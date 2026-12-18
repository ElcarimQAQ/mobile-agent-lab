import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app.run_handler import RunHandler
from utils.pickle_utils import load_gzip_pickle


class RunTimingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.now = 0
        self.policy, self.processor = Mock(), Mock()
        with patch('app.run_handler.DeviceManager'), patch.object(
            RunHandler, '_create_policy_and_processor', return_value=(self.policy, self.processor)
        ):
            self.handler = RunHandler('private-device', tmp.name, ep_config={'step_limit': 3})
        context = self.handler.runtime_context
        context.update_action_description = lambda *_: context.action_description.append('test')
        self.handler.req_from_client = lambda: self.advance(40, {'screenshot_str': 'YQ=='})
        self.processor.process.side_effect = lambda *_: self.advance(10, {})
        self.handler.rsp_to_client = lambda _: self.advance(75, True)

    def advance(self, ms, result=None):
        self.now += ms
        return result

    def run_task(self, actions):
        decisions = iter(actions)
        self.policy.get_next_action.side_effect = lambda _: self.advance(
            1500, (next(decisions), None, 'private-response', '', '')
        )
        with patch('app.run_handler.time.perf_counter', side_effect=lambda: self.now / 1000), \
                patch('app.run_handler.time.sleep', side_effect=lambda s: self.advance(1000 * s)) as wait:
            result = self.handler.run('private-task')
        return result, wait

    def test_phases_and_terminal_step(self):
        supervisor = self.handler.reflection_supervisor = Mock(max_retries=1)
        supervisor.judge_action.side_effect = lambda **_: self.advance(120, {'verdict': 'CORRECT'})
        with patch.dict(sys.modules, {'verify.reflection_supervisor': Mock()}):
            result, wait = self.run_task([{'action_type': 'INPUT', 'input': 'private-chat'}, {'action_type': 'SUCCESS'}])
        self.assertEqual(result, (True, 'success', None))
        wait.assert_called_once_with(2.5)
        path = next(self.root.glob('*/timing.json'))
        raw = path.read_text(encoding='utf-8')
        self.assertNotIn('private', raw)
        report = json.loads(raw)
        self.assertEqual(report['totals_ms'], dict(capture=80, prepare=20, policy=3000, reflection=240,
                                                  save=0, action=75, settle=2500, total=5915))
        self.assertEqual(report['run_ms'], 5915)
        self.assertEqual(report['steps_ms'][1]['settle'], 0)
        trace = load_gzip_pickle(str(path.with_name('trajectory.pkl.gz')))
        self.assertEqual(trace['episode_data'][0]['timing_ms'], report['steps_ms'][0])
        self.assertAlmostEqual(trace['episode_data'][0]['step_time'], 4.245)

    def test_interrupted_screenshot(self):
        self.handler.req_from_client = lambda: self.advance(123, {'ep_end': True})
        result, wait = self.run_task([])
        self.assertEqual(result[1], 'screenshot_failed')
        wait.assert_not_called()
        totals = json.loads(next(self.root.glob('*/timing.json')).read_text())['totals_ms']
        self.assertEqual(totals['capture'], 123)
        self.assertEqual(totals['total'], 123)
        self.assertEqual(totals['policy'], 0)

    def test_timing_write_failure_does_not_change_outcome(self):
        with self.assertLogs(self.handler.logger, level='WARNING'), \
                patch('app.run_handler.json.dump', side_effect=OSError(28, 'full disk')):
            result, wait = self.run_task([{'action_type': 'CallUser', 'input': 'question'}])
        self.assertEqual(result, (False, 'call_user', 'question'))
        wait.assert_not_called()
