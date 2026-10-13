"""Offline regression checks. No API calls, credentials or fabricated benchmark data."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from agent import run_task, _answer_matches
from check import summarize, wilson
from tasks import TASKS
from tools import nearest_place, place_details

def response(name=None, args='{}', text=None):
    calls = [NS(id='call1', function=NS(name=name, arguments=args))] if name else None
    return NS(usage=NS(prompt_tokens=10, completion_tokens=5),
              choices=[NS(message=NS(content=text, tool_calls=calls))])

class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []
        self.chat = NS(completions=self)
    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

class RegressionTests(unittest.TestCase):
    def run_fake(self, replies, task=TASKS[0], **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(replies)
            path = Path(tmp) / 'test.jsonl'
            result = run_task(task, client_obj=client, log_path=path, **kwargs)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['run_id'], result['run_id'])
            return result, client

    def test_success_usage_and_repeat(self):
        r, c = self.run_fake([response('count_places', '{"kind":"аптеки"}'), response(text='2 аптеки')], repeat=3, model='gpt-5-mini')
        self.assertTrue(r['success'])
        self.assertEqual((r['total_tokens'], r['repeat']), (30, 3))
        self.assertNotIn('temperature', c.requests[0])

    def test_error_is_observation_and_recovery(self):
        r, c = self.run_fake([response('count_places', '{"kind":"pharmacy"}'),
                             response('place_details', '{"place_id":999}'), response(text='2 аптеки')])
        self.assertTrue(r['success'])
        self.assertFalse(json.loads(c.requests[-1]['messages'][-1]['content'])['ok'])

    def test_invalid_json_and_step_limit(self):
        r, _ = self.run_fake([response('count_places', '{')], max_steps=1)
        self.assertFalse(r['success'])
        self.assertIn('MaxStepsExceeded', r['error'])
        self.assertFalse(r['tool_events'][0]['ok'])

    def test_api_failure_after_correct_call(self):
        r, _ = self.run_fake([response('count_places', '{"kind":"pharmacy"}'), RuntimeError('offline')])
        self.assertTrue(r['tool_choice_correct'])
        self.assertFalse(r['success'])

    def test_corrected_first_choice(self):
        r, _ = self.run_fake([response('find_places', '{"kind":"pharmacy"}'),
                             response('count_places', '{"kind":"pharmacy"}'), response(text='2 аптеки')])
        self.assertFalse(r['tool_choice_correct'])
        self.assertTrue(r['success'])

    def test_wrong_final_answer(self):
        r, _ = self.run_fake([response('count_places', '{"kind":"pharmacy"}'), response(text='3 аптеки')])
        self.assertTrue(r['tool_choice_correct'])
        self.assertFalse(r['success'])

    def test_quoted_place_name(self):
        self.assertTrue(_answer_matches('T03', 'Кафе «Утро»'))

    def test_details_required(self):
        r, _ = self.run_fake([response('find_places', '{"kind":"pharmacy"}'), response(text='Готово')], task=TASKS[8])
        self.assertFalse(r['success'])

    def test_metrics(self):
        rows = [dict(task_id='T', success=v, tool_choice_correct=True,
                     input_tokens=10, output_tokens=5, total_tokens=15, cost_rub=0, steps=2)
                for v in (True, True, False)]
        s = summarize(rows, 'test')
        self.assertAlmostEqual(s['pass_at_1'], 2/3, places=4)
        self.assertEqual(s['pass3'], 0)
        self.assertIsNone(summarize(rows[:1], 'test')['pass3'])
        self.assertAlmostEqual(wilson(30,30)[0], .88648, places=4)

    def test_coordinate_validation(self):
        self.assertEqual(nearest_place(47.222,39.718,'park')['distance_m'],252)
        for lat in (float('nan'),91,True):
            with self.assertRaises(ValueError): nearest_place(lat,39,'park')
        with self.assertRaises(ValueError): place_details(True)

if __name__ == '__main__':
    unittest.main()
