from pathlib import Path
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluation_plan import due, groups_for, load_plan, target_metrics, save_snapshot


class TestSchedule(unittest.TestCase):
    def test_union(self):
        rule = dict(every=3, rounds=[1], final=True)
        self.assertEqual([i for i in range(6) if due(rule,i,i==5)], [0,1,3,5])
        self.assertFalse(due({}, 0, True))
        plan = {'tests': {'a': {'full': {'final':True}, 'target': {'every':1}}}}
        self.assertEqual(groups_for(plan,'a',1,False), {'target'})
        self.assertIn('hierarchy', groups_for(plan,'a',2,True))

    def test_bad_rules(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'plan.json'
            for bad in [{'every':0},{'final':'false'},{'rounds':[-1]}, {'unknown':5}, {}]:
                f.write_text(json.dumps({'tests':{'a':{'full':bad}}}))
                with self.assertRaises(ValueError):
                    load_plan(f,['a.csv'],None)
            f.write_text(json.dumps({'tests':{'a':{'target':{'final':True}}}}))
            for paths, target in [(['a.csv'],None), (['b.csv'],'ec'), (['a.csv','a.csv'],'ec')]:
                with self.assertRaises(ValueError):
                    load_plan(f,paths,target)

    def test_auto(self):
        for target, name, step in [('1.2.3.4', 'target', 1), (None, 'classification', 10)]:
            plan = load_plan('auto', ['a.csv', 'b.csv'], target)
            self.assertEqual(groups_for(plan, 'a', step, False), {name})
            self.assertTrue(due(plan['snapshots'], 3, False))
            self.assertIn('ranking', groups_for(plan, 'b', 0, False))
            self.assertIn('hierarchy', groups_for(plan, 'a', 7, True))
        self.assertEqual(load_plan('auto', None, None)['tests'], {})

    def test_snapshot_precedence(self):
        net = torch.nn.Linear(2, 1)
        pool = SimpleNamespace(labeled_indices=[2, 0],
                               query_dataset=SimpleNamespace(full_list=['a', 'b', 'c']))
        with tempfile.TemporaryDirectory() as d, patch.dict('os.environ', SNAP_ROUNDS='1, 3'):
            folder = Path(d)
            ids = folder / 'labeled_ids.json'
            with patch('torch.save', wraps=torch.save) as write:
                def run(plan):
                    rounds = []
                    for i in range(5):
                        before = write.call_count
                        save_snapshot(plan, i, i == 4, d, net, pool)
                        if write.call_count != before:
                            self.assertEqual(write.call_count, before + 1)
                            rounds.append(i)
                    return rounds
                self.assertEqual(run(None), [1, 3, 4])
                self.assertFalse(ids.exists())
                self.assertEqual(run({'tests': {}}), [])
                self.assertEqual(run({'snapshots': {'rounds': [2]}}), [2])
                self.assertEqual(json.loads(ids.read_text()), ['c', 'a'])
                write.side_effect = OSError('write failure')
                with self.assertRaises(OSError):
                    save_snapshot({'snapshots': {'final': True}}, 4, True, d, net, pool)

    def test_zero_support(self):
        m=target_metrics([['X'],['Y']],[['X'],['Z']],'Z')
        self.assertEqual(m['fp'],1)
        self.assertIsNone(m['recall'])
        self.assertIsNone(m['f1'])
