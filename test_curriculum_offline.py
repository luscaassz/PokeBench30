"""No simulator, torch or gym needed. Tests schedule and parent manifest."""
import json
import math
import unittest
from collections import Counter
from pathlib import Path
from curriculum_schedule import GROUPS, OPPONENTS, STAGES, MIXED, stage_at, probabilities, selection

class ScheduleTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual([stage_at(x,2048) for x in (0,2047,2048,4095,4096,6143,6144)],[0,0,1,1,2,2,2])
        with self.assertRaises(ValueError):stage_at(-1,2048)
    def test_probabilities(self):
        for group in GROUPS:
            for stage in range(3):
                p=probabilities(group,stage)
                self.assertAlmostEqual(sum(p),1.)
                self.assertTrue(all(0<=x<=1 for x in p))
        for i in range(3):self.assertAlmostEqual(MIXED[i],sum(s[i] for s in STAGES)/3)
    def test_distribution_and_repeat(self):
        for group in GROUPS:
            for stage in range(3):
                values=[selection(2026121442,1,i,group,stage*2048,2048) for i in range(10000)]
                self.assertTrue(all(s==stage for s,_ in values))
                self.assertEqual(values[:100],[selection(2026121442,1,i,group,stage*2048,2048) for i in range(100)])
                counts=Counter(n for _,n in values)
                for name,p in zip(OPPONENTS,probabilities(group,stage)):
                    if p==0:self.assertEqual(counts[name],0)
                    else:self.assertLess(abs(counts[name]/len(values)-p),.025)
    def test_group_fixed(self):
        for i in range(100):
            for step in (0,2048,4096):
                self.assertEqual(selection(4,9,i,'random',step,2048)[1],'random')
                self.assertEqual(selection(4,9,i,'heuristic',step,2048)[1],'heuristic')
    def test_manifest(self):
        m=json.loads(Path(__file__).with_name('curriculum_parent_manifest.json').read_text())
        self.assertEqual({(r['seed'],r['label']) for r in m['models']},{(s,f'v2_shared_gen{g}') for s in (42,43,44) for g in (1,9)})
        self.assertEqual(len(m['models']),6)
        for r in m['models']:
            self.assertEqual(r['parameters'],114818)
            for k in ('checkpoint_sha256','config_sha256'):self.assertEqual(len(r[k]),64)

if __name__=='__main__':unittest.main(verbosity=2)
