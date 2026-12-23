import unittest
from specialist_schedule import stage_at,selection,probabilities
class ScheduleTests(unittest.TestCase):
    def test_boundaries(self):
        b=2048
        for i in range(4):
            self.assertEqual(stage_at(i*b,b),i)
            self.assertEqual(stage_at((i+1)*b-1,b),i)
        self.assertEqual(stage_at(4*b,b),3)
    def test_opponents(self):
        for i in range(4):
            self.assertEqual(selection(i*32768,32768),(i,'random' if i==0 else 'heuristic'))
            self.assertEqual(sum(probabilities(i)),1.)
    def test_invalid(self):
        for args in [(-1,2048),(0,0)]:
            with self.assertRaises(ValueError):stage_at(*args)
        with self.assertRaises(ValueError):probabilities(4)
if __name__=='__main__':unittest.main()
