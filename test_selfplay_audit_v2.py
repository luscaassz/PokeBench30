import unittest
from selfplay_audit_v2 import validate_terminal,GEN1_MARKER
from curriculum_audit import LIMIT_MESSAGE

def sample():
    return {'request':{'ticket_id':'synthetic','format':'gen1randombattle'},'endType':'normal','data':{'winner':'','turns':981},'roomLog':'|turn|980\n|move|p1a: A|Splash\n'+GEN1_MARKER+'\n|tie\n'}

class Tests(unittest.TestCase):
    def test_gen1(self):self.assertEqual(validate_terminal(sample(),'draw','draw',980),'gen1_endless_battle')
    def test_old_limit(self):
        a=sample();a['data']['turns']=1001;a['roomLog']='|turn|1000\n'+LIMIT_MESSAGE+'\n|tie'
        self.assertEqual(validate_terminal(a,'draw','draw',1000),'turn_limit_1000')
    def test_exact(self):self.assertEqual(validate_terminal(sample(),'draw','draw',981),'exact')
    def test_missing_marker(self):
        a=sample();a['roomLog']=a['roomLog'].replace(GEN1_MARKER,'|bigerror|warning')
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',980)
    def test_wrong_format(self):
        a=sample();a['request']['format']='gen9randombattle'
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',980)
    def test_wrong_turn(self):
        with self.assertRaises(RuntimeError):validate_terminal(sample(),'draw','draw',979)
    def test_wrong_result(self):
        with self.assertRaises(RuntimeError):validate_terminal(sample(),'draw','loss',980)
    def test_wrong_end(self):
        a=sample();a['endType']='forfeit'
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',980)
    def test_wrong_winner(self):
        a=sample();a['data']['winner']='p1'
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',980)
    def test_marker_order(self):
        a=sample();a['roomLog']='|turn|980\n|tie\n'+GEN1_MARKER
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',980)
    def test_wrong_public_turn(self):
        a=sample();a['roomLog']=a['roomLog'].replace('|turn|980','|turn|979')
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',980)
    def test_multiple_endings(self):
        a=sample();a['roomLog']+='|win|p1\n'
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',980)
if __name__=='__main__':unittest.main(verbosity=2)
