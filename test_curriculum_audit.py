import copy
import unittest
from curriculum_audit import validate_terminal, LIMIT_MESSAGE


def sample():
    return {'request':{'ticket_id':'synthetic'}, 'roomid':'synthetic',
            'endType':'normal','data':{'winner':'','turns':1001},
            'roomLog':'|turn|999\n|turn|1000\n|move|p1a: A|Splash\n'+LIMIT_MESSAGE+'\n|\n|tie\n'}


class AuditTests(unittest.TestCase):
    def test_normal(self):
        a=sample();a['data']={'winner':'p1','turns':42}
        self.assertEqual(validate_terminal(a,'win','win',42),'exact')
    def test_auto_tie(self):
        self.assertEqual(validate_terminal(sample(),'draw','draw',1000),'turn_limit_1000')
    def test_result_mismatch(self):
        with self.assertRaises(RuntimeError):validate_terminal(sample(),'draw','loss',1000)
    def test_other_turns(self):
        for n in (999,1001,1002):
            a=sample();a['data']['turns']=1002 if n==1001 else 1001
            with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',n)
    def test_missing_marker(self):
        a=sample();a['roomLog']=a['roomLog'].replace(LIMIT_MESSAGE,'|message|different')
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',1000)
    def test_missing_tie(self):
        a=sample();a['roomLog']=a['roomLog'].replace('|tie','|win|p1')
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',1000)
    def test_bad_audit(self):
        for key,value in [('winner','p1'),('turns',1002)]:
            a=sample();a['data'][key]=value
            with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',1000)
        a=sample();a['endType']='forfeit'
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',1000)
    def test_wrong_public_turn(self):
        a=sample();a['roomLog']=a['roomLog'].replace('|turn|1000','|turn|999')
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',1000)
    def test_marker_order(self):
        a=sample();a['roomLog']='|turn|1000\n|tie\n'+LIMIT_MESSAGE
        with self.assertRaises(RuntimeError):validate_terminal(a,'draw','draw',1000)

if __name__=='__main__':unittest.main(verbosity=2)
