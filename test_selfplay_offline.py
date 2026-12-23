import unittest
import collections
import random
import numpy as np
import torch
from agents.shared_action_network import SharedActionNetwork
from selfplay_schedule import selection,PROBABILITIES,OPPONENTS,stage_at
from selfplay_policy import freeze_network,sample_action

class TestSelfPlay(unittest.TestCase):
    def test_distribution(self):
        pool=['base','stage1','stage2','parent'];n=20000
        for group,weights in PROBABILITIES.items():
            count=collections.Counter(selection(12,1,i,group,pool)[0] for i in range(n))
            for name,w in zip(OPPONENTS,weights):
                self.assertLess(abs(count[name]/n-w),.02)
    def test_history(self):
        pool=['base','stage1','stage2','parent'];choices={selection(12,1,i,'historical',pool)[1] for i in range(200)}
        self.assertEqual(choices,set(pool[:-1]));self.assertEqual(selection(12,1,0,'latest',pool),('latest','parent'))
        pool.append('new');self.assertEqual(selection(12,1,0,'latest',pool),('latest','new'))
    def test_rng_schedule(self):
        pool=['a','b'];state=random.getstate();a=selection(12,9,0,'hybrid',pool);self.assertEqual(state,random.getstate());self.assertEqual(a,selection(12,9,0,'hybrid',pool))
    def test_invalid_pool(self):
        for pool in ([],['x'],['x','x']):
            with self.assertRaises(ValueError):selection(12,9,0,'hybrid',pool)
    def test_stage(self):
        self.assertEqual([stage_at(i,2048) for i in (0,2047,2048,4095,4096,6144)],[0,0,1,1,2,2])
    def test_frozen(self):
        net=SharedActionNetwork();frozen=freeze_network(net);before=[p.clone() for p in frozen.parameters()]
        with torch.no_grad():
            for p in net.parameters():p.add_(1.)
        self.assertFalse(frozen.training)
        for p,b in zip(frozen.parameters(),before):self.assertFalse(p.requires_grad);self.assertTrue(torch.equal(p,b))
    def test_policy_rng(self):
        net=freeze_network(SharedActionNetwork());obs=np.ones(1942,np.float32);mask=np.zeros(27,bool);mask[[0,8,26]]=True
        t=torch.random.get_rng_state().clone();a=np.random.default_rng(123);b=np.random.default_rng(123)
        x=[sample_action(net,obs,mask,a) for _ in range(64)];y=[sample_action(net,obs,mask,b) for _ in range(64)]
        self.assertEqual(x,y);self.assertTrue(set(x)<=set(np.flatnonzero(mask)));self.assertTrue(torch.equal(t,torch.random.get_rng_state()))
        mask[:]=False;mask[26]=True;self.assertEqual(sample_action(net,obs,mask,a),26)
    def test_invalid_observation(self):
        net=freeze_network(SharedActionNetwork());rng=np.random.default_rng(1)
        with self.assertRaises(ValueError):sample_action(net,np.zeros(1942),np.zeros(27),rng)
        with self.assertRaises(ValueError):sample_action(net,np.full(1942,np.nan),np.ones(27),rng)

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
