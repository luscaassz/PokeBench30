"""Pure tests: no simulator, torch or SB3 required."""
import unittest, tempfile, json, copy
from pathlib import Path
from types import SimpleNamespace
from evaluate_selfplay import validate_block, atomic_json, load, FINAL_LABELS, INTERMEDIATE_LABELS, summary
from reproducibility.scenarios import create_scenario
from selfplay_audit_v2 import validate_terminal

class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.sc=create_scenario(1,30,20261214)
        self.cfg=dict(labels=['parent_base_gen1','hybrid_final_gen1'],repeat=2,training_seed=42,opponent='seeded_random',deterministic=False,models={'parent_base_gen1':dict(checkpoint_sha256='p',additional_steps=0),'hybrid_final_gen1':dict(checkpoint_sha256='c',additional_steps=98304)})
        def teams(row, hashes):
            for role in ('agent','opponent'):
                seed=row[role+'_team_seed'];h=row[role+'_team_hash']
                if hashes.setdefault(seed,h)!=h:raise RuntimeError('Team mismatch')
        def repeat(a,b):
            if any(a[k]!=b[k] for k in ('result','turns','steps','reward','trajectory_hash','audit_turns','turn_validation')):raise RuntimeError('Repeat mismatch')
        self.paired=SimpleNamespace(validate_team_mapping=teams,validate_repeat=repeat)
        self.rows=[]
        for o in ('A','B'):
            for label in self.cfg['labels']:
                for rep in (1,2):
                    r={k:self.sc[k] for k in ('master_seed','scenario_id','scenario_index','generation','battle_seed','policy_seed','opponent_seed')}
                    group,stage,_=label.split('_');seeds=[self.sc['team_p1_seed'],self.sc['team_p2_seed']];h=['h1','h2']
                    if o=='B':seeds.reverse();h.reverse()
                    r.update(model=label,group=group,checkpoint_stage=stage,orientation=o,repeat=rep,ticket_id=str(len(self.rows)),training_seed=42,training_generation=1,opponent='seeded_random',deterministic=False,model_sha256=self.cfg['models'][label]['checkpoint_sha256'],additional_steps=self.cfg['models'][label]['additional_steps'],agent_team_seed=seeds[0],opponent_team_seed=seeds[1],agent_team_hash=h[0],opponent_team_hash=h[1],result='win',win=1,turns=20,audit_turns=20,turn_validation='exact',steps=27,reward=1.,trajectory_hash='trace')
                    self.rows.append(r)
    def check(self,rows):validate_block(rows,self.sc,self.cfg,self.paired)
    def test_labels(self):self.assertEqual((len(FINAL_LABELS),len(INTERMEDIATE_LABELS)),(10,16))
    def test_commit_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'block.json';self.check(self.rows);atomic_json(path,self.rows);self.check(load(path))
    def test_missing(self):
        with self.assertRaises(RuntimeError):self.check(self.rows[:-1])
    def test_bad_repeat(self):
        rows=copy.deepcopy(self.rows);rows[1]['steps']+=1
        with self.assertRaises(RuntimeError):self.check(rows)
    def test_bad_checkpoint(self):
        rows=copy.deepcopy(self.rows);rows[0]['model_sha256']='wrong'
        with self.assertRaises(RuntimeError):self.check(rows)
    def test_bad_team(self):
        rows=copy.deepcopy(self.rows);rows[0]['agent_team_hash']='wrong'
        with self.assertRaises(RuntimeError):self.check(rows)
    def test_summary(self):self.assertEqual(sum(x['battles'] for x in summary(self.rows)),4)
    def test_neural_opponent_hash(self):
        self.cfg['opponent']='latest_final_gen1'
        self.cfg['models']['latest_final_gen1']=dict(checkpoint_sha256='neural',additional_steps=98304)
        for row in self.rows:row.update(opponent='latest_final_gen1',opponent_model_sha256='neural')
        self.check(self.rows)
        self.rows[0]['opponent_model_sha256']='bad'
        with self.assertRaises(RuntimeError):self.check(self.rows)
    def test_endless(self):
        for row in self.rows[:2]:row.update(turn_validation='gen1_endless_battle',turns=145,audit_turns=146,result='draw',win=0)
        self.check(self.rows)
        self.rows[0]['audit_turns']=147
        with self.assertRaises(RuntimeError):self.check(self.rows)
    def test_turn_limit(self):
        audit={'endType':'normal','data':{'turns':1001,'winner':''},'roomLog':'|turn|1000\n|message|It is turn 1000. You have hit the turn limit!\n|tie|'}
        self.assertEqual(validate_terminal(audit,'draw','draw',1000),'turn_limit_1000')
        audit['roomLog']='|turn|1000\n|tie|'
        with self.assertRaises(RuntimeError):validate_terminal(audit,'draw','draw',1000)
if __name__=='__main__':unittest.main()
