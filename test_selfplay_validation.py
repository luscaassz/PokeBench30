"""Synthetic validator regression; no Showdown or SB3 required."""
import unittest,tempfile,json,csv
from pathlib import Path
from unittest.mock import patch
import validate_selfplay_run as v
from selfplay_schedule import selection,stage_at,OPPONENTS,probabilities
from reproducibility.scenarios import create_scenario

class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.folder=self.root/'results'/'selfplay_v1'/'fake';self.folder.mkdir(parents=True)
        ck=self.root/'checkpoints'/'selfplay_v1'/'fake';ck.mkdir(parents=True)
        self.parents=[({'label':n,'checkpoint_sha256':n},None) for n in ['base','s1','s2','parent']]
        initial=[r['label'] for r,p in self.parents];pool={r['label']:dict(sha256=r['checkpoint_sha256'],published_step=0,source=r) for r,p in self.parents}
        snapshots={}
        for n,step in [('pool_002048',2048),('stage_1',2048),('pool_004096',4096),('stage_2',4096),('stage_3',6144),('final_model',6144)]:
            p=ck/(n+'.zip');p.write_text(n);snapshots[n]=dict(sha256=v.file_hash(p),additional_steps=step)
            if n.startswith('pool_'):pool[n]=dict(sha256=snapshots[n]['sha256'],published_step=step,source=n)
        stats={k:{str(s):{n:0 for n in OPPONENTS} for s in (1,2,3)} for k in ('transitions_by_actual_stage','transitions_by_episode_start_stage','episodes_started','episodes_finished')}
        stats.update(transitions=6144,completed_episodes=6,started_episodes=7,unfinished_episode_steps=0)
        starts=[];episodes=[];mon=[]
        for i in range(7):
            pos=i*1024;stage=stage_at(pos,2048)+1;avail=initial+[n for n,x in pool.items() if 0<x['published_step']<pos];name,snap=selection(2026121542,1,i,'hybrid',avail)
            r=dict(episode=i,start_step=pos,start_stage=stage,ticket_id=f't{i}',opponent=name,opponent_snapshot=snap or '',opponent_checkpoint_sha256=pool[snap]['sha256'] if snap else '',pool_at_start=json.dumps(avail));starts.append(r)
            stats['episodes_started'][str(stage)][name]+=1
            if i==6:continue
            scenario=create_scenario(1,i,2026121542)
            episodes.append({**r,**{k:scenario[k] for k in ('scenario_id','battle_seed','team_p1_seed','team_p2_seed','opponent_seed')},'steps':1024,'end_step':pos+1024,'result':'win','turns':800,'audit_turns':800,'turn_validation':'exact','orientation':'B' if i%2 else 'A','reward':1})
            mon.append(dict(r=1,l=1024,result='win',turns=800,opponent=name,start_stage=stage,episode_start_step=pos))
            for k in ('transitions_by_actual_stage','transitions_by_episode_start_stage'):stats[k][str(stage)][name]+=1024
            stats['episodes_finished'][str(stage)][name]+=1
        self.cfg=dict(status='complete',actual_additional_steps=6144,statistics=stats,stage_steps=2048,snapshot_steps=2048,training_master_seed=2026121542,seed=42,gen=1,group='hybrid',stage_probabilities=[dict(zip(OPPONENTS,probabilities('hybrid',s))) for s in range(3)],source_sha256={},parent=self.parents[-1][0],initial_pool=initial,pool=pool,snapshots=snapshots)
        (self.folder/'config.json').write_text(json.dumps(self.cfg))
        self.starts=starts
        for fn,rs in [('episode_starts.csv',starts),('episodes.csv',episodes),('monitor.csv',mon)]:self.write(fn,rs)
    def write(self,fn,rs):
        with (self.folder/fn).open('w',newline='') as f:
            if fn=='monitor.csv':f.write('#{}\n')
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    def check(self):
        with patch.object(v,'ROOT',self.root),patch.object(v,'parent_records',return_value=({},self.parents)):return v.validate(self.folder)
    def test_complete(self):self.check()
    def test_future_snapshot_rejected(self):
        self.starts[2]['pool_at_start']=json.dumps(['base','s1','s2','parent','pool_002048']);self.write('episode_starts.csv',self.starts)
        with self.assertRaisesRegex(RuntimeError,'Pool publication timing'):self.check()
    def test_wrong_hash_rejected(self):
        self.cfg['snapshots']['stage_1']['sha256']='bad';(self.folder/'config.json').write_text(json.dumps(self.cfg))
        with self.assertRaisesRegex(RuntimeError,'Snapshot mismatch'):self.check()
    def tearDown(self):self.tmp.cleanup()
if __name__=='__main__':unittest.main()
