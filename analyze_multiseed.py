import argparse, zipfile, json, pandas as pd, numpy as np, io, pathlib
from scipy.stats import t as student
parser=argparse.ArgumentParser()
parser.add_argument('--evaluation', default='architecture_evaluation_multiseed.zip')
parser.add_argument('--training', default='architecture_training_multiseed.zip')
parser.add_argument('--out', default='pokebench_multiseed_analysis')
args=parser.parse_args()
e=zipfile.ZipFile(args.evaluation); t=zipfile.ZipFile(args.training)
ec=[(n,json.loads(e.read(n))) for n in e.namelist() if n.endswith('config.json')]
tc=[(n,json.loads(t.read(n))) for n in t.namelist() if n.endswith('config.json')]
def readcsv(z,n): return pd.read_csv(io.BytesIO(z.read(n)))
from itertools import product
tr={}; ts=[]; mons=[]
for n,c in tc:
 if c['steps']!=32768: continue
 key=(c['seed'],c['arch'],c['gen']); assert key not in tr; tr[key]=c
 m=pd.read_csv(io.BytesIO(t.read(n.replace('config.json','monitor.csv'))),comment='#')
 m['win']=m.result.eq('win').astype(int); m['steps_end']=m.l.cumsum()
 ts.append(dict(seed=key[0],architecture=key[1],training_generation=key[2],episodes=len(m),wins=m.win.sum(),win_rate=m.win.mean(),last100=m.win.tail(100).mean(),reward=m.r.mean(),last100_reward=m.r.tail(100).mean(),turns=m.turns.mean(),seconds=c['elapsed_seconds'],parameters=c['parameters'],steps=c['actual_steps']))
 mons.append(m.assign(seed=key[0],architecture=key[1],training_generation=key[2]))
assert len(tr)==12
assert len({json.dumps(c['source_sha256'],sort_keys=True) for c in tr.values()})==1
assert len({json.dumps(c['versions'],sort_keys=True) for c in tr.values()})==1
assert len({json.dumps({k:v for k,v in c['hyperparameters'].items() if k!='seed'},sort_keys=True) for c in tr.values()})==1
dfs=[]; manifest=[]; checks=[]; modelhash={}
for n,c in ec:
 s=c.get('training_seed',42); op=c['opponent']
 b=readcsv(e,n.replace('config.json','battles.csv'))
 complete=c['status']=='complete' and c['completed_blocks']==90 and c['repeat']==1
 manifest.append(dict(run=n,seed=s,opponent=op,status=c['status'],rows=len(b),included=complete,recovered_blocks=c.get('recovered_blocks',0)))
 for label, v in c['training_configs'].items():
  assert v==tr[(s,v['arch'],v['gen'])]
  k=(s,label); h=c['model_sha256'][label]; assert modelhash.setdefault(k,h)==h
 if not complete:
  if c['status']=='complete' and c['repeat']==2:
   for _,g in b.groupby(['generation','scenario_index','orientation','model']):
    assert len(g)==2
    for col in ['result','turns','steps','reward','trajectory_hash','input_log_hash','agent_team_hash','opponent_team_hash']: assert g[col].nunique()==1
   checks.append(len(b)//2)
  continue
 assert len(b)==720
 assert set(b.generation)==set(range(1,10)) and set(b.scenario_index)==set(range(10,20))
 assert b.groupby(['generation','scenario_index','orientation','model']).size().eq(1).all()
 assert set(b.model)=={'mlp_gen1','mlp_gen9','shared_gen1','shared_gen9'}
 assert b.win.eq(b.result.eq('win')).all()
 dfs.append(b.assign(seed=s,run=n))
D=pd.concat(dfs,ignore_index=True); T=pd.DataFrame(ts)
assert len(D)==6480 and D.ticket_id.is_unique
assert D.groupby(['seed','generation','scenario_index','orientation','model','opponent']).size().eq(1).all()
for col in ['agent_team_hash','opponent_team_hash','agent_team_seed','opponent_team_seed','battle_seed','policy_seed','opponent_seed']:
 assert D.groupby(['generation','scenario_index','orientation'])[col].nunique().eq(1).all(),col
for n,c in ec:
 if c['status']=='failed':
  f=readcsv(e,n.replace('config.json','battles.csv'))
  r=D[(D.seed==44)&(D.opponent=='heuristic')]
  print('recovered IDs',len(set(f.ticket_id)&set(r.ticket_id)), 'failed rows',len(f))
  a=f[f.ticket_id.isin(r.ticket_id)].set_index('ticket_id').sort_index()
  bb=r[r.ticket_id.isin(a.index)].set_index('ticket_id').sort_index()
  assert a.equals(bb[a.columns]), 'Recovered rows changed'
print('repeat pairs',sum(checks))
print(T.round(4).to_string(index=False))
print(D.groupby(['seed','architecture']).win.agg(['sum','mean']))
print(D.groupby(['opponent','architecture']).win.agg(['sum','mean']))
p=D.groupby(['seed','opponent','architecture']).win.mean().unstack()
p['delta']=p.shared-p.mlp
q=D.groupby(['seed','architecture']).win.mean().unstack()
q['delta']=q.shared-q.mlp
def ci(v):
    v=np.asarray(v)
    return (v.mean(),v.std(ddof=1),*student.interval(.95,len(v)-1,loc=v.mean(),scale=v.std(ddof=1)/np.sqrt(len(v))))
z=D[D.generation!=D.training_generation]
cell=D.groupby(['seed','training_generation','generation','opponent','architecture']).win.mean().unstack()
M=pd.concat(mons,ignore_index=True); M['block']=((M.steps_end-1)//8192+1)
cur=M.groupby(['seed','architecture','training_generation','block']).win.agg(['sum','count','mean']).reset_index()
import pathlib
out=pathlib.Path(args.out)
out.mkdir(exist_ok=True)
D.to_csv(out/'battles_consolidated.csv',index=False)
T.to_csv(out/'training_summary.csv',index=False)
pd.DataFrame(manifest).to_csv(out/'run_manifest.csv',index=False)
cur.to_csv(out/'training_blocks.csv',index=False)
p.reset_index().to_csv(out/'opponent_by_seed.csv',index=False)
q.reset_index().to_csv(out/'architecture_by_seed.csv',index=False)
D.groupby(['seed','architecture','training_generation','generation','opponent']).agg(battles=('win','size'),wins=('win','sum'),win_rate=('win','mean'),mean_turns=('turns','mean'),mean_steps=('steps','mean'),mean_reward=('reward','mean')).reset_index().to_csv(out/'summary_conditions.csv',index=False)
z.groupby(['seed','architecture','training_generation']).win.agg(['size','sum','mean']).reset_index().to_csv(out/'zero_shot.csv',index=False)
cell.reset_index().to_csv(out/'paired_condition_rates.csv',index=False)
cirows=[]
for name,v in [('overall',q.delta),*[(op,g.delta) for op,g in p.groupby('opponent')]]:
 mean,sd,lo,hi=ci(v); cirows.append(dict(scope=name,n_seeds=3,mean_difference=mean,sd_difference=sd,ci95_low=lo,ci95_high=hi))
pd.DataFrame(cirows).to_csv(out/'seed_intervals.csv',index=False)
