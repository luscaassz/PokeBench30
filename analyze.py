import hashlib,zipfile,json,pandas as pd,numpy as np,sys
from pathlib import Path
from scipy.stats import t
from pandas.testing import assert_frame_equal
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../curriculum_evaluation.zip')
out=Path(__file__).resolve().parent
z=zipfile.ZipFile(src); names=z.namelist(); frames=[]; tests=[]; runs=[]; models={}; codes=set(); versions=set()
for n in names:
 if not n.endswith('config.json'): continue
 p=n.rsplit('\\',1)[0]; c=json.loads(z.read(n)); s=json.loads(z.read(p+'\\status.json')); d=pd.read_csv(z.open(p+'\\battles.csv')); blocks=[x for x in names if x.startswith(p+'\\blocks\\') and x.endswith('.json')]; b=pd.DataFrame([r for x in blocks for r in json.loads(z.read(x))]);
 assert_frame_equal(d.sort_values('ticket_id').reset_index(drop=True),b[d.columns].sort_values('ticket_id').reset_index(drop=True),check_dtype=False,rtol=1e-12,atol=1e-12)
 assert s['status']=='complete' and len(d)==s['battles']==len(c['labels'])*len(c['gens'])*c['scenarios']*2*c['repeat']
 assert len(blocks)==len(c['gens'])*c['scenarios']
 assert not d.duplicated(['generation','scenario_index','orientation','model','repeat']).any()
 assert set(d.model)==set(c['labels']) and set(d.generation)==set(c['gens']) and set(d.scenario_index)==set(range(c['start_index'],c['start_index']+c['scenarios'])) and set(d.orientation)=={'A','B'} and set(d['repeat'])==set(range(1,c['repeat']+1))
 for k in ['training_seed','master_seed','opponent','deterministic']: assert (d[k]==c[k]).all()
 for label,m in c['models'].items():
  k=(c['training_seed'],label); assert k not in models or models[k]==m; models[k]=m; assert (d.loc[d.model==label,'model_sha256']==m['checkpoint_sha256']).all()
 assert (d.win==(d.result=='win').astype(int)).all()
 codes.add((json.dumps(c['expected_source_sha256'],sort_keys=True),c['evaluator_sha256'])); versions.add(json.dumps(c['versions'],sort_keys=True))
 phase='validation' if c['repeat']==2 else 'intermediate' if all('stage' in l for l in c['labels']) else 'final'
 assert c['master_seed']==20261214 and not c['deterministic']
 if phase=='validation':
  assert c['training_seed']==43 and c['scenarios']==1 and c['start_index']==0 and c['gens']==[1,9] and len(c['labels'])==26
  a=d[d['repeat']==1].sort_values(['generation','scenario_index','orientation','model']).reset_index(drop=True); b=d[d['repeat']==2].sort_values(['generation','scenario_index','orientation','model']).reset_index(drop=True)
  cols=['generation','scenario_index','orientation','model','result','turns','audit_turns','steps','reward','trajectory_hash','input_log_hash','agent_team_hash','opponent_team_hash','model_sha256']; assert_frame_equal(a[cols],b[cols],check_dtype=False); tests.append(d)
 else:
  assert c['repeat']==1 and c['scenarios']==10 and c['start_index']==30 and c['gens']==(list(range(1,10)) if phase=='final' else [1,9]) and len(c['labels'])==(10 if phase=='final' else 16)
  frames.append(d)
 runs.append(dict(run=p,phase=phase,seed=c['training_seed'],opponent=c['opponent'],battles=len(d),blocks=len(blocks)))
d=pd.concat(frames,ignore_index=True); v=pd.concat(tests,ignore_index=True); rr=pd.DataFrame(runs); assert len(codes)==len(versions)==1 and len(models)==78 and len(d)==21960 and len(v)==624 and not pd.concat([d,v]).ticket_id.duplicated().any(); assert len(rr)==21 and not rr.duplicated(['phase','seed','opponent']).any(); assert not d.duplicated(['training_seed','model','opponent','generation','scenario_index','orientation']).any()
for data in [d,v]:
 key=['generation','scenario_index','orientation']; cols=['battle_seed','policy_seed','opponent_seed','agent_slot','agent_team_seed','opponent_team_seed','agent_team_hash','opponent_team_hash']; assert data.groupby(key)[cols].nunique().max().max()==1
 a=data[data.orientation=='A'].drop_duplicates(['generation','scenario_index']).set_index(['generation','scenario_index']).sort_index(); b=data[data.orientation=='B'].drop_duplicates(['generation','scenario_index']).set_index(['generation','scenario_index']).sort_index(); assert (a.agent_team_hash==b.opponent_team_hash).all() and (a.opponent_team_hash==b.agent_team_hash).all(); assert (a.battle_seed==b.battle_seed).all()
f=d[d.checkpoint_stage.isin(['base','final'])].copy(); e=d[d.generation.isin([1,9])].copy(); e['stage']=e.checkpoint_stage.map({'base':0,'stage1':1,'stage2':2,'final':3}); print('stage labels',d.checkpoint_stage.value_counts().to_dict()); print('result',d.result.value_counts().to_dict(),'warn',d.mapping_warnings.sum(),'turn validation',d.turn_validation.value_counts().to_dict())
def agg(data,keys):
 return data.groupby(keys).agg(battles=('win','size'),wins=('win','sum'),win_rate=('win','mean'),turns=('turns','mean'),steps=('steps','mean')).reset_index()
for name,data,keys in [('overall',f,['group']),('by_opponent',f,['group','opponent']),('by_seed',f,['group','training_seed']),('by_generation',f,['group','generation']),('transfer',f,['group','training_generation','generation']),('stage_curves',e,['group','stage','opponent']),('stage_seed',e,['group','stage','training_seed','opponent'])]:
 a=agg(data,keys); a.to_csv(out/(name+'.csv'),index=False); print(name); print(a.to_string(index=False) if name in ['overall','by_opponent','by_seed','stage_curves'] else '')
f['zero_shot']=f.training_generation!=f.generation; a=agg(f,['group','zero_shot']); a.to_csv(out/'zero_shot.csv',index=False);print(a.to_string(index=False))
# Paired differences with training seed as unit; conditional scenario bootstrap on all six models
key=['training_seed','training_generation','generation','scenario_index','orientation','opponent']; wide=f.pivot(index=key,columns='group',values='win'); assert wide.notna().all().all(); rng=np.random.default_rng(42); res=[]
for ga,gb in [('curriculum','mixed'),('curriculum','parent'),('curriculum','random'),('curriculum','heuristic'),('heuristic','mixed'),('mixed','parent'),('heuristic','parent'),('random','parent')]:
 for opp in ['all','seeded_random','max_power','heuristic','zero_shot']:
  x=(wide[ga]-wide[gb]).rename('difference').reset_index();
  if opp=='zero_shot': x=x[x.training_generation!=x.generation]
  elif opp!='all': x=x[x.opponent==opp]
  seed=x.groupby('training_seed').difference.mean()*100; mu=seed.mean(); ci=t.ppf(.975,2)*seed.std(ddof=1)/np.sqrt(3)
  mat=x.groupby(['generation','scenario_index']).difference.mean().unstack().to_numpy(); weights=x.groupby("generation").size().to_numpy(); draws=np.average(mat[np.arange(9)[None,:,None],rng.integers(0,10,size=(20000,9,10))].mean(axis=2),axis=1,weights=weights)*100; lo,hi=np.quantile(draws,[.025,.975]); res.append(dict(a=ga,b=gb,opponent=opp,gain_pp=mu,seed42=seed.loc[42],seed43=seed.loc[43],seed44=seed.loc[44],seed_ci_low=mu-ci,seed_ci_high=mu+ci,scenario_ci_low=lo,scenario_ci_high=hi))
r=pd.DataFrame(res);r.to_csv(out/'contrasts.csv',index=False); print(r.to_string(index=False));
print('win turns',f[f.win==1].groupby('group').turns.mean());print('transfer extremes',agg(f[f.generation.isin([1,9])],['group','training_generation','generation']).to_string(index=False));
d.to_csv(out/'battles_consolidated.csv',index=False);rr.to_csv(out/'run_manifest.csv',index=False);pd.DataFrame(models.values()).to_csv(out/'model_manifest.csv',index=False)

if len(sys.argv)>2:
 tz=zipfile.ZipFile(sys.argv[2]); tc={}
 for n in tz.namelist():
  if n.endswith('config.json'):
   raw=tz.read(n); c=json.loads(raw)
   if c['status']=='complete' and c['stage_steps']==32768: tc[n.split('\\')[-2]]=(c,hashlib.sha256(raw).hexdigest())
 assert len(tc)==24
 for (seed,label),m in models.items():
  if m['folder']!='curriculum_v1':continue
  c,h=tc[m['run']]; assert m['config_sha256']==h and m['checkpoint_sha256']==c['snapshots'][m['snapshot']]['sha256']; parent=models[(seed,'parent_base_gen'+str(c['gen']))]; assert parent['checkpoint_sha256']==c['parent']['checkpoint_sha256'] and c['training_master_seed']!=20261214
 print('Training config and snapshot hashes: PASS (72); parent linkage PASS (24)')
selected=[m for (seed,label),m in models.items() if label.startswith('heuristic_final_')]
(out/'selfplay_parent_candidates.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
