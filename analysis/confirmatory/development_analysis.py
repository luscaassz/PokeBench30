"""Validate PokeBench specialist results, then summarize a balanced paired benchmark.
Usage: python analyze.py --evaluation specialists_evaluation.zip --training specialists_training.zip
 --previous pokebench_selfplay_evaluation_analysis.zip --package pokebench_specialist_evaluation_v1.zip
 --output analysis_output
Requires numpy, pandas, matplotlib. No simulator or model deserialization.
"""
import argparse, collections, csv, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

G = list(range(1,10)); SEEDS = [42,43,44]
OPP = ['seeded_random','max_power','heuristic']
ACTIONS = ['switch_actions','move_actions','mega_actions','z_move_actions','dynamax_actions','tera_actions','automatic_actions']
PAIR = ['training_seed','generation','scenario_index','opponent','orientation']
KEY = PAIR + ['training_generation']
REPEAT_FIELDS = ['agent_slot','agent_team_hash','opponent_team_hash','result','turns','steps','reward','trajectory_hash','input_log_hash','audit_turns','turn_validation']
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def archive(path):
    z=zipfile.ZipFile(path)
    require(z.testzip() is None, f'Corrupt archive: {path}')
    names={n.replace('\\','/'):n for n in z.namelist() if not n.endswith(('/', '\\'))}
    require(len(names)==len([n for n in z.namelist() if not n.endswith(('/', '\\'))]),'Duplicate member')
    return z,names
def read(z,names,n):return z.read(names[n])
def load(z,names,n):return json.loads(read(z,names,n))
def csvread(z,names,n):return pd.read_csv(io.BytesIO(read(z,names,n)),float_precision='round_trip',keep_default_na=False)
def scenario(g,i,master):
    def derive(stream):return hashlib.sha256(f'pokebench-v1:{master}:{g}:{i}:{stream}'.encode()).digest()
    def ss(stream):return 'sodium,'+derive(stream)[:16].hex()
    def ps(stream):return int.from_bytes(derive(stream)[:4],'big')
    return dict(master_seed=master,generation=g,scenario_index=i,scenario_id=f'gen{g}_{i:06d}',battle_seed=ss('battle'),
                policy_seed=ps('policy'),opponent_seed=ps('opponent'),team_p1_seed=ss('team_p1'),team_p2_seed=ss('team_p2'))
def frame_equal(a,b):
    a=a.sort_values('ticket_id').reset_index(drop=True)
    b=b.sort_values('ticket_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=True)
def verify(args):
    z,n=archive(args.evaluation);t,tn=archive(args.training);p,pn=archive(args.package);o,on=archive(args.previous)
    mb=read(p,pn,'specialist_eval_manifest.json');m=json.loads(mb)
    model={(r['seed'],r['label']):r for r in m['models']}
    require(len(model)==27,'Model manifest count')
    for (seed,label),r in model.items():
        b=read(t,tn,f"specialists_v1/{r['run']}/config.json");c=json.loads(b)
        require(sha(b)==r['config_sha256'] and c['status']=='complete' and c['actual_steps']==131072 and c['snapshots']['final_model']['sha256']==r['checkpoint_sha256'],'Training config/checkpoint record mismatch')
        require(c['gen']==int(label.split('gen')[-1]) and c['seed']==seed,'Training identity mismatch')
    old=csvread(o,on,'battles_consolidated.csv')
    old=old[old.kind=='final'].copy()
    require(len(old)==16200 and old.master_seed.eq(20261215).all() and old.scenario_index.between(30,39).all() and old.repeat.eq(1).all() and ~old.deterministic.any(),'Prior panel mismatch')
    old_teams={}
    for r in old.itertuples():
        k=f'{r.generation}:{r.scenario_index}'
        ref=m['reference']['blocks'][k]
        require(all(str(getattr(r,f))==ref['scenario'][f] for f in ('scenario_id','battle_seed','policy_seed','opponent_seed')),'Prior scenario discrepancy')
        for role in ('agent','opponent'):
            require(ref['teams'][getattr(r,role+'_team_seed')]==getattr(r,role+'_team_hash'),'Prior team discrepancy')
        old_teams[k]=ref['teams']
    require(len(old_teams)==90,'Prior panel incomplete')
    root='specialist_evaluation_v1'
    require(load(z,n,root+'/validation.json')==dict(status='PASS',conditions=9,models=27,battles=14580,primary=14580,matched_prior_scenarios=90),'Suite receipt mismatch')
    primary=[];smoke=[];runs=[];tickets=set();conditions=set();block_count=0
    for cfgpath in sorted(x for x in n if x.endswith('/config.json')):
        folder=cfgpath.rsplit('/',1)[0];c=load(z,n,cfgpath);s=load(z,n,folder+'/status.json')
        require(c['manifest_sha256']==sha(mb) and c['evaluator_sha256']==sha(read(p,pn,'evaluate_specialists.py')),'Evaluator identity mismatch')
        require(c['expected_source_sha256']==m['expected_source_sha256'] and c['versions']==m['versions'],'Recorded source identity mismatch')
        require(c['master_seed']==20261215 and c['start_index']==30 and not c['deterministic'],'Run panel mismatch')
        aseed,opp=c['training_seed'],c['opponent']
        for label,r in c['models'].items():
            expected=model[aseed,label]
            require({k:r[k] for k in expected}==expected,'Recorded model mismatch')
        is_full=c['repeat']==1 and c['scenarios']==10 and c['gens']==G and c['labels']==[f'specialist_final_gen{g}' for g in G]
        if is_full:
            require((aseed,opp) not in conditions,'Duplicate condition')
            conditions.add((aseed,opp))
        else:
            require(c['repeat']==2 and c['scenarios']==1 and c['gens']==[1,5,9] and c['labels']==[f'specialist_final_gen{g}' for g in [1,5,9]] and aseed==42 and opp=='heuristic','Unknown extra run')
        expected_names=set();allrows=[]
        for g in c['gens']:
            for i in range(c['start_index'],c['start_index']+c['scenarios']):
                f=folder+f'/blocks/gen{g}_{i:06d}.json'
                expected_names.add(f);rows=load(z,n,f)
                expected={(label,ori,rep) for label in c['labels'] for ori in ['A','B'] for rep in range(1,c['repeat']+1)}
                require(len(rows)==len(expected) and {(r['model'],r['orientation'],r['repeat']) for r in rows}==expected,'Block coverage mismatch')
                sc=scenario(g,i,c['master_seed']);first={}
                for r in sorted(rows,key=lambda v:v['repeat']):
                    require(r['ticket_id'] not in tickets,'Repeated ticket');tickets.add(r['ticket_id'])
                    require(all(r[k]==sc[k] for k in ('master_seed','generation','scenario_index','scenario_id','battle_seed','policy_seed','opponent_seed')),'Scenario identity mismatch')
                    seed_pair=[sc['team_p1_seed'],sc['team_p2_seed']][::(-1 if r['orientation']=='B' else 1)]
                    require([r['agent_team_seed'],r['opponent_team_seed']]==seed_pair,'Orientation mismatch')
                    for role in ('agent','opponent'):
                        require(r[role+'_team_hash']==old_teams[f'{g}:{i}'][r[role+'_team_seed']],'Team mismatch across experiments')
                    require(r['training_seed']==aseed and r['opponent']==opp and r['training_generation']==int(r['model'].split('gen')[-1]) and r['model_sha256']==model[aseed,r['model']]['checkpoint_sha256'] and r['group']=='specialist' and r['checkpoint_stage']=='final' and r['additional_steps']==131072 and not r['deterministic'] and not r['opponent_model_sha256'],'Model/condition mismatch')
                    require(r['result'] in ('win','loss','draw') and r['win']==int(r['result']=='win'),'Result mismatch')
                    require(r['turn_validation']=='exact' and r['turns']==r['audit_turns'],'Non-exact audit turns')
                    require(0<r['steps']<=5000 and all(r[k]>=0 for k in ACTIONS) and sum(r[k] for k in ACTIONS)==r['steps'] and np.isfinite(r['reward']),'Action budget/reward mismatch')
                    key=(r['model'],r['orientation'])
                    if r['repeat']==1:first[key]=r
                    else:require(all(r[k]==first[key][k] for k in REPEAT_FIELDS),'Smoke repeat mismatch')
                allrows+=rows
                if is_full:block_count+=1
        require(expected_names=={x for x in n if x.startswith(folder+'/blocks/') and x.endswith('.json')},'Block coverage mismatch')
        require(s==dict(status='complete',battles=len(allrows),primary=len(allrows)//c['repeat']),'Run status mismatch')
        df=pd.DataFrame(allrows);frame_equal(df,csvread(z,n,folder+'/battles.csv'))
        (primary if is_full else smoke).extend(allrows)
        runs.append(dict(run=folder,kind='main' if is_full else 'smoke',training_seed=aseed,opponent=opp,battles=len(allrows),primary=len(allrows)//c['repeat'],blocks=len(expected_names),seconds=df.elapsed_seconds.sum()))
    require(conditions=={(s,o) for s in SEEDS for o in OPP} and block_count==810 and len(primary)==14580 and len(smoke)==36,'Coverage mismatch')
    d=pd.DataFrame(primary);frame_equal(d,csvread(z,n,root+'/battles_consolidated.csv'))
    require(not d.duplicated(KEY).any(),'Repeated primary condition')
    require(d.groupby(['training_seed','training_generation','generation','opponent']).size().eq(20).all(),'Unbalanced cells')
    sm=pd.DataFrame(smoke)
    replay=sm[sm.repeat==1].merge(d,on=KEY,suffixes=('_smoke','_main'),validate='one_to_one')
    require(len(replay)==18 and all(replay[k+'_smoke'].eq(replay[k+'_main']).all() for k in REPEAT_FIELDS if k!='input_log_hash'),'Smoke/main trajectory mismatch')
    input_log_matches=int(replay.input_log_hash_smoke.eq(replay.input_log_hash_main).sum())
    require(not d.ticket_id.isin(old.ticket_id).any(),'Prior ticket collision')
    audit=dict(status='PASS',primary_battles=len(d),full_conditions=len(conditions),blocks=block_count,models=len(model),prior_reference_scenarios=len(old_teams),smoke_battles=len(sm),smoke_primary=18,smoke_trajectory_matches_main=18,smoke_raw_input_log_matches_main=input_log_matches,exact_terminal_records=int(d.turn_validation.eq('exact').sum()),mapping_warnings=int(d.mapping_warnings.sum()),training_configs_matched=len(model),independently_reexecuted_battles=0)
    return d,old,pd.DataFrame(runs),audit

def summarize(d, keys):
    return d.groupby(keys,dropna=False).agg(battles=('win','size'),wins=('win','sum'),losses=('loss','sum'),draws=('draw','sum'),win_rate=('win','mean'),score=('score','mean'),mean_turns=('turns','mean'),mean_steps=('steps','mean'),mean_reward=('reward','mean'),mapping_warnings=('mapping_warnings','sum')).reset_index()

def bootstrap(x):
    # x shape seed x target generation x scenario. The target generations are fixed strata.
    # Same random index samples for all contrasts, resampling both paired orientations and opponents as a block.
    rng=np.random.default_rng(20261216);B=10000
    si=rng.integers(0,3,size=(B,3))
    ci=rng.integers(0,10,size=(B,9,10))
    gi=np.arange(9)[None,None,:,None]
    arr=x[si[:,:,None,None],gi,ci[:,None,:,:]].mean(axis=(1,2,3))
    conditional=x[np.arange(3)[None,:,None,None],gi,ci[:,None,:,:]].mean(axis=(1,2,3))
    return dict(estimate=x.mean(),seed42=x[0].mean(),seed43=x[1].mean(),seed44=x[2].mean(),
                conditional_scenario_lo=np.quantile(conditional,.025),conditional_scenario_hi=np.quantile(conditional,.975),
                seed_scenario_sensitivity_lo=np.quantile(arr,.025),seed_scenario_sensitivity_hi=np.quantile(arr,.975))
def paired_array(values):
    # per seed, target gen, scenario, mean over inseparable orientation and opponent rows
    s=values.groupby(['training_seed','generation','scenario_index']).mean()
    return s.reindex(pd.MultiIndex.from_product([SEEDS,G,range(30,40)],names=s.index.names)).to_numpy().reshape(3,9,10)

def analyze(d,old,runs,audit,out):
    out.mkdir(parents=True,exist_ok=True)
    d=d.copy()
    d['native']=d.training_generation.eq(d.generation)
    d['distance']=(d.training_generation-d.generation).abs()
    d['direction']=np.where(d.native,'native',np.where(d.training_generation<d.generation,'forward','backward'))
    d['draw']=d.result.eq('draw').astype(int);d['loss']=d.result.eq('loss').astype(int);d['score']=d.win+.5*d.draw
    tables={'overall':summarize(d,['group']),'by_opponent':summarize(d,['opponent']),
            'by_training_generation':summarize(d,['training_generation']),'by_test_generation':summarize(d,['generation']),
            'by_seed':summarize(d,['training_seed']),'by_model':summarize(d,['training_seed','training_generation']),
            'transfer':summarize(d,['training_generation','generation','opponent']),
            'transfer_by_seed':summarize(d,['training_seed','training_generation','generation','opponent']),
            'native_zero_shot':summarize(d,['native','opponent']),
            'native_zero_shot_by_seed':summarize(d,['training_seed','native','opponent']),
            'generation_difficulty':summarize(d,['generation','opponent']),
            'by_distance':summarize(d,['distance','opponent']),'by_direction':summarize(d,['direction','opponent']),'runs':runs}
    n=d[d.native].set_index(PAIR).win.rename('native_win')
    transfer=d.join(n,on=PAIR)
    transfer['relative_to_native']=transfer.win-transfer.native_win
    tables['native_relative_by_distance']=transfer.groupby(['distance','opponent']).relative_to_native.agg(['count','mean']).reset_index()
    tables['native_relative_by_direction']=transfer.groupby(['direction','opponent']).relative_to_native.agg(['count','mean']).reset_index()
    tables['native_relative_by_training_generation']=transfer[~transfer.native].groupby(['training_generation','opponent']).relative_to_native.agg(['count','mean']).reset_index()
    tables['native_relative_by_test_generation']=transfer[~transfer.native].groupby(['generation','opponent']).relative_to_native.agg(['count','mean']).reset_index()
    contrasts=[]
    for opp in ['all']+OPP:
        x=transfer[~transfer.native]
        if opp!='all':x=x[x.opponent==opp]
        vals=-x.set_index(PAIR).relative_to_native
        contrasts.append(dict(contrast='native minus mean nonnative',opponent=opp,**bootstrap(paired_array(vals))))
    # Opposite direction of the endpoint pair, centered on destination's native specialist.
    ep=d[d.training_generation.isin([1,9]) & d.generation.isin([1,9])]
    tables['endpoint_transfer']=summarize(ep,['training_generation','generation','opponent'])
    # Compare strictly matched endpoint specialists with earlier model cohorts.
    endpoint=d[d.training_generation.isin([1,9])].set_index(KEY)
    comp=[]
    for group,sub in old.groupby('group'):
        oldwin=sub.set_index(KEY).win
        require(len(oldwin)==len(endpoint) and oldwin.index.is_unique and endpoint.index.difference(oldwin.index).empty,'Prior comparison not balanced')
        v=endpoint.win-oldwin.reindex(endpoint.index)
        for opp in ['all']+OPP:
            x=v if opp=='all' else v[v.index.get_level_values('opponent')==opp]
            # join with matched prior values using keys; old and new share panel.
            prior=oldwin.reindex(x.index)
            comp.append(dict(prior_group=group,opponent=opp,battles=len(x),new_rate=endpoint.win.reindex(x.index).mean(),prior_rate=prior.mean(),**bootstrap(paired_array(x))))
    tables['paired_contrasts']=pd.DataFrame(contrasts)
    tables['comparison_previous']=pd.DataFrame(comp)
    # Overall pooled matrices, each cell n=180; opponent specific n=60.
    for opp in ['all']+OPP:
        x=d if opp=='all' else d[d.opponent==opp]
        rates=x.pivot_table(index='training_generation',columns='generation',values='win',aggfunc='mean')
        rates.to_csv(out/f'matrix_{opp}.csv')
    tables['actions']=d.groupby(['generation','opponent'])[ACTIONS+['steps']].sum().reset_index()
    for a in ACTIONS:tables['actions'][a+'_fraction']=tables['actions'][a]/tables['actions'].steps
    for name,df in tables.items():df.to_csv(out/(name+'.csv'),index=False)
    d.to_csv(out/'battles_consolidated.csv',index=False)
    (out/'validation.json').write_text(json.dumps(audit,indent=2))
    # Editable numeric CSVs are produced regardless of plotting.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.dpi':160,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    gnames=['All opponents','Seeded random','Max power','Heuristic']
    fig,axs=plt.subplots(2,2,figsize=(13,12),layout='constrained')
    for ax,opp,title in zip(axs.ravel(),['all']+OPP,gnames):
        x=d if opp=='all' else d[d.opponent==opp]
        mat=x.pivot_table(index='training_generation',columns='generation',values='win',aggfunc='mean').values*100
        im=ax.imshow(mat,vmin=0,vmax=100,cmap='viridis')
        ax.set_title(title+(' (180 battles/cell)' if opp=='all' else ' (60 battles/cell)'))
        ax.set_xticks(range(9),G);ax.set_yticks(range(9),G)
        ax.set_xlabel('Evaluation generation');ax.set_ylabel('Training generation')
        for i in range(9):
            for j in range(9):
                ax.text(j,i,f'{mat[i,j]:.0f}',ha='center',va='center',fontsize=9,color='white' if mat[i,j]<60 else 'black',fontweight='bold' if i==j else 'normal')
                if i==j:
                    from matplotlib.patches import Rectangle
                    ax.add_patch(Rectangle((j-.49,i-.49),.98,.98,fill=False,edgecolor='white',linewidth=1.5))
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Win rate (%)',shrink=.75)
    fig.savefig(out/'transfer_heatmaps.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    agg=d.groupby(['opponent','native']).win.mean().unstack().reindex(OPP)*100
    xx=np.arange(3)
    b1=ax.bar(xx-.18,agg[False],.36,label='Zero-shot',color='#778DA9');b2=ax.bar(xx+.18,agg[True],.36,label='Native',color='#136F63')
    ax.bar_label(b1,fmt='%.1f%%',padding=3,fontsize=9);ax.bar_label(b2,fmt='%.1f%%',padding=3,fontsize=9)
    ax.set_xticks(xx,['Seeded random','Max power','Heuristic']);ax.set_ylim(0,110);ax.set_ylabel('Win rate (%)');ax.legend(loc='lower left')
    ax.set_title('Native vs cross-generation performance');fig.savefig(out/'native_vs_zero_shot.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
    t=transfer.groupby('distance').relative_to_native.mean()*100
    ax.plot(t.index,t.values,marker='o',color='#136F63');ax.axhline(0,color='gray',lw=1)
    ax.set_xticks(range(9));ax.set_xlabel('Absolute generation distance');ax.set_ylabel('Win rate relative to destination native (p.p.)');ax.set_title('Transfer penalty by generation distance (descriptive)')
    ax.grid(axis='y',alpha=.25);fig.savefig(out/'distance_penalty.png');plt.close(fig)
    print(json.dumps(audit,indent=2));print(tables['paired_contrasts'].to_string(index=False));print(tables['comparison_previous'].query("opponent == 'all'").to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('evaluation','training','previous','package','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    analyze(*verify(a),a.output)
