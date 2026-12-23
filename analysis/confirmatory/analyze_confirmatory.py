"""Independent record audit and confirmatory analysis, no model execution.
Usage: python analyze_confirmatory.py --confirmatory specialists_confirmatory.zip
 --evaluation specialists_evaluation.zip --training specialists_training.zip
 --previous pokebench_selfplay_evaluation_analysis.zip --package pokebench_specialist_evaluation_v1.zip
 --output output
"""
import argparse, json, hashlib, collections, io
from pathlib import Path
import numpy as np
import pandas as pd
import development_analysis as b
G=b.G; SEEDS=b.SEEDS; OPP=b.OPP; PAIR=b.PAIR; KEY=b.KEY
MASTER=20261217
require=b.require

def verify_fresh(a, dev):
    z,n=b.archive(a.confirmatory); p,pn=b.archive(a.package)
    tr,tn=b.archive(a.training); old,on=b.archive(a.evaluation)
    mb=b.read(p,pn,'specialist_eval_manifest.json'); m=json.loads(mb)
    model={(r['seed'],r['label']):r for r in m['models']}
    expected_deps={}
    for path in on:
        if path.endswith('/config.json'):
            c=b.load(old,on,path)
            if c['repeat']==1 and c['scenarios']==10:
                expected_deps[c['training_seed'],c['opponent']]=c['dependencies_sha256']
    training_seed_values=set()
    for x in tn:
        if not x.endswith('/config.json'): continue
        c=b.load(tr,tn,x)
        if c['stage_steps']!=32768: continue
        require(c['training_master_seed']!=MASTER,'Training master reused')
        ep=pd.read_csv(io.BytesIO(b.read(tr,tn,x.replace('config.json','episodes.csv'))),usecols=['battle_seed','team_p1_seed','team_p2_seed'])
        for col in ep:training_seed_values.update(ep[col])
    teams={}; tickets=set(); cond=set(); allrows=[]; runs=[]; blocks=0
    cfgs=sorted(x for x in n if x.endswith('/config.json'))
    for cfgpath in cfgs:
        folder=cfgpath.rsplit('/',1)[0];c=b.load(z,n,cfgpath)
        key=c['training_seed'],c['opponent']
        require(key not in cond and key in expected_deps,'Duplicate or unknown condition');cond.add(key)
        require(c['master_seed']==MASTER and c['start_index']==0 and c['scenarios']==10 and c['repeat']==1 and c['gens']==G and c['labels']==[f'specialist_final_gen{g}' for g in G] and not c['deterministic'],'Wrong panel')
        require(c['manifest_sha256']==b.sha(mb) and c['evaluator_sha256']==b.sha(b.read(p,pn,'evaluate_specialists.py')),'Evaluator identity mismatch')
        require(c['expected_source_sha256']==m['expected_source_sha256'] and c['versions']==m['versions'] and c['dependencies_sha256']==expected_deps[key],'Source or dependency discrepancy')
        require(set(c['models'])==set(c['labels']),'Model selection discrepancy')
        for label,r in c['models'].items():
            expected=model[key[0],label]
            require({k:r[k] for k in expected}==expected,'Model mismatch')
        require(b.load(z,n,folder+'/status.json')==dict(status='complete',battles=1620,primary=1620),'Condition not complete')
        expected_paths=set();rows=[]
        for g in G:
            for i in range(10):
                f=folder+f'/blocks/gen{g}_{i:06d}.json';expected_paths.add(f)
                block=b.load(z,n,f);blocks+=1
                require(len(block)==18 and {(r['model'],r['orientation']) for r in block}=={(label,o) for label in c['labels'] for o in ['A','B']},'Incomplete block')
                sc=b.scenario(g,i,MASTER)
                require(not (set([sc['battle_seed'],sc['team_p1_seed'],sc['team_p2_seed']])&training_seed_values),'Fresh seed overlaps logged training')
                tm=teams.setdefault((g,i),{})
                for r in block:
                    require(r['ticket_id'] not in tickets,'Duplicate ticket');tickets.add(r['ticket_id'])
                    require(all(r[k]==sc[k] for k in ('generation','master_seed','scenario_index','scenario_id','battle_seed','policy_seed','opponent_seed')),'Scenario identity mismatch')
                    sd=[sc['team_p1_seed'],sc['team_p2_seed']][::(-1 if r['orientation']=='B' else 1)]
                    require([r['agent_team_seed'],r['opponent_team_seed']]==sd,'Team orientation mismatch')
                    for role in ('agent','opponent'):
                        seed=r[role+'_team_seed'];h=r[role+'_team_hash']
                        require(tm.setdefault(seed,h)==h,'Unmatched team across conditions')
                    require(r['training_seed']==key[0] and r['opponent']==key[1] and r['repeat']==1 and not r['deterministic'] and r['group']=='specialist' and r['checkpoint_stage']=='final' and r['additional_steps']==131072 and r['training_generation']==int(r['model'].split('gen')[-1]) and r['model_sha256']==model[key[0],r['model']]['checkpoint_sha256'] and not r['opponent_model_sha256'],'Model/condition mismatch')
                    require(r['result'] in ('win','loss','draw') and r['win']==int(r['result']=='win'),'Result mismatch')
                    require(r['turn_validation']=='exact' and r['turns']==r['audit_turns'],'Terminal turn mismatch')
                    require(0<r['steps']<=5000 and all(r[k]>=0 for k in b.ACTIONS) and sum(r[k] for k in b.ACTIONS)==r['steps'] and np.isfinite(r['reward']),'Action/reward mismatch')
                rows+=block
        require(expected_paths=={x for x in n if x.startswith(folder+'/blocks/') and x.endswith('.json')},'Block coverage mismatch')
        d=pd.DataFrame(rows);b.frame_equal(d,b.csvread(z,n,folder+'/battles.csv'))
        # Summary is derived independently; allow only float serialization variation.
        scols=['training_seed','model','generation','opponent']
        s=d.groupby(scols).agg(battles=('win','size'),wins=('win','sum'),win_rate=('win','mean'),mean_turns=('turns','mean'),mean_steps=('steps','mean')).reset_index()
        other=b.csvread(z,n,folder+'/summary.csv').sort_values(scols).reset_index(drop=True)
        pd.testing.assert_frame_equal(s,other,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
        runs.append(dict(run=folder,training_seed=key[0],opponent=key[1],battles=len(d),seconds=d.elapsed_seconds.sum()))
        allrows+=rows
    require(cond=={(s,o) for s in SEEDS for o in OPP} and len(allrows)==14580 and blocks==810 and len(teams)==90 and all(len(t)==2 and len(set(t.values()))==2 for t in teams.values()),'Incomplete suite')
    d=pd.DataFrame(allrows)
    require(not d.duplicated(KEY).any() and d.groupby(['training_seed','training_generation','generation','opponent']).size().eq(20).all(),'Unbalanced primary cells')
    require(not d.ticket_id.isin(dev.ticket_id).any(),'Duplicate development ticket')
    fresh_seed=set(pd.unique(d[['agent_team_seed','opponent_team_seed','battle_seed']].values.ravel()))
    dev_seed=set(pd.unique(dev[['agent_team_seed','opponent_team_seed','battle_seed']].values.ravel()))
    require(not fresh_seed&dev_seed,'Panel seed overlap')
    fresh_team=set(pd.unique(d[['agent_team_hash','opponent_team_hash']].values.ravel()))
    dev_team=set(pd.unique(dev[['agent_team_hash','opponent_team_hash']].values.ravel()))
    require(not fresh_team&dev_team,'Panel team fingerprint overlap')
    require(d.mapping_warnings.eq(0).all(),'Unexpected action mapping warning')
    return d,pd.DataFrame(runs),dict(status='PASS',conditions=len(cond),battles=len(d),blocks=blocks,models=len(model),scenarios=len(teams),unique_team_fingerprints=len(fresh_team),overlap_with_development_team_seeds=0,overlap_with_development_team_fingerprints=0,overlap_with_logged_training_battle_or_team_seeds=0,exact_turn_records=int(d.turn_validation.eq('exact').sum()),mapping_warnings=int(d.mapping_warnings.sum()),independently_reexecuted_battles=0,checked_model_records=len(model))

def prep(d,panel):
    d=d.copy();d['panel']=panel;d['native']=d.generation.eq(d.training_generation)
    d['distance']=(d.generation-d.training_generation).abs()
    d['direction']=np.where(d.native,'native',np.where(d.generation>d.training_generation,'forward','backward'))
    d['draw']=d.result.eq('draw').astype(int);d['loss']=d.result.eq('loss').astype(int);d['score']=d.win+.5*d.draw
    n=d[d.native].set_index(PAIR).win.rename('native_win')
    d=d.join(n,on=PAIR);d['relative_to_native']=d.win-d.native_win
    return d

def seed_case_array(x, start):
    s=x.groupby(['training_seed','generation','scenario_index']).mean()
    v=s.reindex(pd.MultiIndex.from_product([SEEDS,G,range(start,start+10)],names=s.index.names)).to_numpy().reshape(3,9,10)
    require(np.isfinite(v).all(),'Incomplete contrast array')
    return v

def analysis(dev,fresh,runs,audit,out):
    out.mkdir(parents=True,exist_ok=True)
    panels=[prep(dev,'development'),prep(fresh,'confirmatory')]
    d=pd.concat(panels,ignore_index=True);tables={}
    for name,cols in [('overall',[]),('by_opponent',['opponent']),('by_seed',['training_seed']),('by_model',['training_seed','training_generation']),('transfer',['training_generation','generation','opponent']),('transfer_by_seed',['training_seed','training_generation','generation','opponent']),('by_test_generation',['generation']),('by_training_generation',['training_generation']),('native_zero_shot',['native','opponent']),('native_zero_shot_overall',['native']),('native_by_seed',['training_seed','native','opponent']),('direction',['direction','opponent']),('distance',['distance','opponent'])]:
        tables[name]=b.summarize(d,['panel']+cols)
    tables['native_relative_direction']=d.groupby(['panel','direction','opponent']).relative_to_native.agg(['count','mean']).reset_index()
    tables['native_relative_distance']=d.groupby(['panel','distance','opponent']).relative_to_native.agg(['count','mean']).reset_index()
    tables['native_relative_by_test_generation']=d[~d.native].groupby(['panel','generation','opponent']).relative_to_native.agg(['count','mean']).reset_index()
    tables['endpoint_transfer']=b.summarize(d[d.training_generation.isin([1,9])&d.generation.isin([1,9])],['panel','training_generation','generation','opponent'])
    contrasts=[]
    for panel,p in zip(['development','confirmatory'],panels):
        for opp in ['all']+OPP:
            s=p[~p.native]
            if opp!='all':s=s[s.opponent==opp]
            x=-s.set_index(PAIR).relative_to_native
            v=seed_case_array(x,30 if panel=='development' else 0)
            contrasts.append(dict(panel=panel,contrast='native minus mean nonnative',opponent=opp,**b.bootstrap(v)))
    tables['paired_contrasts']=pd.DataFrame(contrasts)
    # Overall panel means are computed separately. Difference is descriptive, not a matched-scenario contrast.
    for name,col in [('opponent_comparison','opponent'),('train_generation_comparison','training_generation'),('test_generation_comparison','generation')]:
        t=d.groupby([col,'panel']).win.mean().unstack().reset_index()
        t['confirmatory_minus_development']=t.confirmatory-t.development;tables[name]=t
    tables['actions']=d.groupby(['panel','generation','opponent'])[b.ACTIONS+['steps']].sum().reset_index()
    for col in b.ACTIONS:tables['actions'][col+'_fraction']=tables['actions'][col]/tables['actions'].steps
    tables['runs']=runs
    for name,t in tables.items():t.to_csv(out/(name+'.csv'),index=False)
    for panel,p in zip(['development','confirmatory'],panels):
        for opp in ['all']+OPP:
            s=p if opp=='all' else p[p.opponent==opp]
            s.pivot_table(index='training_generation',columns='generation',values='win',aggfunc='mean').to_csv(out/f'matrix_{panel}_{opp}.csv')
    d.to_csv(out/'battles_both_panels.csv',index=False)
    (out/'validation.json').write_text(json.dumps(audit,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'figure.dpi':160,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(13,12),layout='constrained')
    for row,(panel,p) in enumerate(zip(['Development','Confirmatory'],panels)):
        for col,opp in enumerate(['all','heuristic']):
            ax=axs[row,col];x=p if opp=='all' else p[p.opponent==opp]
            mat=x.pivot_table(index='training_generation',columns='generation',values='win').values*100
            im=ax.imshow(mat,vmin=0,vmax=100,cmap='viridis')
            ax.set_title(panel+' — '+('All opponents' if opp=='all' else 'Heuristic'))
            ax.set_xticks(range(9),G);ax.set_yticks(range(9),G)
            ax.set_xlabel('Evaluation generation');ax.set_ylabel('Training generation')
            for i in range(9):
                for j in range(9):
                    ax.text(j,i,f'{mat[i,j]:.0f}',ha='center',va='center',fontsize=9,color='white' if mat[i,j]<60 else 'black',fontweight='bold' if i==j else 'normal')
                    if i==j:ax.add_patch(Rectangle((j-.49,i-.49),.98,.98,fill=False,edgecolor='white',linewidth=1.5))
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Win rate (%)',shrink=.75);fig.savefig(out/'panel_transfer_heatmaps.png');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,col,title in zip(axs,['training_generation','generation'],['Performance by training generation','Performance by evaluation generation']):
        for panel,p,color in zip(['Development','Confirmatory'],panels,['#8196ac','#087f73']):
            y=p.groupby(col).win.mean()*100
            ax.plot(y.index,y,marker='o',label=panel,color=color)
        ax.set_xticks(G);ax.set_ylim(65,90);ax.set_xlabel('Generation');ax.set_ylabel('Win rate (%)');ax.set_title(title);ax.grid(axis='y',alpha=.25);ax.legend()
    fig.savefig(out/'panel_generation_comparison.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    pos=np.arange(4);labels=['Random','Max power','Heuristic','Overall']
    for i,(panel,p) in enumerate(zip(['Development','Confirmatory'],panels)):
        rates=[p[p.opponent==o].win.mean()*100 for o in OPP]+[p.win.mean()*100]
        rect=ax.bar(pos+(i-.5)*.35,rates,.35,label=panel,color=['#8196ac','#087f73'][i])
        ax.bar_label(rect,fmt='%.1f%%',padding=2,fontsize=9)
    ax.set_xticks(pos,labels);ax.set_ylim(0,110);ax.set_ylabel('Win rate (%)');ax.legend(loc='lower left');ax.set_title('Independent scenario panel replication')
    fig.savefig(out/'panel_opponent_comparison.png');plt.close(fig)
    print(json.dumps(audit,indent=2));print(tables['paired_contrasts'].to_string(index=False))
    print(tables['overall'].to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('confirmatory','evaluation','training','previous','package','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    dev,old,dev_runs,dev_audit=b.verify(a)
    fresh,runs,audit=verify_fresh(a,dev)
    analysis(dev,fresh,runs,audit,a.output)
