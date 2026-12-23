"""Check complete curriculum runs against logs, schedule, and saved checkpoints."""
import argparse,csv,json,math
from collections import Counter
from pathlib import Path
from train_curriculum import ROOT,require,file_hash,read_json
from curriculum_schedule import OPPONENTS,selection,stage_at
from reproducibility.scenarios import create_scenario
from curriculum_audit import validate_terminal
from reproducibility.seed_bridge import BRIDGE_DIR,read_audit


def validate(folder):
    c=read_json(folder/'config.json');s=c['statistics'];budget=c['stage_steps'];total=3*budget
    require(c['status']=='complete' and c['actual_additional_steps']==s['transitions']==total,'Incomplete run')
    with (folder/'episodes.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    with (folder/'monitor.csv').open(encoding='utf-8-sig',newline='') as f:
        first=f.readline();require(first.startswith('#'),'Monitor header missing');monitor=list(csv.DictReader(f))
    require(len(rows)==len(monitor)==s['completed_episodes'] and len(rows)>0,'Episode count mismatch')
    start=0;tickets=set();actual=Counter();by_start=Counter();finished=Counter();normalized=0
    for i,(r,m) in enumerate(zip(rows,monitor)):
        length=int(r['steps']);end=int(r['end_step']);stage,name=selection(c['training_master_seed'],c['gen'],i,c['group'],start,budget)
        require(int(r['episode'])==i and int(r['start_step'])==start and end==start+length and length>0,'Episode index or boundary mismatch')
        require(int(r['start_stage'])==stage+1 and r['opponent']==name,'Wrong opponent schedule')
        scenario=create_scenario(c['gen'],i,c['training_master_seed'])
        for key in ('scenario_id','battle_seed','team_p1_seed','team_p2_seed','opponent_seed'):
            require(str(scenario[key])==r[key],f'Scenario mismatch: {key}')
        require(r['orientation']==('B' if i%2 else 'A') and r['ticket_id'] not in tickets,'Orientation or ticket mismatch')
        tickets.add(r['ticket_id'])
        require(r['result'] in ('win','loss','draw') and r['result']==m['result'] and r['turns']==m['turns'] and length==int(m['l']),'Monitor result mismatch')
        if c.get('audit_turn_policy') == 'exact_or_verified_turn_limit_1000_v1':
            audit_turn=int(r['audit_turns']);client_turn=int(r['turns']);mode=r['turn_validation']
            if mode=='exact':
                require(audit_turn==client_turn,'Exact audit turn mismatch')
            else:
                require(mode=='turn_limit_1000' and audit_turn==1001 and client_turn==1000 and r['result']=='draw','Invalid normalized turn record')
                stored=read_json(BRIDGE_DIR/f"audit_{r['ticket_id']}.json")
                request=stored['request']
                require(request['ticket_id']==r['ticket_id'] and request['scenario_id']==r['scenario_id'] and request['battle_seed']==r['battle_seed'],'Normalized audit identity mismatch')
                require(request['master_seed']==c['training_master_seed'] and request['format']==scenario['format'],'Normalized audit scenario mismatch')
                require(request['swapped']==(i%2==1),'Normalized audit orientation mismatch')
                expected=[r['team_p1_seed'],r['team_p2_seed']]
                if i%2:expected.reverse()
                require(request['team_seeds']==dict(zip((request['agent_id'],request['opponent_id']),expected)),'Normalized audit team seeds mismatch')
                audit=read_audit(request)
                require(audit['data']['turns']==audit_turn and validate_terminal(audit,'draw',r['result'],client_turn)==mode,'Normalized audit evidence mismatch')
                normalized+=1
        require(name==m['opponent'] and str(stage+1)==m['start_stage'] and str(start)==m['episode_start_step'],'Monitor schedule mismatch')
        require(math.isclose(float(r['reward']),float(m['r']),abs_tol=1e-5),'Monitor reward mismatch')
        for st in range(3):actual[st+1,name]+=max(0,min(end,(st+1)*budget)-max(start,st*budget))
        by_start[stage+1,name]+=length;finished[stage+1,name]+=1
        start=end
    partial=total-start
    require(partial==s['unfinished_episode_steps'] and 0<=partial<5000,'Unfinished episode mismatch')
    if partial:
        stage,name=selection(c['training_master_seed'],c['gen'],len(rows),c['group'],start,budget)
        for st in range(3):actual[st+1,name]+=max(0,min(total,(st+1)*budget)-max(start,st*budget))
        by_start[stage+1,name]+=partial
    for st in range(1,4):
        for name in OPPONENTS:
            require(actual[st,name]==s['transitions_by_actual_stage'][str(st)][name],'Actual stage exposure mismatch')
            require(by_start[st,name]==s['transitions_by_episode_start_stage'][str(st)][name],'Episode stage exposure mismatch')
            require(finished[st,name]==s['episodes_finished'][str(st)][name],'Completed exposure mismatch')
    require(s['started_episodes']==len(rows)+1,'Expected one pending episode after SB3 auto-reset')
    ckpt=ROOT/'checkpoints'/'curriculum_v1'/folder.name
    for key,steps in [('stage_1',budget),('stage_2',2*budget),('stage_3',total),('final_model',total)]:
        info=c['snapshots'][key]
        require(info['additional_steps']==steps and file_hash(ckpt/f'{key}.zip')==info['sha256'],f'Snapshot mismatch: {key}')
    print(f'PASS {folder.name}: {total} steps, {len(rows)} audited battles, {partial} unfinished steps')
    if c.get('audit_turn_policy'):print(f'Verified turn-limit normalizations: {normalized}')
    print('Transitions by stage:',json.dumps(s['transitions_by_actual_stage']))
    return c

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',nargs='?');p.add_argument('--stage-steps',type=int,default=2048)
    a=p.parse_args()
    if a.folder:validate(Path(a.folder))
    else:
        found=0
        for folder in sorted((ROOT/'results'/'curriculum_v1').glob('*')):
            path=folder/'config.json'
            if path.is_file():
                c=read_json(path)
                if c['stage_steps']==a.stage_steps and c['status']=='complete':validate(folder);found+=1
        require(found>0,'No completed runs for selected budget')
        print(f'Validation: PASS ({found} runs)')
