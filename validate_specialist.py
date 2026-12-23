"""Validate matched specialist training records, snapshots and exceptional tie evidence."""
import argparse,csv,math
from collections import Counter
from pathlib import Path
from train_specialist import ROOT,require,file_hash,read_json,preflight
from specialist_schedule import OPPONENTS,selection,stage_at,probabilities
from reproducibility.scenarios import create_scenario
from reproducibility.seed_bridge import BRIDGE_DIR,read_audit
from selfplay_audit_v2 import validate_terminal

def rows(path,monitor=False):
    with path.open(encoding='utf-8-sig',newline='') as f:
        if monitor:require(f.readline().startswith('#'),'Monitor header missing')
        return list(csv.DictReader(f))

def validate(folder):
    c=read_json(folder/'config.json');s=c['statistics'];b=c['stage_steps'];total=4*b
    require(c['status']=='complete' and c['actual_steps']==s['transitions']==c['total_steps']==total,'Incomplete run')
    require(c['training_master_seed']==2026121600+c['seed'],'Master mismatch')
    require(c['stage_probabilities']==[dict(zip(OPPONENTS,probabilities(st))) for st in range(4)],'Schedule mismatch')
    manifest=preflight();require(c['versions']==manifest['versions'],'Version mismatch')
    for rel,digest in c['source_sha256'].items():require(file_hash(ROOT/rel)==digest,f'Source mismatch: {rel}')
    ck=ROOT/'checkpoints'/'specialists_v1'/folder.name
    expected={'initial_model':0,**{f'stage_{i}':i*b for i in range(1,5)},'final_model':total}
    require(set(c['snapshots'])==set(expected),'Snapshot set mismatch')
    for name,step in expected.items():
        r=c['snapshots'][name];require(r['additional_steps']==step and file_hash(ck/f'{name}.zip')==r['sha256'],f'Snapshot mismatch {name}')
    eps=rows(folder/'episodes.csv');mon=rows(folder/'monitor.csv',True)
    require(len(eps)==len(mon)==s['completed_episodes'] and len(eps)>0,'Episode count mismatch')
    pos=0;actual=Counter();by_start=Counter();finished=Counter();started=Counter();tickets=set();normalized=0
    for i,(e,m) in enumerate(zip(eps,mon)):
        stage,op=selection(pos,b);stage+=1;end=int(e['end_step']);length=int(e['steps'])
        require(int(e['episode'])==i and int(e['start_step'])==pos and int(e['start_stage'])==stage and e['opponent']==op and end==pos+length and 0<length<=5000 and end<=total,'Episode schedule mismatch')
        scenario=create_scenario(c['gen'],i,c['training_master_seed'])
        for k in ('scenario_id','battle_seed','team_p1_seed','team_p2_seed','opponent_seed'):require(e[k]==str(scenario[k]),f'Scenario mismatch {k}')
        require(e['orientation']==('B' if i%2 else 'A') and e['ticket_id'] not in tickets,'Orientation/ticket mismatch');tickets.add(e['ticket_id'])
        require(e['result'] in ('win','loss','draw') and e['result']==m['result'] and e['turns']==m['turns'] and length==int(m['l']) and m['opponent']==op and m['start_stage']==str(stage) and m['episode_start_step']==str(pos),'Monitor mismatch')
        require(math.isclose(float(e['reward']),float(m['r']),abs_tol=1e-5),'Reward mismatch')
        if e['turn_validation']=='exact':require(e['turns']==e['audit_turns'],'Turn mismatch')
        else:
            request=read_json(BRIDGE_DIR/f"audit_{e['ticket_id']}.json")['request']
            require(request['ticket_id']==e['ticket_id'] and request['scenario_id']==e['scenario_id'] and request['battle_seed']==e['battle_seed'] and request['master_seed']==c['training_master_seed'] and request['format']==scenario['format'] and request['swapped']==bool(i%2),'Audit identity mismatch')
            seeds=[e['team_p1_seed'],e['team_p2_seed']][::-1] if i%2 else [e['team_p1_seed'],e['team_p2_seed']]
            require(request['team_seeds']==dict(zip((request['agent_id'],request['opponent_id']),seeds)),'Audit seed mismatch')
            audit=read_audit(request);require(e['result']=='draw' and audit['data']['turns']==int(e['audit_turns']) and validate_terminal(audit,'draw',e['result'],int(e['turns']))==e['turn_validation'],'Audit evidence mismatch');normalized+=1
        for st in range(4):actual[st+1,op]+=max(0,min(end,(st+1)*b)-max(pos,st*b))
        by_start[stage,op]+=length;started[stage,op]+=1;finished[stage,op]+=1;pos=end
    pending=total-pos;require(pending==s['unfinished_episode_steps'] and 0<=pending<5000,'Pending episode mismatch')
    if s['started_episodes']==len(eps)+1:
        stage,op=selection(pos,b);stage+=1;started[stage,op]+=1;by_start[stage,op]+=pending
        for st in range(4):actual[st+1,op]+=max(0,min(total,(st+1)*b)-max(pos,st*b))
    else:require(s['started_episodes']==len(eps) and pending==0,'Start count mismatch')
    for st in range(1,5):
        for op in OPPONENTS:
            for key,counts in [('transitions_by_actual_stage',actual),('transitions_by_episode_start_stage',by_start),('episodes_started',started),('episodes_finished',finished)]:require(s[key][str(st)][op]==counts[st,op],f'Exposure mismatch {key} {st} {op}')
    print(f'PASS {folder.name}: {total} steps; {len(eps)} episodes; {normalized} verified normalized ties')
    return c

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',nargs='?');p.add_argument('--stage-steps',type=int,default=2048);a=p.parse_args()
    if a.folder:validate(Path(a.folder))
    else:
        found=set()
        for folder in sorted((ROOT/'results'/'specialists_v1').glob('*')):
            if not (folder/'config.json').is_file():continue
            c=read_json(folder/'config.json')
            if c['stage_steps']==a.stage_steps and c['status']=='complete':
                key=(c['gen'],c['seed']);require(key not in found,'Duplicate complete condition');validate(folder);found.add(key)
        require(found,'No complete runs');print(f'Validation: PASS ({len(found)} runs)')
