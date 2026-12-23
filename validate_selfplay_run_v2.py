"""Validate completed self-play logs, exposure, frozen pool and checkpoint files."""
import argparse,csv,json,math
from collections import Counter
from pathlib import Path
from train_selfplay_v2 import ROOT,require,file_hash,read_json,parent_records
from selfplay_schedule import OPPONENTS,selection,stage_at,probabilities
from reproducibility.scenarios import create_scenario
from selfplay_audit_v2 import validate_terminal
from reproducibility.seed_bridge import BRIDGE_DIR,read_audit


def rows(path,monitor=False):
    with path.open(encoding='utf-8-sig',newline='') as f:
        if monitor:require(f.readline().startswith('#'),'Monitor header missing')
        return list(csv.DictReader(f))


def validate(folder):
    c=read_json(folder/'config.json');s=c['statistics'];budget=c['stage_steps'];total=3*budget;interval=c['snapshot_steps']
    require(c['status']=='complete' and c['actual_additional_steps']==s['transitions']==total,'Incomplete run')
    require(c['training_master_seed']==2026121500+c['seed'],'Training master mismatch')
    require(c['stage_probabilities']==[dict(zip(OPPONENTS,probabilities(c['group'],st))) for st in range(3)],'Schedule mismatch')
    for rel,digest in c['source_sha256'].items():require(file_hash(ROOT/rel)==digest,f'Source mismatch: {rel}')
    _,parents=parent_records(c['seed'],c['gen'])
    require(c['parent']==parents[-1][0],'Parent mismatch')
    ckpt=ROOT/'checkpoints'/'selfplay_v1'/folder.name
    initial=[r['label'] for r,p in parents];require(c['initial_pool']==initial,'Initial pool mismatch')
    expected={r['label']:dict(sha256=r['checkpoint_sha256'],published_step=0,source=r) for r,p in parents}
    expected_snapshots={f'pool_{st:06d}':st for st in range(interval,total,interval)}
    expected_snapshots.update(stage_1=budget,stage_2=2*budget,stage_3=total,final_model=total)
    require(set(c['snapshots'])==set(expected_snapshots),'Snapshot set mismatch')
    for name,step in expected_snapshots.items():
        record=c['snapshots'][name];require(record['additional_steps']==step and file_hash(ckpt/f'{name}.zip')==record['sha256'],f'Snapshot mismatch: {name}')
        if name.startswith('pool_'):expected[name]=dict(sha256=record['sha256'],published_step=step,source=name)
    require(c['pool']==expected and list(c['pool'])==list(expected),'Pool mismatch')
    complete=rows(folder/'episodes.csv');monitor=rows(folder/'monitor.csv',True);starts=rows(folder/'episode_starts.csv')
    require(len(complete)==len(monitor)==s['completed_episodes'] and len(complete)>0,'Episode count mismatch')
    require(len(starts)==s['started_episodes']==len(complete)+1,'Expected one pending episode after auto-reset')
    pos=0;actual=Counter();by_start=Counter();finished=Counter();started=Counter();tickets=set();normalized=0
    for i,r in enumerate(starts):
        stage=stage_at(pos,budget)+1
        require(int(r['episode'])==i and int(r['start_step'])==pos and int(r['start_stage'])==stage,'Episode boundary mismatch')
        # SB3 resets at the terminal transition, before the update/publication at that same step.
        available=initial+[name for name,st in expected_snapshots.items() if name.startswith('pool_') and st<pos]
        require(json.loads(r['pool_at_start'])==available,'Pool publication timing mismatch')
        name,chosen=selection(c['training_master_seed'],c['gen'],i,c['group'],available)
        require(r['opponent']==name and r['opponent_snapshot']==(chosen or '') and r['opponent_checkpoint_sha256']==(expected[chosen]['sha256'] if chosen else ''),'Opponent mismatch')
        require(r['ticket_id'] not in tickets,'Duplicate ticket');tickets.add(r['ticket_id']);started[stage,name]+=1
        if i<len(complete):
            e,m=complete[i],monitor[i]
            require(all(e[k]==r[k] for k in r),'Episode start/completion mismatch')
            length=int(e['steps']);end=int(e['end_step']);require(0<length<=5000 and end==pos+length and end<=total,'Episode length mismatch')
            scenario=create_scenario(c['gen'],i,c['training_master_seed'])
            for key in ('scenario_id','battle_seed','team_p1_seed','team_p2_seed','opponent_seed'):
                require(str(scenario[key])==e[key],f'Scenario mismatch {key}')
            require(e['orientation']==('B' if i%2 else 'A'),'Orientation mismatch')
            require(e['result'] in ('win','loss','draw') and e['result']==m['result'] and e['turns']==m['turns'] and length==int(m['l']),'Monitor result mismatch')
            require(name==m['opponent'] and str(stage)==m['start_stage'] and str(pos)==m['episode_start_step'],'Monitor schedule mismatch')
            require(math.isclose(float(e['reward']),float(m['r']),abs_tol=1e-5),'Monitor reward mismatch')
            if e['turn_validation']=='exact':require(e['turns']==e['audit_turns'],'Exact turn mismatch')
            else:
                require(e['turn_validation'] in ('turn_limit_1000','gen1_endless_battle') and e['result']=='draw' and int(e['audit_turns'])==int(e['turns'])+1,'Invalid turn normalization')
                if e['turn_validation']=='gen1_endless_battle':require(c.get('audit_turn_policy')=='exact_or_verified_terminal_tie_v2' and c['gen']==1,'Unexpected normalization policy')
                request=read_json(BRIDGE_DIR/f"audit_{e['ticket_id']}.json")['request']
                require(request['ticket_id']==e['ticket_id'] and request['scenario_id']==e['scenario_id'] and request['battle_seed']==e['battle_seed'] and request['master_seed']==c['training_master_seed'] and request['format']==scenario['format'] and request['swapped']==bool(i%2),'Audit identity mismatch')
                seeds=[e['team_p1_seed'],e['team_p2_seed']][::-1] if i%2 else [e['team_p1_seed'],e['team_p2_seed']]
                require(request['team_seeds']==dict(zip((request['agent_id'],request['opponent_id']),seeds)),'Audit seed mismatch')
                audit=read_audit(request);require(audit['data']['turns']==int(e['audit_turns']) and validate_terminal(audit,'draw',e['result'],int(e['turns']))==e['turn_validation'],'Audit evidence mismatch');normalized+=1
            finished[stage,name]+=1
        else:
            end=total;length=end-pos;require(0<=length<5000 and length==s['unfinished_episode_steps'],'Pending episode mismatch')
        for st in range(3):actual[st+1,name]+=max(0,min(end,(st+1)*budget)-max(pos,st*budget))
        by_start[stage,name]+=length;pos=end
    for st in range(1,4):
        for name in OPPONENTS:
            for key,counts in [('transitions_by_actual_stage',actual),('transitions_by_episode_start_stage',by_start),('episodes_finished',finished),('episodes_started',started)]:
                require(s[key][str(st)][name]==counts[st,name],f'Exposure mismatch {key} {st} {name}')
    print(f'PASS {folder.name}: {total} steps; {len(complete)} audited battles; {normalized} verified normalized ties; {len(expected)} frozen models')
    return c

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',nargs='?');p.add_argument('--stage-steps',type=int,default=2048);p.add_argument('--snapshot-steps',type=int,default=2048)
    a=p.parse_args()
    if a.folder:validate(Path(a.folder))
    else:
        found=set()
        for folder in sorted((ROOT/'results'/'selfplay_v1').glob('*')):
            if not (folder/'config.json').is_file():continue
            c=read_json(folder/'config.json')
            if c['stage_steps']==a.stage_steps and c['snapshot_steps']==a.snapshot_steps and c['status']=='complete':
                key=(c['group'],c['gen'],c['seed']);require(key not in found,'Duplicate completed condition; retain both and inspect manually');validate(folder);found.add(key)
        require(found,'No complete runs');print(f'Validation: PASS ({len(found)} runs)')
