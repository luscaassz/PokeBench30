"""Offline recovery tests: standard library only, synthetic fixture."""
import csv
import tempfile
from pathlib import Path
from architecture_recovery import recover_blocks, retry_audit, LABELS


def scenario(g,i,master):
    return dict(generation=g,scenario_index=i,master_seed=master,scenario_id=f'gen{g}_{i:06}',battle_seed=f'b{g}-{i}',policy_seed=1,opponent_seed=2,team_p1_seed=f'a{g}-{i}',team_p2_seed=f'b{g}-{i}')


def mapping(r,t):
    for role in ('agent','opponent'):
        assert t.setdefault(r[role+'_team_seed'],r[role+'_team_hash'])==r[role+'_team_hash']


def repeat(a,b):
    assert a['result']==b['result']


def marker(rows,s,opp,teams):
    return dict(generation=s['generation'],scenario_index=s['scenario_index'],opponent=opp,wins=sum(r['win'] for r in rows),team_a_hash=teams[s['team_p1_seed']],team_b_hash=teams[s['team_p2_seed']])


def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    attempts=[]
    def flaky(request,timeout):
        attempts.append(1)
        if len(attempts)<3:
            raise PermissionError('simulated temporary lock')
        return {'ok':True}
    assert retry_audit(flaky,{'ticket_id':'x'},timeout=2)=={'ok':True} and len(attempts)==3
    def bad(request,timeout):
        raise AssertionError('seed mismatch')
    try: retry_audit(bad,{'ticket_id':'x'},timeout=1)
    except AssertionError: pass
    else: raise AssertionError('Validation error suppressed')
    cfg=dict(gens=list(range(1,10)),start_index=10,scenarios=10,repeat=1,master_seed=20261212,opponent='heuristic',deterministic=False,completed_blocks=45)
    rows=[];markers=[]
    for g in cfg['gens']:
        for i in range(10,20):
            s=scenario(g,i,cfg['master_seed']); block=[];teams={}
            for orient in ('A','B'):
                seeds=(s['team_p1_seed'],s['team_p2_seed'])
                if orient=='B':seeds=seeds[::-1]
                for label in LABELS:
                    arch,gen=label.split('_gen')
                    r={k:v for k,v in s.items() if not k.startswith('team_')}
                    r.update(ticket_id=f'{g}-{i}-{orient}-{label}',orientation=orient,model=label,architecture=arch,training_generation=int(gen),opponent=cfg['opponent'],deterministic=False,repeat=1,result='win',win=1,turns=10,steps=15,reward=1.,elapsed_seconds=1.,agent_team_seed=seeds[0],opponent_team_seed=seeds[1],agent_team_hash='h'+seeds[0],opponent_team_hash='h'+seeds[1])
                    for k in ('switch_actions','move_actions','mega_actions','z_move_actions','dynamax_actions','tera_actions','automatic_actions'):r[k]=0
                    mapping(r,teams);block.append(r)
            if (g,i)<(5,15):rows.extend(block);markers.append(marker(block,s,cfg['opponent'],teams))
            elif (g,i)==(5,15):rows.extend(block[:6])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);write(p/'battles.csv',rows);write(p/'paired_scenarios.csv',markers)
        recovered,discarded=recover_blocks(p,cfg,scenario,mapping,repeat,marker)
        assert len(recovered)==45 and sum(len(v[0]) for v in recovered.values())==360 and discarded==6
        assert (5,15) not in recovered
        rows[0]['agent_team_seed']='wrong';write(p/'battles.csv',rows)
        try:recover_blocks(p,cfg,scenario,mapping,repeat,marker)
        except RuntimeError:pass
        else:raise AssertionError('Corrupt seed accepted')
    print('PASS: transient lock retry, no validation bypass, 360 recovered / 6 discarded, corrupt seed rejected')

if __name__=='__main__':main()
