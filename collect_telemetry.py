"""Offline audit extraction for PokeBench paired development runs."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BRIDGE = ROOT / 'results/reproducibility/bridge'
EVENTS = {'move', 'switch', 'drag', 'faint', '-damage', '-heal', '-crit',
          '-supereffective', '-resisted', '-immune', '-miss', '-status',
          '-curestatus', '-boost', '-unboost', '-mega', '-zpower', '-terastallize',
          '-start', '-end', '-weather', '-fieldstart', '-fieldend', '-sidestart', '-sideend'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def uid(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def parse_room(log, agent_slot):
    require(isinstance(log, str), 'Unexpected roomLog type')
    lines = log.splitlines()
    require('|start' in lines, 'Missing battle start')
    require(not any(l.startswith('|split|') for l in lines), 'Unresolved split channels')
    turn = 0
    rows = []
    for seq, line in enumerate(lines):
        if not line.startswith('|'):
            continue
        fields = line.split('|')[1:]
        tag, args = fields[0], fields[1:]
        if tag == 'turn':
            turn = int(args[0])
        subject = args[0] if args else ''
        m = re.match(r'^(p[12])(?:[a-z])?:', subject)
        slot = m.group(1) if m else ''
        role = ('agent' if slot == agent_slot else 'opponent') if slot else ''
        event = 'dynamax_start' if tag == '-start' and len(args)>1 and args[1].lower() == 'dynamax' else tag
        rows.append(dict(sequence=seq, turn=turn, tag=tag, event=event,
                         subject=subject, subject_slot=slot, subject_role=role,
                         detail=args[1] if len(args)>1 else '',
                         target=args[2] if tag=='move' and len(args)>2 else '',
                         arguments_json=json.dumps(args, ensure_ascii=False), raw=line))
    require(any(r['tag']=='move' for r in rows), 'No move events')
    return rows, turn


def find_run(parent, opponent):
    matches=[]
    for path in parent.glob('*/config.json'):
        cfg=json.loads(path.read_text(encoding='utf-8-sig'))
        if (cfg.get('status')=='complete' and cfg.get('opponent')==opponent
            and cfg.get('scenarios')==10 and cfg.get('repeat')==1
            and cfg.get('master_seed')==20261212 and cfg.get('start_index',0)==0
            and sorted(cfg.get('gens',[]))==list(range(1,10))):
            matches.append(path.parent)
    require(len(matches)==1, f'Expected exactly one development run for {opponent}; found {matches}. Use --runs explicitly.')
    return matches[0]


def collect(runs, out):
    out.mkdir(parents=True, exist_ok=False)
    tickets=set(); conditions=set(); total_events=0; missing_terminal=0
    model_hashes=None
    with (out/'events.csv').open('w', encoding='utf-8', newline='') as ef, (out/'battle_metrics.csv').open('w', encoding='utf-8', newline='') as bf, (out/'commands.csv').open('w', encoding='utf-8', newline='') as cf:
        ew=bw=cw=None
        for run in runs:
            cfg=json.loads((run/'config.json').read_text(encoding='utf-8-sig'))
            require(cfg['status']=='complete', f'Incomplete run {run}')
            if model_hashes is None: model_hashes=cfg['model_sha256']
            require(model_hashes==cfg['model_sha256'], 'Checkpoint hashes differ across runs')
            with (run/'battles.csv').open(encoding='utf-8-sig', newline='') as f:
                rows=[r for r in csv.DictReader(f) if int(r['repeat'])==1]
            require(len(rows)==360, f'Expected 360 primary battles in {run}')
            for row in rows:
                ticket=row['ticket_id']; require(ticket not in tickets, f'Duplicate {ticket}')
                key=tuple(row[k] for k in ('opponent','generation','scenario_index','orientation','training_generation'))
                require(key not in conditions, f'Duplicate condition {key}')
                audit=json.loads((BRIDGE/f'audit_{ticket}.json').read_text(encoding='utf-8'))
                req=audit['request']; data=audit['data']; slot=row['agent_slot']; other='p2' if slot=='p1' else 'p1'
                require(int(row['master_seed'])==20261212 and row['deterministic'].lower()=='false', 'Not the expected development protocol')
                require(req['ticket_id']==ticket and audit['roomid']==row['roomid'] and req['scenario_id']==row['scenario_id'], 'Audit identity mismatch')
                require(audit['endType']=='normal' and data['seed']==row['battle_seed'], 'Audit seed/end mismatch')
                require(uid(data[slot])==req['agent_id'] and uid(data[other])==req['opponent_id'], 'Agent identity mismatch')
                require(digest(data[slot+'team'])==row['agent_team_hash'] and digest(data[other+'team'])==row['opponent_team_hash'], 'Team hash mismatch')
                require(digest(data['inputLog'])==row['input_log_hash'], 'Input log hash mismatch')
                winner=uid(data['winner']) if data['winner'] else ''
                require((('win' if winner==req['agent_id'] else 'loss') if winner else 'draw')==row['result'], 'Result mismatch')
                events, last_turn=parse_room(audit['roomLog'], slot)
                require(last_turn==int(row['turns'])==int(data['turns']), f'Turn mismatch {ticket}: log={last_turn}, csv={row["turns"]}')
                terminal=any(e['tag'] in ('win','tie') for e in events)
                missing_terminal+=not terminal
                meta={k:row[k] for k in ('ticket_id','opponent','generation','scenario_index','orientation','training_generation')}
                counts=Counter((e['subject_role'],e['event']) for e in events)
                metrics={**meta, 'result':row['result'],'turns':row['turns'],'terminal_in_room_log':terminal}
                for role in ('agent','opponent'):
                    for tag in sorted((EVENTS - {'-weather', '-fieldstart', '-fieldend', '-sidestart', '-sideend'}) | {'dynamax_start'}):
                        metrics[f'{role}_{tag.lstrip("-").replace("-","_")}']=counts[role,tag]
                for tag in ('-weather', '-fieldstart', '-fieldend', '-sidestart', '-sideend'):
                    metrics['battle_'+tag[1:]]=sum(e['tag']==tag for e in events)
                for e in events:
                    r={**meta,**e}
                    if ew is None: ew=csv.DictWriter(ef,fieldnames=list(r));ew.writeheader()
                    ew.writerow(r)
                for seq,command in enumerate(data['inputLog']):
                    r={**meta,'command_index':seq,'command':command}
                    if cw is None: cw=csv.DictWriter(cf,fieldnames=list(r));cw.writeheader()
                    cw.writerow(r)
                if bw is None: bw=csv.DictWriter(bf,fieldnames=list(metrics));bw.writeheader()
                bw.writerow(metrics)
                total_events+=len(events);tickets.add(ticket);conditions.add(key)
            print(f'{run.name}: PASS ({len(rows)} battles)',flush=True)
    require(len(tickets)==1080 and {k[0] for k in conditions}=={'seeded_random','max_power','heuristic'}, 'Expected complete three-opponent dataset')
    expected={(o,str(g),str(i),s,str(a)) for o in ('seeded_random','max_power','heuristic') for g in range(1,10) for i in range(10) for s in ('A','B') for a in (1,9)}
    require(conditions==expected, 'Incomplete condition grid')
    report={'status':'PASS','battles':len(tickets),'protocol_events':total_events,'room_logs_without_terminal_marker':missing_terminal,'runs':[str(r) for r in runs],'model_sha256':model_hashes}
    (out/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));print('Saved:',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs=3,type=Path)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        events,turn=parse_room('|start\n|switch|p2a: Pikachu|Pikachu|100/100\n|turn|1\n|move|p2a: Pikachu|Thunderbolt|p1a: Eevee\n|-damage|p1a: Eevee|50/100\n|-start|p2a: Pikachu|Dynamax\n|win|A', 'p2')
        assert turn==1 and events[3]['subject_role']=='agent' and events[4]['subject_role']=='opponent' and events[5]['event']=='dynamax_start'
        print('Synthetic parser test: PASS');return
    runs=args.runs or [find_run(ROOT/'results/paired_evaluation','SeededOpponent'),find_run(ROOT/'results/paired_evaluation_v2','max_power'),find_run(ROOT/'results/paired_evaluation_v2','heuristic')]
    out=ROOT/'results/telemetry'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    collect(runs,out)

if __name__=='__main__': main()
