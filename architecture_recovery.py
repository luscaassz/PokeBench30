"""Read-only recovery of complete, audited architecture evaluation blocks."""
import csv
import math
import time
from collections import defaultdict
from pathlib import Path

LABELS = ('mlp_gen1', 'shared_gen1', 'mlp_gen9', 'shared_gen9')
INT_FIELDS = {'master_seed','scenario_index','generation','policy_seed','opponent_seed','win','turns','steps','switch_actions','move_actions','mega_actions','z_move_actions','dynamax_actions','tera_actions','automatic_actions','training_generation','repeat'}
FLOAT_FIELDS = {'reward','elapsed_seconds'}


def retry_audit(original, request, timeout=60):
    """Retry transient file access errors, never bypass original validation."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return original(request, timeout=max(0.1, deadline-time.monotonic()))
        except (PermissionError, FileNotFoundError) as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Audit remained inaccessible: {request["ticket_id"]}') from exc
            time.sleep(0.25)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if any(None in r or any(v is None for v in r.values()) for r in rows):
        raise RuntimeError(f'Malformed CSV: {path}')
    return rows


def parse_battle(row):
    row = dict(row)
    for k in INT_FIELDS:
        row[k] = int(row[k])
    for k in FLOAT_FIELDS:
        row[k] = float(row[k])
        if not math.isfinite(row[k]):
            raise ValueError(f'Nonfinite {k}')
    if row['deterministic'] not in ('True','False'):
        raise ValueError('Invalid deterministic flag')
    row['deterministic'] = row['deterministic'] == 'True'
    return row


def recover_blocks(folder, config, create_scenario, validate_team_mapping, validate_repeat, paired_row):
    """Recover only blocks with matching completed pair markers. Reject corruption."""
    folder = Path(folder)
    expected = {(g,i) for g in config['gens'] for i in range(config['start_index'], config['start_index']+config['scenarios'])}
    expected_keys = {(o,l,r) for o in ('A','B') for l in LABELS for r in range(1,config['repeat']+1)}
    groups = defaultdict(list)
    tickets = set()
    for raw in read_rows(folder/'battles.csv'):
        row = parse_battle(raw)
        key = (row['generation'],row['scenario_index'])
        if key not in expected or row['ticket_id'] in tickets:
            raise RuntimeError('Unexpected scenario or duplicate ticket')
        tickets.add(row['ticket_id'])
        groups[key].append(row)
    recovered = {}
    markers = read_rows(folder/'paired_scenarios.csv')
    for marker in markers:
        key = (int(marker['generation']),int(marker['scenario_index']))
        if key not in expected or key in recovered:
            raise RuntimeError('Unexpected or duplicate paired marker')
        rows = groups[key]
        if len(rows) != len(expected_keys) or {(r['orientation'],r['model'],r['repeat']) for r in rows} != expected_keys:
            raise RuntimeError(f'Incomplete/duplicate marked block {key}')
        scenario = create_scenario(*key,config['master_seed'])
        teams, first = {}, {}
        for r in sorted(rows,key=lambda r:(r['orientation'], LABELS.index(r['model']),r['repeat'])):
            for field in ('master_seed','scenario_id','scenario_index','generation','battle_seed','policy_seed','opponent_seed'):
                if r[field] != scenario[field]:
                    raise RuntimeError(f'Scenario mismatch {key}: {field}')
            arch, gen = r['model'].split('_gen')
            if r['architecture'] != arch or r['training_generation'] != int(gen) or r['opponent'] != config['opponent'] or r['deterministic'] != config['deterministic']:
                raise RuntimeError(f'Condition mismatch {key}')
            if r['result'] not in ('win','loss','draw') or r['win'] != int(r['result']=='win'):
                raise RuntimeError(f'Result mismatch {key}')
            seeds = (scenario['team_p1_seed'],scenario['team_p2_seed'])
            if r['orientation']=='B':
                seeds = seeds[::-1]
            if (r['agent_team_seed'],r['opponent_team_seed']) != seeds:
                raise RuntimeError(f'Team orientation mismatch {key}')
            validate_team_mapping(r,teams)
            identity = (r['orientation'],r['model'])
            if r['repeat']==1:
                first[identity] = r
            else:
                validate_repeat(first[identity],r)
        if len(teams)!=2 or len(set(teams.values()))!=2:
            raise RuntimeError(f'Invalid team mapping {key}')
        rebuilt = paired_row([r for r in rows if r['repeat']==1],scenario,config['opponent'],teams)
        if {k:str(v) for k,v in rebuilt.items()} != marker:
            raise RuntimeError(f'Paired marker mismatch {key}')
        recovered[key] = (rows, rebuilt)
    if len(recovered) < int(config.get('completed_blocks',0)):
        raise RuntimeError('Missing committed blocks; inspect original folder')
    return recovered, sum(len(v) for k,v in groups.items() if k not in recovered)
