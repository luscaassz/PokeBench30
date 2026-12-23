"""Client-side local scenario ticket and audit validation."""
import json
import os
import re
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIDGE_DIR = ROOT / 'results' / 'reproducibility' / 'bridge'

def userid(name):
    result = re.sub(r'[^a-z0-9]', '', name.lower())
    if not 1 <= len(result) <= 18:
        raise ValueError(f'Invalid userid: {name!r}')
    return result

def issue_ticket(env, scenario, swap=False):
    a = userid(env.core.agent1.username)
    b = userid(env.core.agent2.username)
    if a == b:
        raise ValueError('Identical player IDs')
    seeds = [scenario['team_p1_seed'], scenario['team_p2_seed']]
    if swap:
        seeds.reverse()
    request = {
        'ticket_id': uuid.uuid4().hex,
        'scenario_id': scenario['scenario_id'],
        'master_seed': scenario['master_seed'],
        'format': scenario['format'],
        'battle_seed': scenario['battle_seed'],
        'team_seeds': {a: seeds[0], b: seeds[1]},
        'agent_id': a,
        'opponent_id': b,
        'swapped': swap,
    }
    BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    pair = '_'.join(sorted((a,b)))
    pending = BRIDGE_DIR / f'pending_{pair}.json'
    if pending.exists():
        raise RuntimeError(f'Unconsumed ticket: {pending}')
    tmp = BRIDGE_DIR / f"ticket_{request['ticket_id']}.tmp"
    tmp.write_text(json.dumps(request), encoding='utf-8')
    os.replace(tmp, pending)  # single producer per player pair
    return request, pending

def read_audit(request, timeout=20):
    path = BRIDGE_DIR / f"audit_{request['ticket_id']}.json"
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Missing server audit: {path}; check server output and POKEBENCH_BRIDGE_DIR')
        time.sleep(.1)
    audit = json.loads(path.read_text(encoding='utf-8'))
    if audit['request'] != request:
        raise AssertionError('Scenario ticket mismatch')
    data = audit['data']
    if audit['endType'] != 'normal':
        raise AssertionError(f"Unexpected battle termination: {audit['endType']}")
    if data['seed'] != request['battle_seed']:
        raise AssertionError('Simulator battle seed mismatch')
    lines = data['inputLog']
    start = json.loads(next(line[len('>start '):] for line in lines if line.startswith('>start ')))
    assert start['seed'] == request['battle_seed']
    assert start['formatid'] == request['format']
    for slot in ('p1','p2'):
        prefix = f'>player {slot} '
        player = json.loads(next(line[len(prefix):] for line in lines if line.startswith(prefix)))
        name = userid(player['name'])
        assert name == userid(data[slot])
        assert player['seed'] == request['team_seeds'][name], f'{slot} team seed mismatch'
        assert not player.get('team'), f'{slot} used explicit team instead of native generator'
        assert data[slot + 'team'], f'{slot} missing team data'
    assert {userid(data['p1']), userid(data['p2'])} == set(request['team_seeds'])
    return audit

def remove_pending(request, pending):
    if pending.exists():
        stored = json.loads(pending.read_text(encoding='utf-8'))
        if stored.get('ticket_id') == request['ticket_id']:
            pending.unlink()
