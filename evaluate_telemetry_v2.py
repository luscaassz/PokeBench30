"""Telemetry V2: paired evaluation with pre-decision observations and legal alternatives."""
import argparse
import csv
import hashlib
import gzip
import importlib.metadata
import json
import random
import struct
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from environments.universal_env import MaskedPokemonEnv
from environments.action_space import get_action_orders
from reproducibility.scenarios import create_scenario
from reproducibility.seed_bridge import issue_ticket, read_audit, remove_pending, userid
from test_seed_bridge import SeededOpponent
from reproducibility.seeded_baselines import SeededMaxPower, SeededHeuristic

OPPONENTS = {"seeded_random": SeededOpponent, "max_power": SeededMaxPower, "heuristic": SeededHeuristic}

ROOT = Path(__file__).resolve().parent
DEV_MASTER_SEED = 20261212


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def episode(env, model, scenario, swap, deterministic, trace_dir):
    request, pending = issue_ticket(env, scenario, swap=swap)
    trace = hashlib.sha256()
    counts = np.zeros(env.action_space.n, dtype=np.int64)
    reward_sum = 0.0
    steps = 0
    decisions = []
    start = perf_counter()
    try:
        opponent = env.inner.opponent
        opponent.rng = np.random.default_rng(scenario['opponent_seed'])
        if hasattr(opponent, 'reset_policy_rng'):
            opponent.reset_policy_rng(scenario['opponent_seed'])
        obs, _ = env.reset(seed=scenario['policy_seed'])
        # Seed stochastic PPO sampling AFTER reset; opponent has its own RNG.
        random.seed(scenario['policy_seed'])
        np.random.seed(scenario['policy_seed'])
        torch.manual_seed(scenario['policy_seed'])
        while True:
            mask = env.action_masks()
            require(mask.any(), 'Empty action mask')
            battle = env.core.battle1
            needs_action = bool(env.core.agent1_to_move)
            legal = np.flatnonzero(mask).tolist()
            # Map only actions exposed to this agent, never hidden opponent data.
            waiting = bool(battle.wait)
            orders = get_action_orders(battle) if needs_action and not battle.finished and not waiting else {}
            if needs_action and not battle.finished and not waiting:
                require(set(legal) == set(orders), 'Action mask/order mismatch')
            def visible_pokemon(pokemon):
                if pokemon is None:
                    return None
                hp = pokemon.current_hp_fraction
                return {'species': str(pokemon.species),
                        'hp_fraction': float(hp) if hp is not None else None}
            decision = dict(step=steps, turn_before=int(battle.turn),
                            needs_action=needs_action, waiting=waiting, force_switch=bool(battle.force_switch),
                            active=visible_pokemon(battle.active_pokemon),
                            opponent_active=visible_pokemon(battle.opponent_active_pokemon),
                            observation=np.asarray(obs, dtype=np.float32).tolist(),
                            legal_actions=legal,
                            legal_orders={str(k): str(v.message) for k,v in orders.items()})
            action, _ = model.predict(obs, action_masks=mask, deterministic=deterministic)
            action = int(np.asarray(action).item())
            require(0 <= action < len(mask) and mask[action], f'Illegal action {action}')
            trace.update(np.asarray(obs, dtype='<f4').tobytes())
            trace.update(np.asarray(mask, dtype=np.uint8).tobytes())
            counts[action] += 1
            obs, reward, terminated, truncated, info = env.step(action)
            require(np.isfinite(reward), 'Non-finite reward')
            trace.update(struct.pack('<id??', action, float(reward), bool(terminated), bool(truncated)))
            decision.update(action=action, reward=float(reward),
                            turn_after=int(info['turns']), terminated=bool(terminated),
                            truncated=bool(truncated))
            decisions.append(decision)
            reward_sum += float(reward)
            steps += 1
            if terminated or truncated:
                require(terminated and not truncated, 'Unexpected truncation')
                trace.update(np.asarray(obs, dtype='<f4').tobytes())
                decision['terminal_observation'] = np.asarray(obs, dtype=np.float32).tolist()
                break
            require(steps < 5000, 'Transition limit exceeded')
        audit = read_audit(request)
        data = audit['data']
        require(info['turns'] == data['turns'], 'Server turn count mismatch')
        agent_id = request['agent_id']
        winner = userid(data['winner']) if data['winner'] else None
        result = 'draw' if winner is None else 'win' if winner == agent_id else 'loss'
        require(result == info['result'], 'Server result mismatch')
        # Use identities, not p1/p2 ordering, to associate the actual teams.
        agent_slot = next(slot for slot in ('p1','p2') if userid(data[slot]) == agent_id)
        opp_slot = 'p2' if agent_slot == 'p1' else 'p1'
        agent_team = digest(data[agent_slot + 'team'])
        opp_team = digest(data[opp_slot + 'team'])
        require(len(decisions)==steps, 'Decision count mismatch')
        require(all(d['action'] in d['legal_actions'] for d in decisions), 'Trace illegal action')
        trace_path = trace_dir / (request['ticket_id'] + '.jsonl.gz')
        with gzip.open(trace_path, 'wt', encoding='utf-8', newline='\n') as f:
            for d in decisions:
                f.write(json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
        return dict(ticket_id=request['ticket_id'], roomid=audit['roomid'],
                    master_seed=scenario['master_seed'], scenario_id=scenario['scenario_id'],
                    scenario_index=scenario['scenario_index'], generation=scenario['generation'],
                    battle_seed=scenario['battle_seed'], policy_seed=scenario['policy_seed'],
                    opponent_seed=scenario['opponent_seed'], orientation='B' if swap else 'A',
                    agent_slot=agent_slot, agent_team_seed=request['team_seeds'][agent_id],
                    opponent_team_seed=request['team_seeds'][request['opponent_id']],
                    agent_team_hash=agent_team, opponent_team_hash=opp_team,
                    result=result, win=int(result == 'win'), turns=info['turns'], steps=steps,
                    reward=reward_sum, trajectory_hash=trace.hexdigest(),
                    input_log_hash=digest(data['inputLog']),
                    switch_actions=int(counts[:6].sum()), move_actions=int(counts[6:10].sum()),
                    mega_actions=int(counts[10:14].sum()), z_move_actions=int(counts[14:18].sum()),
                    dynamax_actions=int(counts[18:22].sum()), tera_actions=int(counts[22:26].sum()),
                    automatic_actions=int(counts[26]), elapsed_seconds=perf_counter()-start)
    finally:
        remove_pending(request, pending)


def validate_team_mapping(row, teams):
    for role in ('agent', 'opponent'):
        seed = row[f'{role}_team_seed']
        fingerprint = row[f'{role}_team_hash']
        require(teams.setdefault(seed, fingerprint) == fingerprint,
                f'Team mismatch for seed {seed}')


def validate_repeat(first, second):
    fields = ('agent_slot','agent_team_hash','opponent_team_hash','result','turns','steps',
              'reward','trajectory_hash','input_log_hash')
    mismatches = [k for k in fields if first[k] != second[k]]
    require(not mismatches, f'Repeat mismatch: {mismatches}')


def append_row(path, row):
    with path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def write_summary(out, rows):
    # Repeat runs are verification only; never inflate the evaluation sample.
    primary = [r for r in rows if r['repeat'] == 1]
    summary = []
    for gen in sorted({r['generation'] for r in primary}):
        for source in (1, 9):
            selected = [r for r in primary if r['generation'] == gen and r['training_generation'] == source]
            if not selected:
                continue
            summary.append(dict(generation=gen, training_generation=source,
                                opponent=selected[0]['opponent'], scenarios=len(selected)//2,
                                battles=len(selected), wins=sum(r['win'] for r in selected),
                                draws=sum(r['result']=='draw' for r in selected),
                                losses=sum(r['result']=='loss' for r in selected),
                                win_rate=sum(r['win'] for r in selected)/len(selected)))
    if summary:
        with (out/'summary.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader(); writer.writerows(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gen1-model-dir', type=Path, required=True)
    p.add_argument('--gen9-model-dir', type=Path, required=True)
    p.add_argument('--gens', type=int, nargs='+', choices=range(1,10), default=[1,9])
    p.add_argument('--scenarios', type=int, default=3)
    p.add_argument('--start-index', type=int, default=0)
    p.add_argument('--master-seed', type=int, default=DEV_MASTER_SEED)
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--opponent', choices=OPPONENTS, default='seeded_random')
    args = p.parse_args()
    require(args.scenarios > 0 and args.repeat > 0 and args.start_index >= 0, 'Invalid scenario/repeat count')
    require(len(set(args.gens)) == len(args.gens), 'Duplicate generation')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paths = {1: (args.gen1_model_dir/'final_model.zip').resolve(),
             9: (args.gen9_model_dir/'final_model.zip').resolve()}
    require(paths[1] != paths[9], 'Same checkpoint for both agents')
    models = {g: MaskablePPO.load(str(path), device='cpu') for g, path in paths.items()}
    out = ROOT/'results'/'telemetry_v2'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    trace_dir = out/'decisions'
    trace_dir.mkdir()
    manifest = {**vars(args), 'gen1_model_dir': str(args.gen1_model_dir),
                'gen9_model_dir': str(args.gen9_model_dir), 'opponent': args.opponent, 'opponent_class': OPPONENTS[args.opponent].__name__,
                'model_paths': {g:str(p) for g,p in paths.items()},
                'model_sha256': {g:file_hash(p) for g,p in paths.items()},
                'versions': {name:importlib.metadata.version(name) for name in
                             ('poke-env','numpy','torch','sb3-contrib','stable-baselines3','gymnasium')},
                'status':'running'}
    manifest_path = out/'config.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    completed = []
    try:
        for gen in args.gens:
            env = MaskedPokemonEnv(generation=gen, opponent_class=OPPONENTS[args.opponent])
            try:
                for model in models.values():
                    require(model.observation_space.shape == env.observation_space.shape and
                            model.action_space.n == env.action_space.n, 'Model/env space mismatch')
                for index in range(args.start_index, args.start_index + args.scenarios):
                    scenario = create_scenario(gen, index, args.master_seed)
                    teams = {}
                    block = []
                    for swap in (False, True):
                        for source in (1,9):
                            first = None
                            for repetition in range(1,args.repeat+1):
                                row = episode(env, models[source], scenario, swap, args.deterministic, trace_dir)
                                row.update(training_generation=source, opponent=args.opponent,
                                           deterministic=args.deterministic, repeat=repetition)
                                validate_team_mapping(row, teams)
                                if first is None:
                                    first = row
                                else:
                                    validate_repeat(first, row)
                                append_row(out/'battles.csv', row)
                                block.append(row)
                                print(f"Gen {gen} | scenario {index} | orientation {row['orientation']} | "
                                      f"PPO Gen {source} | repeat {repetition} | {row['result']} | turns {row['turns']}", flush=True)
                    require(len(teams)==2, 'Expected two audited team seeds')
                    require(len(set(teams.values()))==2, 'Identical teams in scenario; review before analysis')
                    require(len(block)==4*args.repeat, 'Incomplete paired block')
                    primary = [r for r in block if r['repeat']==1]
                    wins1 = sum(r['win'] for r in primary if r['training_generation']==1)
                    wins9 = sum(r['win'] for r in primary if r['training_generation']==9)
                    append_row(out/'paired_scenarios.csv', dict(master_seed=args.master_seed, opponent=args.opponent,
                        generation=gen, scenario_id=scenario['scenario_id'], scenario_index=index,
                        wins_gen1=wins1, wins_gen9=wins9, difference=(wins1-wins9)/2,
                        team_a_hash=teams[scenario['team_p1_seed']], team_b_hash=teams[scenario['team_p2_seed']]))
                    completed.extend(block)
                    write_summary(out, completed)
                    print(f'PAIR PASS | Gen {gen} | scenario {index} | teams and repetitions verified', flush=True)
            finally:
                env.close()
        manifest['status']='complete'
        print(f'Validation: PASS ({len(completed)} battles; {len(completed)//args.repeat} primary battles)')
    except BaseException as exc:
        manifest['status']='failed'
        manifest['error']=repr(exc)
        raise
    finally:
        manifest['completed_blocks']=len(completed)//(4*args.repeat)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print('Results saved:', out, flush=True)


if __name__ == '__main__':
    main()
