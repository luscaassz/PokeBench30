"""Paired evaluation V2: one seeded baseline per run. Sequential execution only."""
import argparse
import csv
import hashlib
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
from reproducibility.scenarios import create_scenario
from reproducibility.seed_bridge import issue_ticket, read_audit, remove_pending, userid
from test_seed_bridge import SeededOpponent
from selfplay_audit_v2 import validate_terminal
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


def episode(env, model, scenario, swap, deterministic):
    request, pending = issue_ticket(env, scenario, swap=swap)
    trace = hashlib.sha256()
    counts = np.zeros(env.action_space.n, dtype=np.int64)
    reward_sum = 0.0
    steps = 0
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
            action, _ = model.predict(obs, action_masks=mask, deterministic=deterministic)
            action = int(np.asarray(action).item())
            require(0 <= action < len(mask) and mask[action], f'Illegal action {action}')
            trace.update(np.asarray(obs, dtype='<f4').tobytes())
            trace.update(np.asarray(mask, dtype=np.uint8).tobytes())
            counts[action] += 1
            obs, reward, terminated, truncated, info = env.step(action)
            require(np.isfinite(reward), 'Non-finite reward')
            trace.update(struct.pack('<id??', action, float(reward), bool(terminated), bool(truncated)))
            reward_sum += float(reward)
            steps += 1
            if terminated or truncated:
                require(terminated and not truncated, 'Unexpected truncation')
                trace.update(np.asarray(obs, dtype='<f4').tobytes())
                break
            require(steps < 5000, 'Transition limit exceeded')
        audit = read_audit(request)
        data = audit['data']
        agent_id = request['agent_id']
        winner = userid(data['winner']) if data['winner'] else None
        result = 'draw' if winner is None else 'win' if winner == agent_id else 'loss'
        turn_validation = validate_terminal(audit, result, info['result'], info['turns'])
        # Use identities, not p1/p2 ordering, to associate the actual teams.
        agent_slot = next(slot for slot in ('p1','p2') if userid(data[slot]) == agent_id)
        opp_slot = 'p2' if agent_slot == 'p1' else 'p1'
        agent_team = digest(data[agent_slot + 'team'])
        opp_team = digest(data[opp_slot + 'team'])
        return dict(ticket_id=request['ticket_id'], roomid=audit['roomid'],
                    master_seed=scenario['master_seed'], scenario_id=scenario['scenario_id'],
                    scenario_index=scenario['scenario_index'], generation=scenario['generation'],
                    battle_seed=scenario['battle_seed'], policy_seed=scenario['policy_seed'],
                    opponent_seed=scenario['opponent_seed'], orientation='B' if swap else 'A',
                    agent_slot=agent_slot, agent_team_seed=request['team_seeds'][agent_id],
                    opponent_team_seed=request['team_seeds'][request['opponent_id']],
                    agent_team_hash=agent_team, opponent_team_hash=opp_team,
                    result=result, win=int(result == 'win'), turns=info['turns'], audit_turns=data['turns'], turn_validation=turn_validation, steps=steps,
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
              'reward','trajectory_hash','input_log_hash','audit_turns','turn_validation')
    mismatches = [k for k in fields if first[k] != second[k]]
    require(not mismatches, f'Repeat mismatch: {mismatches}')

