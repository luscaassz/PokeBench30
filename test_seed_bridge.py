"""Run two complete seeded battles per generation with identical policies."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from poke_env.player import RandomPlayer
from environments.universal_env import MaskedPokemonEnv
from environments.action_space import get_action_orders
from reproducibility.scenarios import create_scenario
from reproducibility.seed_bridge import issue_ticket, read_audit, remove_pending, userid

OUTPUT = Path(__file__).resolve().parent / 'results' / 'reproducibility' / 'bridge_validation.json'

class SeededOpponent(RandomPlayer):
    def choose_move(self, battle):
        orders = get_action_orders(battle)
        action = int(self.rng.choice(sorted(orders)))
        return orders[action]

def episode(env, scenario):
    request, pending = issue_ticket(env, scenario)
    rng = np.random.default_rng(scenario['policy_seed'])
    env.inner.opponent.rng = np.random.default_rng(scenario['opponent_seed'])
    trace = hashlib.sha256()
    try:
        obs, _ = env.reset(seed=scenario['policy_seed'])
        steps = 0
        total_reward = 0.0
        while True:
            mask = env.action_masks()
            action = int(rng.choice(np.flatnonzero(mask)))
            trace.update(np.asarray(obs, dtype='<f4').tobytes())
            trace.update(np.asarray(mask, dtype=np.uint8).tobytes())
            obs, reward, terminated, truncated, info = env.step(action)
            trace.update(struct.pack('<id??', action, float(reward), bool(terminated), bool(truncated)))
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                assert terminated and not truncated
                trace.update(np.asarray(obs, dtype='<f4').tobytes())
                break
            if steps > 5000:
                raise RuntimeError('Transition limit exceeded')
        audit = read_audit(request)
        data = audit['data']
        assert info['turns'] == data['turns'], 'Turn count mismatch'
        agent = request['agent_id']
        winner = userid(data['winner']) if data['winner'] else None
        assert info['result'] == ('draw' if winner is None else 'win' if winner == agent else 'loss')
        return {
            'ticket_id': request['ticket_id'], 'roomid': audit['roomid'],
            'result': info['result'], 'turns': info['turns'], 'steps': steps,
            'reward': total_reward, 'trajectory_hash': trace.hexdigest(),
            'server': {k: data[k] for k in ('seed','p1','p2','p1team','p2team','turns','score','winner','inputLog')},
        }
    finally:
        remove_pending(request, pending)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gens', nargs='+', type=int, choices=range(1,10), default=[1,9])
    parser.add_argument('--index', type=int, default=0)
    args = parser.parse_args()
    results = []
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for gen in args.gens:
        scenario = create_scenario(gen, args.index)
        env = MaskedPokemonEnv(generation=gen, opponent_class=SeededOpponent)
        try:
            first = episode(env, scenario)
            second = episode(env, scenario)
            fields = ('result','turns','steps','reward','trajectory_hash','server')
            checks = {field: first[field] == second[field] for field in fields}
            row = {'scenario': scenario, 'first': first, 'second': second, 'checks': checks}
            results.append(row)
            OUTPUT.write_text(json.dumps(results, indent=2), encoding='utf-8')
            print(f"Gen {gen}: {first['result']} | turns={first['turns']} | steps={first['steps']} | {checks}", flush=True)
            if not all(checks.values()):
                raise AssertionError(f'Gen {gen}: trajectory mismatch; see {OUTPUT}')
        finally:
            env.close()
    print(f'Validation: PASS ({len(results)} generations, {2*len(results)} battles)')
    print('Saved:', OUTPUT)

if __name__ == '__main__':
    main()
