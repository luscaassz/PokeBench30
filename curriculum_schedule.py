"""Pure schedule utilities for sequential curriculum training."""
import random
import hashlib

OPPONENTS = ('random', 'max_power', 'heuristic')
GROUPS = ('random', 'heuristic', 'mixed', 'curriculum')
STAGES = ((.5,.5,0.), (.2,.4,.4), (.1,.2,.7))
MIXED = tuple(sum(stage[i] for stage in STAGES)/len(STAGES) for i in range(3))


def stage_at(step, stage_steps):
    if step < 0 or stage_steps <= 0:
        raise ValueError('Invalid step or stage duration')
    return min(step//stage_steps, 2)


def probabilities(group, stage):
    if stage not in range(3): raise ValueError('Invalid stage')
    return {'random': (1.,0.,0.), 'heuristic': (0.,0.,1.),
            'mixed': MIXED, 'curriculum': STAGES[stage]}[group]


def selection(master, generation, episode, group, step, stage_steps):
    # Same random variate by episode index across groups, independent of learner RNG.
    stage = stage_at(step, stage_steps)
    payload = f'pokebench-curriculum-v1:{master}:{generation}:{episode}:opponent-choice'
    rng = random.Random(int.from_bytes(hashlib.sha256(payload.encode()).digest(), 'big'))
    u = rng.random()
    cumulative = 0.
    for name,p in zip(OPPONENTS, probabilities(group,stage)):
        cumulative += p
        if u < cumulative:
            return stage, name
    raise RuntimeError('Invalid probability distribution')
