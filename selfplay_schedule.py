"""Reproducible opponent choice, independent of learner RNG."""
import hashlib
import random

GROUPS = ('heuristic','latest','historical','hybrid')
OPPONENTS = ('random','max_power','heuristic','latest','historical')
PROBABILITIES = {
    'heuristic': (0.,0.,1.,0.,0.),
    'latest': (0.,0.,0.,1.,0.),
    'historical': (0.,0.,0.,0.,1.),
    'hybrid': (.05,.05,.20,.30,.40),
}

def stage_at(step, stage_steps):
    if step < 0 or stage_steps <= 0: raise ValueError('Invalid stage')
    return min(step // stage_steps, 2)

def probabilities(group, stage):
    if stage not in range(3): raise ValueError('Invalid stage')
    return PROBABILITIES[group]

def selection(master, generation, episode, group, pool):
    """pool ordered oldest->latest; historical excludes latest. Separate RNG streams."""
    if len(pool)<2 or len(set(pool))!=len(pool): raise ValueError('Invalid frozen pool')
    def rng(stream):
        key=f'pokebench-selfplay-v1:{master}:{generation}:{episode}:{stream}'
        return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest(),'big'))
    u=rng('opponent-kind').random(); cum=0.
    for name,p in zip(OPPONENTS,PROBABILITIES[group]):
        cum+=p
        if u<cum:
            snapshot=pool[-1] if name=='latest' else rng('historical-id').choice(pool[:-1]) if name=='historical' else None
            return name,snapshot
    raise RuntimeError('Invalid probabilities')
