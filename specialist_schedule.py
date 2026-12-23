"""Four stages: random warmup then three heuristic stages."""
OPPONENTS=('random','max_power','heuristic')
def stage_at(step, stage_steps):
    if step<0 or stage_steps<=0:raise ValueError('Invalid schedule')
    return min(step//stage_steps,3)
def probabilities(stage):
    if stage not in range(4):raise ValueError('Invalid stage')
    return (1.,0.,0.) if stage==0 else (0.,0.,1.)
def selection(step,stage_steps):
    stage=stage_at(step,stage_steps)
    return stage,'random' if stage==0 else 'heuristic'
