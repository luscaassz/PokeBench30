"""PokeBench: fresh matched specialists, four equal stages, audited training."""
import argparse
import csv
from datetime import datetime
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import time
from specialist_schedule import OPPONENTS, probabilities, selection, stage_at
from selfplay_audit_v2 import validate_terminal

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok: raise RuntimeError(message)


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    for i in range(60):
        try:
            os.replace(temp,path); return
        except PermissionError:
            if i == 59: raise
            time.sleep(.25)


def preflight():
    manifest=read_json(ROOT/'specialist_source_manifest.json')
    for name,version in manifest['versions'].items():
        require(md.version(name)==version,f'Package mismatch: {name}')
    for rel,digest in manifest['expected_source_sha256'].items():
        require(file_hash(ROOT/rel)==digest,f'Source mismatch: {rel}')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gen',type=int,choices=range(1,10),required=True)
    p.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    p.add_argument('--stage-steps',type=int,default=32768)
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    if a.stage_steps <= 0 or a.stage_steps%2048: p.error('--stage-steps must be a positive multiple of 2048')
    manifest=preflight()
    if a.check_only:
        print('Source and versions: PASS');return
    import numpy as np
    import torch
    from poke_env.player import RandomPlayer
    from agents.shared_action_policy import SharedActionPolicy,SynchronizedMaskEnv
    from environments.universal_env import MaskedPokemonEnv,create_unique_account
    from environments.action_space import get_action_orders
    from reproducibility.seeded_baselines import SeededMaxPower,SeededHeuristic
    from reproducibility.scenarios import create_scenario
    from reproducibility.seed_bridge import issue_ticket,read_audit,remove_pending,userid
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import BaseCallback
    from sb3_contrib import MaskablePPO
    torch.set_num_threads(2)
    settings=dict(learning_rate=3e-4,gamma=.99,gae_lambda=.95,n_steps=2048,
                  batch_size=128,n_epochs=10,ent_coef=.01,clip_range=.2,
                  vf_coef=.5,max_grad_norm=.5,device='cpu',seed=a.seed)
    total=4*a.stage_steps
    master=2026121600+a.seed
    run=f'specialist_gen{a.gen}_seed{a.seed}_stage{a.stage_steps}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out=ROOT/'results'/'specialists_v1'/run
    ckpt=ROOT/'checkpoints'/'specialists_v1'/run
    out.mkdir(parents=True,exist_ok=False);ckpt.mkdir(parents=True,exist_ok=False)
    config=dict(gen=a.gen,seed=a.seed,stage_steps=a.stage_steps,total_steps=total,
                training_master_seed=master,parameters=114818,hyperparameters=settings,
                stage_probabilities=[dict(zip(OPPONENTS,probabilities(s))) for s in range(4)],
                opponent_selection='episode start; held until termination',
                team_orientation='alternate by episode index',optimizer='fresh; retained across stages',
                versions=manifest['versions'],source_sha256={**manifest['expected_source_sha256'],
                    **{f:file_hash(ROOT/f) for f in ('train_specialist.py','specialist_schedule.py','specialist_source_manifest.json','validate_specialist.py')}},
                status='running',snapshots={},audit_turn_policy='exact_or_verified_terminal_tie_v2')
    write_json(out/'config.json',config)
    start=time.perf_counter()

    class CurriculumOpponent(RandomPlayer):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.delegates={name:cls(account_configuration=create_unique_account(),
                       battle_format=kwargs['battle_format'],start_listening=False)
                       for name,cls in [('max_power',SeededMaxPower),('heuristic',SeededHeuristic)]}
            self.selected=None
        def prepare(self,name,seed):
            self.selected=name
            if name=='random':self.rng=np.random.default_rng(seed)
            else:self.delegates[name].reset_policy_rng(seed)
        def choose_move(self,battle):
            require(self.selected is not None,'Opponent not prepared')
            if self.selected=='random':
                orders=get_action_orders(battle)
                return orders[int(self.rng.choice(sorted(orders)))]
            return self.delegates[self.selected].choose_move(battle)

    def audit_retry(request):
        deadline=time.monotonic()+60
        while True:
            try:return read_audit(request,timeout=max(.1,deadline-time.monotonic()))
            except (PermissionError,FileNotFoundError):
                if time.monotonic()>=deadline:raise
                time.sleep(.25)

    class TrainingEnv(SynchronizedMaskEnv):
        def __init__(self):
            super().__init__(MaskedPokemonEnv(generation=a.gen,opponent_class=CurriculumOpponent))
            self.steps=0;self.episode=0;self.active=None;self.completed=0
            self.exposure={str(s+1):{o:0 for o in OPPONENTS} for s in range(4)}
            self.episode_exposure={str(s+1):{o:0 for o in OPPONENTS} for s in range(4)}
            self.started={str(s+1):{o:0 for o in OPPONENTS} for s in range(4)}
            self.finished={str(s+1):{o:0 for o in OPPONENTS} for s in range(4)}
            self.log=(out/'episodes.csv').open('w',encoding='utf-8',newline='')
            self.fields=('episode','scenario_id','ticket_id','opponent','start_stage','start_step','end_step','steps','turns','audit_turns','turn_validation','result','reward','battle_seed','team_p1_seed','team_p2_seed','opponent_seed','orientation','agent_team_sha256','opponent_team_sha256')
            self.writer=csv.DictWriter(self.log,fieldnames=self.fields);self.writer.writeheader();self.log.flush()
        @property
        def core(self):return self.env.core
        @property
        def inner(self):return self.env.inner
        def reset(self,**kw):
            require(self.active is None,'Unexpected reset of active training battle')
            stage,name=selection(self.steps,a.stage_steps)
            scenario=create_scenario(a.gen,self.episode,master)
            swap=bool(self.episode%2)
            request,pending=issue_ticket(self,scenario,swap=swap)
            self.active=dict(scenario=scenario,request=request,pending=pending,opponent=name,stage=stage,start=self.steps,swap=swap)
            self.inner.opponent.prepare(name,scenario['opponent_seed'])
            self.started[str(stage+1)][name]+=1
            self.episode+=1;self.ep_steps=0;self.reward_sum=0.;self.stale=0
            obs,info=super().reset(**kw)
            self.last_turn=self.core.battle1.turn
            return obs,info
        def step(self,action):
            require(self.active is not None,'No active training battle')
            obs,reward,terminated,truncated,info=super().step(action)
            current=self.active
            stage=stage_at(self.steps,a.stage_steps)
            self.exposure[str(stage+1)][current['opponent']]+=1
            self.episode_exposure[str(current['stage']+1)][current['opponent']]+=1
            self.steps+=1;self.ep_steps+=1;self.reward_sum+=float(reward)
            require(np.isfinite(reward),'Non-finite reward')
            turn=info['turns']; self.stale=self.stale+1 if turn==self.last_turn else 0;self.last_turn=turn
            if not (terminated or truncated):
                require(self.stale<128 and self.ep_steps<5000,
                        f'STALL/LIMIT: {self.core.battle1.battle_tag} turn={turn} steps={self.ep_steps} action={action}')
            else:
                require(terminated and not truncated,'Unexpected truncation')
                request=current['request'];scenario=current['scenario']
                audit=audit_retry(request);data=audit['data']
                winner=userid(data['winner']) if data['winner'] else None
                result='draw' if winner is None else 'win' if winner==request['agent_id'] else 'loss'
                turn_validation=validate_terminal(audit,result,info['result'],turn)
                if turn_validation!='exact':
                    print(f"AUDIT TURN LIMIT PASS | ticket={request['ticket_id']} | client={turn} | server={data['turns']} | result={result}",flush=True)
                slot=next(s for s in ('p1','p2') if userid(data[s])==request['agent_id'])
                other='p2' if slot=='p1' else 'p1'
                digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                row=dict(episode=self.episode-1,scenario_id=scenario['scenario_id'],ticket_id=request['ticket_id'],
                    opponent=current['opponent'],start_stage=current['stage']+1,start_step=current['start'],end_step=self.steps,
                    steps=self.ep_steps,turns=turn,audit_turns=data['turns'],turn_validation=turn_validation,result=result,reward=self.reward_sum,battle_seed=scenario['battle_seed'],
                    team_p1_seed=scenario['team_p1_seed'],team_p2_seed=scenario['team_p2_seed'],opponent_seed=scenario['opponent_seed'],
                    orientation='B' if current['swap'] else 'A',agent_team_sha256=digest(data[slot+'team']),opponent_team_sha256=digest(data[other+'team']))
                self.writer.writerow(row);self.log.flush()
                remove_pending(request,current['pending'])
                self.finished[str(current['stage']+1)][current['opponent']]+=1
                self.completed+=1;self.active=None
                info=dict(info,opponent=row['opponent'],start_stage=row['start_stage'],episode_start_step=row['start_step'])
            return obs,reward,terminated,truncated,info
        def stats(self):
            return dict(transitions=self.steps,completed_episodes=self.completed,started_episodes=self.episode,
                        transitions_by_actual_stage=self.exposure,transitions_by_episode_start_stage=self.episode_exposure,
                        episodes_started=self.started,episodes_finished=self.finished,
                        unfinished_episode_steps=self.ep_steps if self.active is not None else 0)
        def close(self):
            try:
                if self.active is not None:
                    remove_pending(self.active['request'],self.active['pending'])
                super().close()
            finally:self.log.close()

    env=None;monitor=None
    def snapshot(name):
        path=ckpt/f'{name}.zip';model.save(path)
        config['snapshots'][name]={'sha256':file_hash(path),'additional_steps':int(model.num_timesteps)}
        write_json(out/'config.json',config)

    class SaveStages(BaseCallback):
        def _on_rollout_start(self):
            step=self.model.num_timesteps
            if step in (a.stage_steps,2*a.stage_steps,3*a.stage_steps):
                snapshot(f'stage_{step//a.stage_steps}')
                write_json(out/'progress.json',env.stats())
        def _on_step(self):return True

    try:
        env=TrainingEnv()
        monitor=Monitor(env,filename=str(out/'monitor.csv'),info_keywords=('result','turns','opponent','start_stage','episode_start_step'))
        model=MaskablePPO(SharedActionPolicy,monitor,verbose=1,tensorboard_log=str(out),**settings)
        require(sum(p.numel() for p in model.policy.parameters())==114818,'Parameter mismatch')
        snapshot('initial_model')
        model.learn(total_timesteps=total,reset_num_timesteps=True,callback=SaveStages())
        model.logger.dump(model.num_timesteps)
        require(model.num_timesteps==env.steps==total,'Training transition count mismatch')
        require(sum(sum(x.values()) for x in env.exposure.values())==total,'Exposure count mismatch')
        require(all(sum(x.values())==a.stage_steps for x in env.exposure.values()),'Stage budget mismatch')
        snapshot('stage_4');snapshot('final_model')
        config['status']='complete'
    except BaseException as exc:
        config['status']='failed';config['error']=repr(exc)
        raise
    finally:
        config['elapsed_seconds']=time.perf_counter()-start
        config['actual_steps']=env.steps if env is not None else 0
        if env is not None:config['statistics']=env.stats()
        write_json(out/'config.json',config)
        print('Status:',config['status'],'\nCheckpoints:',ckpt,'\nResults:',out,flush=True)
        if monitor is not None:monitor.close()
        elif env is not None:env.close()

if __name__=='__main__':main()
