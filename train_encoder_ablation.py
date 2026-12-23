"""V2 compact and V3 architecture ablation; isolated output directories."""
import argparse
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
from datetime import datetime
from time import perf_counter
import torch
from poke_env.player import RandomPlayer
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from sb3_contrib import MaskablePPO
from agents.shared_action_policy import SharedActionPolicy, SynchronizedMaskEnv
from environments.universal_env import MaskedPokemonEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arch', choices=['mlp','shared','compact'], required=True)
    p.add_argument('--encoder', choices=['v2','v3'], required=True)
    p.add_argument('--gen', type=int, choices=range(1,10), required=True)
    p.add_argument('--steps', type=int, default=32768)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.steps <= 0 or args.steps % 2048:
        p.error('--steps must be a positive multiple of 2048')
    if args.arch == 'compact' and args.encoder != 'v2': p.error('compact control is V2 only')
    if args.encoder == 'v3':
        from agents.shared_action_policy_v3 import SharedActionPolicyV3 as Policy, SynchronizedMaskEnvV3 as MaskWrapper
        from environments.universal_env_v3 import MaskedPokemonEnvV3 as Env
    else:
        Policy, MaskWrapper, Env = SharedActionPolicy, SynchronizedMaskEnv, MaskedPokemonEnv
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    run = f'{args.encoder}_{args.arch}_gen{args.gen}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    ckpt = root/'checkpoints'/'encoder_ablation_v1'/run
    out = root/'results'/'encoder_ablation_v1'/run
    ckpt.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(learning_rate=3e-4, gamma=.99, gae_lambda=.95, n_steps=2048,
                    batch_size=128, n_epochs=10, ent_coef=.01, clip_range=.2,
                    vf_coef=.5, max_grad_norm=.5, device='cpu', seed=args.seed)
    policy = Policy if args.arch == 'shared' else 'MlpPolicy'
    width = 29 if args.arch == 'compact' else 256
    policy_kwargs = {} if args.arch=='shared' else dict(net_arch=dict(pi=[width,width],vf=[width,width]))
    config = dict(**vars(args), hyperparameters=settings, policy_kwargs=policy_kwargs,
                  legal_flags='synchronized_v1', opponent='RandomPlayer',
                  training_showdown_seeds='uncontrolled', status='running',
                  versions={n:md.version(n) for n in ('torch','gymnasium','stable-baselines3','sb3-contrib','poke-env','numpy')},
                  source_sha256={str(f):hashlib.sha256((root/f).read_bytes()).hexdigest() for f in
                     map(Path,['environments/observation_encoder.py','environments/observation_encoder_v1.py','environments/action_space.py','environments/universal_env.py','agents/shared_action_policy.py','agents/shared_action_network.py','train_encoder_ablation.py','environments/observation_encoder_v3.py','environments/universal_env_v3.py','agents/shared_action_network_v3.py','agents/shared_action_policy_v3.py'])})
    def save_config():
        (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    save_config()
    env = None
    model = None
    start = perf_counter()
    try:
        env = Monitor(MaskWrapper(Env(generation=args.gen,opponent_class=RandomPlayer)),
                      filename=str(out/'monitor.csv'), info_keywords=('result','turns'))
        model = MaskablePPO(policy,env, policy_kwargs=policy_kwargs, verbose=1,
                            tensorboard_log=str(out), **settings)
        config['parameters'] = sum(p.numel() for p in model.policy.parameters())
        save_config()
        model.save(ckpt/'initial_model.zip')
        model.learn(total_timesteps=args.steps, callback=CheckpointCallback(save_freq=8192,save_path=str(ckpt),name_prefix='checkpoint'))
        model.logger.dump(step=model.num_timesteps)
        model.save(ckpt/'final_model.zip')
        config['status']='complete'
    except BaseException as exc:
        config['status']='failed'; config['error']=repr(exc)
        if model is not None:
            model.save(ckpt/'interrupted_model.zip')
        raise
    finally:
        config['actual_steps']=model.num_timesteps if model is not None else 0
        config['elapsed_seconds']=perf_counter()-start
        save_config()
        if env is not None: env.close()
        print('Status:',config['status'], '\nCheckpoints:',ckpt,'\nResults:',out,flush=True)

if __name__ == '__main__':
    main()
