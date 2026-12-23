"""Offline integration test against actual installed SB3; no Showdown needed."""
import tempfile
from pathlib import Path
import json
import gymnasium as gym
import numpy as np
import torch as th
from sb3_contrib import MaskablePPO
from agents.shared_action_policy_v3 import SharedActionPolicyV3, SynchronizedMaskEnvV3
from environments.observation_encoder_v3 import OBSERVATION_SIZE, GLOBAL_FEATURES, ACTION_FEATURES


class ToyEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (OBSERVATION_SIZE,), dtype=np.float32)
    action_space = gym.spaces.Discrete(27)

    def action_masks(self):
        mask = np.zeros(27, dtype=bool)
        mask[[26] if self.t % 3 == 0 else [0, 6, 7]] = True
        return mask

    def observation(self):
        obs = self.np_random.normal(size=OBSERVATION_SIZE).astype(np.float32)
        obs[GLOBAL_FEATURES::ACTION_FEATURES] = 0  # deliberately inconsistent before wrapper
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observation(), {}

    def step(self, action):
        assert self.action_masks()[action]
        self.t += 1
        return self.observation(), float(action == 6), self.t >= 11, False, {}


def main():
    th.set_num_threads(2)
    env = SynchronizedMaskEnvV3(ToyEnv())
    model = MaskablePPO(SharedActionPolicyV3, env, n_steps=64, batch_size=32,
                        n_epochs=2, seed=42, device='cpu', verbose=0)
    obs, _ = env.reset(seed=42)
    for _ in range(12):
        mask = env.action_masks()
        x = th.as_tensor(obs).unsqueeze(0)
        with th.no_grad():
            a, v, lp = model.policy(x, action_masks=mask)
            v2, lp2, ent = model.policy.evaluate_actions(x, a, action_masks=mask)
            th.testing.assert_close(v, v2)
            th.testing.assert_close(v, model.policy.predict_values(x))
            th.testing.assert_close(lp, lp2)
            probs = model.policy.get_distribution(x, action_masks=mask).distribution.probs[0]
            assert th.isfinite(ent).all() and th.isfinite(lp).all()
            assert (probs[~th.as_tensor(mask)] == 0).all()
            assert mask[int(a.item())]
        obs, _, done, _, _ = env.step(int(a.item()))
        if done:
            obs, _ = env.reset()
    before = {k:v.detach().clone() for k,v in model.policy.named_parameters()}
    model.learn(128)
    assert model.num_timesteps == 128
    assert all(th.isfinite(p).all() for p in model.policy.parameters())
    assert any(not th.equal(p, before[k]) for k,p in model.policy.named_parameters())
    assert all(any(not th.equal(p, before[k]) for k,p in model.policy.named_parameters() if k.startswith('shared_network.'+group)) for group in ['scorer','critic'])
    obs, _ = env.reset(seed=51)
    obs, *_ = env.step(26)
    mask = env.action_masks()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'model.zip'
        model.save(path)
        loaded = MaskablePPO.load(path, device='cpu')
        with th.no_grad():
            x = th.as_tensor(obs).unsqueeze(0)
            p1 = model.policy.get_distribution(x, action_masks=mask).distribution.probs
            p2 = loaded.policy.get_distribution(x, action_masks=mask).distribution.probs
            th.testing.assert_close(p1,p2,rtol=0,atol=0)
            th.testing.assert_close(model.policy.predict_values(x),loaded.policy.predict_values(x),rtol=0,atol=0)
        assert int(model.predict(obs, action_masks=mask, deterministic=True)[0]) == int(loaded.predict(obs, action_masks=mask, deterministic=True)[0])
    print(json.dumps(dict(status='PASS', synthetic_steps=model.num_timesteps,
        parameters=sum(p.numel() for p in model.policy.parameters()),
        masked_distribution='PASS', value_consistency='PASS', weight_update='PASS', save_load='PASS'),indent=2))
    env.close()

if __name__ == '__main__':
    main()
