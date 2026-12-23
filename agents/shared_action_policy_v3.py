"""MaskablePPO adapter for the previously validated shared scorer."""
import numpy as np
import torch as th
import gymnasium as gym
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from agents.shared_action_network_v3 import (
    SharedActionNetworkV3, N_ACTIONS, GLOBAL_FEATURES, ACTION_FEATURES, OBSERVATION_SIZE,
)


def synchronize_legal_flags(observation, mask):
    """Copy V3 observation and synchronize the existing legal bits."""
    obs = np.array(observation, dtype=np.float32, copy=True)
    mask = np.asarray(mask, dtype=bool)
    if obs.shape != (OBSERVATION_SIZE,) or mask.shape != (N_ACTIONS,) or not mask.any():
        raise ValueError('Invalid V3 observation or legal mask')
    if not np.isfinite(obs).all():
        raise ValueError('Non-finite observation')
    obs[GLOBAL_FEATURES::ACTION_FEATURES] = mask
    return obs


class SynchronizedMaskEnvV3(gym.Wrapper):
    """Ensures predict_values(obs) can infer the same mask as the actor."""
    def action_masks(self):
        return np.asarray(self.env.action_masks(), dtype=bool).copy()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return synchronize_legal_flags(obs, self.action_masks()), info

    def step(self, action):
        mask = self.action_masks()
        action = int(action)
        if not (0 <= action < N_ACTIONS and mask[action]):
            raise ValueError(f'Illegal action: {action}')
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated:
            mask = np.zeros(N_ACTIONS, dtype=bool)
            mask[-1] = True
        else:
            mask = self.action_masks()
        return synchronize_legal_flags(obs, mask), reward, terminated, truncated, info


class SharedActionPolicyV3(MaskableActorCriticPolicy):
    """SB3-compatible actor and critic; no independent output head per slot."""
    def _build(self, lr_schedule):
        if self.observation_space.shape != (OBSERVATION_SIZE,):
            raise ValueError('Expected V3 observations')
        if not isinstance(self.action_space, gym.spaces.Discrete) or self.action_space.n != N_ACTIONS:
            raise ValueError('Expected Discrete(27)')
        self.shared_network = SharedActionNetworkV3(hidden=128)
        if self.ortho_init:
            for module in self.shared_network.modules():
                if isinstance(module, th.nn.Linear):
                    th.nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                    th.nn.init.zeros_(module.bias)
            th.nn.init.orthogonal_(self.shared_network.scorer[-1].weight, gain=0.01)
            th.nn.init.orthogonal_(self.shared_network.critic[-1].weight, gain=1.0)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _mask(self, obs, action_masks=None):
        if action_masks is None:
            mask = obs[:, GLOBAL_FEATURES::ACTION_FEATURES] > 0.5
        else:
            mask = th.as_tensor(action_masks, dtype=th.bool, device=obs.device).reshape(-1, N_ACTIONS)
        if mask.shape != (obs.shape[0], N_ACTIONS) or not mask.any(dim=1).all():
            raise ValueError('Missing legal actions; use SynchronizedMaskEnvV3 or pass action_masks')
        return mask

    def _scores(self, obs, action_masks=None):
        obs = obs.float()
        mask = self._mask(obs, action_masks)
        # Also canonicalize explicit-mask predictions made by legacy evaluators.
        obs = obs.clone()
        obs[:, GLOBAL_FEATURES::ACTION_FEATURES] = mask.to(obs.dtype)
        logits, values = self.shared_network(obs, mask)
        return logits, values.unsqueeze(-1), mask

    def _distribution(self, logits, mask):
        # Use SB3's native masked distribution, including its masked entropy.
        # Remove -inf sentinels before the library applies its own mask.
        dist = self.action_dist.proba_distribution(action_logits=logits.masked_fill(~mask, 0.0))
        dist.apply_masking(mask)
        return dist

    def forward(self, obs, deterministic=False, action_masks=None):
        logits, values, mask = self._scores(obs, action_masks)
        dist = self._distribution(logits, mask)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, values, dist.log_prob(actions)

    def evaluate_actions(self, obs, actions, action_masks=None):
        logits, values, mask = self._scores(obs, action_masks)
        dist = self._distribution(logits, mask)
        return values, dist.log_prob(actions.long().flatten()), dist.entropy()

    def get_distribution(self, obs, action_masks=None):
        logits, _, mask = self._scores(obs, action_masks)
        return self._distribution(logits, mask)

    def predict_values(self, obs):
        # MaskablePPO calls this without an explicit mask at rollout boundaries.
        _, values, _ = self._scores(obs)
        return values
