"""PokeBench shared scorer prototype; does NOT replace SB3's policy yet."""
import torch
from torch import nn
from torch.distributions import Categorical

N_ACTIONS = 27
GLOBAL_FEATURES = 52
ACTION_FEATURES = 70
OBSERVATION_SIZE = GLOBAL_FEATURES + N_ACTIONS * ACTION_FEATURES


class SharedActionNetwork(nn.Module):
    """Permutation-equivariant actor, permutation-invariant critic over action rows.

    Inputs: V2 observation [B,1942], actual legal mask [B,27].
    Outputs: masked logits [B,27] and value [B].
    The input mask, not the encoded legal flag, is authoritative.
    """
    def __init__(self, hidden=128):
        super().__init__()
        self.global_encoder = nn.Sequential(nn.Linear(GLOBAL_FEATURES, hidden), nn.Tanh())
        self.action_encoder = nn.Sequential(nn.Linear(ACTION_FEATURES, hidden), nn.Tanh(),
                                            nn.Linear(hidden, hidden), nn.Tanh())
        self.scorer = nn.Sequential(nn.Linear(3*hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.critic = nn.Sequential(nn.Linear(2*hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, obs, mask):
        if obs.ndim != 2 or obs.shape[-1] != OBSERVATION_SIZE:
            raise ValueError('Expected obs [batch,1942]')
        if mask.shape != (obs.shape[0], N_ACTIONS):
            raise ValueError('Expected mask [batch,27]')
        mask = mask.to(device=obs.device, dtype=torch.bool)
        if not mask.any(dim=1).all():
            raise ValueError('At least one legal action is required')
        g = self.global_encoder(obs[:, :GLOBAL_FEATURES])
        rows = obs[:, GLOBAL_FEATURES:].reshape(-1, N_ACTIONS, ACTION_FEATURES)
        # Mask rows before encoding so illegal features cannot affect the result.
        rows = rows.masked_fill(~mask.unsqueeze(-1), 0.0)
        h = self.action_encoder(rows)
        pool = h.masked_fill(~mask.unsqueeze(-1), 0.0).sum(1) / mask.sum(1, keepdim=True)
        ctx = torch.cat([g, pool], dim=-1)
        logits = self.scorer(torch.cat([h, ctx[:, None, :].expand(-1, N_ACTIONS, -1)], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~mask, -torch.inf)
        value = self.critic(ctx).squeeze(-1)
        return logits, value

    def distribution(self, obs, mask):
        logits, value = self(obs, mask)
        return Categorical(logits=logits), value
