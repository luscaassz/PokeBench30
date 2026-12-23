"""Frozen neural opponent, stochastic legal actions with a private NumPy RNG."""
import copy
import numpy as np
import torch


def freeze_network(network):
    frozen=copy.deepcopy(network).cpu().eval()
    frozen.requires_grad_(False)
    return frozen


def sample_action(network, observation, mask, rng):
    obs=np.asarray(observation,dtype=np.float32).copy()
    mask=np.asarray(mask,dtype=bool)
    if obs.shape!=(1942,) or mask.shape!=(27,) or not mask.any() or not np.isfinite(obs).all():
        raise ValueError('Invalid neural opponent observation/mask')
    obs[52::70]=mask
    legal=np.flatnonzero(mask)
    with torch.inference_mode():
        logits,_=network(torch.from_numpy(obs[None]),torch.from_numpy(mask[None]))
        probs=torch.softmax(logits[0,legal],dim=0).cpu().numpy().astype(np.float64)
    if not np.isfinite(probs).all() or (probs<0).any() or probs.sum()<=0:
        raise RuntimeError('Invalid frozen policy distribution')
    return int(rng.choice(legal,p=probs/probs.sum()))
