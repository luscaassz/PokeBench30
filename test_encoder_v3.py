"""Live integration validation. Requires local Showdown; no model training."""
import argparse, json
import numpy as np
import torch
from environments import observation_encoder_v3 as v3
from environments.universal_env_v3 import MaskedPokemonEnvV3
from agents.shared_action_policy_v3 import SynchronizedMaskEnvV3
from agents.shared_action_network_v3 import SharedActionNetworkV3

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gens',type=int,nargs='+',default=list(range(1,10)),choices=range(1,10))
    p.add_argument('--battles',type=int,default=10)
    a=p.parse_args()
    if a.battles<=0: p.error('positive battle count required')
    torch.set_num_threads(2)
    rng=np.random.default_rng(42)
    net=SharedActionNetworkV3().eval(); coverage=set(); results=[]
    for gen in a.gens:
        env=SynchronizedMaskEnvV3(MaskedPokemonEnvV3(generation=gen))
        steps=0; wins=0; max_error=0.; local=set()
        try:
            for episode in range(a.battles):
                obs,_=env.reset(seed=42+episode)
                done=False
                while not done:
                    mask=env.action_masks(); ids=np.flatnonzero(mask)
                    assert obs.shape==(v3.OBSERVATION_SIZE,) and np.isfinite(obs).all()
                    assert mask.shape==(27,) and len(ids)>0
                    assert np.array_equal(obs[v3.GLOBAL_FEATURES::v3.ACTION_FEATURES],mask)
                    local.update(map(int,ids))
                    if steps%25==0:
                        with torch.no_grad():
                            x=torch.from_numpy(obs[None]); m=torch.from_numpy(mask[None]); perm=torch.randperm(27)
                            logits,val=net(x,m); probs=logits.softmax(-1)
                            assert torch.isfinite(val).all() and (probs[~m]==0).all()
                            assert torch.allclose(probs.sum(-1),torch.ones(1))
                            y=torch.cat([x[:,:v3.GLOBAL_FEATURES], x[:,v3.GLOBAL_FEATURES:].reshape(1,27,-1)[:,perm].reshape(1,-1)],1)
                            logits2,val2=net(y,m[:,perm]); err=max((probs[:,perm]-logits2.softmax(-1)).abs().max().item(),(val-val2).abs().max().item())
                            assert err<1e-5; max_error=max(max_error,err)
                    obs,reward,term,trunc,info=env.step(int(rng.choice(ids)))
                    assert np.isfinite(reward) and np.isfinite(obs).all()
                    steps+=1; done=term or trunc
                    if done: wins+=int(info.get('result')=='win')
            results.append(dict(generation=gen,battles=a.battles,decisions=steps,wins=wins,legal_actions=sorted(local),max_permutation_error=max_error))
            coverage.update(local); print(f'Gen {gen}: PASS ({a.battles} battles, {steps} decisions)',flush=True)
        finally: env.close()
    print(json.dumps(dict(status='PASS',encoder=v3.ENCODER_VERSION,global_features=v3.GLOBAL_FEATURES,action_features=v3.ACTION_FEATURES,observation_size=v3.OBSERVATION_SIZE,parameters=sum(p.numel() for p in net.parameters()),coverage=sorted(coverage),results=results),indent=2))
if __name__=='__main__': main()
