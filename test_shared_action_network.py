"""Offline tests against the exact uploaded V2 decision ZIP. No Showdown required."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import zipfile
import torch
from agents.shared_action_network import SharedActionNetwork, N_ACTIONS, GLOBAL_FEATURES, ACTION_FEATURES


def load_primary(path):
    with zipfile.ZipFile(path) as archive:
        names = {n.replace('\\', '/'): n for n in archive.namelist()}
        opponents = set()
        for n in sorted(names):
            if not n.endswith('/config.json'):
                continue
            conf = json.loads(archive.read(names[n]))
            if conf.get('status') != 'complete' or set(conf['gens']) != set(range(1,10)):
                continue
            if conf['opponent'] in opponents:
                raise ValueError('Multiple full runs for same opponent')
            opponents.add(conf['opponent'])
            prefix = n.rsplit('/',1)[0]
            rows = list(csv.DictReader(io.StringIO(archive.read(names[prefix+'/battles.csv']).decode('utf-8-sig'))))
            for row in rows:
                if int(row['repeat']) != 1:
                    continue
                file = prefix+'/decisions/'+row['ticket_id']+'.jsonl.gz'
                for line in gzip.decompress(archive.read(names[file])).splitlines():
                    yield json.loads(line)
        assert opponents == {'max_power','seeded_random','heuristic'}, opponents


def batches(records, size=128):
    pending = []
    for r in records:
        pending.append(r)
        if len(pending) == size:
            yield pending
            pending = []
    if pending:
        yield pending


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(20261213)
    torch.set_num_threads(2)
    net = SharedActionNetwork()
    net.eval()
    n = 0
    singleton = 0
    max_error = 0.
    max_value_error = 0.
    last = None
    with torch.no_grad():
        for records in batches(load_primary(args.archive)):
            x = torch.tensor([r['observation'] for r in records], dtype=torch.float32)
            mask = torch.zeros(len(records),N_ACTIONS,dtype=torch.bool)
            for i,r in enumerate(records):
                mask[i,r['legal_actions']] = True
                assert mask[i,r['action']]
            assert torch.isfinite(x).all()
            dist, value = net.distribution(x,mask)
            prob = dist.probs
            assert torch.isfinite(prob).all() and torch.isfinite(value).all()
            assert (prob[~mask]==0).all()
            assert torch.allclose(prob.sum(1),torch.ones(len(records)),atol=1e-6)
            for _ in range(3):
                action = dist.sample()
                assert mask.gather(1,action[:,None]).all()
            perm = torch.randperm(N_ACTIONS)
            xx = torch.cat([x[:,:GLOBAL_FEATURES], x[:,GLOBAL_FEATURES:].reshape(-1,N_ACTIONS,ACTION_FEATURES)[:,perm].reshape(len(records),-1)],dim=1)
            pdist,pval = net.distribution(xx,mask[:,perm])
            max_error = max(max_error,(pdist.probs-prob[:,perm]).abs().max().item())
            max_value_error = max(max_value_error,(pval-value).abs().max().item())
            assert torch.allclose(pdist.probs,prob[:,perm],atol=1e-6,rtol=1e-5)
            assert torch.allclose(pval,value,atol=1e-6,rtol=1e-5)
            # Invalid action rows must not affect the scores.
            noisy = x.clone()
            rows = noisy[:,GLOBAL_FEATURES:].reshape(-1,N_ACTIONS,ACTION_FEATURES)
            rows[~mask] = 123.0
            ndist,nval = net.distribution(noisy,mask)
            assert torch.equal(ndist.probs,prob) and torch.equal(nval,value)
            n += len(records)
            singleton += (mask.sum(1)==1).sum().item()
            last = (x,mask)
    assert n > 0
    # All-false mask should fail, not silently sample an illegal action.
    x,mask = last
    try:
        net(x,torch.zeros_like(mask))
    except ValueError:
        pass
    else:
        raise AssertionError('Empty mask accepted')
    net.train()
    dist,value = net.distribution(x,mask)
    action = dist.sample()
    loss = -dist.log_prob(action).mean() + value.square().mean() - 0.01*dist.entropy().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print(json.dumps({'status':'PASS','observations_tested':n,'single_legal_action':singleton,
                      'parameters':sum(p.numel() for p in net.parameters()),
                      'max_permutation_probability_error':max_error,
                      'max_permutation_value_error':max_value_error,
                      'gradient_test':'PASS','training_performed':False},indent=2))


if __name__ == '__main__':
    main()
