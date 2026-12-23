"""Check compressed decision records against the paired evaluation trajectory hashes."""
import argparse,csv,gzip,hashlib,json,struct
from pathlib import Path
import numpy as np

def require(ok,msg):
    if not ok: raise ValueError(msg)

def validate(run):
    cfg=json.loads((run/'config.json').read_text(encoding='utf-8'))
    require(cfg['status']=='complete','Incomplete run')
    with (run/'battles.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    require(len(rows)==4*len(cfg['gens'])*cfg['scenarios']*cfg['repeat'],'Unexpected battle count')
    require(len({r['ticket_id'] for r in rows})==len(rows),'Duplicate tickets')
    total=0; voluntary=forced=automatic=0
    for r in rows:
        with gzip.open(run/'decisions'/(r['ticket_id']+'.jsonl.gz'),'rt',encoding='utf-8') as f: ds=[json.loads(line) for line in f]
        require(len(ds)==int(r['steps']) and len(ds)>0,'Step count mismatch')
        h=hashlib.sha256();reward=0.0
        for i,d in enumerate(ds):
            require(d['step']==i,'Step index mismatch')
            obs=np.asarray(d['observation'],dtype='<f4');require(obs.shape==(1942,) and np.isfinite(obs).all(),'Observation invalid')
            legal=d['legal_actions'];require(len(legal)==len(set(legal)) and all(0<=a<27 for a in legal),'Invalid mask')
            mask=np.zeros(27,dtype=np.uint8);mask[legal]=1
            a=d['action'];require(a in legal,'Illegal action')
            h.update(obs.tobytes());h.update(mask.tobytes());h.update(struct.pack('<id??',a,d['reward'],d['terminated'],d['truncated']))
            reward+=d['reward'];require(d['terminated']==(i==len(ds)-1) and not d['truncated'],'Termination mismatch')
            if a==26: automatic+=1
            if a<6 and d['needs_action'] and not d['waiting']:
                if d['force_switch']: forced+=1
                else: voluntary+=1
        final=np.asarray(ds[-1]['terminal_observation'],dtype='<f4');require(final.shape==(1942,) and np.isfinite(final).all(),'Terminal observation invalid');h.update(final.tobytes())
        require(h.hexdigest()==r['trajectory_hash'],'Trajectory hash mismatch')
        require(abs(reward-float(r['reward']))<1e-8,'Reward mismatch')
        require(ds[-1]['turn_after']==int(r['turns']),'Turn count mismatch')
        total+=len(ds)
    print(json.dumps(dict(status='PASS',battles=len(rows),decision_records=total,forced_switch_actions=forced,other_switch_actions=voluntary,default_actions=automatic),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);validate(p.parse_args().run)
