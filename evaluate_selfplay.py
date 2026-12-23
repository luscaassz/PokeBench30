"""PokeBench Self-Play evaluation: matched parents, final and intermediate checkpoints.
Repeat the identical command to resume. Committed blocks are never overwritten.
"""
import argparse, csv, hashlib, importlib.metadata as md, json, os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = ("heuristic", "latest", "historical", "hybrid")
FINAL_LABELS = tuple(f"parent_base_gen{g}" for g in (1,9)) + tuple(f"{group}_final_gen{g}" for group in GROUPS for g in (1,9))
INTERMEDIATE_LABELS = tuple(f"{group}_{stage}_gen{g}" for group in GROUPS for stage in ("stage1","stage2") for g in (1,9))
LABELS = FINAL_LABELS + INTERMEDIATE_LABELS
OPPS = ("seeded_random","max_power","heuristic")

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    for i in range(40):
        try:
            os.replace(temp,path)
            return
        except PermissionError:
            if i==39: raise
            time.sleep(.25)

def preflight(root, manifest, seed, labels):
    for pkg, version in manifest["versions"].items():
        require(md.version(pkg)==version,f"Package mismatch: {pkg}")
    for rel, expected in manifest["expected_source_sha256"].items():
        require(file_hash(root/rel)==expected,f"Source mismatch: {rel}")
    records = {}
    for label in labels:
        matches = [e for e in manifest["models"] if e["seed"]==seed and e["label"]==label]
        require(len(matches)==1,f"Missing/duplicate manifest entry {seed} {label}")
        e = matches[0]
        cfg = root/"results"/e["folder"]/e["run"]/"config.json"
        require(file_hash(cfg)==e["config_sha256"],f"Training config changed: {cfg}")
        path = root/"checkpoints"/e["folder"]/e["run"]/f"{e['snapshot']}.zip"
        fingerprint = file_hash(path)
        require(fingerprint==e.get("checkpoint_sha256",fingerprint),f"Checkpoint mismatch: {path}")
        records[label] = {**e,"path":str(path),"checkpoint_sha256":fingerprint}
    return records

def validate_block(rows, scenario, config, paired):
    labels=config["labels"]
    expected={(o,l,r) for o in ("A","B") for l in labels for r in range(1,config["repeat"]+1)}
    require(len(rows)==len(expected) and
            {(r["orientation"],r["model"],r["repeat"]) for r in rows}==expected,
            "Incomplete or duplicate block")
    require(len({r["ticket_id"] for r in rows})==len(rows),"Duplicate ticket")
    teams={}; first={}
    for row in sorted(rows,key=lambda r:r["repeat"]):
        label=row["model"]
        group, stage, gen=label.split("_")
        for field in ("master_seed","scenario_id","scenario_index","generation","battle_seed","policy_seed","opponent_seed"):
            require(row[field]==scenario[field],f"Scenario mismatch {field}")
        require(row["training_seed"]==config["training_seed"] and
                row["opponent"]==config["opponent"] and row["deterministic"]==config["deterministic"] and
                row["group"]==group and row["checkpoint_stage"]==stage and row["training_generation"]==int(gen[3:]),
                "Condition mismatch")
        require(row["model_sha256"]==config["models"][label]["checkpoint_sha256"] and row["additional_steps"]==config["models"][label]["additional_steps"],"Model mismatch")
        require(row.get("opponent_model_sha256", "")== (config["models"][config["opponent"]]["checkpoint_sha256"] if config["opponent"] in FINAL_LABELS else ""),"Opponent model mismatch")
        require((row["turn_validation"]=="exact" and row["audit_turns"]==row["turns"]) or (row["turn_validation"]=="turn_limit_1000" and row["audit_turns"]==1001 and row["turns"]==1000 and row["result"]=="draw") or (row["turn_validation"]=="gen1_endless_battle" and row["generation"]==1 and 0<=row["turns"]<=1000 and row["audit_turns"]==row["turns"]+1 and row["result"]=="draw"),"Invalid terminal record")
        require(row["result"] in ("win","loss","draw") and row["win"]==int(row["result"]=="win"),"Result mismatch")
        seeds=(scenario["team_p1_seed"],scenario["team_p2_seed"])
        if row["orientation"]=="B":seeds=seeds[::-1]
        require((row["agent_team_seed"],row["opponent_team_seed"])==seeds,"Orientation mismatch")
        paired.validate_team_mapping(row,teams)
        key=(row["orientation"],label)
        if row["repeat"]==1:first[key]=row
        else:paired.validate_repeat(first[key],row)
    require(len(teams)==2 and len(set(teams.values()))==2,"Invalid teams")

def export_csv(path, rows):
    if not rows:return
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    os.replace(temp,path)

def summary(rows):
    groups={}
    for r in rows:
        if r["repeat"]!=1:continue
        key=(r["training_seed"],r["model"],r["generation"],r["opponent"])
        groups.setdefault(key,[]).append(r)
    return [dict(training_seed=s,model=l,generation=g,opponent=o,battles=len(b),
                 wins=sum(r["win"] for r in b),win_rate=sum(r["win"] for r in b)/len(b),
                 mean_turns=sum(r["turns"] for r in b)/len(b),
                 mean_steps=sum(r["steps"] for r in b)/len(b))
            for (s,l,g,o),b in sorted(groups.items())]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-seed",type=int,choices=(42,43,44),required=True)
    p.add_argument("--gens",type=int,nargs="+",choices=range(1,10),default=list(range(1,10)))
    p.add_argument("--models",nargs="+",choices=LABELS)
    p.add_argument("--phase",choices=("final","intermediate","all"),default="final")
    p.add_argument("--scenarios",type=int,default=10)
    p.add_argument("--start-index",type=int,default=30)
    p.add_argument("--master-seed",type=int,default=20261215)
    p.add_argument("--repeat",type=int,default=1)
    p.add_argument("--opponent",choices=OPPS+FINAL_LABELS,default="seeded_random")
    p.add_argument("--deterministic",action="store_true")
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    if a.models is None:a.models=list({"final":FINAL_LABELS,"intermediate":INTERMEDIATE_LABELS,"all":LABELS}[a.phase])
    require(a.scenarios>0 and a.repeat>0 and a.start_index>=0,"Invalid counts")
    require(len(set(a.gens))==len(a.gens) and len(set(a.models))==len(a.models),"Duplicate inputs")
    manifest=load(ROOT/"selfplay_eval_manifest.json")
    neural=a.opponent in FINAL_LABELS
    require(not neural or a.opponent not in a.models,"Select explicit --models excluding the neural opponent")
    records=preflight(ROOT,manifest,a.training_seed,a.models+([a.opponent] if neural else []))
    import torch
    from sb3_contrib import MaskablePPO
    from agents.shared_action_policy import SharedActionPolicy,SynchronizedMaskEnv
    from environments.universal_env import MaskedPokemonEnv
    from architecture_recovery import retry_audit
    import selfplay_paired_eval as paired
    from reproducibility.scenarios import create_scenario
    from functools import partial
    import logging
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paired.read_audit=partial(retry_audit,paired.read_audit)
    models={}
    for label,e in records.items():
        m=MaskablePPO.load(e["path"],device="cpu")
        require(m.num_timesteps==e["model_timesteps"],"Wrong timestep count")
        require(m.observation_space.shape==(1942,) and m.action_space.n==27,"Model space mismatch")
        require(sum(x.numel() for x in m.policy.parameters())==e["parameters"],"Parameter count mismatch")
        require(isinstance(m.policy,SharedActionPolicy),"Policy class mismatch")
        models[label]=m
        print("MODEL PASS",label,e["run"],flush=True)
    if a.check_only:
        print("Preflight: PASS",flush=True);return

    if neural:
        import numpy as np
        from poke_env.player import RandomPlayer
        from environments.action_space import get_action_orders
        from environments.observation_encoder import encode_battle
        from selfplay_policy import freeze_network,sample_action
        frozen=freeze_network(models[a.opponent].policy.shared_network)
        class NeuralOpponent(RandomPlayer):
            def choose_move(self,battle):
                orders=get_action_orders(battle)
                if len(orders)==1:return next(iter(orders.values()))
                mask=np.zeros(27,dtype=bool);mask[list(orders)]=True
                return orders[sample_action(frozen,encode_battle(battle),mask,self.rng)]
        class NeuralLearner:
            def __init__(self,model,seed):
                self.network=model.policy.shared_network.eval()
                self.rng=np.random.default_rng(seed)
            def predict(self,obs,action_masks,deterministic=False):
                require(not deterministic,"Neural tournament uses stochastic policies on both sides")
                legal=np.flatnonzero(action_masks)
                if len(legal)==1:return int(legal[0]),None
                return sample_action(self.network,obs,action_masks,self.rng),None
        require(not a.deterministic,"Neural tournament uses stochastic policies on both sides")
        opponent_class=NeuralOpponent
    else:
        opponent_class=paired.OPPONENTS[a.opponent]

    class GuardMixin:
        @property
        def core(self):return self.env.core
        @property
        def inner(self):return self.env.inner
        def reset(self,**kw):
            obs,info=super().reset(**kw)
            self.last_turn=self.core.battle1.turn
            self.stale=0;self.transitions=0
            return obs,info
        def step(self,action):
            obs,reward,terminated,truncated,info=super().step(action)
            self.transitions+=1
            turn=info["turns"]
            self.stale=self.stale+1 if turn==self.last_turn else 0
            self.last_turn=turn
            if not (terminated or truncated) and self.stale>=128:
                b=self.core.battle1
                raise RuntimeError(f"STALL: battle={b.battle_tag} turn={turn} transitions={self.transitions} action={action} wait={b.wait} force_switch={b.force_switch}")
            return obs,reward,terminated,truncated,info
    class Env2(GuardMixin,SynchronizedMaskEnv):pass
    # Log recovered action mappings separately. Counts are warnings, not necessarily unique decisions.
    class RecoveryCounter(logging.Handler):
        def __init__(self):
            super().__init__();self.messages=[]
        def emit(self,record):
            msg=record.getMessage()
            if "ACTION_MAPPING_RECOVERY" in msg:self.messages.append(msg)
    counter=RecoveryCounter()
    logger=logging.getLogger("environments.action_space")
    logger.addHandler(counter)
    logger.setLevel(logging.WARNING)
    config=dict(training_seed=a.training_seed,gens=a.gens,labels=a.models,scenarios=a.scenarios,
                start_index=a.start_index,master_seed=a.master_seed,repeat=a.repeat,opponent=a.opponent,
                deterministic=a.deterministic,models=records,expected_source_sha256=manifest["expected_source_sha256"],
                evaluator_sha256=file_hash(Path(__file__)),versions=manifest["versions"],
                dependencies_sha256={rel:file_hash(ROOT/rel) for rel in (
                    "selfplay_paired_eval.py","selfplay_audit_v2.py","selfplay_policy.py","curriculum_audit.py","architecture_recovery.py","reproducibility/scenarios.py",
                    "reproducibility/seed_bridge.py","reproducibility/seeded_baselines.py","test_seed_bridge.py")},
                stall_guard=128,transition_limit=5000,neural_sampling="private_numpy_both_sides" if neural else None)
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    out=ROOT/"results"/"selfplay_evaluation_v1"/f"seed{a.training_seed}_{a.opponent}_{key}"
    blocks=out/"blocks";blocks.mkdir(parents=True,exist_ok=True)
    cfg=out/"config.json"
    if cfg.exists():require(load(cfg)==config,"Resume config mismatch")
    else:atomic_json(cfg,config)
    print("Output:",out,flush=True)
    allrows=[]
    try:
        for gen in a.gens:
            envs={}
            try:
                for idx in range(a.start_index,a.start_index+a.scenarios):
                    scenario=create_scenario(gen,idx,a.master_seed)
                    blockpath=blocks/f"gen{gen}_{idx:06d}.json"
                    if blockpath.exists():
                        rows=load(blockpath)
                        validate_block(rows,scenario,config,paired)
                        allrows.extend(rows)
                        print(f"SKIP: Gen {gen} scenario {idx}",flush=True)
                        continue
                    if not envs:
                        envs["v2"]=Env2(MaskedPokemonEnv(generation=gen,opponent_class=opponent_class))
                    rows=[]
                    for swap in (False,True):
                        for label in a.models:
                            group,stage,source=label.split("_")
                            for rep in range(1,a.repeat+1):
                                counter.messages.clear()
                                policy=NeuralLearner(models[label],scenario['policy_seed']) if neural else models[label]
                                row=paired.episode(envs["v2"],policy,scenario,swap,a.deterministic)
                                row.update(model=label,group=group,checkpoint_stage=stage,additional_steps=records[label]["additional_steps"],training_generation=int(source[3:]),
                                           training_seed=a.training_seed,opponent=a.opponent,repeat=rep,deterministic=a.deterministic,
                                           model_sha256=records[label]["checkpoint_sha256"],opponent_model_sha256=records[a.opponent]["checkpoint_sha256"] if neural else "",mapping_warnings=len(counter.messages))
                                rows.append(row)
                                print(f"Gen {gen} scenario {idx} {row['orientation']} {label} repeat {rep}: {row['result']} turns={row['turns']} steps={row['steps']}",flush=True)
                    validate_block(rows,scenario,config,paired)
                    atomic_json(blockpath,rows)
                    allrows.extend(rows)
                    print(f"PAIR PASS | Gen {gen} scenario {idx}",flush=True)
            finally:
                for env in envs.values():env.close()
        require(len(allrows)==len(a.gens)*a.scenarios*len(a.models)*2*a.repeat,"Wrong final count")
        require(len({r["ticket_id"] for r in allrows})==len(allrows),"Duplicate ticket across blocks")
        export_csv(out/"battles.csv",allrows)
        export_csv(out/"summary.csv",summary(allrows))
        atomic_json(out/"status.json",{"status":"complete","battles":len(allrows),"primary":len(allrows)//a.repeat})
        print(f"Validation: PASS ({len(allrows)} battles; {len(allrows)//a.repeat} primary battles)",flush=True)
    except BaseException as exc:
        atomic_json(out/"status.json",{"status":"failed","error":repr(exc),"committed_rows":len(allrows)})
        print("Interrupted. Repeat the identical command to resume.",flush=True)
        raise
    finally:logger.removeHandler(counter)

if __name__=="__main__":main()
