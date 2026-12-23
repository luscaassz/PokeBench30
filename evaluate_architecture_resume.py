"""Paired development evaluation of MLP vs Shared Action, using V2 observations."""
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
from datetime import datetime
from pathlib import Path
import torch
from sb3_contrib import MaskablePPO
from agents.shared_action_policy import SynchronizedMaskEnv
from environments.universal_env import MaskedPokemonEnv
from evaluate_paired_v2 import (
    OPPONENTS, episode, require, file_hash, validate_team_mapping,
    validate_repeat, append_row,
)
from reproducibility.scenarios import create_scenario
from architecture_recovery import recover_blocks, retry_audit
import evaluate_paired_v2 as paired
from functools import partial

ROOT = Path(__file__).resolve().parent
LABELS = ("mlp_gen1", "shared_gen1", "mlp_gen9", "shared_gen9")


class EvalEnv(SynchronizedMaskEnv):
    # The existing Seed Bridge and evaluator access these attributes directly.
    @property
    def core(self):
        return self.env.core

    @property
    def inner(self):
        return self.env.inner


def discover(label, training_seed):
    """Resolve exactly one completed 32768-step run for the requested training seed; never select by date."""
    arch, gen = label.split("_gen")
    results = ROOT / "results" / "architecture_v1"
    matches = []
    for cfg in results.glob(f"{label}_seed{training_seed}_*/config.json"):
        data = json.loads(cfg.read_text(encoding="utf-8-sig"))
        if (data.get("status") == "complete" and data.get("actual_steps") == 32768
            and data.get("steps") == 32768 and data.get("seed") == training_seed
            and data.get("arch") == arch and data.get("gen") == int(gen)):
            ckpt = ROOT / "checkpoints" / "architecture_v1" / cfg.parent.name
            matches.append((ckpt, data))
    require(len(matches) == 1,
            f"{label}: expected exactly one complete seed{training_seed}/32768 run; got {len(matches)}. "
            "Use the explicit --model-dirs option.")
    return matches[0]


def resolve_models(args):
    if args.model_dirs:
        entries = []
        for label, directory in zip(LABELS, args.model_dirs):
            directory = Path(directory).resolve()
            cfg = ROOT / "results" / "architecture_v1" / directory.name / "config.json"
            entries.append((directory, json.loads(cfg.read_text(encoding="utf-8-sig"))))
    else:
        entries = [discover(label, args.training_seed) for label in LABELS]
    paths, configs = {}, {}
    for label, (directory, config) in zip(LABELS, entries):
        arch, gen = label.split("_gen")
        require(config.get("arch") == arch and config.get("gen") == int(gen)
                and config.get("status") == "complete"
                and config.get("actual_steps") == config.get("steps") == 32768
                and config.get("seed") == args.training_seed, f"Wrong training config for {label}")
        require(config.get("legal_flags") == "synchronized_v1", f"Wrong legal flags: {label}")
        for rel, expected in config["source_sha256"].items():
            f = ROOT / Path(rel.replace("\\", "/"))
            require(f.is_file() and file_hash(f) == expected, f"Source hash mismatch: {f}")
        path = directory / "final_model.zip"
        require(path.is_file(), f"Missing checkpoint: {path}")
        paths[label], configs[label] = path, config
    require(len(set(paths.values())) == 4, "Duplicate checkpoints")
    reference = configs[LABELS[0]]
    for label, c in configs.items():
        for key in ("hyperparameters", "versions", "source_sha256", "opponent", "legal_flags"):
            require(c[key] == reference[key], f"Configuration mismatch: {label} {key}")
        for package, version in c["versions"].items():
            require(md.version(package) == version, f"Package version mismatch: {package}")
    return paths, configs


def write_table(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summary_rows(rows):
    result = []
    primary = [r for r in rows if r["repeat"] == 1]
    for gen in sorted({r["generation"] for r in primary}):
        for label in LABELS:
            b = [r for r in primary if r["generation"] == gen and r["model"] == label]
            if not b:
                continue
            n = len(b)
            result.append(dict(generation=gen, model=label, architecture=b[0]["architecture"],
                               training_generation=b[0]["training_generation"],
                               opponent=b[0]["opponent"], battles=n,
                               wins=sum(r["win"] for r in b),
                               losses=sum(r["result"] == "loss" for r in b),
                               draws=sum(r["result"] == "draw" for r in b),
                               win_rate=sum(r["win"] for r in b)/n,
                               mean_reward=sum(r["reward"] for r in b)/n,
                               mean_turns=sum(r["turns"] for r in b)/n,
                               mean_steps=sum(r["steps"] for r in b)/n))
    return result


def paired_row(primary, scenario, opponent, teams):
    require(len(primary) == 8, "Incomplete primary block")
    wins = {}
    for label in LABELS:
        b = [r for r in primary if r["model"] == label]
        require({r["orientation"] for r in b} == {"A", "B"} and len(b) == 2,
                "Missing orientation")
        wins[label] = sum(r["win"] for r in b)
    return dict(master_seed=scenario["master_seed"], generation=scenario["generation"],
                scenario_id=scenario["scenario_id"], scenario_index=scenario["scenario_index"],
                opponent=opponent, **{f"wins_{k}":v for k,v in wins.items()},
                difference_gen1=(wins["shared_gen1"]-wins["mlp_gen1"])/2,
                difference_gen9=(wins["shared_gen9"]-wins["mlp_gen9"])/2,
                team_a_hash=teams[scenario["team_p1_seed"]],
                team_b_hash=teams[scenario["team_p2_seed"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume-from", type=str, help="Interrupted evaluation directory; original options are restored")
    p.add_argument("--training-seed", type=int, default=42)
    p.add_argument("--gens", type=int, nargs="+", choices=range(1,10), default=[1,9])
    p.add_argument("--scenarios", type=int, default=10)
    p.add_argument("--start-index", type=int, default=10)
    p.add_argument("--master-seed", type=int, default=20261212)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--opponent", choices=OPPONENTS)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--model-dirs", nargs=4, metavar="DIR",
                   help="Order: MLP Gen1, Shared Gen1, MLP Gen9, Shared Gen9")
    a = p.parse_args()
    resume = Path(a.resume_from).resolve() if a.resume_from else None
    previous = None
    if resume:
        previous = json.loads((resume/"config.json").read_text(encoding="utf-8-sig"))
        require(previous["status"] in ("failed", "running"), "Resume requires an interrupted run, not a completed run")
        # Original options are authoritative. No CLI overrides on resume.
        import sys
        require(len(sys.argv)==3 and sys.argv[1]=="--resume-from", "Use --resume-from alone")
        for k in ("training_seed","gens","scenarios","start_index","master_seed","repeat","opponent","deterministic"):
            setattr(a,k,previous[k])
        a.model_dirs = [str(Path(previous["model_paths"][k]).parent) for k in LABELS]
    else:
        require(a.opponent is not None, "--opponent required for new run")
    # The existing paired evaluator calls its module-level read_audit function.
    paired.read_audit = partial(retry_audit, paired.read_audit)
    require(0 <= a.training_seed < 2**32, "Invalid training seed")
    require(a.scenarios>0 and a.repeat>0 and a.start_index>=0, "Invalid counts")
    require(len(set(a.gens)) == len(a.gens), "Duplicate generation")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paths, configs = resolve_models(a)
    recovered = {}
    if previous:
        require({k:file_hash(v) for k,v in paths.items()} == previous["model_sha256"], "Resume checkpoint hashes differ")
        require(configs == previous["training_configs"], "Resume training configs differ")
        recovered, discarded = recover_blocks(resume, previous, create_scenario, validate_team_mapping, validate_repeat, paired_row)
        print(f"Recovery: {len(recovered)} complete blocks / {sum(len(v[0]) for v in recovered.values())} battles; {discarded} uncommitted rows excluded",flush=True)
    models = {label:MaskablePPO.load(str(path), device="cpu") for label,path in paths.items()}
    from agents.shared_action_policy import SharedActionPolicy
    for label, model in models.items():
        require(isinstance(model.policy, SharedActionPolicy) == label.startswith("shared"),
                f"Wrong policy class: {label}")
        require(sum(p.numel() for p in model.policy.parameters()) == configs[label]["parameters"],
                f"Wrong parameter count: {label}")
        require(model.num_timesteps == 32768, f"Wrong model timestep count: {label}")

    out = ROOT/"results"/"architecture_evaluation_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    config = dict(**vars(a), model_paths={k:str(v) for k,v in paths.items()},
                  model_sha256={k:file_hash(v) for k,v in paths.items()},
                  training_configs=configs, status="running",
                  legal_flags="synchronized_v1", completed_blocks=0,
                  recovered_blocks=len(recovered), audit_read_retry_seconds=60)
    def save_config():
        (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    save_config()
    completed = []
    try:
        for key,(rows,marker) in sorted(recovered.items()):
            for row in rows:
                append_row(out/"battles.csv",row)
            append_row(out/"paired_scenarios.csv",marker)
            completed.extend(rows)
            config["completed_blocks"] += 1
        if completed:
            write_table(out/"summary.csv",summary_rows(completed))
            save_config()
        print("Output:",out,flush=True)
        for gen in a.gens:
            if all((gen,i) in recovered for i in range(a.start_index,a.start_index+a.scenarios)):
                continue
            env = EvalEnv(MaskedPokemonEnv(generation=gen, opponent_class=OPPONENTS[a.opponent]))
            try:
                for model in models.values():
                    require(model.observation_space.shape == env.observation_space.shape and
                            model.action_space.n == env.action_space.n, "Model/env space mismatch")
                for index in range(a.start_index,a.start_index+a.scenarios):
                    if (gen,index) in recovered:
                        continue
                    scenario = create_scenario(gen,index,a.master_seed)
                    teams, block = {}, []
                    for swap in (False,True):
                        for label in LABELS:
                            arch, source = label.split("_gen")
                            first = None
                            for rep in range(1,a.repeat+1):
                                row = episode(env,models[label],scenario,swap,a.deterministic)
                                row.update(model=label,architecture=arch,training_generation=int(source),
                                           opponent=a.opponent,repeat=rep,deterministic=a.deterministic)
                                validate_team_mapping(row,teams)
                                if first is None:
                                    first = row
                                else:
                                    validate_repeat(first,row)
                                append_row(out/"battles.csv",row)
                                block.append(row)
                                print(f"Gen {gen} | scenario {index} | {row['orientation']} | "
                                      f"{label} | repeat {rep} | {row['result']} | turns {row['turns']}",flush=True)
                    require(len(block)==8*a.repeat and len(teams)==2 and len(set(teams.values()))==2,
                            "Incomplete paired block or invalid team mapping")
                    append_row(out/"paired_scenarios.csv",paired_row(
                        [r for r in block if r["repeat"]==1],scenario,a.opponent,teams))
                    completed.extend(block)
                    config["completed_blocks"]+=1
                    write_table(out/"summary.csv",summary_rows(completed))
                    save_config()
                    print(f"PAIR PASS | Gen {gen} | scenario {index}",flush=True)
            finally:
                env.close()
        require(len(completed)==len(a.gens)*a.scenarios*8*a.repeat, "Final battle count mismatch")
        config["status"]="complete"
        print(f"Validation: PASS ({len(completed)} battles; {len(completed)//a.repeat} primary battles)")
    except BaseException as exc:
        config["status"]="failed"
        config["error"]=repr(exc)
        raise
    finally:
        save_config()
        print("Results saved:",out,flush=True)


if __name__=="__main__":
    main()
