"""Frozen specialist evaluation on the same scenario panel as Self-Play V1."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
from functools import partial
from evaluate_selfplay import (require, load, file_hash, atomic_json, export_csv,
                               preflight, validate_block, summary)

ROOT = Path(__file__).resolve().parent
LABELS = tuple(f"specialist_final_gen{g}" for g in range(1, 10))
OPPONENTS = ("seeded_random", "max_power", "heuristic")
SEEDS = (42, 43, 44)
FIELDS = ("scenario_id", "battle_seed", "policy_seed", "opponent_seed")


def validate_reference(rows, scenario, manifest):
    ref = manifest["reference"]
    if scenario["master_seed"] != ref["master_seed"]:
        return
    if not ref["start_index"] <= scenario["scenario_index"] < ref["start_index"] + ref["scenarios"]:
        return
    key = f"{scenario['generation']}:{scenario['scenario_index']}"
    expected = ref["blocks"][key]
    require(all(str(scenario[k]) == expected["scenario"][k] for k in FIELDS),
            f"Prior evaluation scenario mismatch: {key}")
    for row in rows:
        for role in ("agent", "opponent"):
            seed = row[f"{role}_team_seed"]
            require(expected["teams"].get(seed) == row[f"{role}_team_hash"],
                    f"Prior evaluation team mismatch: {key}, {role}")


def check_block(rows, scenario, config, paired, manifest):
    validate_block(rows, scenario, config, paired)
    validate_reference(rows, scenario, manifest)


def suite_config(c, manifest):
    r = manifest["reference"]
    return (c.get("training_seed") in SEEDS and c.get("opponent") in OPPONENTS
            and c.get("gens") == list(range(1, 10)) and c.get("labels") == list(LABELS)
            and c.get("scenarios") == r["scenarios"] and c.get("start_index") == r["start_index"]
            and c.get("master_seed") == r["master_seed"] and c.get("repeat") == 1
            and c.get("deterministic") is False)


def validate_suite(manifest, paired, create_scenario):
    base = ROOT / "results" / "specialist_evaluation_v1"
    conditions = set()
    tickets = set()
    allrows = []
    for folder in sorted(base.glob("*")):
        cfgfile = folder / "config.json"
        if not cfgfile.is_file():
            continue
        config = load(cfgfile)
        if not suite_config(config, manifest):
            continue
        if not (folder / "status.json").is_file() or load(folder / "status.json").get("status") != "complete":
            continue
        require(config["manifest_sha256"] == file_hash(ROOT / "specialist_eval_manifest.json"), "Manifest changed")
        require(config["evaluator_sha256"] == file_hash(Path(__file__)), "Evaluator changed")
        for rel, digest in config["dependencies_sha256"].items():
            require(file_hash(ROOT / rel) == digest, f"Dependency mismatch: {rel}")
        condition = config["training_seed"], config["opponent"]
        require(condition not in conditions, f"Duplicate complete condition {condition}")
        records = preflight(ROOT, manifest, condition[0], list(LABELS))
        require(records == config["models"], "Model manifest mismatch")
        rows = []
        expected = set()
        for gen in config["gens"]:
            for idx in range(config["start_index"], config["start_index"] + config["scenarios"]):
                block = folder / "blocks" / f"gen{gen}_{idx:06d}.json"
                expected.add(block.name)
                new = load(block)
                check_block(new, create_scenario(gen, idx, config["master_seed"]), config, paired, manifest)
                for row in new:
                    require(row["ticket_id"] not in tickets, "Duplicate ticket across suite")
                    tickets.add(row["ticket_id"])
                rows.extend(new)
        require({p.name for p in (folder / "blocks").glob("*.json")} == expected, "Unexpected block")
        require(len(rows) == 1620, "Wrong condition count")
        require(load(folder/"status.json") == {"status":"complete", "battles":1620, "primary":1620}, "Status mismatch")
        # Recreate exports from checked committed blocks.
        export_csv(folder / "battles.csv", rows)
        export_csv(folder / "summary.csv", summary(rows))
        allrows.extend(rows)
        conditions.add(condition)
        print("CONDITION PASS", condition, len(rows), flush=True)
    require(conditions == {(s, o) for s in SEEDS for o in OPPONENTS},
            f"Missing completed conditions: {sorted({(s,o) for s in SEEDS for o in OPPONENTS} - conditions)}")
    require(len(allrows) == 14580, "Wrong suite count")
    export_csv(base / "battles_consolidated.csv", allrows)
    export_csv(base / "summary_consolidated.csv", summary(allrows))
    atomic_json(base / "validation.json", {"status": "PASS", "conditions": 9,
                "models": 27, "battles": len(allrows), "primary": len(allrows),
                "matched_prior_scenarios": 90})
    print(f"SUITE PASS ({len(allrows)} primary battles; 27 models; 9 conditions)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-seed", type=int, choices=SEEDS)
    p.add_argument("--gens", type=int, nargs="+", choices=range(1, 10), default=list(range(1, 10)))
    p.add_argument("--models", nargs="+", choices=LABELS, default=list(LABELS))
    p.add_argument("--scenarios", type=int, default=10)
    p.add_argument("--start-index", type=int, default=30)
    p.add_argument("--master-seed", type=int, default=20261215)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--opponent", choices=OPPONENTS, default="seeded_random")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--validate-suite", action="store_true")
    a = p.parse_args()
    require(a.scenarios > 0 and a.repeat > 0 and a.start_index >= 0, "Invalid counts")
    require(len(set(a.gens)) == len(a.gens) and len(set(a.models)) == len(a.models), "Duplicate inputs")
    require(not (a.validate_suite and a.check_only), "Choose one validation mode")
    manifest = load(ROOT / "specialist_eval_manifest.json")
    require(a.master_seed not in (2026121642, 2026121643, 2026121644), "Training scenario master prohibited")
    if a.validate_suite:
        from reproducibility.scenarios import create_scenario
        import selfplay_paired_eval as paired
        validate_suite(manifest, paired, create_scenario)
        return
    require(a.training_seed is not None, "--training-seed required")
    records = preflight(ROOT, manifest, a.training_seed, a.models)
    import torch
    from sb3_contrib import MaskablePPO
    from agents.shared_action_policy import SharedActionPolicy, SynchronizedMaskEnv
    from environments.universal_env import MaskedPokemonEnv
    from architecture_recovery import retry_audit
    from reproducibility.scenarios import create_scenario
    import selfplay_paired_eval as paired
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paired.read_audit = partial(retry_audit, paired.read_audit)
    models = {}
    for label, record in records.items():
        m = MaskablePPO.load(record["path"], device="cpu")
        require(m.num_timesteps == record["model_timesteps"], "Wrong timestep count")
        require(m.observation_space.shape == (1942,) and m.action_space.n == 27, "Model space mismatch")
        require(isinstance(m.policy, SharedActionPolicy), "Policy class mismatch")
        require(sum(x.numel() for x in m.policy.parameters()) == record["parameters"], "Parameter mismatch")
        models[label] = m
        print("MODEL PASS", label, record["run"], flush=True)
    if a.check_only:
        print("Preflight: PASS", flush=True)
        return

    class GuardedEnv(SynchronizedMaskEnv):
        @property
        def core(self): return self.env.core
        @property
        def inner(self): return self.env.inner
        def reset(self, **kw):
            obs, info = super().reset(**kw)
            self.last_turn = self.core.battle1.turn
            self.stale = 0
            return obs, info
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            turn = info["turns"]
            self.stale = self.stale + 1 if turn == self.last_turn else 0
            self.last_turn = turn
            if not (terminated or truncated):
                require(self.stale < 128, f"STALL: {self.core.battle1.battle_tag} turn={turn}")
            return obs, reward, terminated, truncated, info

    class RecoveryCounter(logging.Handler):
        def __init__(self): super().__init__(); self.count = 0
        def emit(self, record):
            if "ACTION_MAPPING_RECOVERY" in record.getMessage(): self.count += 1

    manifest_path = ROOT / "specialist_eval_manifest.json"
    config = dict(training_seed=a.training_seed, gens=a.gens, labels=a.models,
                  scenarios=a.scenarios, start_index=a.start_index, master_seed=a.master_seed,
                  repeat=a.repeat, opponent=a.opponent, deterministic=False, models=records,
                  manifest_sha256=file_hash(manifest_path), evaluator_sha256=file_hash(Path(__file__)),
                  versions=manifest["versions"],
                  expected_source_sha256=manifest["expected_source_sha256"],
                  dependencies_sha256={rel:file_hash(ROOT / rel) for rel in
                     ("evaluate_selfplay.py", "selfplay_paired_eval.py", "architecture_recovery.py",
                      "test_seed_bridge.py", "selfplay_audit_v2.py")},
                  stall_guard=128, transition_limit=5000)
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT / "results" / "specialist_evaluation_v1" / f"seed{a.training_seed}_{a.opponent}_{key}"
    blocks = out / "blocks"
    blocks.mkdir(parents=True, exist_ok=True)
    require(not (out/"config.json").exists() or load(out/"config.json") == config, "Resume config mismatch")
    if not (out/"config.json").exists(): atomic_json(out/"config.json", config)
    print("Output:", out, flush=True)
    counter = RecoveryCounter()
    logger = logging.getLogger("environments.action_space")
    logger.addHandler(counter)
    logger.setLevel(logging.WARNING)
    allrows = []
    try:
        for gen in a.gens:
            env = None
            try:
                for idx in range(a.start_index, a.start_index + a.scenarios):
                    scenario = create_scenario(gen, idx, a.master_seed)
                    path = blocks / f"gen{gen}_{idx:06d}.json"
                    if path.exists():
                        rows = load(path)
                        check_block(rows, scenario, config, paired, manifest)
                        print(f"SKIP: Gen {gen} scenario {idx}", flush=True)
                    else:
                        if env is None:
                            env = GuardedEnv(MaskedPokemonEnv(generation=gen, opponent_class=paired.OPPONENTS[a.opponent]))
                        rows = []
                        for swap in (False, True):
                            for label in a.models:
                                for rep in range(1, a.repeat + 1):
                                    counter.count = 0
                                    row = paired.episode(env, models[label], scenario, swap, False)
                                    row.update(model=label, group="specialist", checkpoint_stage="final",
                                               training_generation=int(label.split("gen")[-1]),
                                               additional_steps=131072, training_seed=a.training_seed,
                                               opponent=a.opponent, repeat=rep, deterministic=False,
                                               model_sha256=records[label]["checkpoint_sha256"],
                                               opponent_model_sha256="", mapping_warnings=counter.count)
                                    rows.append(row)
                                    print(f"Gen {gen} scenario {idx} {row['orientation']} {label} repeat {rep}: {row['result']} turns={row['turns']} steps={row['steps']}", flush=True)
                        check_block(rows, scenario, config, paired, manifest)
                        atomic_json(path, rows)
                        print(f"PAIR PASS | Gen {gen} scenario {idx}", flush=True)
                    allrows.extend(rows)
            finally:
                if env is not None: env.close()
        require(len(allrows) == len(a.gens) * a.scenarios * len(a.models) * 2 * a.repeat, "Wrong final count")
        require(len({r["ticket_id"] for r in allrows}) == len(allrows), "Duplicate ticket")
        export_csv(out/"battles.csv", allrows)
        export_csv(out/"summary.csv", summary(allrows))
        atomic_json(out/"status.json", {"status":"complete", "battles":len(allrows), "primary":len(allrows)//a.repeat})
        print(f"Validation: PASS ({len(allrows)} battles; {len(allrows)//a.repeat} primary battles)", flush=True)
    except BaseException as exc:
        atomic_json(out/"status.json", {"status":"failed", "error":repr(exc), "committed_rows":len(allrows)})
        print("Interrupted. Repeat identical command to resume.", flush=True)
        raise
    finally:
        logger.removeHandler(counter)

if __name__ == "__main__":
    main()
