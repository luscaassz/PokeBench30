"""Create a separate evaluation manifest for a newly trained, validated cohort."""
import argparse
import json
from pathlib import Path
from package_specialist_checkpoints import digest

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    historical = ROOT / "specialist_eval_manifest.json"
    if a.output.resolve() == historical.resolve():
        raise RuntimeError("Refusing to overwrite original evaluation manifest")
    manifest = json.loads(historical.read_text())
    base = ROOT / "results" / "specialists_v1"
    candidates = {}
    for path in base.glob("*/config.json"):
        c = json.loads(path.read_text(encoding="utf-8-sig"))
        if (c.get("status"), c.get("stage_steps"), c.get("actual_steps")) != ("complete", 32768, 131072):
            continue
        key = (c["seed"], c["gen"])
        if key in candidates:
            raise RuntimeError(f"Duplicate completed condition {key}")
        candidates[key] = (path, c)
    expected = {(s, g) for s in (42, 43, 44) for g in range(1, 10)}
    if set(candidates) != expected:
        raise RuntimeError(f"Unexpected conditions; missing {sorted(expected - set(candidates))}")
    for e in manifest["models"]:
        key = (e["seed"], int(e["label"].split("gen")[-1]))
        path, c = candidates[key]
        if c["versions"] != manifest["versions"] or c["parameters"] != e["parameters"]:
            raise RuntimeError(f"Version/parameter mismatch: {path}")
        for rel, h in c["source_sha256"].items():
            if digest(ROOT / rel) != h:
                raise RuntimeError(f"Training source mismatch: {rel}")
        if c["snapshots"]["final_model"]["additional_steps"] != 131072:
            raise RuntimeError(f"Incorrect final snapshot step count: {path}")
        ckpt = ROOT / "checkpoints" / e["folder"] / path.parent.name / "final_model.zip"
        h = digest(ckpt)
        if h != c["snapshots"]["final_model"]["sha256"]:
            raise RuntimeError(f"Checkpoint mismatch: {ckpt}")
        e.update(run=path.parent.name, config_sha256=digest(path), checkpoint_sha256=h)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"PASS: separate manifest for 27 trained models: {a.output}")


if __name__ == "__main__":
    main()
