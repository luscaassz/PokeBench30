"""Check public source, archived training configs and analysis data without ML dependencies."""
import hashlib
import json
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    count = 0
    for filename in ("specialist_source_manifest.json", "specialist_eval_manifest.json"):
        m = json.loads((ROOT / filename).read_text())
        for rel, expected in m["expected_source_sha256"].items():
            if digest(ROOT / rel) != expected:
                raise RuntimeError(f"Source hash mismatch: {rel}")
            count += 1
    cases = {(s, f"specialist_final_gen{g}") for s in (42, 43, 44) for g in range(1, 10)}
    if len(m["models"]) != 27 or {(e["seed"], e["label"]) for e in m["models"]} != cases:
        raise RuntimeError("Unexpected model manifest")
    for e in m["models"]:
        path = ROOT / "data/published/training_configs" / e["run"] / "config.json"
        if digest(path) != e["config_sha256"]:
            raise RuntimeError(f"Config hash mismatch: {path}")
    for p in ROOT.rglob("*.py"):
        if not set(p.relative_to(ROOT).parts) & {".venv", "venv", "archive", "results", "checkpoints", ".git"}:
            ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))
    index = ROOT / "data/published/SHA256SUMS.json"
    entries = json.loads(index.read_text())
    for rel, expected in entries.items():
        if digest(ROOT / rel) != expected:
            raise RuntimeError(f"Published data hash mismatch: {rel}")
    print(f"PASS: {count} source hash checks, 27 training configs, {len(entries)} data/figure hashes; Python source parsed")


if __name__ == "__main__":
    main()
