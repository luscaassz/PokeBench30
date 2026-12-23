"""Package the exact historical final checkpoints and configs, without deserialization."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Root of the original PokeBench experiment")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    manifest = json.loads((ROOT / "specialist_eval_manifest.json").read_text())
    entries = []
    require_count = {(s, f"specialist_final_gen{g}") for s in (42, 43, 44) for g in range(1, 10)}
    if len(manifest["models"]) != 27 or {(e["seed"], e["label"]) for e in manifest["models"]} != require_count:
        raise RuntimeError("Expected exactly 27 frozen models")
    for entry in manifest["models"]:
        for kind, name, key in (
            ("results", "config.json", "config_sha256"),
            ("checkpoints", entry["snapshot"] + ".zip", "checkpoint_sha256"),
        ):
            rel = Path(kind) / entry["folder"] / entry["run"] / name
            path = source / rel
            if not path.is_file() or digest(path) != entry[key]:
                raise RuntimeError(f"Missing or mismatched frozen artifact: {rel}")
            entries.append((path, rel.as_posix(), entry[key]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create: never overwrite an older release artifact.
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_STORED) as out:
        for path, name, expected in entries:
            out.write(path, name)
    with zipfile.ZipFile(args.output, "r") as out:
        for _, name, expected in entries:
            with out.open(name) as f:
                h = hashlib.sha256()
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != expected:
                raise RuntimeError(f"Changed while packaging: {name}; discard incomplete archive")
    print(f"PASS: 27 frozen checkpoints and 27 matching configs: {args.output}")


if __name__ == "__main__":
    main()
