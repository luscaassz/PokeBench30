"""Recalculate descriptive tables, bootstrap and plots from published primary rows."""
import argparse
from pathlib import Path
import pandas as pd
import analyze_confirmatory as original

ROOT = Path(__file__).resolve().parents[2]
DERIVED = ["panel", "native", "distance", "direction", "draw", "loss", "score",
           "native_win", "relative_to_native"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results" / "public_analysis")
    a = p.parse_args()
    data = ROOT / "data" / "published"
    d = pd.read_csv(data / "battles_both_panels.csv.gz", keep_default_na=False)
    expected = {"development": 14580, "confirmatory": 14580}
    if len(d) != 29160 or d.groupby("panel").size().to_dict() != expected:
        raise RuntimeError("Unexpected panel sizes")
    if d.duplicated(["panel", "training_seed", "training_generation", "generation",
                     "scenario_index", "orientation", "opponent"]).any():
        raise RuntimeError("Duplicate primary battle")
    if not (d["repeat"].eq(1).all() and d["win"].eq(d["result"].eq("win").astype(int)).all()):
        raise RuntimeError("Invalid primary outcome records")
    if not d["mapping_warnings"].eq(0).all():
        raise RuntimeError("Unexpected mapping warnings")
    dev = d[d.panel == "development"].drop(columns=DERIVED)
    confirm = d[d.panel == "confirmatory"].drop(columns=DERIVED)
    # This reproduces statistics, not the original raw archive/seed-bridge audit.
    original.analysis(dev, confirm, pd.read_csv(data / "runs.csv"),
                      {"status": "STATISTICS_RECOMPUTED", "primary_battles": len(d),
                       "raw_archives_reaudited": False, "simulator_reruns": 0}, a.output)
    print(f"PASS: statistics recomputed from {len(d)} published primary rows")


if __name__ == "__main__":
    main()
