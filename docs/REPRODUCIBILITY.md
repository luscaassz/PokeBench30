# Reproducibility

There are three different workflows: (1) regenerate statistics from the public CSV, (2) replay the original frozen checkpoints, and (3) train a new cohort from scratch. These are not interchangeable.

## 1. Verify and regenerate published results

From the repository root, with Python 3.11 recommended:

```powershell
python tools/check_release.py
python -m unittest test_specialist_offline test_specialist_eval_offline test_curriculum_offline test_curriculum_audit test_selfplay_audit_v2 test_selfplay_eval_offline
python test_scenarios.py
```

Install the three analysis packages in a separate virtual environment if you only need to reproduce the tables and graphs:

```powershell
python -m pip install numpy pandas matplotlib
python analysis/confirmatory/reproduce_tables.py
```

The exact research versions are in `requirements.txt`; using different analysis-package versions can affect numerical precision, plotting or compatibility. The command validates the primary row count and key uniqueness and regenerates statistics without loading model weights. The full raw-archive audit requires the original inputs listed below.

## 2. Historical training environment

The recorded environment used Windows, Python 3.11.18, Node.js 24.19.0 and CPU training. The key ML/simulator client dependencies are fixed in `specialist_source_manifest.json`. The portable workflow is to create a fresh environment, install the recorded pip freeze and verify the pins. Availability of every recorded distribution/platform wheel is not tested by the public package.

```powershell
conda create -n pokebench python=3.11.18 pip -y
conda activate pokebench
python -m pip install -r requirements.txt
python train_specialist.py --gen 2 --seed 42 --check-only
```

`environment_pilot_v1.yml` is the recorded Windows Conda export with its machine-specific prefix removed. Pin mismatches are intentionally rejected by the training/evaluation programs. Do not silently substitute versions and claim exact reproduction.

### Local Pokémon Showdown server

Use a dedicated, non-OneDrive workspace where the simulator is a sibling of the benchmark:

```text
Research/
  PokeBench30/
  pokemon-showdown/
```

From a clean benchmark clone, run:

```powershell
cd ..
git clone https://github.com/smogon/pokemon-showdown.git
cd pokemon-showdown
git checkout a5df8274e85b0889bf2a9b3422a08b39732374fc
cd ../PokeBench30
python reproducibility/install_seed_bridge.py
```

The installer checks the pinned commit and applies a local opt-in patch to the dedicated Showdown checkout. It refuses to overwrite a changed target (a previously installed marker is treated as already installed). The patch does not target a public Showdown server. Review the local diff; use Showdown's own [server documentation](https://github.com/smogon/pokemon-showdown/blob/master/server/README.md) and [command-line instructions](https://github.com/smogon/pokemon-showdown/blob/master/COMMANDLINE.md) for installation and configuration. Keep the server restricted to localhost/loopback and port 8000; do not expose it publicly.

In a separate PowerShell terminal, starting at the benchmark root:

```powershell
$env:POKEBENCH_BRIDGE_DIR = Join-Path (Get-Location).Path 'results\reproducibility\bridge'
New-Item -ItemType Directory -Force $env:POKEBENCH_BRIDGE_DIR | Out-Null
cd ../pokemon-showdown
node pokemon-showdown start 8000
```

The Showdown launcher builds the server if needed; follow its output if dependencies are missing. Keep this terminal open. From the benchmark root in another terminal:

```powershell
conda activate pokebench
$env:PYTHONHASHSEED = "0"
python test_connection.py
python test_seed_bridge.py --gens 1 2 3 4 5 6 7 8 9
```

The bridge directory must agree with the Python client path under this checkout. Do not share a bridge directory between different checkouts or run experiments against a public server. Synchronization tools may temporarily lock audit files; a non-synced experiment workspace is recommended.

## 3. Replay the exact frozen cohort

The historical `specialist_eval_manifest.json` pins the 27 final model ZIP files and their matching original training configs. They must be installed in their original relative paths. Obtain the checksum-verified checkpoint archive from the maintainer, then extract it into the repository root. Do not load arbitrary third-party model ZIPs: model loading may deserialize Python objects.

```powershell
Expand-Archive -LiteralPath .\artifacts\specialist_final_checkpoints.zip -DestinationPath .
python evaluate_specialists.py --training-seed 42 --check-only
python evaluate_specialists.py --training-seed 43 --check-only
python evaluate_specialists.py --training-seed 44 --check-only
```

The archive is **not bundled** in the source repository. Its required layout is `checkpoints/specialists_v1/<run>/final_model.zip` and `results/specialists_v1/<run>/config.json`. The configs in `data/published/training_configs/` are preserved separately for inspection.

Smoke-test a small pair before a full run:

```powershell
python evaluate_specialists.py --training-seed 42 --models specialist_final_gen1 --gens 1 9 --master-seed 20261217 --start-index 0 --scenarios 1 --repeat 2 --opponent seeded_random
```

The development panel (14,580 battles):

```powershell
powershell -ExecutionPolicy Bypass -File .\run_specialist_evaluation.ps1
```

The confirmatory panel (14,580 battles):

```powershell
foreach ($seed in @(42,43,44)) {
    foreach ($opponent in @("seeded_random","max_power","heuristic")) {
        python evaluate_specialists.py --training-seed $seed --gens 1 2 3 4 5 6 7 8 9 --master-seed 20261217 --start-index 0 --scenarios 10 --repeat 1 --opponent $opponent
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $seed $opponent" }
    }
}
```

Both suites use `results/specialist_evaluation_v1/`; run configurations are hashed, and rerunning identical parameters resumes committed blocks. The built-in `--validate-suite` validates the historical development panel only. The confirmatory archive audit is separate (see section 5). Replay need not produce byte-identical operational logs or room IDs; compare outcomes/trajectories using the validation rules.

## 4. Train a new cohort

Use a **separate clean clone** for retraining, with a dedicated sibling Showdown checkout/bridge. Do not mix new checkpoints or results with the historical cohort.

```powershell
$env:PYTHONHASHSEED = "0"
python test_specialist_offline.py
python train_specialist.py --gen 2 --seed 42 --stage-steps 2048
python validate_specialist.py --stage-steps 2048
```

The smoke run performs 8,192 transitions (four stages). It cannot serve as a final specialist. Once validated, train all 27 full agents:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_specialists.ps1
python validate_specialist.py --stage-steps 32768
```

Expect substantial CPU time; the script skips and validates already completed conditions. Preserve failed run directories for diagnosis. Training requires the local server and validated bridge throughout; do not delete audit files needed by the validator.

New models have new run names/checkpoint hashes. The evaluation program intentionally refuses to substitute them for the original frozen models. After validating all 27 runs, build a separate manifest:

```powershell
python tools/build_retrained_manifest.py --output artifacts/specialist_eval_manifest.retrained.json
```

To use the unchanged evaluator with your own cohort, **only in the separate retraining clone**, preserve the original manifest, then copy the new manifest into the evaluator's expected filename:

```powershell
Copy-Item specialist_eval_manifest.json artifacts/specialist_eval_manifest.historical.json
Copy-Item artifacts/specialist_eval_manifest.retrained.json specialist_eval_manifest.json -Force
```

Run evaluation as above, labeling results as a new cohort, not a reproduction of the original frozen weights. The historical development scenario/team reference remains fixed. The public release integrity check is for the original manifest; it will not validate the replacement manifest against archived historical configs. Never commit a replacement manifest as if it were the original.

## 5. Deeper archived-record audit

The original analysis scripts in `analysis/confirmatory/` validate exported run/block records and compare the final model fingerprints. They require these separately retained original archives:

- `specialists_confirmatory.zip` (main confirmatory run records)
- `specialists_evaluation.zip` (development records and smoke checks)
- `specialists_training.zip` (training records; not the complete checkpoint binaries)
- `pokebench_selfplay_evaluation_analysis.zip` (earlier reference scenario data)
- `pokebench_specialist_evaluation_v1.zip` (historical evaluator/manifest package)

Obtain these from the maintainer if available and permitted to share. They are not prerequisites for computing statistics from the published battle table. Historical archives may contain original absolute paths; review them for privacy before redistribution.

```powershell
python analysis/confirmatory/analyze_confirmatory.py --confirmatory artifacts/specialists_confirmatory.zip --evaluation artifacts/specialists_evaluation.zip --training artifacts/specialists_training.zip --previous artifacts/pokebench_selfplay_evaluation_analysis.zip --package artifacts/pokebench_specialist_evaluation_v1.zip --output results/archive_audit
```

Archived-record validation does not replace direct simulator/weight verification. Full historical training validation additionally requires all initial and intermediate stage snapshots and any relevant exceptional-tie server audit records.
