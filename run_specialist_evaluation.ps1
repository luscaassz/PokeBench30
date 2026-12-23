$ErrorActionPreference = "Stop"
if (-not $env:CONDA_PREFIX) { throw "Activate the pokebench conda environment first." }
$python = Join-Path $env:CONDA_PREFIX "python.exe"
if (-not (Test-Path $python)) { throw "Interpreter not found: $python" }
Set-Location $PSScriptRoot
$env:PYTHONHASHSEED = "0"
foreach ($seed in @(42,43,44)) {
    foreach ($opponent in @("seeded_random","max_power","heuristic")) {
        & $python evaluate_specialists.py --training-seed $seed --opponent $opponent
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: seed $seed opponent $opponent. Repeat the same script to resume." }
    }
}
& $python evaluate_specialists.py --validate-suite
if ($LASTEXITCODE -ne 0) { throw "Suite validation failed" }
