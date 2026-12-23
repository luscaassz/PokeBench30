$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not $env:CONDA_PREFIX) { throw 'Activate the pokebench Conda environment first.' }
$python = Join-Path $env:CONDA_PREFIX 'python.exe'
if (-not (Test-Path $python)) { throw "Python not found: $python" }
$env:PYTHONHASHSEED = '0'
& $python -c "import torch, sb3_contrib, poke_env; import sys; print(sys.executable)"
if ($LASTEXITCODE -ne 0) { throw 'Python environment preflight failed.' }
foreach ($seed in @(42, 43, 44)) {
    foreach ($gen in @(1, 9)) {
        foreach ($group in @('random', 'heuristic', 'mixed', 'curriculum')) {
            $completed = @(Get-ChildItem .\results\curriculum_v1 -Filter config.json -Recurse -File | Where-Object {
                $c = Get-Content $_.FullName -Raw | ConvertFrom-Json
                $c.group -eq $group -and $c.gen -eq $gen -and $c.seed -eq $seed -and
                $c.stage_steps -eq 32768 -and $c.status -eq 'complete' -and
                $c.actual_additional_steps -eq 98304
            })
            if ($completed.Count -gt 1) { throw "Multiple complete runs: $group Gen $gen Seed $seed. Preserve them and inspect before selection." }
            if ($completed.Count -eq 1) {
                & $python validate_curriculum_run.py $completed[0].DirectoryName
                if ($LASTEXITCODE -ne 0) { throw 'Existing run validation failed.' }
                Write-Host "SKIP: $group Gen $gen Seed $seed"
                continue
            }
            Write-Host "TRAIN: $group Gen $gen Seed $seed"
            & $python train_curriculum.py --group $group --gen $gen --seed $seed --stage-steps 32768
            if ($LASTEXITCODE -ne 0) { throw "Training failed: $group Gen $gen Seed $seed" }
        }
    }
}
& $python validate_curriculum_run.py --stage-steps 32768
if ($LASTEXITCODE -ne 0) { throw 'Final validation failed.' }
