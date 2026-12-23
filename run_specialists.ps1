$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not $env:CONDA_PREFIX) { throw 'Activate pokebench first' }
$python = Join-Path $env:CONDA_PREFIX 'python.exe'
$env:PYTHONHASHSEED = '0'
foreach ($seed in @(42,43,44)) {
    foreach ($gen in (1..9)) {
        $completed = @(Get-ChildItem .\results\specialists_v1 -Filter config.json -Recurse -ErrorAction SilentlyContinue | Where-Object {
            $c = Get-Content $_.FullName -Raw | ConvertFrom-Json
            $c.gen -eq $gen -and $c.seed -eq $seed -and $c.stage_steps -eq 32768 -and $c.status -eq 'complete' -and $c.actual_steps -eq 131072
        })
        if ($completed.Count -gt 1) { throw "Duplicate run: Gen $gen Seed $seed" }
        if ($completed.Count -eq 1) {
            & $python validate_specialist.py $completed[0].DirectoryName
            if ($LASTEXITCODE -ne 0) { throw 'Existing run validation failed' }
            continue
        }
        & $python train_specialist.py --gen $gen --seed $seed --stage-steps 32768
        if ($LASTEXITCODE -ne 0) { throw "Training failed: Gen $gen Seed $seed" }
    }
}
& $python validate_specialist.py --stage-steps 32768
if ($LASTEXITCODE -ne 0) { throw 'Final validation failed' }
