$ErrorActionPreference = "Stop"
$env:PYTHONHASHSEED = "0"
$python = Join-Path $env:CONDA_PREFIX "python.exe"
if (!(Test-Path $python)) { throw "Activate the pokebench Conda environment first" }
foreach ($seed in @(42,43,44)) {
    foreach ($gen in @(1,9)) {
        foreach ($group in @("heuristic","latest","historical","hybrid")) {
            $completed = @(Get-ChildItem .\results\selfplay_v1 -Filter config.json -Recurse | Where-Object {
                $c = Get-Content $_.FullName -Raw | ConvertFrom-Json
                $c.group -eq $group -and $c.gen -eq $gen -and $c.seed -eq $seed -and $c.stage_steps -eq 32768 -and $c.snapshot_steps -eq 8192 -and $c.status -eq "complete" -and $c.actual_additional_steps -eq 98304
            })
            if ($completed.Count -gt 1) { throw "Duplicate completed runs: $group Gen $gen Seed $seed" }
            if ($completed.Count -eq 0) {
                & $python train_selfplay_v2.py --group $group --gen $gen --seed $seed --stage-steps 32768 --snapshot-steps 8192
                if ($LASTEXITCODE -ne 0) { throw "Training failed: $group Gen $gen Seed $seed" }
                $completed = @(Get-ChildItem .\results\selfplay_v1 -Filter config.json -Recurse | Where-Object {
                    $c = Get-Content $_.FullName -Raw | ConvertFrom-Json
                    $c.group -eq $group -and $c.gen -eq $gen -and $c.seed -eq $seed -and $c.stage_steps -eq 32768 -and $c.snapshot_steps -eq 8192 -and $c.status -eq "complete" -and $c.actual_additional_steps -eq 98304
                })
            }
            if ($completed.Count -ne 1) { throw "Expected one completed run" }
            & $python validate_selfplay_run_v2.py $completed[0].DirectoryName
            if ($LASTEXITCODE -ne 0) { throw "Run validation failed: $group Gen $gen Seed $seed" }
        }
    }
}
& $python validate_selfplay_run_v2.py --stage-steps 32768 --snapshot-steps 8192
if ($LASTEXITCODE -ne 0) { throw "Final validation failed" }
