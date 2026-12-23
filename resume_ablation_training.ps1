$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
foreach ($seed in @(42,43,44)) {
    foreach ($gen in @(1,9)) {
        foreach ($spec in @('v2 compact','v3 mlp','v3 shared')) {
            $enc,$arch = $spec -split ' '
            $done = @()
            foreach ($f in (Get-ChildItem .\results\encoder_ablation_v1 -Filter config.json -Recurse)) {
                $c = Get-Content $f.FullName -Raw | ConvertFrom-Json
                if ($c.encoder -eq $enc -and $c.arch -eq $arch -and $c.gen -eq $gen -and $c.seed -eq $seed -and $c.steps -eq 32768 -and $c.actual_steps -eq 32768 -and $c.status -eq 'complete') {
                    $model = Join-Path (Join-Path '.\checkpoints\encoder_ablation_v1' $f.Directory.Name) 'final_model.zip'
                    if (Test-Path $model -PathType Leaf) { $done += $f.Directory.Name }
                }
            }
            if ($done.Count -gt 1) { throw "Multiple completed runs: $enc $arch Gen $gen Seed $seed" }
            if ($done.Count -eq 1) { Write-Host "SKIP: $enc $arch Gen $gen Seed $seed ($($done[0]))"; continue }
            python train_encoder_ablation.py --encoder $enc --arch $arch --gen $gen --steps 32768 --seed $seed
            if ($LASTEXITCODE -ne 0) { throw "Training failed: $enc $arch Gen $gen Seed $seed" }
        }
    }
}
