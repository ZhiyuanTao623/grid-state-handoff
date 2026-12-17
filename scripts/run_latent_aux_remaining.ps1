$ErrorActionPreference = 'Stop'

$workspace = Split-Path -Parent $PSScriptRoot
$python = Join-Path $workspace '.venv\Scripts\python.exe'
$outRoot = Join-Path $workspace 'runs\latent_aux_20260922'
$logRoot = Join-Path $outRoot 'logs'

Set-Location -LiteralPath $workspace
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

foreach ($seed in 1, 2) {
    $result = Join-Path $outRoot "segmented_latent_aux_seed$seed\results.json"
    if (Test-Path -LiteralPath $result) {
        continue
    }

    $stdout = Join-Path $logRoot "seed$seed.out.log"
    $stderr = Join-Path $logRoot "seed$seed.err.log"
    & $python -u -m arc_latent.stepwise_executor train `
        --variant segmented_latent_aux `
        --out-root $outRoot `
        --seed $seed `
        --steps 15000 `
        --batch 64 `
        --lr 0.0003 `
        --eval-every 250 `
        --intermediate-weight 1.0 `
        --device cuda 1> $stdout 2> $stderr

    if ($LASTEXITCODE -ne 0) {
        throw "Seed $seed failed with exit code $LASTEXITCODE. See $stderr"
    }
}
