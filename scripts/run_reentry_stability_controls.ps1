$ErrorActionPreference = 'Continue'
$workspace = Split-Path -Parent $PSScriptRoot
$python = Join-Path $workspace '.venv\Scripts\python.exe'
$logRoot = Join-Path $workspace 'runs\reentry_stability_controls_20260922'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
Set-Location -LiteralPath $workspace

function Invoke-Experiment {
    param([string]$Variant, [int]$Seed)
    $name = "${Variant}_seed$Seed"
    $done = Join-Path $workspace "runs\stepwise_executor\$name\audit.json"
    if (Test-Path -LiteralPath $done) {
        "$(Get-Date -Format o) SKIP $name (complete)" | Add-Content -LiteralPath (Join-Path $logRoot 'queue.log')
        return
    }
    "$(Get-Date -Format o) START $name" | Add-Content -LiteralPath (Join-Path $logRoot 'queue.log')
    & $python -m arc_latent.stepwise_executor train --variant $Variant --seed $Seed 2>&1 |
        Tee-Object -FilePath (Join-Path $logRoot "$name.log")
    "$(Get-Date -Format o) END $name exit=$LASTEXITCODE" | Add-Content -LiteralPath (Join-Path $logRoot 'queue.log')
}

# Interleave variants by seed so one result from each mechanism is available first.
foreach ($seed in 0..2) {
    foreach ($variant in @('segmented_linear_norm','segmented_sigmoid_l1','segmented_softmax_t2')) {
        Invoke-Experiment $variant $seed
    }
}
"$(Get-Date -Format o) QUEUE COMPLETE" | Add-Content -LiteralPath (Join-Path $logRoot 'queue.log')
