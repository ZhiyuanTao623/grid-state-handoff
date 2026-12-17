$ErrorActionPreference = 'Continue'
$workspace = Split-Path -Parent $PSScriptRoot
$python = Join-Path $workspace '.venv\Scripts\python.exe'
$logRoot = Join-Path $workspace 'runs\overnight_controls_20260922'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
Set-Location -LiteralPath $workspace

function Invoke-Experiment {
    param(
        [string]$Name,
        [string[]]$Arguments,
        [string]$CompletionFile
    )
    if (Test-Path -LiteralPath $CompletionFile) {
        "$(Get-Date -Format o) SKIP $Name (complete)" | Add-Content -LiteralPath (Join-Path $logRoot 'queue.log')
        return
    }
    "$(Get-Date -Format o) START $Name" | Add-Content -LiteralPath (Join-Path $logRoot 'queue.log')
    & $python @Arguments 2>&1 | Tee-Object -FilePath (Join-Path $logRoot "$Name.log")
    $code = $LASTEXITCODE
    "$(Get-Date -Format o) END $Name exit=$code" | Add-Content -LiteralPath (Join-Path $logRoot 'queue.log')
}

# Seed 0 of segmented_reset is launched interactively by the parent process. Wait for it before
# consuming the GPU; if it did not complete within one hour, retry it through the queue.
$reset0 = Join-Path $workspace 'runs\stepwise_executor\segmented_reset_seed0\audit.json'
$deadline = (Get-Date).AddHours(1)
while (-not (Test-Path -LiteralPath $reset0) -and (Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 20
}
Invoke-Experiment 'segmented_reset_seed0' @('-m','arc_latent.stepwise_executor','train','--variant','segmented_reset','--seed','0') $reset0

foreach ($seed in 0..2) {
    $done = Join-Path $workspace "runs\stepwise_executor\segmented_linear_reembed_seed$seed\audit.json"
    Invoke-Experiment "segmented_linear_reembed_seed$seed" @('-m','arc_latent.stepwise_executor','train','--variant','segmented_linear_reembed','--seed',"$seed") $done
}
foreach ($seed in 1..2) {
    $done = Join-Path $workspace "runs\stepwise_executor\segmented_reset_seed$seed\audit.json"
    Invoke-Experiment "segmented_reset_seed$seed" @('-m','arc_latent.stepwise_executor','train','--variant','segmented_reset','--seed',"$seed") $done
}

# Statistical reinforcement of the two headline endpoints.
foreach ($variant in @('segmented_latent','stepwise_final')) {
    foreach ($seed in 3..4) {
        $done = Join-Path $workspace "runs\stepwise_executor\${variant}_seed$seed\audit.json"
        Invoke-Experiment "${variant}_seed$seed" @('-m','arc_latent.stepwise_executor','train','--variant',$variant,'--seed',"$seed") $done
    }
}

# Compute-matched one-shot controls: extend the existing seed-0 results to three seeds.
foreach ($layers in @(8,12)) {
    foreach ($seed in 1..2) {
        $root = Join-Path $workspace "runs\stepwise_attribution\oneshot_L$layers"
        $done = Join-Path $root "onehot_seed$seed\audit.json"
        Invoke-Experiment "oneshot_L${layers}_seed$seed" @('-m','arc_latent.representation_controls','executor','--representation','onehot','--layers',"$layers",'--seed',"$seed",'--out-root',$root) $done
    }
}

"$(Get-Date -Format o) QUEUE COMPLETE" | Add-Content -LiteralPath (Join-Path $logRoot 'queue.log')
