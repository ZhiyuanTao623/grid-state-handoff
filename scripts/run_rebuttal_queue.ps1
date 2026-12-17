# Rebuttal experiments, run one at a time at below-normal priority (child processes inherit it).
# Each finished step is recorded in runs/rebuttal/done.txt, so rerunning the script resumes where it stopped.
$ErrorActionPreference = 'Continue'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = '.venv/Scripts/python.exe'
New-Item -ItemType Directory -Force runs/rebuttal | Out-Null
$log = 'runs/rebuttal/queue.log'
$done = 'runs/rebuttal/done.txt'
if (-not (Test-Path $done)) { New-Item -ItemType File $done | Out-Null }

function Step($name, [string[]]$cmd) {
    if ((Get-Content $done) -contains $name) { return }
    "[$(Get-Date -Format s)] START $name" | Add-Content $log
    & $py @cmd *>> "runs/rebuttal/$name.log"
    if ($LASTEXITCODE -eq 0) {
        Add-Content $done $name
        "[$(Get-Date -Format s)] DONE  $name" | Add-Content $log
        & $py -m arc_latent.rebuttal_experiments report *>> "runs/rebuttal/report.log"
    } else {
        "[$(Get-Date -Format s)] FAIL  $name (exit $LASTEXITCODE)" | Add-Content $log
    }
}

$train3 = @('--visual', 'data/synthetic_concepts_v1_train3/visual.json',
            '--annotations', 'data/synthetic_concepts_v1_train3/annotations.json',
            '--out-root', 'runs/rebuttal/train3')

Step 'intermediate' @('-m', 'arc_latent.rebuttal_experiments', 'intermediate')
Step 'latent_swap' @('-m', 'arc_latent.rebuttal_experiments', 'latent_swap')
Step 'make_train3' @('-m', 'arc_latent.rebuttal_experiments', 'make_train3')
foreach ($s in 0..4) {
    Step "adapter_seed$s" @('-m', 'arc_latent.stepwise_executor', 'train', '--variant', 'segmented_adapter',
                            '--seed', "$s", '--out-root', 'runs/rebuttal/train')
}
foreach ($s in 0..4) {
    Step "untied_init_seed$s" @('-m', 'arc_latent.stepwise_executor', 'train', '--variant',
                                'segmented_untied_codebook_init', '--seed', "$s", '--out-root', 'runs/rebuttal/train')
}
foreach ($s in 0..4) {
    foreach ($v in 'segmented_latent', 'stepwise_final') {
        Step "train3_${v}_seed$s" (@('-m', 'arc_latent.stepwise_executor', 'train', '--variant', $v,
                                     '--seed', "$s") + $train3)
    }
}
foreach ($s in 0..2) {
    Step "cond_adapter_seed$s" @('-m', 'arc_latent.stepwise_executor', 'train', '--variant', 'segmented_cond_adapter',
                                 '--seed', "$s", '--out-root', 'runs/rebuttal/train')
}
foreach ($s in 0..2) {
    Step "train3_scratchpad_latent_seed$s" (@('-m', 'arc_latent.stepwise_executor', 'train', '--variant',
                                              'scratchpad_latent', '--seed', "$s") + $train3)
}
foreach ($s in 0..4) {
    Step "latent_ss_seed$s" @('-m', 'arc_latent.stepwise_executor', 'train', '--variant', 'segmented_latent_ss',
                              '--seed', "$s", '--out-root', 'runs/rebuttal/train')
}
"[$(Get-Date -Format s)] QUEUE FINISHED" | Add-Content $log
