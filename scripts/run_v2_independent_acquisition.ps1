param(
    [int[]]$Seeds = @(1, 2)
)

$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Workspace = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Workspace '.venv\Scripts\python.exe'
$RunRoot = Join-Path $Workspace 'runs\v2_independent_acquisition'
$PrimitiveRoot = Join-Path $RunRoot 'primitives'
$LogRoot = Join-Path $RunRoot 'logs'
New-Item -ItemType Directory -Force -Path $PrimitiveRoot, $LogRoot | Out-Null
Set-Location $Workspace

Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class AwakeState {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
'@
[void][AwakeState]::SetThreadExecutionState([uint32]2147483649)

function Invoke-Stage {
    param(
        [string]$Name,
        [string]$Expected,
        [string[]]$Arguments
    )
    $Log = Join-Path $LogRoot ($Name + '.log')
    if (Test-Path -LiteralPath $Expected) {
        "$(Get-Date -Format o) SKIP $Name (found $Expected)" | Tee-Object -FilePath $Log -Append
        return
    }
    "$(Get-Date -Format o) START $Name" | Tee-Object -FilePath $Log -Append
    & $Python @Arguments 2>&1 | Tee-Object -FilePath $Log -Append
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE; see $Log"
    }
    if (-not (Test-Path -LiteralPath $Expected)) {
        throw "$Name exited successfully but did not create $Expected"
    }
    "$(Get-Date -Format o) DONE $Name" | Tee-Object -FilePath $Log -Append
}

try {
    foreach ($Seed in $Seeds) {
        $CompositionRoot = Join-Path $RunRoot "composition_seed$Seed"
        $Base = Join-Path $PrimitiveRoot "primitive_L8_seed$Seed"
        $Continued = Join-Path $PrimitiveRoot "primitive_L8_nocrop_cont_seed$Seed"

        Invoke-Stage "seed${Seed}_primitive_base" (Join-Path $Base 'audit.json') @(
            '-m', 'arc_latent.v2_primitives', 'train',
            '--layers', '8', '--steps', '30000', '--seed', "$Seed",
            '--out-root', $PrimitiveRoot
        )
        Invoke-Stage "seed${Seed}_primitive_nocrop" (Join-Path $Continued 'audit.json') @(
            '-m', 'arc_latent.v2_primitives', 'train',
            '--layers', '8', '--steps', '30000', '--seed', "$Seed",
            '--init', (Join-Path $Base 'executor.pt'),
            '--exclude-actions', 'crop', '--tag', '_nocrop_cont',
            '--out-root', $PrimitiveRoot
        )
        Invoke-Stage "seed${Seed}_whole_task_A" (Join-Path $CompositionRoot "single_shot_seed$Seed\audit.json") @(
            '-m', 'arc_latent.v2_composition', 'train',
            '--variant', 'single_shot', '--seed', "$Seed",
            '--init', (Join-Path $Continued 'executor.pt'),
            '--out-root', $CompositionRoot
        )
        Invoke-Stage "seed${Seed}_aligned_B" (Join-Path $CompositionRoot "stepwise_final_seed$Seed\audit.json") @(
            '-m', 'arc_latent.v2_composition', 'train',
            '--variant', 'stepwise_final', '--seed', "$Seed",
            '--init', (Join-Path $Continued 'executor.pt'),
            '--out-root', $CompositionRoot
        )
        Invoke-Stage "seed${Seed}_reference" (Join-Path $CompositionRoot 'controls\frozen_reference.json') @(
            '-m', 'arc_latent.v2_composition', 'reference',
            '--seed', "$Seed", '--init', (Join-Path $Continued 'executor.pt'),
            '--out-root', $CompositionRoot
        )
        Invoke-Stage "seed${Seed}_diagnose" (Join-Path $CompositionRoot 'controls\diagnose.json') @(
            '-m', 'arc_latent.v2_composition', 'diagnose',
            '--seeds', "$Seed", '--init', (Join-Path $Continued 'executor.pt'),
            '--out-root', $CompositionRoot
        )
    }

    $AllCheckpoints = @(
        (Join-Path $Workspace 'runs\v2_composition\single_shot_seed0\executor.pt'),
        (Join-Path $RunRoot 'composition_seed1\single_shot_seed1\executor.pt'),
        (Join-Path $RunRoot 'composition_seed2\single_shot_seed2\executor.pt')
    )
    $SelfRoot = Join-Path $RunRoot 'self_rollout_full'
    $SelfRolloutArgs = @(
        '-m', 'arc_latent.self_rollout', 'run', '--domain', 'v2',
        '--seeds', '0', '1', '2', '--v2-checkpoints'
    ) + $AllCheckpoints + @('--out-root', $SelfRoot)
    Invoke-Stage 'full_three_chain_self_rollout' (Join-Path $SelfRoot 'v2.json') $SelfRolloutArgs
    $ControlArgs = @(
        '-m', 'arc_latent.self_rollout', 'controls', '--domain', 'v2',
        '--seeds', '0', '1', '2', '--v2-checkpoints'
    ) + $AllCheckpoints + @('--out-root', $SelfRoot)
    Invoke-Stage 'full_three_chain_controls' (Join-Path $SelfRoot 'v2_controls.json') $ControlArgs

    "$(Get-Date -Format o) ALL COMPLETE" | Set-Content -Encoding utf8 (Join-Path $RunRoot 'COMPLETE.txt')
}
catch {
    "$(Get-Date -Format o) FAILED: $($_.Exception.Message)" | Set-Content -Encoding utf8 (Join-Path $RunRoot 'FAILED.txt')
    throw
}
finally {
    [void][AwakeState]::SetThreadExecutionState([uint32]2147483648)
}
