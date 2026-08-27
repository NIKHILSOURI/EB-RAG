<#
.SYNOPSIS
  Run one paper-experiment pipeline (baseline dense, baseline projection, or our model) for HotpotQA.

.DESCRIPTION
  Chains: build-corpus, build-embeddings, build-index, evaluate-retrieval, train-projection (when needed), run-experiment.
  Run from repository root. Stops on first failure.

.EXAMPLE
  .\scripts\experiments\run_paper_group.ps1 -Group hotpot_dense
.EXAMPLE
  .\scripts\experiments\run_paper_group.ps1 -Group hotpot_our
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet(
        "hotpot_dense",
        "hotpot_projection",
        "hotpot_our",
        "hotpot_bm25",
        "hotpot_bm25_hybrid",
        "twiki_dense",
        "twiki_projection",
        "twiki_our"
    )]
    [string] $Group,
    [int[]] $Seeds = @(42)
)

$ErrorActionPreference = "Stop"

function Get-RepoRoot {
    $d = $PSScriptRoot
    while ($null -ne $d -and $d -ne "") {
        if (Test-Path -LiteralPath (Join-Path $d "pyproject.toml")) {
            return (Resolve-Path -LiteralPath $d).Path
        }
        $next = Split-Path -Path $d -Parent
        if ($next -eq $d) { break }
        $d = $next
    }
    throw "Could not find project root (pyproject.toml) above scripts/experiments"
}

$root = Get-RepoRoot
Set-Location -LiteralPath $root

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path -LiteralPath $venvPython) { $venvPython } else { "python" }

function Invoke-Qrag {
    param([string[]] $PythonArgs)
    & $PythonExe @PythonArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $PythonExe $($PythonArgs -join ' ')"
    }
}

function Test-OllamaReady {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 5 -UseBasicParsing
        return ($r.StatusCode -ge 200 -and $r.StatusCode -lt 300)
    } catch {
        return $false
    }
}

$map = @{
    "hotpot_dense"       = "configs/experiments/hotpot_baseline_dense.yaml"
    "hotpot_projection"  = "configs/experiments/hotpot_baseline_projection.yaml"
    "hotpot_our"         = "configs/experiments/hotpot_our_model.yaml"
    "hotpot_bm25"        = "configs/experiments/hotpot_bm25.yaml"
    "hotpot_bm25_hybrid" = "configs/experiments/hotpot_bm25_hybrid.yaml"
    "twiki_dense"        = "configs/experiments/twiki_baseline_dense.yaml"
    "twiki_projection"   = "configs/experiments/twiki_baseline_projection.yaml"
    "twiki_our"          = "configs/experiments/twiki_our_model.yaml"
}

$config = $map[$Group]
if (-not (Test-Path (Join-Path $root $config))) {
    throw "Config not found: $config (cwd: $root)"
}

function New-SeedConfig {
    param(
        [string] $BaseConfigPath,
        [int] $Seed
    )
    $base = Get-Content -LiteralPath (Join-Path $root $BaseConfigPath) -Raw
    $patched = $base
    $patched = [Regex]::Replace($patched, "(?m)^seed:\s*\d+\s*$", "seed: $Seed")
    if ($patched -eq $base) {
        $patched = "seed: $Seed`n" + $patched
    }
    $patched = [Regex]::Replace(
        $patched,
        "(?m)^(\s*output_subdir:\s*runs/)run(\s*)$",
        "`$1run_seed$Seed`$2"
    )
    $tmpDir = Join-Path $root "tmp_configs"
    New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
    $tmpPath = Join-Path $tmpDir ("{0}_seed{1}.yaml" -f [IO.Path]::GetFileNameWithoutExtension($BaseConfigPath), $Seed)
    Set-Content -LiteralPath $tmpPath -Value $patched -Encoding UTF8
    return $tmpPath
}

if (-not (Test-OllamaReady)) {
    throw @"
Ollama is not reachable at http://127.0.0.1:11434.
Start it first (new terminal), then rerun this command:
  ollama serve
  ollama list
"@
}

Write-Host "=== Group: $Group  Config: $config  Seeds: $($Seeds -join ',') ===" -ForegroundColor Cyan

foreach ($seed in $Seeds) {
    $seedConfig = New-SeedConfig -BaseConfigPath $config -Seed $seed
    Write-Host "--- Running seed $seed with config $seedConfig ---" -ForegroundColor DarkCyan
    Invoke-Qrag @("-m", "qrag.cli.main", "build-corpus", "--config", $seedConfig)
    Invoke-Qrag @("-m", "qrag.cli.main", "build-embeddings", "--config", $seedConfig)
    Invoke-Qrag @("-m", "qrag.cli.main", "build-index", "--config", $seedConfig)
    if ($Group -match "projection|our$|twiki_projection|twiki_our") {
        Invoke-Qrag @("-m", "qrag.cli.main", "train-projection", "--config", $seedConfig)
        Invoke-Qrag @("-m", "qrag.cli.main", "evaluate-retrieval", "--config", $seedConfig)
    } else {
        Invoke-Qrag @("-m", "qrag.cli.main", "evaluate-retrieval", "--config", $seedConfig)
    }
    Invoke-Qrag @("-m", "qrag.cli.main", "run-experiment", "--config", $seedConfig)
}

Write-Host "=== Done: $Group ===" -ForegroundColor Green
