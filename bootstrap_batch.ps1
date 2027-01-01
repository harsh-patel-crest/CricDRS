Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Root = [System.IO.Path]::GetFullPath($PSScriptRoot)
Set-Location -LiteralPath $Root

$RawArgs = @($args)
$InputPath = $null
$OutputPath = $null
$Device = 'cuda:0'
$ExtraArgs = New-Object System.Collections.Generic.List[string]
$ShowHelp = $false

# Parse optional positional <input> <output> plus forwarded run_batch.py flags.
$i = 0
$Positionals = New-Object System.Collections.Generic.List[string]
while ($i -lt $RawArgs.Count) {
    $Arg = [string]$RawArgs[$i]
    if ($Arg -match '^(-h|--help|/\?)$') {
        $ShowHelp = $true
    } elseif ($Arg -match '^--input=(.*)$') {
        $InputPath = $Matches[1]
    } elseif ($Arg -eq '--input') {
        $i++
        if ($i -ge $RawArgs.Count) { throw 'Missing value for --input' }
        $InputPath = [string]$RawArgs[$i]
    } elseif ($Arg -match '^--output=(.*)$') {
        $OutputPath = $Matches[1]
    } elseif ($Arg -eq '--output') {
        $i++
        if ($i -ge $RawArgs.Count) { throw 'Missing value for --output' }
        $OutputPath = [string]$RawArgs[$i]
    } elseif ($Arg -match '^--device=(.*)$') {
        $Device = $Matches[1]
    } elseif ($Arg -eq '--device') {
        $i++
        if ($i -ge $RawArgs.Count) { throw 'Missing value for --device' }
        $Device = [string]$RawArgs[$i]
    } elseif ($Arg -match '^--(model-dir|ball-input)=(.*)$') {
        [void]$ExtraArgs.Add("--$($Matches[1])")
        [void]$ExtraArgs.Add($Matches[2])
    } elseif ($Arg -eq '--model-dir' -or $Arg -eq '--ball-input') {
        $i++
        if ($i -ge $RawArgs.Count) { throw "Missing value for $Arg" }
        [void]$ExtraArgs.Add($Arg)
        [void]$ExtraArgs.Add([string]$RawArgs[$i])
    } elseif ($Arg -eq '--only') {
        [void]$ExtraArgs.Add($Arg)
        while (($i + 1) -lt $RawArgs.Count -and -not ([string]$RawArgs[$i + 1]).StartsWith('-')) {
            $i++
            [void]$ExtraArgs.Add([string]$RawArgs[$i])
        }
    } elseif ($Arg.StartsWith('--')) {
        [void]$ExtraArgs.Add($Arg)
    } else {
        [void]$Positionals.Add($Arg)
    }
    $i++
}

if ($ShowHelp) {
    Write-Host 'Usage:'
    Write-Host '  run.bat'
    Write-Host '  run.bat <input_folder_or_video> [output_folder] [extra options]'
    Write-Host '  run.bat --input <path> --output <path> [--device cuda:0|cpu] [--model-dir <path>] [--ball-input 3frame|rgb] [--check] [--only name1 name2] [--no-resume] [--no-zip]'
    Write-Host ''
    Write-Host 'Defaults: input=videos, output=results, device=cuda:0, ball-input=3frame'
    Write-Host 'Reuses an existing .venv-gpu in this folder, parent folder, or extracted sibling folders.'
    Write-Host 'Auto-finds calibration.tflite in downloads\ or an extracted sibling models\ folder if --model-dir is omitted.'
    exit 0
}

if ($null -eq $InputPath -and $Positionals.Count -ge 1) { $InputPath = $Positionals[0] }
if ($null -eq $OutputPath -and $Positionals.Count -ge 2) { $OutputPath = $Positionals[1] }

function Clean-Path {
    param([string]$Value, [string]$Default)
    $Trimmed = if ($null -eq $Value) { '' } else { $Value.Trim().Trim('"') }
    if ([string]::IsNullOrWhiteSpace($Trimmed)) {
        return $Default
    }
    return $Trimmed
}

$AllowPrompt = ($RawArgs.Count -eq 0 -and [Environment]::UserInteractive -and -not [Console]::IsInputRedirected)

if ($null -eq $InputPath) {
    if ($AllowPrompt) {
        $InputPath = Read-Host 'Input video folder or file [videos]'
    }
    $InputPath = Clean-Path $InputPath (Join-Path $Root 'videos')
} else {
    $InputPath = Clean-Path $InputPath (Join-Path $Root 'videos')
}

if ($null -eq $OutputPath) {
    if ($AllowPrompt) {
        $OutputPath = Read-Host 'Output results folder [results]'
    }
    $OutputPath = Clean-Path $OutputPath (Join-Path $Root 'results')
} else {
    $OutputPath = Clean-Path $OutputPath (Join-Path $Root 'results')
}

if (-not [System.IO.Path]::IsPathRooted($InputPath)) {
    $InputPath = [System.IO.Path]::GetFullPath((Join-Path $Root $InputPath))
}
if (-not [System.IO.Path]::IsPathRooted($OutputPath)) {
    $OutputPath = [System.IO.Path]::GetFullPath((Join-Path $Root $OutputPath))
}

$NeedsCuda = ($Device -ne 'cpu')
$ProbeTemplate = @'
import sys, torch, numpy, cv2, scipy, PIL, imageio_ffmpeg, matplotlib
from ai_edge_litert.interpreter import Interpreter
import ultralytics
if NEEDS_CUDA and not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")
try:
    from fastapi.testclient import TestClient  # noqa: F401
    import httpx, multipart  # noqa: F401
except Exception as exc:
    print("PROBE_CORE", torch.__version__, "|", exc)
else:
    print("PROBE_FULL", torch.__version__)
'@
$ProbeScript = $ProbeTemplate.Replace('NEEDS_CUDA', $(if ($NeedsCuda) { 'True' } else { 'False' }))

function Get-PythonEnvStatus {
    param([string]$PythonExe)
    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) { return 'none' }
    try {
        $PrevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        $Out = @($ProbeScript | & $PythonExe - 2>&1)
        $Code = $LASTEXITCODE
        $ErrorActionPreference = $PrevEap
        if ($Code -ne 0) { return 'none' }
        $Lines = @($Out | ForEach-Object { [string]$_ })
        if ($Lines -match '^PROBE_FULL\b') { return 'full' }
        if ($Lines -match '^PROBE_CORE\b') { return 'core' }
        return 'none'
    } catch {
        return 'none'
    }
}

function Get-ApiPackages {
    $ReqFile = Join-Path $Root 'requirements-api.txt'
    $Packages = New-Object System.Collections.Generic.List[string]
    if (Test-Path -LiteralPath $ReqFile -PathType Leaf) {
        foreach ($RawLine in Get-Content -LiteralPath $ReqFile) {
            $Line = $RawLine.Trim()
            if ([string]::IsNullOrWhiteSpace($Line) -or $Line.StartsWith('#') -or $Line.StartsWith('-')) {
                continue
            }
            [void]$Packages.Add($Line)
        }
    }
    if (-not ($Packages | Where-Object { $_ -match '^httpx\b' })) {
        [void]$Packages.Add('httpx')
    }
    return $Packages.ToArray()
}

$Candidates = New-Object System.Collections.Generic.List[string]
$Seen = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)
function Add-Candidate {
    param([string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) { return }
    try { $Full = [System.IO.Path]::GetFullPath($Path) } catch { return }
    if ($Seen.Add($Full)) { [void]$Candidates.Add($Full) }
}

if (-not [string]::IsNullOrWhiteSpace($env:VIRTUAL_ENV)) {
    Add-Candidate (Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe')
}
if (-not [string]::IsNullOrWhiteSpace($env:CONDA_PREFIX)) {
    Add-Candidate (Join-Path $env:CONDA_PREFIX 'python.exe')
}
Add-Candidate (Join-Path $Root '.venv-gpu\Scripts\python.exe')
if (-not $NeedsCuda) {
    Add-Candidate (Join-Path $Root '.venv-api\Scripts\python.exe')
}
$Parent = Split-Path -Parent $Root
if (-not [string]::IsNullOrWhiteSpace($Parent)) {
    Add-Candidate (Join-Path $Parent '.venv-gpu\Scripts\python.exe')
}
$KnownSiblings = @(
    'FullTrack100-v8', 'FullTrack100-v7', 'FullTrack50-v7', 'FullTrack50-v6', 'FullTrack50-v5',
    'FullTrack36-v4', 'FullTrack30-v2', 'FullTrack30', 'FullTrack26-v4', 'FullTrack26-v3', 'CricDRS'
)
foreach ($Sibling in $KnownSiblings) {
    if (-not [string]::IsNullOrWhiteSpace($Parent)) {
        Add-Candidate (Join-Path $Parent "$Sibling\.venv-gpu\Scripts\python.exe")
    }
}
if (-not [string]::IsNullOrWhiteSpace($Parent) -and (Test-Path -LiteralPath $Parent -PathType Container)) {
    $SkipNames = @('.git', '__pycache__', 'videos', 'results', 'logs')
    $ChildDirs = @(Get-ChildItem -LiteralPath $Parent -Directory -ErrorAction SilentlyContinue)
    foreach ($Dir in $ChildDirs) {
        if ($Dir.FullName -eq $Root -or $SkipNames -contains $Dir.Name) { continue }
        $DirectVenv = Join-Path $Dir.FullName '.venv-gpu\Scripts\python.exe'
        if (Test-Path -LiteralPath $DirectVenv -PathType Leaf) {
            Add-Candidate $DirectVenv
            continue
        }
        # Handle archives extracted into an extra wrapper folder (e.g. FullTrack100-v7-GPU\FullTrack100-v7\.venv-gpu).
        $SubDirs = @(Get-ChildItem -LiteralPath $Dir.FullName -Directory -ErrorAction SilentlyContinue)
        foreach ($Sub in $SubDirs) {
            if ($Sub.FullName -eq $Root -or $SkipNames -contains $Sub.Name) { continue }
            $NestedVenv = Join-Path $Sub.FullName '.venv-gpu\Scripts\python.exe'
            if (Test-Path -LiteralPath $NestedVenv -PathType Leaf) {
                Add-Candidate $NestedVenv
            }
        }
    }
}
foreach ($Sibling in $KnownSiblings) {
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        Add-Candidate (Join-Path $env:USERPROFILE "Desktop\$Sibling\.venv-gpu\Scripts\python.exe")
    }
}

$PythonExe = $null
$CorePythonExe = $null
foreach ($Cand in $Candidates) {
    $Status = Get-PythonEnvStatus $Cand
    if ($Status -eq 'full') {
        $PythonExe = $Cand
        break
    } elseif ($Status -eq 'core' -and $null -eq $CorePythonExe) {
        $CorePythonExe = $Cand
    }
}

if (-not $PythonExe -and $CorePythonExe) {
    $ApiPackages = Get-ApiPackages
    Write-Host "[INFO] Reusing existing environment: $CorePythonExe" -ForegroundColor Cyan
    Write-Host "[INFO] Installing missing API packages only (keeping PyTorch/CUDA as-is): $($ApiPackages -join ', ')" -ForegroundColor Cyan
    $PrevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $CorePythonExe -m pip install @ApiPackages
    $PipCode = $LASTEXITCODE
    $ErrorActionPreference = $PrevEap
    if ($PipCode -ne 0) {
        throw "Found reusable venv '$CorePythonExe', but installing API packages failed. Install manually with: `"$CorePythonExe`" -m pip install $($ApiPackages -join ' ')"
    }
    if ((Get-PythonEnvStatus $CorePythonExe) -ne 'full') {
        throw "Installed API packages into '$CorePythonExe', but the environment probe still failed."
    }
    $PythonExe = $CorePythonExe
}

if (-not $PythonExe) {
    if ($NeedsCuda) {
        Write-Host '[WARN] No working CUDA Python environment found. Installing local .venv-gpu...' -ForegroundColor Yellow
        & (Join-Path $Root 'setup_gpu.cmd')
        if ($LASTEXITCODE -ne 0) {
            throw 'setup_gpu.cmd failed. Install CUDA Python dependencies and try again.'
        }
        $LocalPy = Join-Path $Root '.venv-gpu\Scripts\python.exe'
        $ApiPackages = Get-ApiPackages
        $PrevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        & $LocalPy -m pip install @ApiPackages
        $PipCode = $LASTEXITCODE
        $ErrorActionPreference = $PrevEap
        if ($PipCode -ne 0) {
            throw 'Failed to install API/test client dependencies (requirements-api.txt, httpx).'
        }
        if ((Get-PythonEnvStatus $LocalPy) -ne 'full') {
            throw 'Environment setup finished, but CUDA/import probe still failed.'
        }
        $PythonExe = $LocalPy
    } else {
        throw 'No working CPU Python environment found with CricDRS + API dependencies. Activate your venv and re-run.'
    }
}

Write-Host "[OK] Using Python: $PythonExe" -ForegroundColor Green
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$RunArgs = @('-u', (Join-Path $Root 'run_batch.py'), '--input', $InputPath, '--output', $OutputPath, '--device', $Device) + $ExtraArgs.ToArray()
& $PythonExe @RunArgs
exit $LASTEXITCODE
