param(
    [string]$VideoDir = (Join-Path $HOME 'Downloads'),
    [string]$OutputDir = (Join-Path $PSScriptRoot '..\output'),
    [int]$Width = 1080
)
$ErrorActionPreference = 'Stop'
$oldPath = $env:PYTHONPATH
try {
    $localPackages = Join-Path $PSScriptRoot '..\.deps'
    if (Test-Path -LiteralPath $localPackages) {
        $env:PYTHONPATH = "$localPackages;$oldPath"
    }
    foreach ($id in 2,3) {
        $name = "videoplayback-$id"
        $bundle = Join-Path $PSScriptRoot "samples\$name.json"
        $source = (Get-Content -LiteralPath $bundle -Raw | ConvertFrom-Json).video
        $video = Join-Path $VideoDir $source
        $out = Join-Path $OutputDir "${name}_replay.mp4"
        python (Join-Path $PSScriptRoot 'render_replay.py') --video $video --bundle $bundle --output $out --width $Width
        if ($LASTEXITCODE -ne 0) { throw "Could not render $name" }
    }
} finally {
    $env:PYTHONPATH = $oldPath
}
