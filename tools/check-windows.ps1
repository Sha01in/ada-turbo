# Native CPU build. Run from any directory with PowerShell and Python 3.10+.
param(
    [string]$Compiler = $env:FTLC,
    [string]$Python = 'python.exe',
    [ValidateRange(1,256)] [int]$Jobs = 2
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..").Path
if (-not $Compiler) {
    $Compiler = Join-Path $root '..\ftlc\build\x64-windows\ftlc.exe'
    if (-not (Test-Path -LiteralPath $Compiler)) { $Compiler = 'ftlc.exe' }
}
function Resolve-AdaTool([string]$Name) {
    if (Test-Path -LiteralPath $Name -PathType Leaf) { return (Resolve-Path -LiteralPath $Name).Path }
    return (Get-Command -Name $Name -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
}
$cc = Resolve-AdaTool $Compiler
$py = Resolve-AdaTool $Python
$oldTmp, $oldCache = $env:TMPDIR, $env:FTLC_CACHE_DIR
Push-Location -LiteralPath $root
try {
    $bin = (New-Item -ItemType Directory -Force -Path 'build\windows').FullName
    $env:TMPDIR = (New-Item -ItemType Directory -Force -Path "$bin\tmp").FullName
    $env:FTLC_CACHE_DIR = "$bin\cache"
    Write-Output "Using $cc"
    foreach ($level in '-O0', '-O3') {
        & $cc -j $Jobs -std=c++20 $level -Iinclude tests/prompt_index.cpp -o "$bin\test$level.exe"
        if ($LASTEXITCODE) { throw "Test compilation failed at $level" }
        & "$bin\test$level.exe"
        if ($LASTEXITCODE) { throw "Prompt tests failed at $level" }
    }
    & $cc -j $Jobs -std=c++20 -O3 -Iinclude src/replay.cpp -o "$bin\ada-ftlc.exe"
    if ($LASTEXITCODE) { throw 'Replay compilation failed' }
    & $py tests/test_cli.py "$bin\ada-ftlc.exe"
    if ($LASTEXITCODE) { throw 'CLI tests failed' }
} finally {
    Pop-Location
    $env:TMPDIR, $env:FTLC_CACHE_DIR = $oldTmp, $oldCache
}
