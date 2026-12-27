# Use -MSVC in Developer PowerShell, or supply FTLC with -Compiler.
[CmdletBinding(DefaultParameterSetName = 'FTLC')]
param(
    [Parameter(ParameterSetName = 'MSVC', Mandatory)]
    [switch]$MSVC,
    [Parameter(ParameterSetName = 'FTLC')]
    [string]$Compiler = $env:FTLC,
    [string]$Python = 'python.exe',
    [Parameter(ParameterSetName = 'FTLC')]
    [ValidateRange(1,256)] [int]$Jobs = 2
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..").Path
if ($MSVC) {
    $Compiler = 'cl.exe'
} elseif (-not $Compiler) {
    $Compiler = Join-Path $root '..\ftlc\build\x64-windows\ftlc.exe'
    if (-not (Test-Path -LiteralPath $Compiler)) { $Compiler = 'ftlc.exe' }
}
function Resolve-AdaTool([string]$Name) {
    if (Test-Path -LiteralPath $Name -PathType Leaf) { return (Resolve-Path -LiteralPath $Name).Path }
    $tool = Get-Command -Name $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $tool) { throw "Missing $Name. Use Developer PowerShell with -MSVC, or specify FTLC with -Compiler. Python 3.10+ is required." }
    return $tool.Source
}
function Build-AdaProgram([string]$Source, [string]$Output, [bool]$Optimized) {
    if ($MSVC) {
        $level = if ($Optimized) { '/O2' } else { '/Od' }
        & $cc /nologo /std:c++20 /EHsc /W4 /utf-8 /Iinclude $level $Source "/Fo$Output.obj" "/Fe$Output.exe"
    } else {
        $level = if ($Optimized) { '-O3' } else { '-O0' }
        & $cc -j $Jobs -std=c++20 $level -Iinclude $Source -o "$Output.exe"
    }
    if ($LASTEXITCODE) { throw "Compilation failed for $Source at $level" }
}
$cc = Resolve-AdaTool $Compiler
$py = Resolve-AdaTool $Python
$oldTmp, $oldCache = $env:TMPDIR, $env:FTLC_CACHE_DIR
Push-Location -LiteralPath $root
try {
    $bin = (New-Item -ItemType Directory -Force -Path 'build\windows').FullName
    $toolchain = if ($MSVC) { 'msvc' } else { 'ftlc' }
    if (-not $MSVC) {
        $env:TMPDIR = (New-Item -ItemType Directory -Force -Path "$bin\tmp").FullName
        $env:FTLC_CACHE_DIR = "$bin\cache"
    }
    Write-Output "Using $cc"
    foreach ($mode in 'debug', 'release') {
        $test = "$bin\test-$toolchain-$mode"
        Build-AdaProgram 'tests/prompt_index.cpp' $test ($mode -eq 'release')
        & "$test.exe"
        if ($LASTEXITCODE) { throw "Prompt tests failed in $mode" }
    }
    $replay = "$bin\ada-$toolchain"
    Build-AdaProgram 'src/replay.cpp' $replay $true
    & $py tests/test_cli.py "$replay.exe"
    if ($LASTEXITCODE) { throw 'CLI tests failed' }
    & $py tests/test_benchmarks.py
    if ($LASTEXITCODE) { throw 'Benchmark harness tests failed' }
} finally {
    Pop-Location
    $env:TMPDIR, $env:FTLC_CACHE_DIR = $oldTmp, $oldCache
}
