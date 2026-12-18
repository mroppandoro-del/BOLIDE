param([switch]$Experimental)
$ErrorActionPreference = 'Stop'
$base=Join-Path $PSScriptRoot '../.deps/g25'
New-Item -ItemType Directory -Path $base -Force | Out-Null
$archive=Join-Path $base 'llama.tar.gz'
$src=Join-Path $base 'llama.cpp-aa16847d7/ggml'
if (!(Test-Path $archive)){
    curl.exe -fsSL --retry 3 --max-time 600 https://codeload.github.com/ggml-org/llama.cpp/tar.gz/aa16847d7 -o $archive
    if ($LASTEXITCODE){throw 'Source fetch failed'}
}
if ((Get-FileHash $archive).Hash -ne '4243F213BA78B475B439AB03D1159F0FF6741993D41DB7B83A513BCD418492D0'){throw 'Unexpected source digest'}
if (!(Test-Path "$src/src/ggml-impl.h")) {
    tar.exe -xf $archive -C $base llama.cpp-aa16847d7/ggml llama.cpp-aa16847d7/LICENSE
    if ($LASTEXITCODE){throw 'Header extraction failed'}
}
$zig=Join-Path $base 'tools/ziglang/zig.exe'
if (!(Test-Path $zig)){
    python -m pip install --disable-pip-version-check --no-input --no-deps --only-binary=:all: --target "$base/tools" ziglang==0.14.1
    if ($LASTEXITCODE){throw 'Compiler installation failed'}
}
$old=$env:ZIG_GLOBAL_CACHE_DIR
try {
    $env:ZIG_GLOBAL_CACHE_DIR=[System.IO.Path]::GetFullPath("$base/cache")
    $filename=if ($Experimental) { 'research.dll' } else { 'backend.dll' }
    & $zig cc -std=c11 -O3 -DNDEBUG -I"$src/include" -I"$src/src" -shared "$PSScriptRoot/backend.c" -o "$base/$filename"
    if ($LASTEXITCODE){throw 'CPU extension compile failed'}
} finally {
    $env:ZIG_GLOBAL_CACHE_DIR=$old
}
