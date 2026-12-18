$ErrorActionPreference='Stop'
$dest=Join-Path $PSScriptRoot '../../.deps/g25'
New-Item -ItemType Directory -Path $dest -Force | Out-Null
rustc --edition=2021 -O --test "$PSScriptRoot/frame.rs" -o "$dest/codec_test.exe"
if ($LASTEXITCODE) {throw 'Codec test build failed'}
& "$dest/codec_test.exe"
if ($LASTEXITCODE) {throw 'Codec test failed'}
rustc --edition=2021 --crate-type cdylib -O -C panic=abort -C strip=symbols "$PSScriptRoot/frame.rs" -o "$dest/frame.dll"
if ($LASTEXITCODE) {throw 'Codec build failed'}
