$ErrorActionPreference='Stop'
$dest=Join-Path $PSScriptRoot '../.deps/g25'
New-Item -ItemType Directory -Path $dest -Force | Out-Null
rustc --edition=2021 --crate-type cdylib -O -C target-cpu=haswell -C panic=abort -C strip=symbols "$PSScriptRoot/tile.rs" -o "$dest/iq.dll"
if ($LASTEXITCODE) {throw 'Rust compile failed'}
