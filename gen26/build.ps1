$ErrorActionPreference='Stop'
$dest=Join-Path $PSScriptRoot '../.deps/g26'
New-Item -ItemType Directory -Path $dest -Force | Out-Null
rustc --edition=2021 --crate-type cdylib -O -C target-cpu=haswell -C panic=abort -C strip=symbols "$PSScriptRoot/wide.rs" -o "$dest/wide.dll"
if ($LASTEXITCODE) {throw 'Rust wide kernel build failed'}
