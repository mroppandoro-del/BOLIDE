$ErrorActionPreference='Stop'
$dest=Join-Path $PSScriptRoot '../../.deps/g27'
New-Item -ItemType Directory -Path $dest -Force | Out-Null
rustc --edition=2021 --crate-type cdylib -O -C target-cpu=haswell -C panic=abort -C strip=symbols "$PSScriptRoot/kwide.rs" -o "$dest/kwide.dll"
if ($LASTEXITCODE) {throw 'kwide.rs build failed'}
