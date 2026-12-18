$ErrorActionPreference='Stop'
& "$PSScriptRoot/build.ps1"
& "$PSScriptRoot/build_backend.ps1"
& "$PSScriptRoot/build_tile.ps1"
& "$PSScriptRoot/codec/build.ps1"
Write-Output 'Built the Windows x64 extensions. Run gen25/certify.py to validate the local model.'
