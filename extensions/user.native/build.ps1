# Builds user_native.dll where extension.json expects it.
#
# On this repository's Windows host, `scripts\cargo-msvc.ps1` is the supported
# wrapper: global MinGW CC/CXX variables otherwise produce LNK1143. Point
# BLACKBIRD_CARGO_WRAPPER at it and `blackbird ext build` uses it too.
$ErrorActionPreference = 'Stop'
cargo build --release
$out = Join-Path $PSScriptRoot 'target/release/user_native.dll'
if (-not (Test-Path $out)) {
    throw "expected $out; cargo put the artefact somewhere else"
}
Copy-Item $out (Join-Path $PSScriptRoot 'user_native.dll') -Force
Write-Host "built user_native.dll"
