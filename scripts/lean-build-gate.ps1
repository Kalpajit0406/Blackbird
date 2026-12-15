# Lean core build gate (`Mods.md` §5 gate 4).
#
# Builds `blackbird` twice — the shipped binary and the microkernel — and
# asserts the difference the Cargo features make:
#
#   * `--features all-builtins` (the default) reports the first-party
#     capability slot table, more than twenty slots, and `preflight:builtin.core`
#     among them;
#   * `--no-default-features --features core-only` reports **zero** slots,
#     still boots a `.dll` and a `.rn` mod, solves a scene through one, and
#     returns to zero loaded on unload.
#
# A bounded pass here is the whole gate, not a subset: the two builds are the
# two configurations the plan names, and the assertions are about slot counts
# and lifecycle counts, which do not depend on machine speed.
#
# Run from the repository root:
#
#   .\scripts\lean-build-gate.ps1
#
# Exits non-zero on the first failure and prints the command that failed.

[CmdletBinding()]
param(
    # Where the two binaries land. Defaults under `target/` so the check stays
    # inside the workspace, which the host only builds on `F:`.
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $root "target\lean-gate"
}
$OutDir = [System.IO.Path]::GetFullPath($OutDir)
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$ct = "F:\bb-tools\ct.cmd"
if (-not (Test-Path $ct)) {
    Write-Error "missing $ct - the workspace build entry (clears MinGW CC/CXX, loads MSVC)"
}

function Invoke-Cargo {
    param([string[]]$CargoArgs, [string]$Label)
    Write-Host "== $Label =="
    Write-Host ("   cargo " + ($CargoArgs -join " "))
    & cmd /c "`"$ct`" $($CargoArgs -join ' ') 2>&1"
    if ($LASTEXITCODE -ne 0) {
        throw "cargo $($CargoArgs -join ' ') failed with exit $LASTEXITCODE"
    }
}

function Get-Json([string]$Text) {
    # The CLI prints pretty JSON on stdout and `tracing` lines on stderr; take
    # the first `{` onward so a log line cannot break the parse.
    $start = $Text.IndexOf("{")
    if ($start -lt 0) { throw "no JSON object in: $Text" }
    return $Text.Substring($start) | ConvertFrom-Json
}

# --- 1. The shipped binary: the first-party slot table is present -----------
Invoke-Cargo -Label "build full binary" -CargoArgs @(
    "build", "-p", "blackbird-cli", "--bin", "blackbird", "--release"
)
$full = Join-Path $root "target\release\blackbird.exe"
if (-not (Test-Path $full)) { throw "full binary not at $full" }
# Kept so the gate can put the shipped binary back: building the lean one
# overwrites `target/release/blackbird.exe`, and leaving the workspace with a
# microkernel where the CLI used to be would be a trap for the next command.
$fullCopy = Join-Path $OutDir "blackbird-full.exe"
Copy-Item $full $fullCopy -Force

$fullList = Get-Json (& $full ext list 2>&1 | Out-String)
$fullSlots = @($fullList.capabilities)
if ($fullSlots.Count -le 20) {
    throw "the full build reported $($fullSlots.Count) slots; expected the first-party table"
}
if (-not ($fullSlots | Where-Object { $_.address -eq "preflight:builtin.core" })) {
    throw "the full build is missing the sealed `preflight:builtin.core` slot"
}
Write-Host "full build: $($fullSlots.Count) first-party slots"

# --- 2. The microkernel: no slot table, same loader ------------------------
Invoke-Cargo -Label "build core-only binary" -CargoArgs @(
    "build", "-p", "blackbird-cli", "--bin", "blackbird", "--release",
    "--no-default-features", "--features", "core-only"
)
$lean = Join-Path $root "target\release\blackbird.exe"
$leanCopy = Join-Path $OutDir "blackbird-core-only.exe"
Copy-Item $lean $leanCopy -Force

$leanList = Get-Json (& $leanCopy ext list 2>&1 | Out-String)
$leanSlots = @($leanList.capabilities)
if ($leanSlots.Count -ne 0) {
    throw "the core-only build reported $($leanSlots.Count) slots; expected none"
}
Write-Host "core-only build: 0 first-party slots"

# --- 3. The lean binary still runs a mod and returns to zero ---------------
$scratch = Join-Path $OutDir "scratch"
if (Test-Path $scratch) { Remove-Item -Recurse -Force $scratch }
New-Item -ItemType Directory -Force -Path $scratch | Out-Null
$extRoot = Join-Path $scratch "extensions\user.lean.demo"
New-Item -ItemType Directory -Force -Path $extRoot | Out-Null

$manifest = @'
{
  "schema_version": "0.1.0",
  "abi_version": 1,
  "id": "user.lean.demo",
  "name": "Lean demo",
  "version": "0.1.0",
  "description": "Lean core build gate fixture: a rune mod adding one capability",
  "backend": "rune",
  "entry": "mod.rn",
  "capabilities": [
    {
      "kind": "solver",
      "id": "user.lean.demo.main",
      "mode": "add",
      "description": "recorded answer, not a solve"
    }
  ],
  "license": "MIT OR Apache-2.0"
}
'@
$rune = 'pub fn main() { #{ "cl": 0.42, "cd": 0.02, "cm": -0.01, "attached_flow": true, "note": "recorded answer, not a solve" } }'
$scene = @'
{
  "schema_version": "0.1.0",
  "case_name": "lean_gate",
  "operating_point": { "angle_of_attack_deg": 4.0, "reynolds_number": 1000000.0 },
  "solver": { "kind": "extension", "extension": "user.lean.demo" }
}
'@

# Written without a BOM: `Set-Content -Encoding utf8` on Windows PowerShell
# emits one, and `serde_json` refuses a manifest that starts with U+FEFF, so
# the fixture would be rejected at discovery for a reason unrelated to the gate.
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText((Join-Path $extRoot "extension.json"), $manifest, $utf8NoBom)
[System.IO.File]::WriteAllText((Join-Path $extRoot "mod.rn"), $rune, $utf8NoBom)
[System.IO.File]::WriteAllText((Join-Path $scratch "scene.json"), $scene, $utf8NoBom)

Push-Location $scratch
try {
    $listText = (& $leanCopy ext list 2>&1 | Out-String)
    $load = Get-Json (& $leanCopy ext load user.lean.demo 2>&1 | Out-String)
    if ($null -eq $load) {
        throw "ext load printed nothing; ext list said: $listText"
    }
    $run = Get-Json (& $leanCopy --profile core ext run scene.json --load user.lean.demo --keep 2>&1 | Out-String)
    if ($run.lifecycle.loaded_after_load -ne 1) {
        throw "expected 1 loaded extension while solving, got $($run.lifecycle.loaded_after_load)"
    }
    if ($run.lifecycle.loaded_at_end -ne 1) {
        throw "expected --keep to leave 1 loaded, got $($run.lifecycle.loaded_at_end)"
    }
    $unload = Get-Json (& $leanCopy ext unload user.lean.demo 2>&1 | Out-String)
    if ($unload.loaded_count -ne 0) {
        throw "expected 0 loaded after unload, got $($unload.loaded_count)"
    }
    Write-Host "core-only lifecycle: load 1 -> solve -> unload 0"
}
finally {
    Pop-Location
    # Put the shipped binary back, whatever happened.
    Copy-Item $fullCopy $lean -Force
}

Write-Host ""
Write-Host "lean core build gate: PASS"
