<#
.SYNOPSIS
    Runs Cargo with the MSVC (VS 18 Community) environment loaded and all MinGW
    C/C++ compiler environment variables cleared so MSVC's linker is never fed
    GNU objects.
#>
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CargoArgs
)

if (-not (Get-Command link.exe -ErrorAction SilentlyContinue)) {
    $vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
    if (Test-Path $vcvars) {
        $envLines = cmd /c "`"$vcvars`" >nul 2>&1 && set"
        foreach ($line in $envLines) {
            if ($line -match '^([^=]+)=(.*)$') {
                Set-Item -Path "Env:$($matches[1])" -Value $matches[2]
            }
        }
    }
}

$varsToClear = @(
    'CC',
    'CXX',
    'CC_x86_64-pc-windows-msvc',
    'CXX_x86_64-pc-windows-msvc',
    'TARGET_CC',
    'TARGET_CXX',
    'HOST_CC',
    'HOST_CXX'
)

foreach ($v in $varsToClear) {
    Remove-Item -Path "Env:$v" -ErrorAction SilentlyContinue
}

& cargo @CargoArgs
exit $LASTEXITCODE
