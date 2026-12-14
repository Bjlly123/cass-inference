<#
.SYNOPSIS
  Fresh-user walkthrough of a CIE Windows package, without a GPU and without a model.

.DESCRIPTION
  SPDX-License-Identifier: MIT

  1. Verifies the ZIP against its .sha256 file.
  2. Extracts it into a new temporary directory.
  3. Verifies every extracted file against SHA256SUMS.txt.
  4. Runs the package's check-deps.ps1 in a child shell whose PATH has no AMD/ROCm directory (a fresh user's PC before the
     SDK is on PATH) and shows the result: a plain "MISSING hipblas.dll ..." message.
  5. ONLY when step 4 reports a missing DLL (so the loader cannot get as far as the GPU), starts llama-server.exe --version
     once in that same stripped environment and prints its exit code (0xC0000135 = -1073741515 is what a user without the
     check would see). When nothing is missing the program is NOT started.
  6. Prints the exact commands a user runs next. Nothing here starts a server, touches a GPU or loads a model.

.PARAMETER Zip
  The package ZIP.
.PARAMETER Keep
  Keep the temporary directory (default: removed at the end).
#>
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Zip, [switch]$Keep)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0
if (-not (Test-Path -LiteralPath $Zip)) { Write-Error "ZIP not found: $Zip"; exit 1 }
$Zip = (Resolve-Path -LiteralPath $Zip).Path
$failures = 0
function Step([string]$t) { Write-Host ''; Write-Host "== $t" }
function Check([bool]$ok, [string]$msg) { if ($ok) { Write-Host "   PASS  $msg" } else { Write-Host "   FAIL  $msg"; $script:failures++ } }

Step '1. ZIP checksum'
$shaFile = "$Zip.sha256"
if (Test-Path -LiteralPath $shaFile) {
    $want = ((Get-Content -LiteralPath $shaFile -Raw) -split '\s+')[0].ToLowerInvariant()
    $got = (Get-FileHash -LiteralPath $Zip -Algorithm SHA256).Hash.ToLowerInvariant()
    Check ($want -eq $got) "SHA-256 of the ZIP matches $([IO.Path]::GetFileName($shaFile)) ($got)"
} else { Write-Host '   (no .sha256 file next to the ZIP; skipped)' }

Step '2. Extract to a new temporary directory'
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("cie-walkthrough-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $tmp | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::ExtractToDirectory($Zip, $tmp)
$root = @(Get-ChildItem -LiteralPath $tmp -Directory)
Check ($root.Count -eq 1) "ZIP has one top-level folder: $($root | ForEach-Object { $_.Name })"
$pkg = $root[0].FullName
Write-Host "   extracted to $pkg"

Step '3. Every file against SHA256SUMS.txt'
$bad = 0; $n = 0
foreach ($l in [IO.File]::ReadAllLines((Join-Path $pkg 'SHA256SUMS.txt'))) {
    if ($l -match '^([0-9a-f]{64}) \*(.+)$') {
        $n++; $p = Join-Path $pkg ($Matches[2] -replace '/', '\')
        if (-not (Test-Path -LiteralPath $p) -or ((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Matches[1])) { $bad++; Write-Host "   mismatch: $($Matches[2])" }
    }
}
Check ($bad -eq 0 -and $n -gt 0) "$n files verified"
foreach ($need in 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'README-BINARY.md', 'BUILD-INFO.json', 'SHA256SUMS.txt', 'check-deps.ps1', 'bin\llama-server.exe', 'bin\llama-cli.exe', 'bin\llama-bench.exe') {
    Check (Test-Path -LiteralPath (Join-Path $pkg $need)) "present: $need"
}
Check (Test-Path -LiteralPath (Join-Path $pkg 'licenses')) 'present: licenses\'
$runtime = @(Get-ChildItem -LiteralPath $pkg -Recurse -File | Where-Object { $_.Name -match '(?i)^(amdhip64|hipblas|rocblas|amd_comgr|hiprtc|libomp|vcruntime|msvcp|vcomp|concrt)' })
Check ($runtime.Count -eq 0) "no AMD / Microsoft runtime DLL inside the package$(if ($runtime.Count) { ': ' + ($runtime.Name -join ', ') })"

Step '4. Dependency check from a shell WITHOUT the ROCm / AMD HIP SDK directory on PATH'
$cleanPath = (($env:PATH -split ';' | Where-Object { $_ -and $_ -notmatch '(?i)\\AMD\\|rocm|\\hip\b|hip_path' }) -join ';')
Write-Host "   PATH directories removed: $((($env:PATH -split ';' | Where-Object { $_ -and $_ -match '(?i)\\AMD\\|rocm|\\hip\b|hip_path' }) -join '; ')) $(if (-not ($env:PATH -match '(?i)\\AMD\\|rocm')) { '(none were on PATH)' })"
$out = & powershell -NoProfile -ExecutionPolicy Bypass -Command "`$env:PATH = '$($cleanPath -replace "'", "''")'; `$env:HIP_PATH = ''; & '$pkg\check-deps.ps1' -Dir '$pkg\bin' -Quiet; exit `$LASTEXITCODE" 2>&1
$rc = $LASTEXITCODE
$out | ForEach-Object { Write-Host "   | $_" }
$missing = ($out -join "`n") -match 'MISSING'
if ($rc -eq 2 -and $missing) {
    Check $true 'check-deps reports the missing DLL(s) by name, with where to get them (exit code 2)'
    Check (($out -join "`n") -match '0xC0000135') 'the message names the Windows error the user would otherwise get (0xC0000135)'
    Step '5. What the user would see WITHOUT the check (the program fails in the loader, before any GPU or model code)'
    if (($out -join "`n") -match 'delay-loaded') { Write-Host '   Step 5 skipped on purpose: a missing DLL is only delay-loaded, so the program could start and initialise the GPU.' }
    else {
        # every missing DLL is a load-time import: the Windows loader stops before any program code runs (no GPU, no model)
        $code = & powershell -NoProfile -ExecutionPolicy Bypass -Command "`$env:PATH = '$($cleanPath -replace "'", "''")'; `$pr = Start-Process -FilePath '$pkg\bin\llama-server.exe' -ArgumentList '--version' -PassThru -Wait -WindowStyle Hidden; `$pr.ExitCode"
        Write-Host "   llama-server.exe --version exit code: $code (0xC0000135 as a signed 32-bit number is -1073741515)"
        Check ([string]$code -eq '-1073741515') 'the loader failure code is the expected one (so this PC really lacked the DLL)'
    }
} elseif ($rc -eq 0) {
    Write-Host '   check-deps found every DLL on this PC even without the ROCm directory on PATH (the SDK DLLs are reachable some other way).'
    Write-Host '   Step 5 skipped on purpose: starting the program now could initialise the GPU.'
} else { Check $false "check-deps exited with $rc" }

Step '6. Commands a user runs next (GPU steps are for a machine and time that is free)'
@'
   # once, after installing: AMD Adrenalin driver, AMD HIP SDK, Visual C++ Redistributable (x64)
   $env:PATH = "C:\Program Files\AMD\ROCm\6.4\bin;$env:PATH"
   powershell -NoProfile -ExecutionPolicy Bypass -File .\check-deps.ps1 -ExtraPath "C:\Program Files\AMD\ROCm\6.4\bin"
   # start (GPU): pick a model, a free port
   .\bin\llama-server.exe -m C:\models\model.gguf -ngl 99 -c 8192 --host 127.0.0.1 --port 8080
   # in another shell
   curl.exe http://127.0.0.1:8080/health
   curl.exe http://127.0.0.1:8080/completion -H "Content-Type: application/json" -d "{\"prompt\":\"Hello\",\"n_predict\":16}"
   # stop: Ctrl+C in the server shell
'@ | Write-Host

if (-not $Keep) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue } else { Write-Host "kept: $tmp" }
Write-Host ''
if ($failures -eq 0) { Write-Host 'WALKTHROUGH: all checks passed'; exit 0 } else { Write-Host "WALKTHROUGH: $failures check(s) FAILED"; exit 1 }
