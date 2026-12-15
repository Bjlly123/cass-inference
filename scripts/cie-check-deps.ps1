<#
.SYNOPSIS
  Check that the DLLs a CIE binary needs can be found, without starting a GPU or loading any model.

.DESCRIPTION
  SPDX-License-Identifier: MIT

  Reads the import tables of every .exe and .dll in -Dir (plain PE parsing; nothing is executed or loaded),
  and looks each imported DLL up: the program directory, the system directory, the HIP SDK bin folder that
  tools\cie\cie.ps1 run gives the server (HIP_PATH\bin, else the newest C:\Program Files\AMD\ROCm\<version>\bin
  holding hipblas.dll), then the directories on PATH (used when the programs are started directly). Missing DLLs are reported with a plain explanation, instead of the
  Windows loader error 0xC0000135 ("The code execution cannot proceed because X.dll was not found").

  Exit code: 0 = everything found, 2 = something missing, 1 = bad arguments.

  Runtime DLLs CIE does not ship (AMD HIP runtime, MSVC runtime) are explained by name.

.PARAMETER Dir
  Directory with the binaries. Default: the directory of this script, or its bin\ subfolder if that exists.

.PARAMETER ExtraPath
  Extra directories to search, as if they were on PATH (for example 'C:\Program Files\AMD\ROCm\6.4\bin').

.PARAMETER IgnoreInstalledSdk
  Check as a PC without the HIP SDK would: HIP_PATH and C:\Program Files\AMD\ROCm are not searched (packaging tests).

.PARAMETER Quiet
  Print only the problems and the verdict.

.PARAMETER Json
  Print the raw import table of every binary as JSON (file -> imported DLL names, delay-loaded ones prefixed 'delay:') and exit 0. Used by the packaging script.
#>
[CmdletBinding()]
param([string]$Dir = '', [string[]]$ExtraPath = @(), [switch]$IgnoreInstalledSdk, [switch]$Quiet, [switch]$Json)

$ErrorActionPreference = 'Stop'
if (-not $Dir) {
    $here = Split-Path -Parent $MyInvocation.MyCommand.Path
    $Dir = if (Test-Path -LiteralPath (Join-Path $here 'bin')) { Join-Path $here 'bin' } else { $here }
}
if (-not (Test-Path -LiteralPath $Dir)) { Write-Error "directory not found: $Dir"; exit 1 }
$Dir = (Resolve-Path -LiteralPath $Dir).Path.TrimEnd('\')

Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
public static class CiePe {
    static uint U32(byte[] b, int o) { return BitConverter.ToUInt32(b, o); }
    static ushort U16(byte[] b, int o) { return BitConverter.ToUInt16(b, o); }
    // returns import DLL names; delay-load imports are prefixed with "delay:"
    public static string[] Imports(string path) {
        byte[] b = File.ReadAllBytes(path);
        var res = new List<string>();
        if (b.Length < 0x40 || b[0] != 'M' || b[1] != 'Z') return res.ToArray();
        int pe = (int)U32(b, 0x3c);
        if (pe < 0 || pe + 24 > b.Length || U32(b, pe) != 0x00004550) return res.ToArray();
        int nsec = U16(b, pe + 6);
        int optSize = U16(b, pe + 20);
        int opt = pe + 24;
        ushort magic = U16(b, opt);
        int ddOff = opt + (magic == 0x20b ? 112 : 96);
        int secOff = opt + optSize;
        Func<uint, int> r2o = rva => {
            for (int i = 0; i < nsec; i++) {
                int s = secOff + 40 * i;
                uint va = U32(b, s + 12), vs = U32(b, s + 8), rs = U32(b, s + 16), rp = U32(b, s + 20);
                uint span = Math.Max(vs, rs);
                if (rva >= va && rva < va + span) return (int)(rp + (rva - va));
            }
            return -1;
        };
        Func<uint, string> str = rva => {
            int o = r2o(rva); if (o < 0) return null;
            int e = o; while (e < b.Length && b[e] != 0) e++;
            return Encoding.ASCII.GetString(b, o, e - o);
        };
        uint impRva = U32(b, ddOff + 8 * 1);
        if (impRva != 0) {
            int o = r2o(impRva);
            while (o >= 0 && o + 20 <= b.Length) {
                uint nameRva = U32(b, o + 12);
                if (nameRva == 0) break;
                string n = str(nameRva); if (n != null) res.Add(n);
                o += 20;
            }
        }
        uint dlyRva = U32(b, ddOff + 8 * 13);
        if (dlyRva != 0) {
            int o = r2o(dlyRva);
            while (o >= 0 && o + 32 <= b.Length) {
                uint attrs = U32(b, o), nameRva = U32(b, o + 4);
                if (nameRva == 0) break;
                string n = str(nameRva); if (n != null) res.Add("delay:" + n);
                o += 32;
            }
        }
        return res.ToArray();
    }
}
'@

if ($Json) {
    $all = [ordered]@{}
    foreach ($f in (Get-ChildItem -LiteralPath $Dir -File | Where-Object { $_.Extension -in '.exe', '.dll' } | Sort-Object Name)) { $all[$f.Name] = @([CiePe]::Imports($f.FullName)) }
    $all | ConvertTo-Json -Depth 4
    exit 0
}

# what to tell the user for DLLs this package does not ship
$explain = [ordered]@{
    '^amdhip64(_\d+)?\.dll$'     = 'AMD HIP runtime. Installed with the AMD Adrenalin graphics driver or the AMD HIP SDK for Windows. CIE does not ship it. Install the AMD HIP SDK 6.4.2 for Windows (https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html), or a current Adrenalin driver. tools\cie\cie.ps1 run looks in HIP_PATH\bin and C:\Program Files\AMD\ROCm\<version>\bin; running the programs directly also searches PATH.'
    '^(hipblas|rocblas|hipblaslt|rocsolver|rocsparse)\.dll$' = 'AMD HIP SDK math library. Not shipped by CIE; install the AMD HIP SDK 6.4.2 for Windows (default C:\Program Files\AMD\ROCm\6.4). tools\cie\cie.ps1 run finds it there or through HIP_PATH; to run the programs directly, put its bin directory on PATH.'
    '^amd_comgr.*\.dll$'          = 'AMD code-object manager, part of the AMD HIP SDK. Not shipped by CIE; install the AMD HIP SDK (see hipblas.dll above).'
    '^(vcruntime140|vcruntime140_1|msvcp140|msvcp140_1|msvcp140_2|concrt140|vcomp140)\.dll$' = 'Microsoft Visual C++ runtime. Not shipped by CIE; install the "Microsoft Visual C++ Redistributable for Visual Studio 2015-2022 (x64)" from https://aka.ms/vs/17/release/vc_redist.x64.exe'
    '^libomp\.dll$' = 'LLVM OpenMP runtime (the LLVM project build that CIE packages bundle in bin\\, next to the programs). If it is missing, the ZIP is incomplete: extract the whole ZIP again and check it against SHA256SUMS.txt.'
    '^libomp[\w.]*\.dll$' = 'LLVM OpenMP runtime (Microsoft build, libomp140.x86_64.dll) that this build was linked against. Microsoft does not allow redistributing it separately, so CIE cannot ship it, and it is not certain that the Visual C++ Redistributable installs it. Install the latest Visual C++ Redistributable (x64) first and run this check again; if it is still missing, use a CIE build made with OpenMP off (see README-BINARY.md).'
}

function Test-ApiSet([string]$n) { return ($n -match '^(api|ext)-ms-') }
$sysDirs = @([Environment]::SystemDirectory, $env:windir) | Where-Object { $_ }
$pathDirs = @($env:PATH -split ';' | Where-Object { $_ }) + @($ExtraPath)
# tools\cie\cie.ps1 run does not pass PATH on: it gives the server HIP_PATH\bin or the newest C:\Program Files\AMD\ROCm\<version>\bin
# (the first holding hipblas.dll). Say so when an SDK DLL was found only on PATH / -ExtraPath, so this check and run do not disagree silently.
$runHip = ''
if (-not $IgnoreInstalledSdk) {
foreach ($b in @($(if ($env:HIP_PATH) { Join-Path $env:HIP_PATH 'bin' })) + @(Get-ChildItem -Path 'C:\Program Files\AMD\ROCm' -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName 'bin' })) {
    if ($b -and -not $b.Contains(';') -and (Test-Path -LiteralPath (Join-Path $b 'hipblas.dll'))) { $runHip = $b; break }
}
}
$localNames = @{}
Get-ChildItem -LiteralPath $Dir -File | ForEach-Object { $localNames[$_.Name.ToLowerInvariant()] = $_.FullName }

$files = @(Get-ChildItem -LiteralPath $Dir -File | Where-Object { $_.Extension -in '.exe', '.dll' } | Sort-Object Name)
$missing = [ordered]@{}   # dll name -> list of importers
$found = [ordered]@{}     # dll name -> where
foreach ($f in $files) {
    $imps = @()
    try { $imps = [CiePe]::Imports($f.FullName) } catch { Write-Warning "cannot read imports of $($f.Name): $($_.Exception.Message)"; continue }
    foreach ($raw in $imps) {
        $delay = $raw.StartsWith('delay:'); $n = if ($delay) { $raw.Substring(6) } else { $raw }
        $key = $n.ToLowerInvariant()
        if (Test-ApiSet $n) { continue }
        $where = $null
        if ($localNames.ContainsKey($key)) { $where = "package ($Dir)" }
        if (-not $where) { foreach ($d in $sysDirs) { if (Test-Path -LiteralPath (Join-Path $d $n)) { $where = $d; break } } }
        if (-not $where -and $runHip -and (Test-Path -LiteralPath (Join-Path $runHip $n))) { $where = "HIP SDK (used by cie.ps1 run): $runHip" }
        if (-not $where) { foreach ($d in $pathDirs) { try { if (Test-Path -LiteralPath (Join-Path $d $n)) { $where = "PATH: $d"; break } } catch {} } }
        if ($where) { if (-not $found.Contains($key)) { $found[$key] = $where } }
        else {
            if (-not $missing.Contains($key)) { $missing[$key] = @{ name = $n; by = New-Object System.Collections.ArrayList; delay = $delay } }
            $null = $missing[$key].by.Add($f.Name)
        }
    }
}

if (-not $Quiet) {
    Write-Host "CIE dependency check: $($files.Count) binaries in $Dir"
    foreach ($k in $found.Keys) { Write-Host ("  found    {0,-28} {1}" -f $k, $found[$k]) }
}
$sdkOnPath = @($found.Keys | Where-Object { $_ -match '^(hipblas|rocblas|amd_comgr)' -and $found[$_] -like 'PATH: *' })
if ($sdkOnPath.Count -gt 0) {
    Write-Host ("  NOT FOUND FOR cie.ps1 run  {0}: found only on PATH ({1}). Starting the programs directly from this shell works, but tools\cie\cie.ps1 run does not use PATH." -f ($sdkOnPath -join ', '), $found[$sdkOnPath[0]])
    Write-Host 'RESULT: cie.ps1 run WOULD NOT FIND THE HIP SDK. Set HIP_PATH to the SDK folder that holds bin\hipblas.dll (or install the SDK in its default folder), open a new shell, then run this check again.'
    exit 2
} elseif (-not $Quiet -and $runHip) { Write-Host "  cie.ps1 run will use the HIP SDK DLLs in $runHip" }
if ($missing.Count -eq 0) { Write-Host 'RESULT: OK, every imported DLL was found.'; exit 0 }
foreach ($k in $missing.Keys) {
    $m = $missing[$k]
    $why = $null; foreach ($rx in $explain.Keys) { if ($m.name -imatch $rx) { $why = $explain[$rx]; break } }
    Write-Host ("  MISSING  {0}  (needed by {1}{2})" -f $m.name, (($m.by | Select-Object -Unique) -join ', '), $(if ($m.delay) { '; delay-loaded, so it is needed only when the feature that uses it runs' } else { '' }))
    if ($why) { Write-Host "           $why" } else { Write-Host '           Not a known CIE prerequisite; check that the package is complete and was extracted whole.' }
}
Write-Host 'RESULT: MISSING DLLS. Windows would stop at start-up with error 0xC0000135 ("the code execution cannot proceed because ... was not found"). Fix the items above, then run this check again.'
exit 2
