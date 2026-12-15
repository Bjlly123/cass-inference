<#
.SYNOPSIS
  Package an existing Windows HIP build of this source tree into a versioned, portable ZIP.

.DESCRIPTION
  SPDX-License-Identifier: MIT

  Takes the output of scripts\build-hip-windows.ps1 (it does not build anything) and writes
  cie-<version>-windows-x64-hip-<gpu>.zip (+ .sha256) containing:
    bin\                 llama-server, llama-cli, llama-bench and the DLLs built from this tree
    LICENSE, THIRD_PARTY_NOTICES.md, licenses\   (the vendored third-party license texts are collected there)
    README-BINARY.md     quick start for a user of the ZIP
    BUILD-INFO.json      source commit and tree, build flags from CMakeCache.txt, ROCm / compiler versions, external DLL imports
    SHA256SUMS.txt       SHA-256 of every other file in the ZIP
    check-deps.ps1       no-GPU dependency check (explains missing runtime DLLs instead of error 0xC0000135)
    docs\cie\, CIE-PATCHES.md
    tools\cie\           copied from the source tree when it exists (the CIE launcher); this script does not write it
    ui\                  only with -UiDir (a built web UI; see README-BINARY.md)

  Safety rules, enforced:
    * Only files that match the CIE binary allow-list (llama-*, ggml*, llama.dll, mtmd.dll; no test programs) are taken from bin\.
    * No AMD, ROCm/HIP or Microsoft runtime DLL is ever put in the ZIP: a deny-list on the file name, the Authenticode
      signer and the version-info company refuses the package. The only way past it is -AllowRuntime <name> together
      with -RedistEvidence <path of the written permission>, and then the script says so loudly in BUILD-INFO.json.
    * The build must come from -Source (CMakeCache CMAKE_HOME_DIRECTORY), the binaries must match BUILD-SHA256SUMS.txt
      when the build script wrote it, and the source tree must be a clean git checkout (or -SourceCommit declared).
    * No private path leaks: every binary and text file is scanned for the build directory, the source directory and the
      user's profile path; the package is refused when one is found unless -AllowPathLeaks (for dry tests only).

.PARAMETER BuildDir
  CMake build directory (default <Source>\build-hip).
.PARAMETER Source
  Source tree root (default: parent of this script).
.PARAMETER OutDir
  Where the ZIP is written (default <BuildDir>\package).
.PARAMETER Version
  Version string for file name and BUILD-INFO (default: exact git tag without a leading v, else 0.0.0-g<short commit>).
.PARAMETER SourceCommit / SourceTree
  Declare the commit / tree when -Source is not a git checkout (an extracted archive). Recorded as "declared".
.PARAMETER UiDir
  A built web UI folder (must contain index.html). Copied to ui\ and served with: llama-server --public-path ui
.PARAMETER AllowRuntime / RedistEvidence
  See above. Do not use without a written redistribution permission.
.PARAMETER AllowDirty, AllowPathLeaks, AllowSourceMismatch, AllowReusedBuildDir
  Dry-test escapes. Each one used (and -AllowRuntime) is written to BUILD-INFO.json under "overrides", and a package with any
  override is named <name>-DRYRUN-NOT-FOR-RELEASE.zip. AllowReusedBuildDir lifts the rule that the build directory was empty
  when the build started (TOOLCHAIN.txt "build dir state: fresh"). AllowSourceMismatch also lifts the check
  below that the commit being packaged is the commit the binaries were built from.
  Build binding: the build script records the source commit in <BuildDir>\TOOLCHAIN.txt ("source:") each time it runs.
  The packager refuses (BUILD_COMMIT_MISMATCH) when that commit is not the commit being packaged, when the build was made
  from a tree with uncommitted changes, or when the build recorded no commit. BUILD-INFO.json records both commits.
  Limit: this trusts TOOLCHAIN.txt; a build made by hand with cmake/ninja instead of the build script has none and is refused.
#>
[CmdletBinding()]
param(
    [string]$BuildDir = '',
    [string]$Source = '',
    [string]$OutDir = '',
    [string]$Version = '',
    [string]$SourceCommit = '',
    [string]$SourceTree = '',
    [string]$UiDir = '',
    [string[]]$AllowRuntime = @(),
    [string]$RedistEvidence = '',
    [switch]$AllowDirty,
    [switch]$AllowPathLeaks,
    [switch]$AllowSourceMismatch,
    [switch]$AllowReusedBuildDir
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0
function Fail([string]$code, [string]$msg) { Write-Error "${code}: $msg"; exit 1 }
$utf8 = New-Object System.Text.UTF8Encoding($false)
function Write-LfFile([string]$path, [string]$text) { [System.IO.File]::WriteAllText($path, (($text -replace "`r`n", "`n").TrimEnd("`n") + "`n"), $utf8) }
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Source) { $Source = Join-Path $scriptDir '..' }
if (-not (Test-Path -LiteralPath $Source)) { Fail 'MISSING_SOURCE' "source directory not found: $Source" }
$Source = (Resolve-Path -LiteralPath $Source).Path.TrimEnd('\')
if (-not $BuildDir) { $BuildDir = Join-Path $Source 'build-hip' }
if (-not (Test-Path -LiteralPath $BuildDir)) { Fail 'MISSING_BUILD' "build directory not found: $BuildDir (run scripts\build-hip-windows.ps1 first)" }
$BuildDir = (Resolve-Path -LiteralPath $BuildDir).Path.TrimEnd('\')
$binDir = Join-Path $BuildDir 'bin'
if (-not (Test-Path -LiteralPath $binDir)) { Fail 'MISSING_BUILD' "no bin\ in $BuildDir" }
if (-not $OutDir) { $OutDir = Join-Path $BuildDir 'package' }
$overrides = New-Object System.Collections.ArrayList

# ---- CMake cache --------------------------------------------------------------------------------------------------
$cache = @{}
$cachePath = Join-Path $BuildDir 'CMakeCache.txt'
if (-not (Test-Path -LiteralPath $cachePath)) { Fail 'MISSING_BUILD' "no CMakeCache.txt in $BuildDir" }
foreach ($l in [System.IO.File]::ReadAllLines($cachePath)) { if ($l -match '^([A-Za-z0-9_\-\.\+/]+)(:[A-Z]+)?=(.*)$') { $cache[$Matches[1]] = $Matches[3] } }
function Get-Cache([string]$k) { if ($cache.ContainsKey($k)) { return $cache[$k] } else { return '' } }
$cmakeHome = (Get-Cache 'CMAKE_HOME_DIRECTORY') -replace '/', '\'
if ($cmakeHome -and ($cmakeHome.TrimEnd('\') -ne $Source)) {
    if ($AllowSourceMismatch) { $null = $overrides.Add('AllowSourceMismatch') }
    else { Fail 'SOURCE_MISMATCH' "the build was configured from '$cmakeHome' but -Source is '$Source'. Pass the tree the build came from, or -AllowSourceMismatch for a dry test." }
}
if ((Get-Cache 'GGML_HIP') -ne 'ON') { Fail 'NOT_HIP' 'GGML_HIP is not ON in this build; this script packages the Windows HIP build only.' }

# ---- source identity -------------------------------------------------------------------------------------------------
$commit = ''; $tree = ''; $dirty = $false; $srcKind = 'declared'; $describe = ''; $commitTime = ''
if ((Test-Path -LiteralPath (Join-Path $Source '.git')) -and (Get-Command git -ErrorAction SilentlyContinue)) {
    $ErrorActionPreference = 'Continue'
    $commit = [string](& git -C $Source rev-parse HEAD 2>$null)
    $tree = [string](& git -C $Source rev-parse 'HEAD^{tree}' 2>$null)
    $dirty = [bool](& git -C $Source status --porcelain --untracked-files=no 2>$null)
    $describe = [string](& git -C $Source describe --tags --exact-match 2>$null)
    $commitTime = [string](& git -C $Source show -s --format=%cI HEAD 2>$null)
    $ErrorActionPreference = 'Stop'
    if ($commit) { $srcKind = 'git' }
}
if ($srcKind -ne 'git') {
    if (-not $SourceCommit) { Fail 'NO_SOURCE_ID' '-Source is not a git checkout: declare -SourceCommit (and -SourceTree).' }
    $commit = $SourceCommit; $tree = $SourceTree
} else {
    if ($SourceCommit -and ($SourceCommit -ne $commit)) { Fail 'SOURCE_ID_CONFLICT' "-SourceCommit $SourceCommit differs from git HEAD $commit" }
    if ($dirty) { if ($AllowDirty) { $null = $overrides.Add('AllowDirty') } else { Fail 'DIRTY_TREE' 'the source tree has uncommitted changes to tracked files; commit them or pass -AllowDirty for a dry test.' } }
}
if (-not $Version) {
    if ($describe) { $Version = $describe -replace '^v', '' } else { $Version = '0.0.0-g' + $commit.Substring(0, [Math]::Min(9, $commit.Length)) }
}
$Version = $Version -replace '^v', ''
if ($Version -notmatch '^[A-Za-z0-9][A-Za-z0-9._+-]*$') { Fail 'BAD_VERSION' "version '$Version' has characters that do not belong in a file name" }
$gpu = ((Get-Cache 'GPU_TARGETS') -replace '[;\s]+', '-').Trim('-')
if (-not $gpu) { $gpu = ((Get-Cache 'AMDGPU_TARGETS') -replace '[;\s]+', '-').Trim('-') }
if (-not $gpu) { Fail 'NO_GPU_TARGET' 'GPU_TARGETS / AMDGPU_TARGETS not found in CMakeCache.txt' }
$pkgName = "cie-$Version-windows-x64-hip-$gpu"
$stampTime = $null
if ($commitTime) { try { $stampTime = [DateTimeOffset]::Parse($commitTime) } catch {} }
if (-not $stampTime) { $stampTime = [DateTimeOffset](Get-Item -LiteralPath $cachePath).LastWriteTimeUtc }
if ($stampTime.Year -lt 1980) { $stampTime = [DateTimeOffset]'1980-01-01T00:00:00Z' }

# ---- choose the binaries ----------------------------------------------------------------------------------------------
$allow = '^(llama-[A-Za-z0-9_\-]+|ggml[A-Za-z0-9_\-]*|llama|mtmd)\.(exe|dll)$'
$deny  = '(?i)^(amdhip64.*|hipblas.*|rocblas.*|hiprtc.*|rocsolver.*|rocsparse.*|rocfft.*|rocrand.*|hipfft.*|hipsparse.*|hipsolver.*|hipcub.*|amd_comgr.*|amdocl.*|libomp.*|libiomp.*|vcruntime.*|msvcp.*|msvcr.*|vcomp.*|concrt.*|ucrtbase.*|vccorlib.*|mfc.*|api-ms-.*|ext-ms-.*|d3dcompiler.*|opencl.*|.*rocm.*|.*tensile.*)\.dll$'
$denyCompany = '(?i)(advanced micro devices|\bAMD\b|microsoft|llvm)'
$wantExe = @('llama-server.exe', 'llama-cli.exe', 'llama-bench.exe')
$selected = New-Object System.Collections.ArrayList; $skipped = New-Object System.Collections.ArrayList
foreach ($f in (Get-ChildItem -LiteralPath $binDir -File | Sort-Object Name)) {
    if ($f.Extension -notin '.exe', '.dll') { $null = $skipped.Add("$($f.Name) (not an exe or dll)"); continue }
    if ($f.Name -match '^test-') { $null = $skipped.Add("$($f.Name) (test program)"); continue }
    if ($f.Name -notmatch $allow) { $null = $skipped.Add("$($f.Name) (not on the CIE binary allow-list)"); continue }
    $null = $selected.Add($f)
}
# The LLVM project's OpenMP runtime (Apache-2.0 WITH LLVM-exception) is the one runtime DLL that may be bundled, and only the
# exact file that upstream llama.cpp pins (LLVM 22.1.8 x64 release, see scripts\build-hip-windows.ps1 -LlvmOpenMP), with its license.
$llvmOmpDllSha = '1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40'
$llvmOmpLicSha = 'fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4'
$bundledOmp = $null; $bundledOmpLicense = $null
$ompDll = Join-Path $binDir 'libomp.dll'
if (Test-Path -LiteralPath $ompDll) {
    $h = (Get-FileHash -LiteralPath $ompDll -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($h -ne $llvmOmpDllSha) { Fail 'RUNTIME_DLL_REFUSED' "bin\libomp.dll has SHA-256 $h; only the pinned LLVM 22.1.8 libomp.dll ($llvmOmpDllSha) may be bundled." }
    $lic = Join-Path $binDir 'LLVM-OpenMP-LICENSE.TXT'
    if (-not (Test-Path -LiteralPath $lic)) { Fail 'MISSING_LICENSE' 'bin\libomp.dll is present but bin\LLVM-OpenMP-LICENSE.TXT is not; rebuild with -LlvmOpenMP.' }
    if ((Get-FileHash -LiteralPath $lic -Algorithm SHA256).Hash.ToLowerInvariant() -ne $llvmOmpLicSha) { Fail 'MISSING_LICENSE' 'bin\LLVM-OpenMP-LICENSE.TXT is not the LLVM 22.1.8 openmp/LICENSE.TXT' }
    $bundledOmp = Get-Item -LiteralPath $ompDll; $bundledOmpLicense = $lic
    $null = $skipped.Remove(($skipped | Where-Object { $_ -like 'libomp.dll *' } | Select-Object -First 1))
}
foreach ($w in $wantExe) { if (-not ($selected | Where-Object { $_.Name -eq $w })) { Fail 'MISSING_BINARY' "$w not found in $binDir" } }
if (-not ($selected | Where-Object { $_.Name -like 'ggml-hip*.dll' })) { Fail 'MISSING_BINARY' 'ggml-hip.dll not found: this is not a HIP build' }

# ---- refuse runtime DLLs of AMD / Microsoft -----------------------------------------------------------------------------
$runtimeAllowed = @($AllowRuntime | ForEach-Object { $_ -split '[,;\s]+' } | Where-Object { $_ } | ForEach-Object { $_.ToLowerInvariant() })
if ($runtimeAllowed.Count -gt 0) {
    if (-not $RedistEvidence -or -not (Test-Path -LiteralPath $RedistEvidence)) { Fail 'NO_REDIST_EVIDENCE' '-AllowRuntime needs -RedistEvidence pointing at the written permission (a file that exists).' }
    Write-Warning "RUNTIME DLLS ALLOWED BY OVERRIDE: $($runtimeAllowed -join ', ') (evidence: $RedistEvidence)"
    $null = $overrides.Add("AllowRuntime:$($runtimeAllowed -join '+')")
}
foreach ($f in $selected) {
    $n = $f.Name.ToLowerInvariant()
    $bad = @()
    if ($f.Name -match $deny) { $bad += 'name matches the AMD/ROCm/Microsoft runtime deny-list' }
    $sig = Get-AuthenticodeSignature -LiteralPath $f.FullName -ErrorAction SilentlyContinue
    if ($sig -and $sig.SignerCertificate -and ($sig.SignerCertificate.Subject -match $denyCompany)) { $bad += "signed by $($sig.SignerCertificate.Subject)" }
    $vi = $f.VersionInfo
    if ($vi -and $vi.CompanyName -and ($vi.CompanyName -match $denyCompany)) { $bad += "version info company '$($vi.CompanyName)'" }
    if ($bad.Count -gt 0 -and ($runtimeAllowed -notcontains $n)) { Fail 'RUNTIME_DLL_REFUSED' "$($f.Name): $($bad -join '; '). AMD, ROCm and Microsoft runtime files are not redistributed by this package; they stay user-installed prerequisites." }
}

# ---- built from this tree: match the build script's checksums -----------------------------------------------------------
$sumFile = Join-Path $BuildDir 'BUILD-SHA256SUMS.txt'
$buildSums = @{}
if (Test-Path -LiteralPath $sumFile) {
    foreach ($l in [System.IO.File]::ReadAllLines($sumFile)) { if ($l -match '^([0-9a-f]{64})\s+(.+)$') { $buildSums[$Matches[2].Trim()] = $Matches[1] } }
    foreach ($f in $selected) {
        $h = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        if (-not $buildSums.ContainsKey($f.Name)) { Fail 'NOT_FROM_BUILD' "$($f.Name) is not listed in BUILD-SHA256SUMS.txt: it was not produced by the build script run." }
        if ($buildSums[$f.Name] -ne $h) { Fail 'CHANGED_AFTER_BUILD' "$($f.Name) differs from BUILD-SHA256SUMS.txt (changed after the build)." }
    }
    if ($bundledOmp -and $buildSums['libomp.dll'] -ne $llvmOmpDllSha) { Fail 'NOT_FROM_BUILD' 'libomp.dll is not recorded in BUILD-SHA256SUMS.txt with the pinned hash.' }
} elseif ($AllowSourceMismatch) { $null = $overrides.Add('AllowSourceMismatch:no-build-sums'); Write-Warning 'BUILD-SHA256SUMS.txt not found: cannot prove the binaries are unchanged since the build (override recorded).' }
else { Fail 'NOT_FROM_BUILD' 'BUILD-SHA256SUMS.txt not found in the build directory: the binaries cannot be bound to the build. Build with scripts\build-hip-windows.ps1, or pass -AllowSourceMismatch for a dry test.' }

# ---- private-path scan of the binaries ----------------------------------------------------------------------------------
function Get-LeakNeedles {
    $n = New-Object System.Collections.ArrayList
    foreach ($p in @($BuildDir, $Source, $env:USERPROFILE, (Split-Path -Parent $BuildDir))) {
        if ($p -and $p.Length -gt 6) { $null = $n.Add($p); $null = $n.Add($p.Replace('\', '/')) }
    }
    if ($env:USERNAME -and $env:USERNAME.Length -ge 4) { $null = $n.Add("Users\$($env:USERNAME)"); $null = $n.Add("Users/$($env:USERNAME)") }
    return @($n | Select-Object -Unique)
}
function Find-Leaks([byte[]]$bytes, [string[]]$needles) {
    $hits = New-Object System.Collections.ArrayList
    $a = [System.Text.Encoding]::GetEncoding(28591).GetString($bytes)
    foreach ($n in $needles) { if ($a.IndexOf($n, [StringComparison]::OrdinalIgnoreCase) -ge 0) { $null = $hits.Add($n) } }
    $a = $null
    $u = [System.Text.Encoding]::Unicode.GetString($bytes)
    foreach ($n in $needles) { if ($u.IndexOf($n, [StringComparison]::OrdinalIgnoreCase) -ge 0) { $null = $hits.Add("$n (UTF-16)") } }
    return @($hits | Select-Object -Unique)
}
$needles = Get-LeakNeedles
$leaks = New-Object System.Collections.ArrayList
foreach ($f in $selected) {
    $hits = @(Find-Leaks ([System.IO.File]::ReadAllBytes($f.FullName)) $needles)
    if ($hits.Count -gt 0) { $null = $leaks.Add("$($f.Name): $($hits -join ' | ')") }
}
if ($leaks.Count -gt 0) {
    if ($AllowPathLeaks) { $null = $overrides.Add('AllowPathLeaks'); Write-Warning "private paths are embedded in the binaries (dry test only):`n  $($leaks -join "`n  ")" }
    else { Fail 'PATH_LEAK' "the binaries contain build or user paths (compiler __FILE__ strings): $($leaks -join ' ;; '). Rebuild with scripts\build-hip-windows.ps1 (it maps the source path out with -ffile-prefix-map), or use -AllowPathLeaks for a dry test only." }
}

# ---- stage ---------------------------------------------------------------------------------------------------------------
$stageRoot = Join-Path $OutDir 'stage'
$stage = Join-Path $stageRoot $pkgName
if (Test-Path -LiteralPath $stageRoot) { Remove-Item -LiteralPath $stageRoot -Recurse -Force }
New-Item -ItemType Directory -Force -Path (Join-Path $stage 'bin') | Out-Null
foreach ($f in $selected) { Copy-Item -LiteralPath $f.FullName -Destination (Join-Path $stage "bin\$($f.Name)") }
if ($bundledOmp) {
    Copy-Item -LiteralPath $bundledOmp.FullName -Destination (Join-Path $stage 'bin\libomp.dll')
    New-Item -ItemType Directory -Force -Path (Join-Path $stage 'licenses') | Out-Null
    Copy-Item -LiteralPath $bundledOmpLicense -Destination (Join-Path $stage 'licenses\LLVM-OpenMP-LICENSE.TXT')
}

function Copy-Required([string]$rel, [string]$dest = '') {
    $p = Join-Path $Source $rel
    if (-not (Test-Path -LiteralPath $p)) { Fail 'MISSING_DOC' "$rel not found in $Source" }
    $d = if ($dest) { $dest } else { $rel }
    $t = Join-Path $stage $d; New-Item -ItemType Directory -Force -Path (Split-Path -Parent $t) | Out-Null
    Copy-Item -LiteralPath $p -Destination $t
}
Copy-Required 'LICENSE'
Copy-Required 'THIRD_PARTY_NOTICES.md'
if (Test-Path -LiteralPath (Join-Path $Source 'CIE-PATCHES.md')) { Copy-Required 'CIE-PATCHES.md' }
if (Test-Path -LiteralPath (Join-Path $Source 'licenses')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $stage 'licenses') | Out-Null
    Copy-Item -Path (Join-Path $Source 'licenses\*') -Destination (Join-Path $stage 'licenses') -Recurse
}
# the license texts of the vendored code that is compiled into the binaries
$vend = Join-Path $Source 'vendor'
if (Test-Path -LiteralPath $vend) {
    foreach ($lf in (Get-ChildItem -LiteralPath $vend -Recurse -File | Where-Object { $_.Name -match '^(LICENSE|LICENCE|COPYING)(\..*)?$' })) {
        $relv = $lf.FullName.Substring($vend.Length).TrimStart('\') -replace '\\', '-'
        $t = Join-Path $stage "licenses\vendor-$relv"; New-Item -ItemType Directory -Force -Path (Split-Path -Parent $t) | Out-Null
        Copy-Item -LiteralPath $lf.FullName -Destination $t
    }
}
if (Test-Path -LiteralPath (Join-Path $Source 'docs\cie')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $stage 'docs\cie') | Out-Null
    Copy-Item -Path (Join-Path $Source 'docs\cie\*.md') -Destination (Join-Path $stage 'docs\cie')
}
Copy-Item -LiteralPath (Join-Path $scriptDir 'cie-check-deps.ps1') -Destination (Join-Path $stage 'check-deps.ps1')
$cieSlot = 'absent'
$cieSrc = Join-Path $Source 'tools\cie'
if (Test-Path -LiteralPath (Join-Path $cieSrc 'cie.ps1')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $stage 'tools\cie') | Out-Null
    Copy-Item -Path (Join-Path $cieSrc '*') -Destination (Join-Path $stage 'tools\cie') -Recurse
    $cieSlot = 'tools\cie\cie.ps1 (copied from the source tree)'
}
$uiNote = 'not included (llama-server answers GET / with a JSON 404)'
if ($UiDir) {
    if (-not (Test-Path -LiteralPath (Join-Path $UiDir 'index.html'))) { Fail 'BAD_UI' "-UiDir $UiDir has no index.html" }
    New-Item -ItemType Directory -Force -Path (Join-Path $stage 'ui') | Out-Null
    Copy-Item -Path (Join-Path $UiDir '*') -Destination (Join-Path $stage 'ui') -Recurse
    $uiNote = 'included in ui\ (start the server with --public-path ui)'
}

# ---- external imports of what is staged (PE import tables; nothing is executed) --------------------------------------------
$impJson = & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $stage 'check-deps.ps1') -Dir (Join-Path $stage 'bin') -Json | Out-String
$imp = $impJson | ConvertFrom-Json
$local = @{}; foreach ($f in $selected) { $local[$f.Name.ToLowerInvariant()] = 1 }
if ($bundledOmp) { $local['libomp.dll'] = 1 }
$external = @{}
foreach ($p in $imp.PSObject.Properties) {
    foreach ($raw in @($p.Value)) {
        $delay = ([string]$raw).StartsWith('delay:'); $n = ([string]$raw) -replace '^delay:', ''
        $k = $n.ToLowerInvariant()
        if ($k -match '^(api|ext)-ms-' -or $local.ContainsKey($k)) { continue }
        if (-not $external.ContainsKey($k)) { $external[$k] = @{ name = $n; importedBy = (New-Object System.Collections.ArrayList); delay = $delay } }
        if ($external[$k].importedBy -notcontains $p.Name) { $null = $external[$k].importedBy.Add($p.Name) }
    }
}
$kindOf = { param($k)
    if ($k -match '^(amdhip64|hipblas|rocblas|hipblaslt|amd_comgr|hiprtc)') { 'AMD runtime or HIP SDK library (user-installed prerequisite, not in this package)' }
    elseif ($k -match '^(vcruntime|msvcp|libomp|vcomp|concrt)') { 'C++/OpenMP runtime (Microsoft Visual C++ Redistributable, user-installed prerequisite, not in this package)' }
    else { 'Windows system DLL' } }
if ($external.ContainsKey('libomp.dll')) { Fail 'MISSING_RUNTIME' 'the programs import libomp.dll but the build has no pinned LLVM libomp.dll to bundle; rebuild with -LlvmOpenMP.' }
if ($bundledOmp -and ($external.Keys | Where-Object { $_ -match '^libomp140' })) { Fail 'OPENMP_WRONG_RUNTIME' 'libomp.dll is bundled but a program still imports Microsoft libomp140; rebuild.' }
$extList = @($external.Keys | Sort-Object | ForEach-Object { [ordered]@{ dll = $external[$_].name; kind = (& $kindOf $_); delayLoaded = $external[$_].delay; importedBy = @($external[$_].importedBy) } })

# ---- toolchain facts (from the build script's TOOLCHAIN.txt; no paths) ------------------------------------------------------
$tc = @{}
$tcFile = Join-Path $BuildDir 'TOOLCHAIN.txt'
if (Test-Path -LiteralPath $tcFile) { foreach ($l in [System.IO.File]::ReadAllLines($tcFile)) { if ($l -match '^([^:]+):\s+(.*)$') { $tc[$Matches[1].Trim()] = $Matches[2].Trim() } } }
function Get-Tc([string]$k) { if ($tc.ContainsKey($k)) { return $tc[$k] } else { return '' } }
# the commit the binaries were built from, as the build script recorded it, must be the commit that is packaged
$buildSrc = Get-Tc 'source'
$buildCommit = ''; $buildDirty = $false
if ($buildSrc -match '^([0-9a-f]{40})(\s|$)') { $buildCommit = $Matches[1]; $buildDirty = ($buildSrc -match 'uncommitted') }
if (-not $buildCommit) {
    if ($AllowSourceMismatch) { $null = $overrides.Add('AllowSourceMismatch:no-build-commit') }
    else { Fail 'BUILD_COMMIT_UNKNOWN' "TOOLCHAIN.txt in the build directory records no source commit ('$buildSrc'); rebuild with scripts\build-hip-windows.ps1 from a git checkout." }
} elseif ($buildCommit -ne $commit) {
    if ($AllowSourceMismatch) { $null = $overrides.Add("AllowSourceMismatch:build=$buildCommit") }
    else { Fail 'BUILD_COMMIT_MISMATCH' "the binaries were built from commit $buildCommit but the source tree being packaged is at $commit. Package the commit that was built, or rebuild." }
} elseif ($buildDirty) {
    if ($AllowDirty) { $null = $overrides.Add('AllowDirty:build') }
    else { Fail 'BUILD_FROM_DIRTY_TREE' "the build of commit $buildCommit was made from a tree with uncommitted changes, so the binaries are not that commit." }
}
# every binary must come from this build: the build directory must have been empty when the build started
if ((Get-Tc 'build dir state') -notmatch '^fresh') {
    if ($AllowReusedBuildDir) { $null = $overrides.Add('AllowReusedBuildDir') }
    else { Fail 'BUILD_DIR_REUSED' "TOOLCHAIN.txt does not record a fresh build directory ('$(Get-Tc 'build dir state')'): a reused directory can hold binaries no CIE target produced. Build the release into a new, empty directory, or pass -AllowReusedBuildDir for a dry test." }
}
$rocmRoot = (Get-Cache 'CMAKE_CXX_COMPILER') -replace '/', '\'
$rocmVer = ''
if ($rocmRoot) { $rr = Split-Path -Parent (Split-Path -Parent $rocmRoot); if ($rr) { $rocmVer = Split-Path -Leaf $rr } }
if ($rocmVer -notmatch '^\d+(\.\d+)+$') {
    $hv = if ($rocmRoot) { Join-Path (Split-Path -Parent $rocmRoot) '.hipVersion' } else { '' }
    if ($hv -and (Test-Path -LiteralPath $hv)) { $rocmVer = ((Get-Content -LiteralPath $hv | Where-Object { $_ -match '^HIP_VERSION_(MAJOR|MINOR|PATCH)=' }) -replace '^HIP_VERSION_\w+=', '') -join '.' } else { $rocmVer = 'unknown' }
}
$clangVer = Get-Tc 'hip clang++'
if (-not $clangVer -and $rocmRoot -and (Test-Path -LiteralPath $rocmRoot)) { $clangVer = [string](& $rocmRoot --version 2>$null | Select-Object -First 1) }
$vsName = ((Get-Tc 'visual studio') -replace '\s*\([A-Za-z]:\\.*\)\s*$', '')
$flags = [ordered]@{}
foreach ($k in 'GGML_HIP', 'GPU_TARGETS', 'GGML_HIP_GRAPHS', 'GGML_HIP_NO_VMM', 'GGML_NATIVE', 'GGML_OPENMP', 'GGML_BACKEND_DL', 'BUILD_SHARED_LIBS', 'CMAKE_BUILD_TYPE', 'LLAMA_BUILD_SERVER', 'LLAMA_BUILD_UI', 'LLAMA_USE_PREBUILT_UI', 'LLAMA_OPENSSL') { $flags[$k] = (Get-Cache $k) }
$binInfo = @($selected | ForEach-Object { [ordered]@{ file = "bin/$($_.Name)"; bytes = $_.Length } })
$info = [ordered]@{
    package   = [ordered]@{ name = $pkgName; version = $Version; createdUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'); tool = 'scripts/cie-package-windows.ps1' }
    source    = [ordered]@{ commit = $commit; tree = $tree; identity = $srcKind; cleanTree = (-not $dirty) }
    build     = [ordered]@{ builtFromCommit = $buildCommit; builtFromCleanTree = (-not $buildDirty); commitBoundToPackage = ($buildCommit -eq $commit); flags = $flags; buildDate = (Get-Tc 'date'); builtTargets = (Get-Tc 'built targets'); cpuCodePortable = ((Get-Cache 'GGML_NATIVE') -eq 'OFF') }
    toolchain = [ordered]@{ rocm = $rocmVer; hipClang = $clangVer; msvc = (Get-Tc 'msvc cl'); visualStudio = $vsName; cmake = (Get-Tc 'cmake'); ninja = (Get-Tc 'ninja') }
    binaries  = $binInfo
    externalImports = $extList
    runtimeFilesIncluded = @($runtimeAllowed)
    bundledThirdParty = @($(if ($bundledOmp) { [ordered]@{ file = 'bin/libomp.dll'; component = 'LLVM OpenMP runtime 22.1.8 (official LLVM-22.1.8-win64.exe release, the file upstream llama.cpp pins)'; sha256 = $llvmOmpDllSha; license = 'Apache-2.0 WITH LLVM-exception, licenses/LLVM-OpenMP-LICENSE.TXT' } }))
    notIncluded = 'No AMD, ROCm/HIP or Microsoft runtime DLLs. They are prerequisites installed by the user; see README-BINARY.md.'
    web_ui    = $uiNote
    cie_launcher = $cieSlot
    skippedFromBin = @($skipped)
    overrides = @($overrides)
}
Write-LfFile (Join-Path $stage 'BUILD-INFO.json') ($info | ConvertTo-Json -Depth 8)

# ---- README-BINARY.md --------------------------------------------------------------------------------------------------------
$openmpOn = ((Get-Cache 'GGML_OPENMP') -ne 'OFF')
$ompKind = if (-not $openmpOn) { 'off' } elseif ($bundledOmp) { 'llvm' } else { 'msvc' }
$libompNote = switch ($ompKind) {
    'msvc' { "`n   The programs also import libomp140.x86_64.dll (Microsoft's OpenMP runtime). Microsoft does not allow it to be shipped separately, so it is not in this ZIP; it is present on many PCs that have Visual C++ runtimes. check-deps.ps1 (step 2) tells you if yours lacks it." }
    'llvm' { "`n   The OpenMP runtime is included: bin\libomp.dll is the LLVM project's own runtime (LLVM 22.1.8, Apache-2.0 WITH LLVM-exception, licenses\LLVM-OpenMP-LICENSE.TXT), the same file upstream llama.cpp ships. Nothing to install for it." }
    default { '' } }
$openmpLimit = switch ($ompKind) {
    'msvc' { '- This build uses OpenMP (libomp140.x86_64.dll, see step 1).' }
    'llvm' { "- This build uses OpenMP with the bundled LLVM runtime (bin\libomp.dll). It is linked from code compiled by the HIP SDK's clang 20 against the LLVM 22.1.8 runtime; upstream llama.cpp pairs that runtime with clang 22. See docs\cie\OPENMP.md for what was measured." }
    default { @"
- OpenMP is OFF in this build (GGML_OPENMP=OFF), so that no Microsoft OpenMP runtime has to be installed. CPU work uses the engine's own thread pool. In single runs on one machine (one model, 64 generated tokens, n=1) the build with OpenMP off was within about 0-5 % of an OpenMP build when the process had no CPU affinity restriction, and 5-10 % slower at --moe-cache-cpu-share 0 under an 8-core mask. These are not guarantees.
- Restricted CPU affinity with --moe-cache-cpu-share 1.0 collapses. When the process is limited to a subset of the CPUs (for example by a job object, by "start /affinity", or by a launcher that sets a mask) AND --moe-cache-cpu-share is 1.0, decoding fell to about 0.6-1.4 tokens/s in the same single runs, versus tens of tokens/s without the mask. Cause: not established; the thread pool and restricted process affinity do not work well together. Do not restrict the CPU affinity of the server when you use --moe-cache-cpu-share above 0. With the default share 0 and no restriction, it was fine.
"@ } }
$readme = @"
# Cassiopeia Inference Engine (CIE) $Version - Windows x64, AMD HIP ($gpu)

Portable build of CIE (llama.cpp plus a few opt-in patches; see CIE-PATCHES.md). Experimental software, no warranty (MIT License, see LICENSE).
This ZIP contains CIE's own compiled programs$(if ($bundledOmp) { ' and the LLVM OpenMP runtime (bin\libomp.dll)' }). It does NOT contain the AMD driver or HIP runtime, the AMD HIP SDK libraries, or the Microsoft Visual C++ runtime. You install those yourself (step 1).
Not signed: Windows SmartScreen or your antivirus may warn about an unsigned download. Check the files against SHA256SUMS.txt (step 2).

Built for: $gpu only (for example Radeon RX 6800 / 6800 XT / 6900 XT / 6950 XT are gfx1030). Other AMD GPUs are not covered by this ZIP; build from source for them.

## 0. Where to put it
Extract the whole ZIP to a folder of your own, for example C:\Users\<you>\CIE or a folder under Documents. CIE trusts its installation: it enforces the model, GPU and no-router settings you choose, but it does not defend against another local account that can replace its files or the HIP SDK. Do not run it from a folder that other accounts can change.

## 1. Prerequisites (install once)
1. A current AMD Radeon (Adrenalin) driver. It provides amdhip64_6.dll.
2. The AMD HIP SDK for Windows 6.4.2 (https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html), installed in its default folder. It provides hipblas.dll and the rocBLAS libraries. This build was made and tested with the HIP SDK 6.4.2 in C:\Program Files\AMD\ROCm\$rocmVer (HIP 6.4.50101; installer package identity in docs\cie\ENVIRONMENT.md).
   RDNA2 cards (gfx1030, for example RX 6800 XT): do not install the newest HIP SDK blindly. AMD's own system-requirements pages list gfx1030 as supported by HIP SDK 6.4.2 and as unsupported by HIP SDK 7.2. Stay on a 6.4 SDK.
3. The Microsoft Visual C++ Redistributable 2015-2022 (x64), the latest: https://aka.ms/vs/17/release/vc_redist.x64.exe
$libompNote

## 2. Check the package, without a GPU or a model
    powershell -NoProfile -ExecutionPolicy Bypass -File .\check-deps.ps1
It lists every DLL the programs import and says which one is missing and where it comes from, instead of Windows error 0xC0000135.
It also looks in the HIP SDK folder (HIP_PATH, or C:\Program Files\AMD\ROCm). If it still reports hipblas.dll missing after you installed the SDK, set HIP_PATH to the SDK folder and open a new shell. Verify file integrity:
    Get-Content .\SHA256SUMS.txt | ForEach-Object { `$h,`$f = `$_ -split '\s+\*?',2; if ((Get-FileHash `$f -Algorithm SHA256).Hash -ne `$h) { "MISMATCH `$f" } }

## 3. Start the server directly (without the launcher, the SDK bin folder must be on PATH)
    `$env:PATH = "C:\Program Files\AMD\ROCm\$rocmVer\bin;`$env:PATH"
    .\bin\llama-server.exe -m C:\models\model.gguf -ngl 99 -c 8192 --host 127.0.0.1 --port 8080
Then, from another shell:
    curl.exe http://127.0.0.1:8080/health
    curl.exe http://127.0.0.1:8080/completion -H "Content-Type: application/json" -d "{\"prompt\":\"Hello\",\"n_predict\":16}"
Stop the server with Ctrl+C. `llama-cli.exe` and `llama-bench.exe` take the same model arguments. For a mixture-of-experts model on a card that cannot hold it, see docs\cie\moe-cache-resize.md (expert cache, `--moe-cache-mib`, `--endpoint-moe-cache`).
Keep the server on 127.0.0.1 unless you set an API key (`--api-key`).

## 4. Web UI
Web UI: $uiNote.

## 5. CIE launcher
CIE launcher (doctor / run / auto): $cieSlot.
If tools\cie\cie.ps1 is in this ZIP, it can start the server on one GPU (llama-server --standalone), size the expert cache from a measured GPU-memory sample and resize it (experimental, see docs\cie\auto-config.md if present). It finds the HIP SDK itself (HIP_PATH or the default folder; no PATH change needed), and doctor prints the folders run will use:
    powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\cie\cie.ps1 doctor -Server .\bin\llama-server.exe
    powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\cie\cie.ps1 run -Server .\bin\llama-server.exe -Model C:\models\model.gguf -VramBudgetMiB 12288 -Auto

## 6. Known limitations (read before you rely on this build)
$openmpLimit
- AMD only, one GPU family: built for $gpu with AMD HIP SDK $rocmVer. The HIP SDK (hipblas.dll, rocBLAS) and the Radeon driver are prerequisites that this ZIP does not contain (step 1); Windows stops the program at start-up if hipblas.dll is not on PATH (check-deps.ps1 shows it first). A different SDK version is not covered.
- No web UI: opening http://127.0.0.1:8080/ in a browser returns a JSON 404. The server API (/health, /completion, /v1/..., /moe-cache) is unchanged and is the supported way to use this build.
- --moe-cache-cpu-share is experimental: it is off by default (0). It computes part of the expert-cache misses on the CPU. It has been measured on one machine and one model only, it grows host memory use with the number of distinct prompts, and it interacts badly with a restricted CPU affinity (above).
- The runtime expert-cache resize (POST /moe-cache, needs --endpoint-moe-cache and a token) and the launcher tools\cie\cie.ps1 are experimental. The VRAM budget that the launcher uses is a sampled measurement, not an enforced limit.
- Not signed, no installer, nothing is installed system-wide. Not tested on another Windows version or on another machine than the build machine.
- Trusted installation: no protection against another local account that can change the package folder or the HIP SDK. GPU selection is not a security boundary.
- cie.ps1 run -AllDevices (split over every GPU) was not tested on hardware.

## What is in this ZIP
bin\ (programs and DLLs$(if ($bundledOmp) { ', including the LLVM OpenMP runtime libomp.dll' })), LICENSE, THIRD_PARTY_NOTICES.md, licenses\ (license texts of the third-party code compiled in or bundled), BUILD-INFO.json (source commit and tree, build flags, toolchain versions, external DLL imports), SHA256SUMS.txt, check-deps.ps1, docs\cie\.
Source: this build was made from commit $commit (tree $tree) of the CIE source, which is MIT licensed and public.
"@
Write-LfFile (Join-Path $stage 'README-BINARY.md') $readme

# ---- verify what was staged (the bytes that go into the ZIP, not the source copies) ---------------------------------------------
# every program and DLL anywhere in the package (also under ui\) must be one of the selected CIE binaries in bin\, or the pinned
# bin\libomp.dll; staged binaries must still match the build's checksums; the bundled runtime and its license must still be the pinned files
$stagedNames = @{}; foreach ($f in $selected) { $stagedNames["bin\$($f.Name)".ToLowerInvariant()] = 1 }
if ($bundledOmp) { $stagedNames['bin\libomp.dll'] = 1 }
foreach ($f in (Get-ChildItem -LiteralPath $stage -Recurse -File | Where-Object { $_.Extension -in '.exe', '.dll', '.sys', '.ocx', '.cpl', '.scr', '.com' })) {
    $rel = $f.FullName.Substring($stage.Length).TrimStart('\')
    if (-not $stagedNames.ContainsKey($rel.ToLowerInvariant())) { Fail 'RUNTIME_DLL_REFUSED' "$rel is a program or DLL that is not one of the CIE binaries selected from bin\ (for example from -UiDir or licenses\); refused." }
    $h = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $n = $f.Name
    if ($n -eq 'libomp.dll') { if ($h -ne $llvmOmpDllSha) { Fail 'CHANGED_AFTER_BUILD' "staged bin\libomp.dll has SHA-256 $h, not the pinned $llvmOmpDllSha" } }
    elseif ($buildSums.Count -gt 0 -and $buildSums[$n] -ne $h) { Fail 'CHANGED_AFTER_BUILD' "staged $rel differs from BUILD-SHA256SUMS.txt (changed while packaging)" }
}
if ($bundledOmp) {
    $stLic = Join-Path $stage 'licenses\LLVM-OpenMP-LICENSE.TXT'
    if (-not (Test-Path -LiteralPath $stLic) -or (Get-FileHash -LiteralPath $stLic -Algorithm SHA256).Hash.ToLowerInvariant() -ne $llvmOmpLicSha) { Fail 'MISSING_LICENSE' 'the staged licenses\LLVM-OpenMP-LICENSE.TXT is missing or is not the LLVM 22.1.8 openmp/LICENSE.TXT (a file of the same name in the source licenses\ folder would replace it)' }
}

# ---- scan the text files, then SHA256SUMS ---------------------------------------------------------------------------------------
$textLeaks = New-Object System.Collections.ArrayList
foreach ($t in (Get-ChildItem -LiteralPath $stage -Recurse -File | Where-Object { $_.Extension -in '.md', '.json', '.ps1', '.txt', '.html', '.js', '.css', '' -and $_.Directory.Name -ne 'bin' })) {
    $c = [System.IO.File]::ReadAllText($t.FullName)
    foreach ($n in $needles) { if ($c.IndexOf($n, [StringComparison]::OrdinalIgnoreCase) -ge 0) { $null = $textLeaks.Add("$($t.Name): $n") } }
}
if ($textLeaks.Count -gt 0) { if ($AllowPathLeaks) { $null = $overrides.Add('AllowPathLeaks:text'); Write-Warning "private path in text files: $($textLeaks -join '; ')" } else { Fail 'PATH_LEAK_TEXT' "private path in a packaged text file: $($textLeaks -join '; ')" } }
# an override found after BUILD-INFO.json was written goes into it too, so the manifest lists every override the package used
if (@($info.overrides).Count -ne $overrides.Count) { $info.overrides = @($overrides); Write-LfFile (Join-Path $stage 'BUILD-INFO.json') ($info | ConvertTo-Json -Depth 8) }

$files = @(Get-ChildItem -LiteralPath $stage -Recurse -File | Sort-Object { $_.FullName.Substring($stage.Length).Replace('\', '/') })
$sumLines = foreach ($f in $files) {
    $rel = $f.FullName.Substring($stage.Length).TrimStart('\').Replace('\', '/')
    "$((Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()) *$rel"
}
Write-LfFile (Join-Path $stage 'SHA256SUMS.txt') ($sumLines -join "`n")

# ---- ZIP (forward-slash names, sorted, fixed timestamps) -----------------------------------------------------------------------
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
# a package made with any override is not a release package: its file name says so
$zipName = $(if ($overrides.Count -gt 0) { "$pkgName-DRYRUN-NOT-FOR-RELEASE.zip" } else { "$pkgName.zip" })
$finalZip = Join-Path $OutDir $zipName
foreach ($old in $finalZip, "$finalZip.sha256") { if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Force } }
# written under a temporary name unique to this run, held open (no sharing) from verification to the move, and moved to the
# release name only after it has been verified
$zipPath = Join-Path $OutDir (".$pkgName." + [guid]::NewGuid().ToString('N') + '.partial')
$all = @(Get-ChildItem -LiteralPath $stage -Recurse -File | Sort-Object { $_.FullName.Substring($stage.Length).Replace('\', '/') })
$fs = [System.IO.File]::Open($zipPath, [System.IO.FileMode]::CreateNew)
try {
    $za = New-Object System.IO.Compression.ZipArchive($fs, [System.IO.Compression.ZipArchiveMode]::Create)
    foreach ($f in $all) {
        $rel = $pkgName + '/' + $f.FullName.Substring($stage.Length).TrimStart('\').Replace('\', '/')
        $e = $za.CreateEntry($rel, [System.IO.Compression.CompressionLevel]::Optimal)
        $e.LastWriteTime = $stampTime
        $es = $e.Open(); $is = [System.IO.File]::OpenRead($f.FullName)
        try { $is.CopyTo($es) } finally { $is.Dispose(); $es.Dispose() }
    }
    $za.Dispose()
} finally { $fs.Dispose() }
$zipHash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()

# ---- verify the ZIP: every entry against SHA256SUMS, no stray names ---------------------------------------------------------------
$zr = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
try {
    $bad = 0; $names = @()
    foreach ($e in $zr.Entries) {
        $names += $e.FullName
        if ($e.FullName -match '\\' -or $e.FullName -notlike "$pkgName/*") { Write-Warning "bad entry name $($e.FullName)"; $bad++ }
    }
    $sumsEntry = $zr.GetEntry("$pkgName/SHA256SUMS.txt")
    $sr = New-Object System.IO.StreamReader($sumsEntry.Open()); $sumsText = $sr.ReadToEnd(); $sr.Dispose()
    $sha = [System.Security.Cryptography.SHA256]::Create()
    foreach ($l in ($sumsText -split "`n" | Where-Object { $_ })) {
        $h, $rel = $l -split ' \*', 2
        $en = $zr.GetEntry("$pkgName/$rel")
        if (-not $en) { Write-Warning "listed but missing in zip: $rel"; $bad++; continue }
        $s = $en.Open(); $got = [BitConverter]::ToString($sha.ComputeHash($s)).Replace('-', '').ToLowerInvariant(); $s.Dispose()
        if ($got -ne $h) { Write-Warning "hash mismatch in zip: $rel"; $bad++ }
        # the bytes in the ZIP against the references that do not come from this run: the pins and the build's own checksums
        if ($rel -eq 'bin/libomp.dll' -and $got -ne $llvmOmpDllSha) { Write-Warning "bin/libomp.dll in the zip is not the pinned LLVM runtime"; $bad++ }
        if ($rel -eq 'licenses/LLVM-OpenMP-LICENSE.TXT' -and $got -ne $llvmOmpLicSha) { Write-Warning "the LLVM OpenMP license in the zip is not the pinned text"; $bad++ }
        if ($rel -like 'bin/*' -and $rel -ne 'bin/libomp.dll' -and $buildSums.Count -gt 0) { $bn = $rel.Substring(4); if ($buildSums.ContainsKey($bn) -and $buildSums[$bn] -ne $got) { Write-Warning "$rel in the zip differs from BUILD-SHA256SUMS.txt"; $bad++ } }
    }
    # every entry whose content is a Windows executable image (MZ header), whatever its name, must be an allowed bin entry
    $allowedPe = @{}; foreach ($k in $stagedNames.Keys) { $allowedPe[($k -replace '\\', '/')] = 1 }
    foreach ($e in $zr.Entries) {
        $r = $e.FullName.Substring($pkgName.Length + 1)
        if ($e.Length -lt 2) { continue }
        $s = $e.Open(); $b0 = $s.ReadByte(); $b1 = $s.ReadByte(); $s.Dispose()
        if ($b0 -eq 0x4D -and $b1 -eq 0x5A -and -not $allowedPe.ContainsKey($r.ToLowerInvariant())) { Write-Warning "$r is a Windows executable image but not an allowed CIE binary"; $bad++ }
    }
    if ($bundledOmp -and -not $zr.GetEntry("$pkgName/licenses/LLVM-OpenMP-LICENSE.TXT")) { Write-Warning 'the LLVM OpenMP license is missing from the zip'; $bad++ }
    $listed = @($sumsText -split "`n" | Where-Object { $_ } | ForEach-Object { ($_ -split ' \*', 2)[1] })
    foreach ($n in $names) { $r = $n.Substring($pkgName.Length + 1); if ($r -ne 'SHA256SUMS.txt' -and $listed -notcontains $r) { Write-Warning "in zip but not in SHA256SUMS: $r"; $bad++ } }
} finally { $zr.Dispose() }
if ($bad -gt 0) { Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue; Fail 'ZIP_VERIFY' "$bad problems verifying the ZIP; it was deleted" }
# hash once more through a handle that denies writers, and move the file while that handle is still open (a rename is allowed
# with FileShare.Delete), so the bytes that get the release name are the bytes that were hashed
$lock = [System.IO.File]::Open($zipPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, ([System.IO.FileShare]::Read -bor [System.IO.FileShare]::Delete))
try {
    $again = [BitConverter]::ToString([System.Security.Cryptography.SHA256]::Create().ComputeHash($lock)).Replace('-', '').ToLowerInvariant()
    if ($again -ne $zipHash) { throw 'the ZIP changed while it was verified' }
    [System.IO.File]::Move($zipPath, $finalZip)
} catch { $lock.Dispose(); Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue; Fail 'ZIP_VERIFY' "$($_.Exception.Message); the ZIP was deleted" }
$lock.Dispose()
# the file now under the release name is hashed again through a handle that denies writers and deletion, and the checksum file
# is written while that handle is open: the .sha256 always describes the bytes that carry the release name at that moment
$final = [System.IO.File]::Open($finalZip, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
try {
    $atFinal = [BitConverter]::ToString([System.Security.Cryptography.SHA256]::Create().ComputeHash($final)).Replace('-', '').ToLowerInvariant()
    if ($atFinal -ne $zipHash) { throw 'the file under the release name is not the verified ZIP' }
    $zipPath = $finalZip
    Write-LfFile "$zipPath.sha256" "$zipHash *$zipName"
} catch { $final.Dispose(); Remove-Item -LiteralPath $finalZip -Force -ErrorAction SilentlyContinue; Fail 'ZIP_VERIFY' "$($_.Exception.Message); it was deleted" }
$final.Dispose()
Remove-Item -LiteralPath $stageRoot -Recurse -Force

Write-Host "PACKAGE_OK $zipPath"
Write-Host "  sha256 $zipHash"
Write-Host ("  files {0}, size {1:N1} MiB, version {2}, source {3} ({4}), overrides: {5}" -f $all.Count, ((Get-Item -LiteralPath $zipPath).Length / 1MB), $Version, $commit, $srcKind, $(if ($overrides.Count) { $overrides -join ',' } else { 'none' }))
if ($skipped.Count -gt 0) { Write-Host "  skipped from bin: $($skipped -join '; ')" }
