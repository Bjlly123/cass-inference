<#
.SYNOPSIS
  Build llama.cpp (this fork) for Windows with the AMD HIP backend.

.DESCRIPTION
  SPDX-License-Identifier: MIT

  Configures and builds this source tree with CMake + Ninja, using the clang
  and clang++ shipped with the AMD HIP SDK for Windows and the MSVC runtime and
  headers from Visual Studio (or the Visual Studio Build Tools).

  Requirements (not installed or modified by this script):
    * AMD HIP SDK for Windows (ROCm 6.4 is the tested version).
    * Visual Studio 2022 or Visual Studio Build Tools with the "Desktop
      development with C++" workload (provides vcvars64.bat, cmake and ninja).
    * Git is optional; it is only used to record the source commit.

  The script changes only the environment of its own process (the Visual Studio
  developer environment and the ROCm bin directory are added to PATH for this
  process only). It does not touch system or user environment variables, the
  driver, or the SDK.

  Outputs, written into -BuildDir:
    TOOLCHAIN.txt          tool versions, source commit (or 'archive'), options
    CONFIGURE-COMMAND.txt  a record of the cmake configure arguments (joined without quoting)
    configure.log          cmake configure output
    build.log              build output
    BUILD-SHA256SUMS.txt   SHA-256 of every .exe and .dll in <BuildDir>\bin

  By default the binaries are portable (no -march=native for the CPU code).
  Pass -Native to optimise the CPU code for the machine doing the build.

.PARAMETER PrebuiltUi
  Let CMake use upstream's prebuilt web UI asset (downloaded unpinned from Hugging Face) when available. Off by default: the server is then built
  without the bundled web UI and is used through its HTTP API.

.PARAMETER Source
  Root of the source tree (the directory with the top-level CMakeLists.txt).
  Default: the parent directory of this script.

.PARAMETER BuildDir
  CMake build directory. Default: <Source>\build-hip.

.PARAMETER RocmPath
  AMD HIP SDK root. Default: $env:HIP_PATH if set, else
  'C:\Program Files\AMD\ROCm\6.4'.

.PARAMETER GpuTargets
  Semicolon-separated AMD GPU architectures (CMake GPU_TARGETS). Default: gfx1030.

.PARAMETER Jobs
  Parallel build jobs. Default: half the logical processors (at least 1).

.PARAMETER Native
  Build CPU code with -march=native (GGML_NATIVE=ON). Default: OFF (portable).

.PARAMETER NoOpenMP
  Build without OpenMP (GGML_OPENMP=OFF). The default OpenMP build links the Microsoft LLVM OpenMP runtime
  (libomp140.x86_64.dll), which Microsoft does not allow to be redistributed; without OpenMP the CPU code uses
  ggml's own thread pool only and the binaries do not import it.

.PARAMETER LlvmOpenMP
  Link the LLVM project's own OpenMP runtime (libomp.dll, Apache-2.0 WITH LLVM-exception) instead of Microsoft's
  libomp140.x86_64.dll. The value is a directory holding libomp.lib, libomp.dll, omp.h and LICENSE.TXT (flat or in
  lib\, bin\, include\). The files must be the ones upstream llama.cpp pins in ggml/src/CMakeLists.txt
  (GGML_OPENMP_FETCH): libomp.lib, libomp.dll and omp.h from the official LLVM-22.1.8-win64.exe release installer
  (SHA-256 16e5709785fef73c854646241c4a92c5cd574318d1b33c63330dd7721903e55c), and openmp/LICENSE.TXT at the tag
  llvmorg-22.1.8. The script checks their SHA-256 and refuses other files. It downloads nothing; see
  docs\cie\OPENMP.md for how to get them. libomp.dll and LICENSE.TXT are copied next to the programs in <BuildDir>\bin.
  Upstream's own fetch requires the compiler's major version to equal LLVM's (22); the HIP SDK 6.4 clang is 20.0.
  This route links clang-20 code against libomp 22, which keeps the __kmpc_* entry points that older compilers emit.

.PARAMETER Targets
  CMake targets to build. A requested target that does not exist in the source
  tree is skipped with a warning (for example a test target that is absent from
  an older tree); the build fails if none of the requested targets exist.

.PARAMETER ExtraDefs
  Extra -D<NAME>=<VALUE> arguments appended to the cmake configure command.

.EXAMPLE
  .\scripts\build-hip-windows.ps1

.EXAMPLE
  .\scripts\build-hip-windows.ps1 -GpuTargets 'gfx1030;gfx1100' -Jobs 8 -Native
#>
[CmdletBinding()]
param(
    [string]$Source     = '',
    [string]$BuildDir   = '',
    [string]$RocmPath   = $(if ($env:HIP_PATH) { $env:HIP_PATH } else { 'C:\Program Files\AMD\ROCm\6.4' }),
    [string]$GpuTargets = 'gfx1030',
    [int]$Jobs          = [Math]::Max(1, [int]([Environment]::ProcessorCount / 2)),
    [switch]$Native,
    [switch]$NoOpenMP,
    [switch]$PrebuiltUi,
    [string]$LlvmOpenMP = '',
    [string[]]$Targets  = @('llama-server', 'llama-cli', 'llama-bench', 'test-moe-resize'),
    [string[]]$ExtraDefs = @()
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0

# Accept both -Targets a,b (PowerShell array) and -Targets "a,b" (single string, as passed via -File).
$Targets   = @($Targets   | ForEach-Object { $_ -split '[,;\s]+' } | Where-Object { $_ })
$ExtraDefs = @($ExtraDefs | Where-Object { $_ })

function Fail([string]$code, [string]$msg) {
    Write-Error "${code}: $msg"
    exit 1
}

# ---- paths -----------------------------------------------------------------
# Windows PowerShell 5.1 does not set $PSScriptRoot inside param() defaults, so the default is resolved here
if (-not $Source) { $Source = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) '..' }
if (-not (Test-Path -LiteralPath $Source)) { Fail 'MISSING_SOURCE' "source directory not found: $Source" }
$Source = (Resolve-Path -LiteralPath $Source).Path.TrimEnd('\')
if (-not (Test-Path -LiteralPath (Join-Path $Source 'CMakeLists.txt'))) {
    Fail 'MISSING_SOURCE' "no CMakeLists.txt in $Source"
}
if (-not $BuildDir) { $BuildDir = Join-Path $Source 'build-hip' }
# a release package is made only from a build directory that was empty when this build started, so every binary in it came
# from this build (a reused directory can hold files that no CIE target produced); recorded for the packager
$buildDirFresh = (-not (Test-Path -LiteralPath $BuildDir)) -or (-not (Get-ChildItem -LiteralPath $BuildDir -Force -ErrorAction Stop | Select-Object -First 1))
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
$BuildDir = (Resolve-Path -LiteralPath $BuildDir).Path.TrimEnd('\')

$RocmPath = $RocmPath.TrimEnd('\')
$hipClang   = Join-Path $RocmPath 'bin\clang.exe'
$hipClangXX = Join-Path $RocmPath 'bin\clang++.exe'
if (-not (Test-Path -LiteralPath $hipClangXX)) {
    Fail 'MISSING_ROCM' "clang++.exe not found under $RocmPath. Install the AMD HIP SDK for Windows or pass -RocmPath."
}

# ---- Visual Studio environment (this process only) --------------------------
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) { Fail 'MISSING_VS' 'vswhere.exe not found; install Visual Studio or the Build Tools.' }
$vs = & $vswhere -latest -products '*' -property installationPath
if (-not $vs) { Fail 'MISSING_VS' 'no Visual Studio installation with C++ tools found.' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path -LiteralPath $vcvars)) { Fail 'MISSING_VS' "vcvars64.bat not found under $vs" }

cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -LiteralPath "env:$($Matches[1])" -Value $Matches[2] }
}
$env:PATH     = "$RocmPath\bin;$env:PATH"
$env:HIP_PATH = "$RocmPath\"

# ---- LLVM OpenMP (optional) ---------------------------------------------------
# SHA-256 pins: the files in the LLVM 22.1.8 x64 release installer that upstream's GGML_OPENMP_FETCH extracts, and openmp/LICENSE.TXT
$llvmOmpPins = [ordered]@{
    'libomp.lib'  = '3f8f26586db975f83db95dac80ef1a264e9c2b65dcb2ddb2d1a9318d2e01940d'
    'libomp.dll'  = '1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40'
    'omp.h'       = 'cb9ab6f531f893ed38634f071417459d147607e1cd2adae0e382dff5e98f18fd'
    'LICENSE.TXT' = 'fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4'
}
$llvmOmp = @{}
if ($LlvmOpenMP) {
    if ($NoOpenMP) { Fail 'BAD_ARGS' '-LlvmOpenMP and -NoOpenMP exclude each other' }
    $ompOverride = @($ExtraDefs | Where-Object { $_ -match '(?i)(OpenMP_|GGML_OPENMP)' })   # any element, also a split '-D' 'OpenMP_x=y'
    if ($ompOverride.Count) { Fail 'BAD_ARGS' "-ExtraDefs must not set OpenMP options together with -LlvmOpenMP: $($ompOverride -join ' ')" }
    if (-not (Test-Path -LiteralPath $LlvmOpenMP -PathType Container)) { Fail 'MISSING_OPENMP' "-LlvmOpenMP directory not found: $LlvmOpenMP" }
    $LlvmOpenMP = (Resolve-Path -LiteralPath $LlvmOpenMP).Path.TrimEnd('\')
    foreach ($name in $llvmOmpPins.Keys) {
        $found = @('', 'lib', 'bin', 'include') | ForEach-Object { Join-Path (Join-Path $LlvmOpenMP $_) $name } | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
        if (-not $found) { Fail 'MISSING_OPENMP' "$name not found in $LlvmOpenMP (or its lib, bin, include folders)" }
        $h = (Get-FileHash -LiteralPath $found -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($h -ne $llvmOmpPins[$name]) { Fail 'OPENMP_HASH_MISMATCH' "$found has SHA-256 $h, expected $($llvmOmpPins[$name]) (LLVM 22.1.8 release)" }
        $llvmOmp[$name] = $found
    }
}

foreach ($tool in 'cmake', 'ninja') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { Fail 'MISSING_TOOL' "$tool not found on PATH after loading the Visual Studio environment." }
}

# ---- toolchain record --------------------------------------------------------
$sourceId = 'archive'
if ((Test-Path -LiteralPath (Join-Path $Source '.git')) -and (Get-Command git -ErrorAction SilentlyContinue)) {
    $ErrorActionPreference = 'Continue'
    $head = & git -C $Source rev-parse HEAD 2>$null
    $dirty = & git -C $Source status --porcelain 2>$null
    $ErrorActionPreference = 'Stop'
    if ($head) { $sourceId = "$head$(if ($dirty) { ' (working tree has uncommitted changes)' })" }
}

$ErrorActionPreference = 'Continue'
$cmakeVer = (& cmake --version | Select-Object -First 1)
$ninjaVer = (& ninja --version | Select-Object -First 1)
$clangVer = (& $hipClangXX --version | Select-Object -First 1)
$clText   = (& cl.exe 2>&1 | Select-Object -First 1)
$vsVer    = (& $vswhere -latest -products '*' -property catalog_productDisplayVersion)
$vsName   = (& $vswhere -latest -products '*' -property displayName)
$ErrorActionPreference = 'Stop'

$nativeFlag = if ($Native) { 'ON' } else { 'OFF' }
# Keep the build machine's directory names out of the binaries: the compiler would otherwise embed the absolute
# source path in assertion and log strings (__FILE__). Map the source tree (and the build directory when it is
# outside it) to '.'. Skipped when -ExtraDefs already sets the compiler flags.
$prefixMaps = @("-ffile-prefix-map=$($Source.Replace('\', '/'))=.")
if (-not $BuildDir.StartsWith($Source + '\', [StringComparison]::OrdinalIgnoreCase)) { $prefixMaps += "-ffile-prefix-map=$($BuildDir.Replace('\', '/'))=.build" }
$prefixDefs = @()
if (-not ($ExtraDefs | Where-Object { $_ -match '^-DCMAKE_(C|CXX|HIP)_FLAGS=' })) {
    $prefixDefs = @("-DCMAKE_C_FLAGS=$($prefixMaps -join ' ')", "-DCMAKE_CXX_FLAGS=$($prefixMaps -join ' ')", "-DCMAKE_HIP_FLAGS=$($prefixMaps -join ' ')")
}
$ompDefs = @()
if ($LlvmOpenMP) {
    $ompInc = (Split-Path -Parent $llvmOmp['omp.h']).Replace('\', '/')
    # FindOpenMP takes these as given; the include directory puts LLVM's omp.h ahead of the MSVC one
    $ompDefs = @(
        "-DOpenMP_C_FLAGS=-fopenmp=libomp -isystem `"$ompInc`"", "-DOpenMP_CXX_FLAGS=-fopenmp=libomp -isystem `"$ompInc`"",
        '-DOpenMP_C_LIB_NAMES=libomp', '-DOpenMP_CXX_LIB_NAMES=libomp',
        "-DOpenMP_libomp_LIBRARY=$($llvmOmp['libomp.lib'].Replace('\', '/'))"
    )
}
$cfg = @(
    '-S', $Source, '-B', $BuildDir, '-G', 'Ninja',
    '-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_C_COMPILER=$hipClang",
    "-DCMAKE_CXX_COMPILER=$hipClangXX",
    '-DGGML_HIP=ON',
    "-DGPU_TARGETS=$GpuTargets",
    '-DGGML_HIP_NO_VMM=ON',
    '-DGGML_HIP_GRAPHS=ON',
    "-DGGML_NATIVE=$nativeFlag",
    "-DGGML_OPENMP=$(if ($NoOpenMP) { 'OFF' } else { 'ON' })",
    '-DLLAMA_BUILD_TESTS=ON',
    '-DLLAMA_BUILD_SERVER=ON',
    '-DLLAMA_OPENSSL=OFF',
    # upstream's default downloads an unpinned prebuilt web UI from Hugging Face at configure time; off unless -PrebuiltUi
    $(if ($PrebuiltUi) { '-DLLAMA_USE_PREBUILT_UI=ON' } else { '-DLLAMA_USE_PREBUILT_UI=OFF' })
) + $prefixDefs + $ompDefs + $ExtraDefs

$toolchain = @(
    "date:        $((Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz'))",
    "source:      $sourceId",
    "source dir:  $Source",
    "build dir:   $BuildDir",
    "build dir state: $(if ($buildDirFresh) { 'fresh (empty when the build started)' } else { 'reused (not empty when the build started)' })",
    "cmake:       $cmakeVer",
    "ninja:       $ninjaVer",
    "hip clang++: $clangVer",
    "rocm path:   $RocmPath",
    "visual studio: $vsName $vsVer ($vs)",
    "msvc cl:     $clText",
    "gpu targets: $GpuTargets",
    "GGML_NATIVE: $nativeFlag",
    "GGML_OPENMP: $(if ($NoOpenMP) { 'OFF' } elseif ($LlvmOpenMP) { 'ON (LLVM OpenMP 22.1.8 runtime libomp.dll, sha256 ' + $llvmOmpPins['libomp.dll'] + ')' } else { 'ON (Microsoft libomp140.x86_64.dll, not redistributable)' })",
    "jobs:        $Jobs",
    "targets:     $($Targets -join ', ')",
    "ccache:      $(if (Get-Command ccache -ErrorAction SilentlyContinue) { 'found on PATH (cmake may use it)' } else { 'not found' })"
)
$utf8 = New-Object System.Text.UTF8Encoding($false)
function Write-LfFile([string]$path, [string[]]$lines) {
    [System.IO.File]::WriteAllText($path, (($lines -join "`n") + "`n"), $utf8)
}
Write-LfFile (Join-Path $BuildDir 'TOOLCHAIN.txt') $toolchain
Write-LfFile (Join-Path $BuildDir 'CONFIGURE-COMMAND.txt') @("cmake $($cfg -join ' ')")
$toolchain | ForEach-Object { Write-Host $_ }

# ---- configure ---------------------------------------------------------------
$ErrorActionPreference = 'Continue'
$t0 = Get-Date
& cmake @cfg *> (Join-Path $BuildDir 'configure.log')
$rc = $LASTEXITCODE
Write-Host ("configure rc={0} in {1}s" -f $rc, [int]((Get-Date) - $t0).TotalSeconds)
if ($rc -ne 0) {
    Get-Content (Join-Path $BuildDir 'configure.log') -Tail 30 | ForEach-Object { Write-Host $_ }
    Fail 'BUILD_FAIL' 'configure failed (see configure.log)'
}

# ---- resolve targets (skip ones this source tree does not have) --------------
$known = & ninja -C $BuildDir -t targets all 2>$null | ForEach-Object {
    if ($_ -match '^([^:\s]+):') { $Matches[1] }
}
$buildTargets = @()
foreach ($t in $Targets) {
    if ($known -contains $t) { $buildTargets += $t }
    else { Write-Warning "target '$t' does not exist in this source tree; skipping" }
}
if ($buildTargets.Count -eq 0) { Fail 'BUILD_FAIL' 'none of the requested targets exist' }
Add-Content -LiteralPath (Join-Path $BuildDir 'TOOLCHAIN.txt') -Value "built targets: $($buildTargets -join ', ')" -Encoding UTF8

# ---- build ---------------------------------------------------------------------
$t1 = Get-Date
& cmake --build $BuildDir -j $Jobs --target @buildTargets *> (Join-Path $BuildDir 'build.log')
$rc = $LASTEXITCODE
$secs = [int]((Get-Date) - $t1).TotalSeconds
Write-Host ("build rc={0} in {1}s" -f $rc, $secs)
if ($rc -ne 0) {
    Get-Content (Join-Path $BuildDir 'build.log') -Tail 40 | ForEach-Object { Write-Host $_ }
    Fail 'BUILD_FAIL' 'build failed (see build.log)'
}
$ErrorActionPreference = 'Stop'

$binDir = Join-Path $BuildDir 'bin'

# ---- LLVM OpenMP runtime next to the programs, and an import check ---------------
if ($LlvmOpenMP) {
    Copy-Item -LiteralPath $llvmOmp['libomp.dll'] -Destination (Join-Path $binDir 'libomp.dll') -Force
    Copy-Item -LiteralPath $llvmOmp['LICENSE.TXT'] -Destination (Join-Path $binDir 'LLVM-OpenMP-LICENSE.TXT') -Force
    $dumpbin = Get-Command dumpbin.exe -ErrorAction SilentlyContinue
    if (-not $dumpbin) { Fail 'OPENMP_CHECK_FAILED' 'dumpbin.exe not found in the Visual Studio environment: the OpenMP import check cannot run, so the -LlvmOpenMP build is not accepted.' }
    if ($dumpbin) {
        $ErrorActionPreference = 'Continue'
        $wrong = @(); $using = @()
        foreach ($f in (Get-ChildItem -LiteralPath $binDir -File | Where-Object { $_.Extension -in '.exe', '.dll' -and $_.Name -ne 'libomp.dll' })) {
            $depLines = @(& $dumpbin.Source /nologo /dependents $f.FullName)
            $dumpRc = $LASTEXITCODE
            $deps = $depLines -join "`n"
            if ($dumpRc -ne 0 -or $deps -notmatch '(?i)Image has the following') { $ErrorActionPreference = 'Stop'; Fail 'OPENMP_CHECK_FAILED' "dumpbin could not list the imports of $($f.Name) (exit $dumpRc)" }
            if ($deps -match '(?i)libomp140|vcomp\d*d?\.dll|libiomp') { $wrong += $f.Name }
            if ($deps -match '(?im)^\s+libomp\.dll\s*$') { $using += $f.Name }
        }
        $ErrorActionPreference = 'Stop'
        if ($wrong.Count) { Fail 'OPENMP_WRONG_RUNTIME' "these binaries import another OpenMP runtime (Microsoft libomp140 or vcomp, or Intel libiomp): $($wrong -join ', ')" }
        if (-not $using.Count) { Fail 'OPENMP_NOT_LINKED' 'no built binary imports libomp.dll' }
        Add-Content -LiteralPath (Join-Path $BuildDir 'TOOLCHAIN.txt') -Value "libomp.dll imported by: $($using -join ', ')" -Encoding UTF8
    }
}

# ---- checksums -----------------------------------------------------------------
$sums = @(Get-ChildItem -LiteralPath $binDir -File | Where-Object { $_.Extension -in '.exe', '.dll' } |
    Sort-Object Name | ForEach-Object {
        $h = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$h  $($_.Name)"
    })
Write-LfFile (Join-Path $BuildDir 'BUILD-SHA256SUMS.txt') $sums
Write-Host "BUILD_OK in ${secs}s -> $binDir"
$sums | ForEach-Object { Write-Host $_ }
