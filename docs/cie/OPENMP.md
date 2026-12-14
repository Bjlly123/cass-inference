# OpenMP in CIE Windows HIP builds

ggml's CPU code (the CPU side of `--cpu-moe`, `--moe-cache-cpu-share`, and everything else that runs on the CPU) can use OpenMP for its worker threads, or its own thread pool when OpenMP is off. On Windows the choice of OpenMP runtime decides what a binary package may contain. This page says which routes exist, what each one ships, and what was measured.

## The three routes

| Route | Build | Runtime the programs import | In the ZIP | Status |
|---|---|---|---|---|
| **LLVM OpenMP** (release route) | `scripts/build-hip-windows.ps1 -LlvmOpenMP <dir>` | `libomp.dll` (LLVM project) | yes, `bin/libomp.dll` + `licenses/LLVM-OpenMP-LICENSE.TXT` | used for the v0.2.0-alpha.1 package |
| Microsoft OpenMP | `scripts/build-hip-windows.ps1` (default) | `libomp140.x86_64.dll` (Microsoft's build of LLVM OpenMP) | no: Microsoft ships it only in the Visual Studio "debug_nonredist" folder, so it may not be redistributed | development builds only |
| OpenMP off | `scripts/build-hip-windows.ps1 -NoOpenMP` | none | nothing to ship | documented fallback |

## Where the LLVM runtime comes from

The files are the ones upstream llama.cpp uses for its own Windows releases (`GGML_OPENMP_FETCH` in `ggml/src/CMakeLists.txt`):

- the official LLVM 22.1.8 Windows x64 installer, `LLVM-22.1.8-win64.exe`, from https://github.com/llvm/llvm-project/releases/tag/llvmorg-22.1.8, SHA-256 `16e5709785fef73c854646241c4a92c5cd574318d1b33c63330dd7721903e55c` (the hash upstream pins);
- from it, unmodified: `libomp.dll` (SHA-256 `1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40`), `libomp.lib` (`3f8f26586db975f83db95dac80ef1a264e9c2b65dcb2ddb2d1a9318d2e01940d`) and `omp.h` (`cb9ab6f531f893ed38634f071417459d147607e1cd2adae0e382dff5e98f18fd`);
- the license: `openmp/LICENSE.TXT` at the tag `llvmorg-22.1.8` (SHA-256 `fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4`, the hash upstream pins), Apache License v2.0 with LLVM Exceptions, including the additional notices of the OpenMP runtime.

The CIE source tree does not contain these files and the build script downloads nothing. To build the release route:

```powershell
# 1. download the installer from the LLVM release page above and check it
(Get-FileHash .\LLVM-22.1.8-win64.exe -Algorithm SHA256).Hash   # 16E57097...
# 2. extract the three files without installing LLVM (7-Zip reads the NSIS installer)
& 'C:\Program Files\7-Zip\7z.exe' e -y -o.\llvm-omp .\LLVM-22.1.8-win64.exe -r libomp.lib libomp.dll omp.h
# 3. the license text
curl.exe -L -o .\llvm-omp\LICENSE.TXT https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-22.1.8/openmp/LICENSE.TXT
# 4. build; the script checks all four SHA-256 values and refuses other files
.\scripts\build-hip-windows.ps1 -LlvmOpenMP .\llvm-omp
```

The build script copies `libomp.dll` and the license next to the programs in `<BuildDir>\bin`, and fails (`OPENMP_WRONG_RUNTIME`, `OPENMP_NOT_LINKED`) if a built binary still imports Microsoft's `libomp140` or if none imports `libomp.dll`. The packager (`scripts/cie-package-windows.ps1`) bundles `libomp.dll` only when its SHA-256 is the pinned one, and only together with the license.

## Compiler and runtime versions

The HIP SDK 6.4 compiles all of CIE's code with its own clang, version 20.0 (a pre-release build of LLVM 20). Upstream's fetch requires the compiler's major version to equal LLVM's (22) and refuses otherwise. The runtime keeps the `__kmpc_*` entry points that older compilers emit, which is what allows older-compiler code to run against a newer `libomp`. This combination (clang 20 code, libomp 22) is not the one upstream ships, so it was checked here rather than assumed:

- every built binary imports `libomp.dll` (or no OpenMP runtime at all) and none imports `libomp140`;
- the server processes in the measurements below had exactly one OpenMP runtime loaded (the module lists are recorded per run);
- outputs: see the table below.

## Measurements (one machine, before the release build)

Windows 10, RX 6800 XT (`-dev ROCm1`), Ryzen 9 5900XT (16 cores, 32 threads); environment as in [ENVIRONMENT.md](ENVIRONMENT.md). Qwen4-35B-A3B UD-Q4_K_XL, `--cpu-moe --moe-cache-mib 8622 -fa on -c 8192 -b 2048 -ub 2048 -t 8 -np 1`, native MTP draft (`--spec-type draft-mtp --spec-draft-n-max 1`), `LLAMA_MOE_CACHE_DIRECT_IO=1`. A fresh server for every measurement; the measured request is its first one: a 300-token prompt (token ids), 128 greedy tokens. The CPU mask was applied to the server process at start (job object). n = 2 per cell, both values shown, decode tokens/s. Same source code in all three builds (only the OpenMP setting differs); these are development builds of the release candidate, not the packaged binaries. Another workload was building on CPUs 0-7 during part of the second round.

| CPU mask (process affinity) | `--moe-cache-cpu-share` | LLVM `libomp.dll` | Microsoft `libomp140` | OpenMP off |
|---|---|---|---|---|
| all 32 logical CPUs | 0 | 23.1, 22.6 | 22.6, 23.1 | 23.3, 22.2 |
| all 32 logical CPUs | 1.0 | 19.2, 19.2 | 18.9, 19.1 | 18.5, 17.4 |
| 8 cores (0x55550000) | 0 | 24.5, 24.6 | 24.8, 23.5 | 23.1, 20.8 |
| 8 cores (0x55550000) | 1.0 | 20.1, 20.9 | 20.2, 19.1 | **0.51, 0.50** |
| 4 cores (0xFF0000) | 0 | 23.6, 22.8 | 23.0, 23.2 | not run |
| 4 cores (0xFF0000) | 1.0 | 18.9, 19.7 | 19.2, 19.5 | not run |

- **LLVM vs Microsoft runtime:** the same within the spread of the two runs in every cell (prefill 73-77 tokens/s in all of them).
- **OpenMP off:** the same at share 0, and the known collapse at share 1.0 under a restricted mask (0.5 tokens/s; prefill also halves). The LLVM OpenMP build does not collapse there. So the release build uses LLVM OpenMP, and OpenMP off stays a documented fallback only.
- **Output:** within each share setting, the generated text (128 tokens) was identical across the three runtimes and the masks. This is not a quality statement for share 1.0: with longer generations its output differs from share 0, and it remains numerically unqualified.
- **Runtime loaded:** each server process had exactly one OpenMP runtime loaded: `libomp.dll` from the program folder (LLVM build), `libomp140.x86_64.dll` from `System32` (Microsoft build), none (OpenMP off).
- `--moe-cache-cpu-share 1.0` remains experimental and numerically unqualified; these runs measure speed, not quality.

The packaged binary is measured again in the release qualification (see the release notes).
