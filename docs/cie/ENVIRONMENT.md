# Verified environment (Windows, AMD HIP)

CIE's Windows HIP results depend on the exact AMD software on the machine. This page records what the v0.2.0-alpha.1 binaries were built and measured with, how to read the same facts on your own machine, and which versions to avoid.

## RDNA2 users: do not install the newest HIP SDK blindly

AMD's own system-requirements pages list the Radeon RX 6800 XT (RDNA2, `gfx1030`) and its siblings as **supported** by HIP SDK 6.4.2 and as **unsupported** by HIP SDK 7.2 (which also supports only Windows 11):

- HIP SDK 6.4.2: https://rocm.docs.amd.com/projects/install-on-windows/en/docs-6.4.2/reference/system-requirements.html
- HIP SDK 7.2: https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.2/reference/system-requirements.html

CIE was built and tested only with the HIP SDK 6.4.2 installation below. On an RDNA2 card, install the **HIP SDK 6.4.2 for Windows 10 & 11**. It is the row "Windows 10 & 11 | 6.4.2 | HIP SDK" on AMD's download page, https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html, whose download link goes through AMD's license page for `AMD-Software-PRO-Edition-25.Q3-Win10-Win11-For-HIP.exe`. A newer SDK is not covered by any CIE test.

## What the binaries were built and measured with

One machine. Values read on 2026-12-14.

| Item | Value | How it was read |
|---|---|---|
| Windows | Windows 10 Pro 22H2, build 10.0.19045.6466 | `Win32_OperatingSystem`, `UBR` in the registry |
| GPU | AMD Radeon RX 6800 XT, `gfx1030` (the machine has two; every test used one, `-dev ROCm1`) | Device Manager, `--list-devices` |
| AMD driver | 32.0.21045.29003 (AMD Software 26.11.2) | `Win32_VideoController.DriverVersion`, installed programs |
| HIP SDK, installed | `C:\Program Files\AMD\ROCm\6.4`; the installer components report version 6.4.0, installed 2026-12-04 | installed programs ("HIP SDK Core" and others) |
| HIP SDK, point release | **6.4.2, by installer package identity.** The SDK was installed from AMD's signed installer "AMD Software: PRO Edition 25.Q3" (file version 25.10.16.01, SHA-256 `db474a0436edecbc2234a8d38402f1bae1cbf5a50c7e9b93eb6c0a7e0eb9c81a`), the package of the "Windows 10 & 11 \| 6.4.2" row on AMD's download page (`AMD-Software-PRO-Edition-25.Q3-Win10-Win11-For-HIP.exe`). The installed files do not name the point release themselves: the components report 6.4.0 and the headers HIP 6.4.50101. The installer was not hash-compared with AMD's current download. | installer file properties and Authenticode signature |
| HIP compiler (build time) | `hipcc --version`: HIP version 6.4.50101-9a6572ae7; clang version 20.0.0git (llvm-project 33ab2c2f7838239f1e2e5c06432bbb8d887e8cb2) | `hip/hip_version.h`, `hipcc --version` |
| HIP runtime (run time) | `C:\Windows\System32\amdhip64_6.dll`, file version 10.0.3652.0, SHA-256 `8a8890f3fc40b9776e326d37b4598359935e509200516c180079746a3663982d`, installed by the graphics driver | the module list of the running `llama-server.exe` |
| Other HIP DLLs loaded | `amd_comgr_2.dll` from `System32` (driver; SHA-256 `4a2d21da…`); `hipblas.dll`, `rocblas.dll`, `hipblaslt.dll` from the SDK's `bin` folder | module list |
| OpenMP runtime | the bundled LLVM 22.1.8 `libomp.dll` (see [OPENMP.md](OPENMP.md)) | module list |
| Visual Studio | Visual Studio Build Tools 2022 (17.14), MSVC 14.44 | `TOOLCHAIN.txt` of the build |

### The HIP runtime that runs is not the SDK's copy

The HIP SDK has its own `amdhip64_6.dll` in its `bin` folder (same file version 10.0.3652.0, SHA-256 `5b22a1bb9d9aa5d4f69b524641a5115edb982c2b605f12195364e977b9927f26`, a different file). Windows searches `System32` before the folders on `PATH`. So even with the SDK's `bin` folder on `PATH`, as the README asks, the process loads the **driver's** HIP runtime and code-object manager from `System32`, and only the math libraries (hipBLAS, rocBLAS, hipBLASLt) from the SDK. The HIP runtime that runs is therefore set by the **graphics driver**, not by the SDK version. Check the loaded modules, not the SDK folder:

```powershell
# while llama-server.exe runs
Get-Process llama-server | ForEach-Object { $_.Modules } |
  Where-Object { $_.ModuleName -match 'amdhip64|amd_comgr|hipblas|rocblas|omp' } |
  ForEach-Object { '{0}  {1}  {2}' -f $_.ModuleName, $_.FileName, (Get-FileHash $_.FileName).Hash }
```

### Historical crash environment vs current build environment

The HIP access violation that `GGML_CUDA_GRAPH_REINSTANTIATE` mitigates ([hip-graph-reinstantiate.md](hip-graph-reinstantiate.md)) was reproduced with the `System32` runtime `amdhip64_6.dll` of SHA-256 `8a8890f3fc40b9776e326d37b4598359935e509200516c180079746a3663982d`, driver 32.0.21045.29003 and the HIP SDK 6.4 installation above. The current build and test environment loads **the same runtime file** (same hash, same driver). The HIP runtime has not been updated since the crash was observed, so the mitigation remains relevant; whether a newer runtime fixes the crash is not known. A different driver brings a different `amdhip64_6.dll`, which CIE has not tested.

## Collect the same facts on your machine (for a bug report or a benchmark record)

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber
(Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion').UBR
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion
& "$env:HIP_PATH\bin\hipcc.bat" --version          # or the bin folder of your SDK
Get-Item C:\Windows\System32\amdhip64_6.dll | ForEach-Object { $_.VersionInfo.FileVersion; (Get-FileHash $_.FullName).Hash }
```

Leave user names and private paths out of what you post. Every CIE benchmark record from v0.2.0-alpha.1 on states the driver version, the HIP runtime hash that was loaded, the HIP SDK version used to build, the OpenMP route and the Windows build.
