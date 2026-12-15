# Changelog (Cassiopeia Inference Engine)

CIE versions are listed below. Each is a pinned upstream llama.cpp commit plus the patches in [CIE-PATCHES.md](CIE-PATCHES.md). Upstream's own changes are in its git history.

## v0.2.0-alpha.1 (release candidate, not yet released)

- Base: upstream llama.cpp `a48159cd9903ccaaa585f393ec086a0a921d89b5` (unchanged from v0.1.0-alpha.1).
- Added: `llama-server --standalone` (command line only, not a config, preset or environment key). The server serves one local model (`-m`) on one GPU, reads no llama.cpp `config.ini`, and before it downloads or loads anything refuses router mode, remote models, presets, built-in tools and MCP servers, RPC devices, more than one device or a row/tensor split, and a GPU whose PCI identity differs from `LLAMA_STANDALONE_DEVICE_ID` when that is set. `llama-server --standalone --list-devices` prints each device's PCI identity. Without the option the server behaves as upstream.
- Changed (opt-in tooling): `tools/cie/cie.ps1` starts every single-GPU server and its device probe with `--standalone` and the chosen PCI identity, gives them a `PATH` of the package folder, one HIP SDK `bin` folder and the Windows folders only, and refuses `GGML_BACKEND_PATH`, server API keys and `cmd.exe` metacharacters. `doctor`, `check-deps.ps1` and `run` look for the HIP SDK in the same folder (`HIP_PATH`, else `C:\Program Files\AMD\ROCm\<version>`). The installation is trusted: CIE does not defend against another local account that can change it (README, Known limitations).
- Added (opt-in tooling): `tools/cie/cie.ps1` starts no `llama-server` on a PC with more than one GPU unless exactly one device is named (`-Device`), in every mode; `-AllDevices` is the explicit opt-in for a plain run. The launched server sees only the chosen GPU (`HIP_VISIBLE_DEVICES` in its environment). Device discovery must be complete, or the launch is refused.
- Changed (packaging): the Windows binary package uses the LLVM project's OpenMP runtime (`libomp.dll` from the official LLVM 22.1.8 release, the file upstream llama.cpp ships), bundled with its license; `scripts/build-hip-windows.ps1 -LlvmOpenMP`. The OpenMP-off build stays a documented fallback. See `docs/cie/OPENMP.md`.
- Added (docs): `docs/cie/ENVIRONMENT.md`, the exact HIP SDK, compiler, runtime, driver and Windows versions that were tested, why the HIP runtime that runs comes from the driver, and a warning for RDNA2 users not to install HIP SDK 7.x. The bug report templates ask for these values.

- Added (experimental, OFF by default): a MoE cache resize can keep the most valuable resident experts. With `LLAMA_MOE_RESIZE_KEEP=1` the rebuilt cache is filled from the host copy of the model before the first decode instead of starting empty; `LLAMA_MOE_RESIZE_VERIFY=1` is a debug byte check. Measured once (7168 <-> 3072 MiB, direct I/O, cache share 0): output identical to a fresh server, +0.5 to +1.5 % on a replayed prompt after a shrink, +3 to +5 % on a new prompt after a grow, resize about 1 s longer; the 10 % goal for the first request was not reached, so it is not the default. See `docs/cie/moe-cache-resize.md`.
- Added (experimental, opt-in): MoE cache seed file. `LLAMA_MOE_CACHE_SEED_FILE` fills the cache of a new context with the experts of an earlier run; `llama_moe_cache_save_seed()` and `POST /moe-cache {"save_seed": true}` write it. See `docs/cie/moe-cache-seed.md`.
- Added (opt-in tooling): `tools/cie/cie.ps1`, a PowerShell launcher that sizes the cache from a measured VRAM figure and can run an elastic controller through `/moe-cache` (`docs/cie/auto-config.md`).
- Added: `scripts/cie-package-windows.ps1` (portable ZIP from an existing HIP build), `scripts/cie-check-deps.ps1` (DLL dependency check), and `-NoOpenMP` and a source-path prefix map in `scripts/build-hip-windows.ps1`.

## v0.1.0-alpha.1 (2026-12-13)

First public preview.

- Base: upstream llama.cpp `a48159cd9903ccaaa585f393ec086a0a921d89b5` (2026-12-12).
- Added (experimental, opt-in): `llama_moe_cache_resize(ctx, bytes)`, which resizes the MoE expert cache of a live context to a target in bytes (including 0) while the model and KV cache stay loaded, and `llama_moe_cache_info(ctx)`, which reports its state. The HTTP endpoint takes whole MiB.
- Added (experimental, opt-in): server `GET/POST /moe-cache` behind `--endpoint-moe-cache` (not combinable with idle sleep). POST needs a control token (`LLAMA_MOE_CACHE_TOKEN`, `X-Moe-Cache-Token`) and is capped by a ceiling on the target size (`--moe-cache-max-mib`, default: launch size). The HTTP results (501, 403, 400, 503, 401, 200, 500) are listed in `docs/cie/moe-cache-resize.md`.
- Added (experimental, opt-in): `GGML_CUDA_GRAPH_REINSTANTIATE` (enabled when set), which replaces GPU graph update with destroy + instantiate. This is an availability mitigation for an access violation observed in the HIP runtime on ROCm 6.4 / Windows.
- Added: `scripts/build-hip-windows.ps1`, the CIE documentation, and a resize demo script.
- Tested on one platform only (Windows, HIP/ROCm 6.4, RX 6800 XT); the CPU (MSVC) build and two test programs also pass. Other backends were not tested.
- Known limitations of the resize path (not fixed in this release) are listed in `docs/cie/moe-cache-resize.md`.
- Not included: automatic cache sizing, the CPU staging bank and other unqualified research features.
