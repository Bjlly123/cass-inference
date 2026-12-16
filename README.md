# Cassiopeia Inference Engine (CIE)

**Adaptive inference on consumer hardware.**

CIE is a small, openly licensed distribution of [llama.cpp](https://github.com/ggml-org/llama.cpp). It applies a few reviewable patches to a pinned upstream commit and is aimed at running large mixture-of-experts (MoE) models on consumer AMD GPUs. It is **not** a new engine written from scratch: almost everything in this repository is upstream llama.cpp and ggml, by the ggml authors and llama.cpp contributors.

> **Status: `v0.5.0-alpha.1` (experimental prerelease).** The features below are opt-in and off by default. Only one platform has been hardware-tested (see [Tested hardware](#tested-hardware)). Do not expose the management endpoint to untrusted networks or users. Live resizing is recommended on a standalone `llama-server` instance, not on a router-managed child (see [Known limitations](#known-limitations)).

CIE is not affiliated with or endorsed by ggml-org, the llama.cpp project or AMD.

## What CIE adds

| Feature | What it does | Default | Status |
|---|---|---|---|
| **Elastic MoE expert cache** (`llama_moe_cache_resize`, `GET/POST /moe-cache`) | Resizes upstream's GPU expert cache (`--moe-cache-mib`) to a requested size in whole MiB, including intermediate sizes and 0, on a live server process. The model and every slot's KV cache stay loaded. Requests that are generating continue across the change: the resize runs between two decode steps, and generation is paused while the cache is rebuilt. | off (`--endpoint-moe-cache`) | experimental; hardware-tested on one AMD HIP platform |
| **Launcher with automatic cache sizing** (`tools/cie/cie.ps1 run -Auto`, Windows) | Starts `llama-server` on one named GPU, measures the server's own GPU memory during a warm-up and grows the expert cache in place until the sampled peak is within a VRAM budget minus a safety margin; reports INFEASIBLE when the budget is below the model's fixed cost. The budget is a **sampled target, not an enforced limit** ([docs/cie/auto-config.md](docs/cie/auto-config.md)). | off (opt-in tool) | experimental; hardware-tested on one AMD HIP platform |
| **Elastic controller** (`cie.ps1 run -Elastic`) | Keeps watching the GPU while the server runs: shrinks the cache when other programs take GPU memory and grows it back when they release it, without restarting the server. | off (opt-in tool) | experimental; hardware-tested on one AMD HIP platform |
| **Host-memory options** (`cie.ps1 -HostWsCapGiB`, `-CacheRamMiB`) | A Windows working-set cap on the server process and the size of the server's prompt cache in host RAM. The working-set cap bounds **resident pages of that one process**; it is not a commit limit and **not a ceiling on total system memory**. | off | experimental |
| **Warm start across a resize** (`LLAMA_MOE_RESIZE_KEEP=1`) and **seed file** (`LLAMA_MOE_CACHE_SEED_FILE`) | Refill the expert cache from the experts of the old cache or of an earlier run instead of starting empty. Output is unchanged; the measured speed-ups were small and below the qualification bar. | **off** | experimental, not qualified |
| **Standalone server mode** (`llama-server --standalone`) | The server serves one local model (`-m`) on one GPU (`-dev`), reads no `config.ini` and refuses, before it downloads or loads a model, to start as a router or with a remote model, a preset, built-in tools, MCP servers or the MCP CORS proxy, RPC devices, an out-of-tree backend (`GGML_BACKEND_PATH`), a second device, a row/tensor split, a tensor override on another device, or a GPU whose PCI identity differs from the one the launcher chose ([details](docs/cie/auto-config.md)). A draft model for speculative decoding on the same GPU is allowed. It is a command-line option only (not a config, preset or environment key). `cie.ps1` passes it whenever it isolates one GPU. Without the option on the command line the server parses its options as upstream does. | off (on in `cie.ps1` isolation) | tested on Windows + HIP only |
| **HIP graph re-instantiation** (`GGML_CUDA_GRAPH_REINSTANTIATE`, enabled by being set) | Replaces the GPU graph *update* call with destroy + instantiate. This is an availability mitigation for an access violation we observed in the HIP runtime on ROCm 6.4 / Windows during a chunked-prefill sequence. Development debugging pointed at `hipGraphExecUpdate`; those records are not part of this release. | off | experimental mitigation, not a root-cause fix |

Everything else (the MoE expert cache itself, direct-I/O expert streaming, CPU expert execution `--moe-cache-cpu-share`, native multi-token prediction, quantization, the backends) comes from upstream llama.cpp. `--moe-cache-cpu-share` above 0 is **numerically unqualified** in CIE's tests: do not rely on it for output quality. See [CIE-PATCHES.md](CIE-PATCHES.md) for the patch list against upstream.

Experimental features added in `v0.3.0-alpha.1` (all opt-in and off by default; measured on one machine only):

- [docs/cie/prefill-readahead.md](docs/cie/prefill-readahead.md): read-ahead of the experts of large batches, and the prefill profile.
- [docs/cie/prefill-cache-fill.md](docs/cie/prefill-cache-fill.md): fill the expert cache after a long prompt.
- [docs/cie/context-resize.md](docs/cie/context-resize.md): resize the context capacity of a live server.
- [docs/cie/performance-configuration.md](docs/cie/performance-configuration.md): measured runtime settings for speed on one AMD GPU (graphs off, a larger expert cache).

Experimental features added in `v0.4.0-alpha.1` (all opt-in and off by default; measured on one machine only):

- [docs/cie/unified-memory.md](docs/cie/unified-memory.md): one memory budget for the expert cache and the context capacity (`LLAMA_MEM_BUDGET_MIB`). A context growth that does not fit shrinks the expert cache first, a cache request is clamped to what fits, and when the server is idle unused context capacity goes back to the cache, all in the running process with the conversation kept.
- [docs/cie/context-resize.md](docs/cie/context-resize.md#growth-in-place-llama_kv_grow_inplace-experimental-off-by-default): context growth in place, one layer at a time (`LLAMA_KV_GROW_INPLACE=1`), so a growth needs far less temporary memory. It is context growth, not KV streaming or paging.
- [docs/cie/telemetry.md](docs/cie/telemetry.md): cumulative expert-cache and transfer counters (`GET /moe-cache` `stats`).
- [docs/cie/upload-stream.md](docs/cie/upload-stream.md): **experimental, off by default, not recommended.** A second GPU stream that uploads the experts of a large batch while the GPU computes (`LLAMA_MOE_UPLOAD_STREAM=1`). It hides part of the upload, but on the tested machine the SSD then limits the first prefill of a fresh server: the measured prefill gain is small (+2.8 % at 2048 tokens; +0.7 to +1.8 % with a warm cache), decode is 3-5.3 % slower at equal memory, cancelling a long prompt takes longer, it did not meet its performance targets, and it cannot be combined with the memory budget.

Experimental features added in `v0.5.0-alpha.1`, "Intelligent Adaptive Inference" (all opt-in and off by default, measured on one machine only; the default-path changes are listed in [CHANGELOG.md](CHANGELOG.md)):

- [docs/cie/host-tier.md](docs/cie/host-tier.md): a bounded **host expert tier** (`LLAMA_MOE_HOST_TIER_MIB`). The experts read with direct I/O are also kept in host memory that the process owns, so decode and short prompts read the SSD less at the same device memory. It is extra host memory, and a host copy is slower than the overlapped read-ahead for a large prefill, so `LLAMA_MOE_HOST_TIER_MAX_BATCH` (default 1024 tokens) keeps ubatches above it on the read-ahead path.
- [docs/cie/kv-tiers.md](docs/cie/kv-tiers.md): relocation of the KV cache between the device and a bounded host allocation, whole layers at a time (`LLAMA_KV_HOST_MIB`), which frees the device memory of the KV cache and the compute buffers while idle. It is not demand paging and not streamed attention.
- [docs/cie/phase-memory.md](docs/cie/phase-memory.md): inside the unified memory plan, a device capability descriptor, a host memory budget with a ledger (`LLAMA_MEM_HOST_BUDGET_MIB`), restore reserves, and the graphs-off decision (`LLAMA_MEM_PHASE_REUSE=1`), which automates the measured graphs-off configuration; it is not a new saving over that configuration.
- [docs/cie/telemetry.md](docs/cie/telemetry.md): the `reads` object of `GET /moe-cache` `stats` (what became of the bytes read from the SSD), additive.
- [docs/cie/moe-cache-seed.md](docs/cie/moe-cache-seed.md): the seed file of `v0.2.0-alpha.1` is documented as a capability and measured again (cold 2048-token prefill faster with a seeded cache); `LLAMA_MOE_CACHE_PREFILL_FILL=2` ([docs/cie/prefill-cache-fill.md](docs/cie/prefill-cache-fill.md)) lets the warm fill replace seeded experts, and did not meet its target.
- [docs/cie/v0.5-qualification.md](docs/cie/v0.5-qualification.md): what was measured for this release, on which configuration, and what was not.

### Why an elastic expert cache?

On a single consumer GPU, a MoE model's expert cache is often the largest movable allocation. In the pinned upstream build, the cache size is fixed when the context is created, so giving that memory to another program (a second model, a game, a vision model) means unloading the model and losing every conversation's KV cache. With CIE, an operator or a resource controller can shrink the cache, let another workload use the memory, and then grow it again, all without restarting the process.

Related upstream work: the expert cache itself (PR [#29887](https://github.com/ggml-org/llama.cpp/pull/29887)) and its in-graph lookup (PR [#33963](https://github.com/ggml-org/llama.cpp/pull/33963)) are merged upstream and are in the pinned base. Llama.cpp issue [#34172](https://github.com/ggml-org/llama.cpp/issues/34172) and the open PR [#34224](https://github.com/ggml-org/llama.cpp/pull/34224) by another contributor propose releasing and restoring the cache at runtime. CIE uses the same flag name (`--endpoint-moe-cache`) and route (`/moe-cache`), but the APIs differ: #34224 proposes `{"action": "release"|"restore"}`, while CIE takes `{"mib": N}`. CIE's additions to this interface are arbitrary target sizes, a control token, a growth ceiling and the HIP qualification. If upstream merges an equivalent, CIE intends to rebase onto it and keep only what upstream lacks.

## Tested hardware

| Platform | Backend | Build | Elastic cache | HIP graph mitigation |
|---|---|---|---|---|
| Windows 10 x86-64, AMD Radeon RX 6800 XT (RDNA2, gfx1030), Ryzen 9 5900XT, 64 GB | HIP (AMD HIP SDK 6.4.2: HIP 6.4.50101, clang 20.0; HIP runtime from driver 32.0.21045.29003; exact versions in [docs/cie/ENVIRONMENT.md](docs/cie/ENVIRONMENT.md)) | locally compiled | hardware-tested (see [Verification](#verification)) | hardware-tested on one reproduction |
| Windows 10, CPU only (MSVC) | CPU | locally compiled | only the two test programs listed under Verification were run; no live resize | not applicable |
| Linux, Vulkan, CUDA, Metal, other GPUs | upstream backends | not built or tested by CIE | not tested | not tested |

Backends other than the two above were not tested. CIE changes shared library and server code and the CUDA/HIP backend source, so do not assume another build behaves exactly like upstream.

### Tested launch modes (`v0.2.0-alpha.1`, Windows 10 + HIP, RX 6800 XT, the release ZIP)

| Launch mode | Status |
|---|---|
| `llama-server` started directly, without `--standalone`, one GPU, a real model, one completion | hardware-tested |
| `llama-server --standalone`, one GPU (refusals of router, remote models, presets, tools, another device, a wrong PCI identity) | hardware-tested; the RPC refusal is untested (RPC is not compiled into this build) |
| `cie.ps1 run -Device <GPU>` (one isolated GPU), including a hostile `config.ini`, a cancelled request and a stop during generation | hardware-tested |
| `cie.ps1 run -Auto` (four budgets) and `-Elastic` (shrink and grow back) | hardware-tested |
| `cie.ps1 run` refusals (no device named on a two-GPU PC, two devices, budget below the fixed cost) | hardware-tested |
| `cie.ps1 run -AllDevices` (split over every GPU, no isolation) | **not hardware-tested**; unit tests with a stand-in server only |
| `-Detach`, `-HostWsCapGiB` | not hardware-tested in this release |
| Other Windows versions, other PCs, other GPUs or backends | not tested |

## Build

Requirements on Windows (HIP): Visual Studio 2022 Build Tools (C++), CMake 3.21+, Ninja, and the [AMD HIP SDK for Windows](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html), **6.4.2** (the tested installation came from AMD's 6.4.2 installer package; it reports HIP 6.4.50101, clang 20.0.0git); see [docs/cie/ENVIRONMENT.md](docs/cie/ENVIRONMENT.md) for the exact compiler, runtime and driver versions.

> **RDNA2 (gfx1030, for example RX 6800 / 6800 XT / 6900 XT): do not install the latest HIP SDK blindly.** AMD lists gfx1030 as supported by HIP SDK 6.4.2 and as unsupported by HIP SDK 7.2. Install the "Windows 10 & 11 | 6.4.2" row of [AMD's HIP SDK page](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html). Also note that the HIP runtime a program actually loads (`amdhip64_6.dll`) comes from the graphics driver in `System32`, not from the SDK folder; [ENVIRONMENT.md](docs/cie/ENVIRONMENT.md) shows how to check it.

```powershell
git clone https://github.com/bjlly123/cass-inference
cd cass-inference
.\scripts\build-hip-windows.ps1 -GpuTargets gfx1030
# binaries: build-hip\bin\llama-server.exe, llama-cli.exe, llama-bench.exe
```

Instead of cloning, you can download `cass-inference-v0.1.0-alpha.1-src.tar.gz` from the [Releases page](https://github.com/bjlly123/cass-inference/releases), check it against `SHA256SUMS.txt`, extract it with `tar -xzf cass-inference-v0.1.0-alpha.1-src.tar.gz` and run the build script from the extracted `cass-inference-v0.1.0-alpha.1` folder.

OpenMP: the default build links Microsoft's OpenMP runtime (`libomp140.x86_64.dll`), which may not be redistributed. For a build you can share, use `-LlvmOpenMP <dir>` (the LLVM project's own `libomp.dll`, the same pinned file upstream llama.cpp ships; the script checks its hash and copies it with its license next to the programs) or `-NoOpenMP`. See [docs/cie/OPENMP.md](docs/cie/OPENMP.md).

If PowerShell's execution policy blocks the script, run it as `powershell -ExecutionPolicy Bypass -File .\scripts\build-hip-windows.ps1 -GpuTargets gfx1030`; that changes the policy for that one process only. The script changes only its own process environment. By default the CPU code is portable (`GGML_NATIVE=OFF`); `-Native` tunes it for the build machine. The script sets `LLAMA_OPENSSL=OFF`, so a build made with it has no TLS (see [SECURITY.md](SECURITY.md)). It builds `llama-server`, `llama-cli`, `llama-bench` and `test-moe-resize`, and writes `TOOLCHAIN.txt` and `CONFIGURE-COMMAND.txt` into the build directory (the second file joins arguments without quoting, so it is a record, not a command to paste when paths contain spaces).

Web UI: by default the build script disables upstream's prebuilt web UI download (upstream fetches it, unpinned, from Hugging Face). Pass `-PrebuiltUi` to let CMake use the upstream prebuilt asset when available. The qualified binaries were built with upstream's default, and the live qualification ran with `--no-webui`.

Other platforms were not tested; see [docs/build.md](docs/build.md) for upstream's build instructions. For example, a CPU-only build:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

**Windows HIP builds, before running any of the programs:** they load libraries from the AMD HIP SDK (`hipblas.dll` and others) that the build does not copy and that may not be on `PATH`. Without them Windows reports a missing DLL (exit code `0xC0000135`) and nothing starts. Add the SDK's `bin` folder in the session you run from (adjust the version or location to match your install):

```powershell
$env:PATH = "C:\Program Files\AMD\ROCm\6.4\bin;$env:PATH"
```

CIE uses upstream's executables and flags, plus the flags described below. A MoE model with its experts kept in host memory (`--cpu-moe`) and a GPU expert cache:

```sh
llama-server -m model.gguf -ngl 99 --cpu-moe --moe-cache-mib 7168 -c 16384 --host 127.0.0.1 --port 8080
```

The expert cache only serves experts that live in host memory. If every expert fits on the GPU, there is nothing to cache: a resize then allocates no cache, although rebuilding the scheduler can still allocate compute buffers.

Models are not distributed with CIE. Download GGUF files from their publishers, and follow each model's license.

**Tested model:** Qwen4-35B-A3B in Unsloth's `UD-Q4_K_XL` quantization, two files of 24.7 GB and 11.5 GB in the `UD-Q4_K_XL` folder of [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (read the license there). The tested machine had 64 GB of RAM and a 16 GB GPU. With the Hugging Face command-line tool (needs Python; if `hf` is not found after installing, add Python's `Scripts` folder to `PATH`):

```powershell
pip install -U huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir models
```

Pass the first file (`models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`; forward slashes work in PowerShell and in `sh`) wherever this page says `model.gguf`; the second file is found automatically. Other MoE models may work, but CIE has not tested them.

## Resize the expert cache at runtime

The endpoint is registered but off by default: until it is enabled, both routes answer 501. Enable it with `--endpoint-moe-cache` (or `LLAMA_ARG_ENDPOINT_MOE_CACHE`), set a control token and (optionally) a ceiling:

```sh
export LLAMA_MOE_CACHE_TOKEN="$(openssl rand -hex 32)"   # PowerShell: $env:LLAMA_MOE_CACHE_TOKEN = ...
llama-server -m model.gguf -ngl 99 --cpu-moe --moe-cache-mib 7168 \
  --endpoint-moe-cache --moe-cache-max-mib 7168 --host 127.0.0.1 --port 8080 &
```

```sh
# after the server reports it is listening, read the state (cache size per device, resize count, last duration)
curl -s http://127.0.0.1:8080/moe-cache

# shrink to 2 GiB; generation in progress continues
curl -s -X POST http://127.0.0.1:8080/moe-cache \
  -H "X-Moe-Cache-Token: $LLAMA_MOE_CACHE_TOKEN" -H "Content-Type: application/json" -d '{"mib": 2048}'

# grow back (refused above --moe-cache-max-mib)
curl -s -X POST http://127.0.0.1:8080/moe-cache \
  -H "X-Moe-Cache-Token: $LLAMA_MOE_CACHE_TOKEN" -H "Content-Type: application/json" -d '{"mib": 7168}'
```

The same steps in Windows PowerShell 5.1, from the repository directory after the build above (in Windows PowerShell, `curl` is an alias for `Invoke-WebRequest`, so these use `Invoke-RestMethod`):

```powershell
# the AMD HIP SDK libraries the server loads at startup (see Run above)
$env:PATH = "C:\Program Files\AMD\ROCm\6.4\bin;$env:PATH"

# a random 32-byte control token for this session
$b = New-Object byte[] 32; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
$env:LLAMA_MOE_CACHE_TOKEN = -join ($b | ForEach-Object { $_.ToString('x2') })

# start the server in its own window; it inherits the token from this session
# (Start-Process joins the arguments: quote a model path that contains spaces, e.g. '"C:\models\my model.gguf"')
$srv = Start-Process .\build-hip\bin\llama-server.exe -PassThru -ArgumentList @(
  '-m', 'model.gguf', '-ngl', '99', '--cpu-moe', '--moe-cache-mib', '7168',
  '--endpoint-moe-cache', '--moe-cache-max-mib', '7168', '--host', '127.0.0.1', '--port', '8080')

# when the server window says it is listening: read the state, shrink, grow back
$h = @{ 'X-Moe-Cache-Token' = $env:LLAMA_MOE_CACHE_TOKEN }
(Invoke-RestMethod -UseBasicParsing -MaximumRedirection 0 http://127.0.0.1:8080/moe-cache).moe_cache
Invoke-RestMethod -UseBasicParsing -MaximumRedirection 0 http://127.0.0.1:8080/moe-cache -Method Post -Headers $h -ContentType 'application/json' -Body '{"mib": 2048}'
Invoke-RestMethod -UseBasicParsing -MaximumRedirection 0 http://127.0.0.1:8080/moe-cache -Method Post -Headers $h -ContentType 'application/json' -Body '{"mib": 7168}'

# or run the demo, which shrinks during a generation and grows back
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\cie-moe-cache-demo.ps1 -Server http://127.0.0.1:8080 -ServerPid $srv.Id
```

Rules:
- The server must be started with a MoE cache (`--moe-cache-mib N`). A context created without one cannot be resized.
- `mib` is a whole number of MiB. `mib: 0` removes the cache. Experts are then used from host memory (with `--cpu-moe`, computed on the CPU), which keeps working but is usually slower.
- **Ceiling.** `--moe-cache-max-mib` (0 or omitted: the launch `--moe-cache-mib`) caps the size that a POST may request. It does not limit the launch size or the library API.
- **Reading the numbers.** `GET /moe-cache` returns `{"loaded": true, "moe_cache": {...}}`. A POST returns `{"status": 1|0, "slots_processing": n, "before": {...}, "after": {...}}` (1 resized, 0 same size). `requested_bytes` is the configured target currently installed on the context; after a failed resize it can show the previous target or zero. `cache_bytes` and `cache_mib` are what is allocated: whole expert slots, so they differ from the request, and the total also includes small host and staging buffers (about 64 MiB in the 2048 MiB example below, which reports 2110 MiB). The `devices` rows give the cache and the scheduler compute buffers per backend; the cache rows can add up to less than the total. GET shows the state as of the last load or resize, so its compute figures can be out of date. It never wakes or loads a model.
- **HTTP results.** 501: the endpoint is disabled, or the server is a router. 403: no token configured at startup, missing or wrong token, or a size above the ceiling (the token is checked before the JSON body is parsed). 400: malformed JSON, not an object, missing or non-integer or negative `mib`, or a size this build cannot represent. 503: the model is still loading, no model is loaded, or the result was lost while the server shut its queue down (the resize may then already have been applied; check with GET). 401: your `--api-key` (it applies to GET and POST). 500: the resize failed or was refused by the library (not capable, rebuild with a nonempty `LLAMA_MOE_CACHE_TRACE`, optimizer active); the body is `{"error": {..., "moe_cache": {"status": -1, ...}}}` and shows the resulting state. Nothing is changed or allocated for 501, 403, 400 and 401, nor for a 503 while loading or with no model. The full table is in [docs/cie/moe-cache-resize.md](docs/cie/moe-cache-resize.md).
- The new cache starts empty, so the first tokens after a resize are slower while it refills. An experimental opt-in (`LLAMA_MOE_RESIZE_KEEP=1`) fills it with the most valuable experts of the old one before the first decode; in our one measurement it gave +0.5 to +5 % on the first requests and made the resize about 1 s longer (see [docs/cie/moe-cache-resize.md](docs/cie/moe-cache-resize.md)).
- If allocating the new size fails, CIE tries to restore the previous size and, if that also fails, to run without a cache. The library returns `-1` on failure, and the HTTP error includes the resulting `after` snapshot when available: check `requested_bytes`, `cache_bytes` and `usable` to see the resulting state. Restoration is best effort. If even the cache-less state cannot be set up, the context reports `"usable": false` and refuses to decode until a later resize succeeds.
- Several POSTs are queued and applied one after another, in the order they reach the queue.
- `--endpoint-moe-cache` cannot be combined with idle sleep (`--sleep-idle-seconds` of 0 or more; `-1`, the default, is fine). In router mode the endpoint answers 501, so call the model's own instance.
- Library users can call `llama_moe_cache_resize(ctx, bytes)` and `llama_moe_cache_info(ctx)` (see `include/llama.h`). They must call it between decodes, never concurrently with `llama_decode`. The string from `llama_moe_cache_info` is valid until the next call on the same context.
- If you set `--api-key`, add your usual `Authorization: Bearer ...` header to the `curl` commands as well; the cache token is an additional requirement for POST.

Details: [docs/cie/moe-cache-resize.md](docs/cie/moe-cache-resize.md).

## Use the HIP graph mitigation

Set the variable before starting the server. Its presence enables it, whatever the value.

```powershell
$env:GGML_CUDA_GRAPH_REINSTANTIATE = '1'    # sh: export GGML_CUDA_GRAPH_REINSTANTIATE=1
```

## Stop the server and turn the features off

- **Stop:** press Ctrl+C in the server's window (or terminal).
- **Cache endpoint:** start without `--endpoint-moe-cache`, with `LLAMA_ARG_ENDPOINT_MOE_CACHE` unset. Both routes then answer 501. With the endpoint on but no `LLAMA_MOE_CACHE_TOKEN`, every POST is refused.
- **HIP mitigation:** unset the variable (`Remove-Item Env:GGML_CUDA_GRAPH_REINSTANTIATE`, or `unset GGML_CUDA_GRAPH_REINSTANTIATE`). Setting it to `0` does not turn it off.

With the endpoint off and the variable unset, CIE's additions do not change inference.

## Troubleshooting

| Symptom | What to check |
|---|---|
| PowerShell says running scripts is disabled | Use the `-ExecutionPolicy Bypass` form shown under [Build](#build). |
| The build stops with `MISSING_ROCM`, `MISSING_VS` or `MISSING_TOOL` | Install the named requirement, or pass `-RocmPath` to point at the HIP SDK. |
| The build stops with `BUILD_FAIL` | Read `build-hip\configure.log` or `build-hip\build.log`. |
| `'vswhere.exe' is not recognized` during the build | Printed by Visual Studio's environment script. The build continues; check that it ends with `BUILD_OK`. |
| A missing-DLL dialog (for example `hipblas.dll`), or the program exits at once with no output | Starting the programs directly: add the HIP SDK `bin` folder to `PATH`, see [Run](#run). Through `cie.ps1`: install the SDK in its default folder or set `HIP_PATH`; `cie.ps1 doctor` shows the folders `run` will use. |
| Which GPU is used? | `.\build-hip\bin\llama-server.exe --list-devices`, then select one with `-dev` (for example `-dev ROCm0`). |
| `cie.ps1 run` exits with code 2 and lists several GPUs | Expected on a PC with more than one GPU: the launcher starts nothing until one device is named. Pass `-Device ROCm1` (or `-AllDevices` for a plain run that should split over all of them). |
| `/moe-cache` answers 501 | The server was started without `--endpoint-moe-cache`, or it is a router. |
| POST answers 403 | No token was set when the server started, the header is missing or different, or the size is above the ceiling. The error message says which. |
| POST answers 500 | The server was started without `--moe-cache-mib`, `LLAMA_MOE_CACHE_TRACE` is set, or the allocation failed. Read `after` in the response. |
| A resize succeeds but GPU memory does not move | The cache only holds experts that live in host memory. Check that the server was started with `--cpu-moe` and that the model is MoE. |
| The server refuses to start with the endpoint | Remove `--sleep-idle-seconds`; the two cannot be combined. |
| The demo says the generation finished before the resize | Raise `-NPredict`. |
| The server runs out of GPU memory while loading | Lower `--moe-cache-mib`, or set a smaller context with `-c`. |
| A crash in graph code on HIP | Try `GGML_CUDA_GRAPH_REINSTANTIATE`; the conservative fallback is `GGML_CUDA_DISABLE_GRAPHS=1`. |
| `GET /` returns 404 | Expected: the build script leaves the web UI out. Use the HTTP API, or build with `-PrebuiltUi`. |

## Verification

The runs in this section are the `v0.1.0-alpha.1` live-resize qualification. Measurements of the `v0.2.0-alpha.1` release binaries (automatic sizing, elastic adaptation, device refusal, performance) are in the release notes of that version.

Measured on the release candidate source before its final documentation corrections (the compiled code is the same as in `v0.1.0-alpha.1`; since then only documentation text and comment lines in `include/llama.h` changed), built with `scripts/build-hip-windows.ps1 -Native` (an earlier revision of the script that kept upstream's prebuilt web UI default; see Web UI above). Each run used one server process, and every figure below is a single sample (n = 1 per step), so speeds are indicative only.

**Setup:**
- Hardware and software: Windows 10, RX 6800 XT (gfx1030, the GPU without a display attached), AMD HIP SDK 6.4.2, driver 32.0.21045.29003, Ryzen 9 5900XT.
- Model: Qwen4-35B-A3B UD-Q4_K_XL (two GGUF files).
- Flags: `-dev ROCm1 -ngl 99 --cpu-moe --moe-cache-mib 7168 -fa on -c 8192 -b 4096 -ub 4096 -t 6 -np 2 --no-webui --endpoint-moe-cache --moe-cache-max-mib 7168`, plus `LLAMA_MOE_CACHE_DIRECT_IO=1` (upstream's direct-I/O expert reader).
- Decoding: greedy (temperature 0), 128 tokens per sample.
- Memory figure: the Windows per-process "GPU Process Memory\Dedicated Usage" counter of the server process. "Shared" below is the matching shared-usage counter.

| Step | Result |
|---|---|
| Server ready (7168 MiB requested; the cache reports 7229 MiB in total) | process GPU memory 11933 MiB |
| Warmed decode before any resize (sample A) | 22.8 tokens/s; process GPU memory 13083 MiB |
| Shrink to 2048 MiB (cache reports 2110 MiB) | 334 ms in the engine (349 ms HTTP round trip); process GPU memory **13083 → 7944 MiB (−5.0 GiB)**; the shared counter was 749 MiB at both samples |
| Decode at 2 GiB (sample B) | 9.0 tokens/s, same server process; the server log and code show the KV allocation is kept |
| Grow back to 7168 MiB | 519 ms in the engine (534 ms round trip); process GPU memory back to 13017 MiB right after |
| Decode after growing back (sample C) | 22.8 tokens/s; output digest equal to sample A |
| Shrink while a 384-token generation was running | applied between two decode steps in 294 ms (`slots_processing: 1`); the generation finished, and its text matched the unresized reference run |
| Intermediate sizes 4096 → 1024 → 0 → 3072 → 7168 MiB | each applied in 163–589 ms in the engine (177–604 ms round trip); process GPU memory 10040 / 6954 / 5930 / 9013 / 13330 MiB |
| Refusals | 7 refused requests: 403 for a missing or wrong token and for a size above the ceiling, 400 for a negative number, a string, an empty object and a non-JSON body. The sampled GPU memory counters did not change and no resize was recorded. The server had a token configured in this run; the case of a server started without a token is covered by the component test, not by this run. |
| Two POSTs sent at once | both returned 200 and were applied one after the other (the second one's `before` equals the first one's `after`) |
| Upstream llama.cpp (base commit, built separately), same inference flags | identical greedy output to sample A; 22.6 tokens/s (single sample) |

Notes:
- **Output at a smaller cache differs.** The output at 2 GiB differs from the output at 7 GiB in this run. A resize alone did not change the output: sample C matches sample A.
- **The first tokens after a resize are slower.** The rebuilt cache starts empty. The intermediate-size decode figures are 32-token samples taken right after each resize, so they are not steady-state speeds. In that sample a cache of 0, with experts computed on the CPU (`--cpu-moe`), was faster (17.4 tokens/s) than a 1 GiB cache that was still refilling (6.2 tokens/s).
- **The other GPU is touched slightly.** The per-process counters showed about 140 MiB on the other GPU, even though only `ROCm1` was selected. We did not trace which component allocated it.
- **What the memory figures do and do not show.** They are the Windows counters of one process, sampled after each step. They are not a claim about every allocation the driver makes.

**HIP graph mitigation:**
- The release replay, on a build of the release candidate (the same compiled code as `v0.1.0-alpha.1`), ran in two consecutive blocks of ten relaunches. With the switch unset, two cycles logged `ECONNRESET` and were marked as crashes. With the switch enabled, all ten returned the expected text. The one-sided Fisher exact p-value was 0.237, so ten cycles per arm cannot establish the effect on their own. The replay records contain no binary hashes or crash stacks. See [docs/cie/hip-graph-reinstantiate.md](docs/cie/hip-graph-reinstantiate.md).

**Tests:**
- `test-moe-resize` (the resize driver; no device needed) passes on the CPU build (MSVC) and on the HIP build.
- `test-server-component` (includes the endpoint request checks) passes on the CPU build.

**End to end from the source tarball:**
- Extracted the source tarball and built it with the documented command (`.\scripts\build-hip-windows.ps1 -GpuTargets gfx1030`) and the script's defaults: portable CPU code, and no prebuilt web UI (`LLAMA_USE_PREBUILT_UI=OFF` in the CMake cache). `test-moe-resize` passed on that build.
- The server was started with the arguments of the resize example above plus `-dev ROCm1 -c 16384 --port 18350` and `LLAMA_MOE_CACHE_DIRECT_IO=1`, by a local test harness rather than `Start-Process` (the harness also put the HIP SDK `bin` folder on `PATH`), and without `--no-webui`. It returned HTTP 404 at `/`.
- The README `curl` commands: the GET returned the state, the shrink to 2048 MiB and the grow to 7168 MiB returned status 1, and a request for 9000 MiB returned HTTP 403 (above the ceiling).
- The README PowerShell steps, with port 18350: the token lines produced 64 lowercase hex characters; the shrink took 254 ms in the engine and the grow 393 ms.
- `scripts/cie-moe-cache-demo.ps1`, run as in the PowerShell block above (`powershell -NoProfile -ExecutionPolicy Bypass -File ... -ServerPid <pid>`), logged a 236 ms shrink round trip with one slot processing (process GPU memory 11544 → 7030 MiB), then a completed 512-token response and a grow back to 7168 MiB (397 ms round trip). Its input checks refused an `ftp://` URL, out-of-range numbers and a shrink size that was not below the starting size.
- With native MTP speculative decoding (`--spec-type draft-mtp --spec-draft-n-max 1`), a shrink to 2 GiB took 233 ms in the engine with one slot processing. The three 256-token greedy outputs (before, during and after the resize) were byte-identical. Draft acceptance changed slightly: 116/139 before, 115/140 during the resize and 116/139 after growing back.
- A later walkthrough used a fresh build of the source archive and ran the PowerShell steps with `Start-Process` as written (with the `PATH` line and a quoted model path), then the `curl` commands and the demo (a 372 ms shrink round trip with one slot processing, process GPU memory 15883 → 11369 MiB), and stopped the server with Ctrl+C (exit code 0). The test PC has two GPUs; `HIP_VISIBLE_DEVICES=1` was set so that only one was used.

## Known limitations

- **Single tested platform.** Live resizing and the HIP mitigation were only run on Windows + HIP (ROCm 6.4) + RX 6800 XT. The CPU (MSVC) build and the two test programs were also run. No other backend or OS was tested.
- **Resize scheduling and reporting.** A few edge cases in the resize path are known and not fixed in this release: a sustained backlog of authorized resize requests can delay generation, and in rare failure paths the reported result can be wrong or a snapshot can show `"capable": false`. The list is in [docs/cie/moe-cache-resize.md](docs/cie/moe-cache-resize.md#known-limitations). Use a standalone (non-router) `llama-server` instance for live resizing.
- **The trust boundary is the local operator.** The token protects against other local users and accidental callers. It is not multi-tenant isolation. Anyone who can read the token, or who runs as the server's user, can resize the cache up to the ceiling.
- **No external resource authority.** The ceiling is fixed at launch. After a contraction, a token holder can grow the cache back up to that ceiling. CIE has no protocol yet for an external controller to lower the ceiling at runtime. Integrators who need managed allocation must enforce it outside the engine.
- **Peak memory during a resize** is the old cache released first, then the new one allocated, so the two never coexist. Compute buffers are re-reserved, so expect transient allocation churn. Generation is paused while the cache is rebuilt; a failed rebuild can leave the context unusable (see the rules above). Memory accounting reflects the backend's view; driver-level residency can lag.
- **Host memory pressure:** releasing the old cache reads its state back from the device into host memory (upstream behaviour). If the host is out of memory at that moment, the process can terminate.
- **Speculative decoding:** only the main model's expert cache is resized. A draft or MTP context keeps its own allocation.
- **The HIP graph mitigation** is an availability mitigation: it avoids the graph update call on one reproduced crash path. It does not prove HIP graphs reliable in general. If you see crashes in graph code, `GGML_CUDA_DISABLE_GRAPHS=1` is the conservative fallback.
- **Automatic sizing is sampled, not enforced.** `cie.ps1 -Auto` compares a sampled per-process GPU-memory counter with the budget, with a safety margin. Nothing stops the process from using more later (longer contexts, more slots, the driver).
- **The working-set cap is not a system memory ceiling.** `-HostWsCapGiB` limits the resident pages of the server process only; it does not limit commit, other processes or the file cache.
- **`--moe-cache-cpu-share` above 0 is numerically unqualified** (upstream feature, off by default). An earlier quality check of CPU-computed expert misses failed and has not been repeated with a passing result.
- **Warm start across a resize and the seed file stay experimental and off by default**: correct in the tests; the seed file's measured gain (a cold 2048-token prefill, [docs/cie/moe-cache-seed.md](docs/cie/moe-cache-seed.md)) is documented, the resize warm start did not reach the bar set for it, and `LLAMA_MOE_CACHE_PREFILL_FILL=2` did not meet its target.
- **Launcher ended from outside.** If the `cie.ps1` process itself is killed (Task Manager, `Stop-Process`), its server keeps running and holds its GPU memory until you stop it (its process id is printed at start). Every other stop and error path stops the server.
- **Trusted installation.** CIE enforces the inference configuration you select (one model, one GPU, no router) when its own binaries and the AMD HIP SDK and driver are a trusted installation. Install it where only you (and administrators) can change it, for example a folder under your user profile. CIE does not defend against another local account that can replace its programs, DLLs or folders, or the HIP SDK; that is outside this alpha's guarantees. `cie.ps1` gives the server a `PATH` of the package folder, one HIP SDK `bin` folder (`HIP_PATH\bin`, else `C:\Program Files\AMD\ROCm\<version>\bin`, the first that holds `hipblas.dll`) and the Windows folders, so an unrelated DLL on your `PATH` is not loaded by accident; it does not check folder permissions.
- **No API key through the launcher.** `cie.ps1` refuses `--api-key`, `--api-key-file`, `LLAMA_API_KEY` and `LLAMA_ARG_API_KEY_FILE`, because its own requests to the server carry no key. Start `llama-server` yourself if you need one.
- **GPU selection is not a security boundary.** The launcher's one-GPU isolation (visibility masks plus `llama-server --standalone`) is meant to stop the server from using a GPU that was not chosen, by mistake or through llama.cpp configuration; it was tested on Windows + HIP only. It is not operating-system isolation and CIE claims no isolation from other local users: any program of the same user, or another local account, can still use every GPU directly.
- **HIP SDK and driver versions:** only the versions in [docs/cie/ENVIRONMENT.md](docs/cie/ENVIRONMENT.md) were tested. HIP SDK 7.x does not support RDNA2.
- **Unified memory plan (`LLAMA_MEM_BUDGET_MIB`)** was run with one slot on one GPU. It reads the device's used memory, which includes other programs on the same GPU (the safe direction). It is a budget for this server, not a limit on the GPU, and a plan, not a strict instantaneous ceiling: with the cache sized at the limit, set `LLAMA_MEM_MARGIN_MIB` to at least 512. The demonstrated idle reclamation used `--cache-ram 0`: the idle path does not shrink the context while the prompt cache in host RAM holds a prompt longer than the smaller size, so with the default `--cache-ram` it may never shrink. With `LLAMA_MEM_BUDGET_MIB` set to a positive value, the server (the model instance, under the router) refuses to start together with the upload stream, idle sleep (`--sleep-idle-seconds`), a target and draft model on more than one GPU, or a tensor split (multi-GPU planning is not implemented; the device refusals were tested as configuration logic only; a multimodal projector on another GPU is not checked and not planned). A budget below what the model needs without any expert cache leaves the server running with a warning, and the plan refuses growth while the memory in use stays above the limit. Correct continuation was checked on the tested conversation turns against a reference server, not for every configuration. After a failed growth that loses the context memory, the server answers completions with HTTP 500 until an explicit resize rebuilds the context (the conversation must then be sent again); it does not rebuild it automatically.
- **Context growth in place** is not KV streaming, paging or host-resident KV: the whole KV cache stays in device memory. It covers growth of an unquantized KV cache with one KV stream; a shrink, several streams, a quantized KV cache, sliding-window caches and the mirrored caches of a draft context use the rebuild of `v0.3.0-alpha.1`.
- **Upload stream:** cancelling a long prompt took 2.2-3.5 s until the next request was served, against 0.2-2.3 s without it; it needs direct I/O; its device buffer comes out of the expert cache at equal memory.
- **Host memory grows with the prompt cache.** By default the server keeps prompts in host RAM up to `--cache-ram` (8 GiB); in a 25-request run its private memory grew by about 175 MiB per request in both `v0.3.0-alpha.1` and `v0.4.0-alpha.1`, and stayed flat with `--cache-ram 0`.
- **Host expert tier (`LLAMA_MOE_HOST_TIER_MIB`)** is extra host memory (its bound, plus about 0.15 % of bookkeeping, plus the pinned read-ahead arenas and read slots that exist without it). Its measured benefit is for decode and short prompts at equal device memory; it makes no claim at equal total (device plus host) resources, and a large prefill can be slower with it unless the cap `LLAMA_MOE_HOST_TIER_MAX_BATCH` keeps that ubatch on the read-ahead path. It needs direct I/O and is fed only by direct I/O reads: do not enable it on a unified-memory device or wherever the filesystem refuses direct I/O and the engine falls back to mmap (the tier stays empty and still holds its memory). With a verification mode on, a read thread may still read a shard once after a mismatch was detected and before the file is flagged (the bytes are never uploaded).
- **KV relocation (`LLAMA_KV_HOST_MIB`)** moves whole layers between the device and host memory while the context is idle; the next decode restores the whole cache first. It is not demand paging and not streamed attention, it covers a plain, a hybrid and a hybrid-with-indexer KV cache only, and its device release was measured on one machine.
- **Auto load mode (default change):** an integrated GPU whose model is larger than the free host memory keeps mmap instead of copying the model into host memory; an explicit load mode, and a discrete GPU, are unchanged.
- **Not run:** a second unified-memory system (it was not available) and any GPU other than the RX 6800 XT for the new features; the heterogeneous CPU share (`--moe-cache-cpu-share`) stays unqualified; the upload stream still cannot be combined with a positive `LLAMA_MEM_BUDGET_MIB`.
- Not included: predictive prefetch, expert-residency policies and other research features. They were not qualified, so they are not in this release.

## Security

See [SECURITY.md](SECURITY.md). In short: bind to `127.0.0.1` (the default unless you pass `--host` or `LLAMA_ARG_HOST`), keep `--endpoint-moe-cache` off unless you need it, treat the token as a secret, and treat model files as untrusted input, as upstream llama.cpp's own security notes describe. The build script builds without TLS (`LLAMA_OPENSSL=OFF`); for remote access put an external TLS terminator in front.

## Contributing and issues

Issues and pull requests that concern CIE's patches are welcome here. Problems that also occur in upstream llama.cpp belong upstream: please reproduce them there first. Changes that are useful outside CIE are offered upstream, following [llama.cpp's contribution and AI-usage policy](AGENTS.md). CIE tries to stay a thin patch set, not a diverging fork.

## How this was made

The CIE patches were developed with substantial AI assistance (Anthropic Claude models), under the direction of the project's human maintainer, who is accountable for the release. Commits carry `Co-Authored-By` trailers that disclose this. Runtime release and restore of the upstream expert cache has also been proposed independently upstream (see above). CIE makes no claim of priority or exclusivity.

## License

MIT, like upstream llama.cpp: see [LICENSE](LICENSE) (Copyright (c) 2023-2026 The ggml authors). CIE's own changes are released under the same MIT license (Copyright (c) 2026 bjlly123). Third-party components that upstream vendors keep their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [licenses/](licenses/).

The upstream llama.cpp README is preserved at [docs/llama.cpp-README.md](docs/llama.cpp-README.md).
