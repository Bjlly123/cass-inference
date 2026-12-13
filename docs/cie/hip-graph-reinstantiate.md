# HIP graph re-instantiation (`GGML_CUDA_GRAPH_REINSTANTIATE`)

Status: **experimental availability mitigation**. Off by default.

## Problem observed

On Windows 10 with the AMD HIP SDK (ROCm 6.4) and an RX 6800 XT (gfx1030), `llama-server` built with HIP graphs (the default) sometimes crashed. Our development debugging pointed at an access violation inside the HIP runtime in `hipGraphExecUpdate`, reached from ggml's CUDA/HIP graph update path. Those debugging records are not part of this release. The crash happened in the last chunk of a chunked prefill, when a resumed multi-turn chat followed a 1-token readiness request. The reproduction used a Qwen MoE model with the expert cache, `-ub 4096` and a 7-message history.

## What the switch does

ggml normally refreshes an existing executable graph with `cudaGraphExecUpdate` (`hipGraphExecUpdate` on HIP). With `GGML_CUDA_GRAPH_REINSTANTIATE` set, it destroys the executable graph and instantiates it again from the newly captured graph instead. Graphs stay enabled, but the update call is never made. The variable is enabled by its presence: any value, including `0`, turns it on. It is read once, on first use, and only in builds with CUDA/HIP graphs. Leave it unset to keep upstream behaviour.

## Evidence (bounded)

One machine, a build of the release candidate (the same compiled code as `v0.1.0-alpha.1`; only documentation text and header comments changed since): the crash-replay harness relaunched the server and replayed the same request sequence, in two consecutive blocks of ten relaunches (switch enabled first, then unset).

| Variant | Result |
|---|---|
| switch unset (graph update) | 2 of 10 cycles logged `ECONNRESET` and were marked as crashes |
| `GGML_CUDA_GRAPH_REINSTANTIATE` set to `1` | all 10 cycles returned the expected text |

The one-sided Fisher exact p-value was 0.237, so this run alone does not establish an effect. The arms were not interleaved. The replay records contain no binary hashes or crash stacks.

## Limits

- This is a mitigation for one reproduced crash path. It is **not** a root-cause fix: we have not determined whether the fault lies in the HIP runtime or in how the graph is used.
- Re-instantiation can cost more than an update on every graph change. We have not measured or profiled that overhead.
- `GGML_CUDA_DISABLE_GRAPHS=1` remains the conservative fallback.
- Tested only on Windows with an RX 6800 XT (gfx1030). Not tested on Linux ROCm, on other AMD GPUs or on NVIDIA. In CUDA builds with graphs the code path is the same, but there is no known reason to use it there.

## Upstream status

A comment on llama.cpp issue [#33673](https://github.com/ggml-org/llama.cpp/issues/33673) by PeterSoder describes similar symptoms on ROCm 10 with a Radeon AI PRO R9700 (gfx1201), with variable MTP verify batches. The commenter found by A/B testing that re-instantiating instead of updating avoids the crash, inferred the faulting call from that, and offered a HIP-only workaround that re-instantiates only when the graph topology changes. That is more targeted than CIE's unconditional switch. We do not claim it is the same fault as ours. CIE will follow whatever upstream adopts and drop this patch once an equivalent is merged. Upstream already re-instantiates in a related case: PR #31284, when CUDA kernel cluster dimensions change.
