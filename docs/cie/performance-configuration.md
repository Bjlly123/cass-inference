# Runtime configuration for speed on one AMD GPU (measured)

Status: a measured recommendation for one setup, not a default (added in `v0.3.0-alpha.1`). Everything here is an environment variable or a command-line option of the existing binary; nothing in the engine changes.

## What was measured

Reference setup:
- **Hardware and software:** RX 6800 XT (16 GiB), HIP 6.4 on Windows, NVMe SSD.
- **Model:** Qwen4-35B-A3B UD-Q4_K_XL with `--cpu-moe` (experts on the host, a device expert cache), `-c 8192`, `-ub 2048`, multi-token prediction (`--spec-type draft-mtp --spec-draft-n-max 1`).
- **Runs:** fresh server, first request, 256 generated tokens, greedy.

With HIP graphs on (the default), a 7000-token prompt left the device-memory peak about 1.9 GiB higher than with graphs off: 14167 against 12276 MiB at an 8000 MiB expert cache. The output text was identical and prefill and decode were not slower with graphs off. Graphs off frees that memory, so the expert cache can be larger for the same device budget, and decode after long prompts gets faster.

| Expert cache, graphs | 7k-prompt device peak | prefill 7k / 2k | first-request decode after 7k / 2k / 300 tokens |
|---|---|---|---|
| 8000 MiB, graphs on | 14167 MiB | 476 / 430 t/s | 25.7 / 24.0 / 38.8 t/s |
| 8820 MiB, graphs off | 13103 MiB | 488 / 419 t/s | 28.6 / 26.5 / 41.8 t/s |
| 9800 MiB, graphs off | 14087 MiB | 518 / 432 t/s | 31.4 / 29.3 / 44.6 t/s |

Medians of 3 runs. The output text was byte-identical in every row. llama-perplexity with graphs off gave a KL divergence of exactly 0 against graphs on, over 2 chunks of 8192 tokens.

## Recommended performance configuration for this setup ("configuration G")

This is the configuration recommended for an RX 6800 XT (RDNA2, gfx1030) with AMD HIP SDK 6.4.2 on Windows and the model above. It was measured only there. It is not the default: HIP graphs stay on, and the three variables stay off, unless you set them.

Exact settings of the measured runs (the expert-cache size `<N>` is chosen from the profiles below):

```
set GGML_CUDA_DISABLE_GRAPHS=1
set LLAMA_MOE_CACHE_DIRECT_IO=1
set LLAMA_MOE_CACHE_PREFILL_FILL=1
set LLAMA_MOE_PREFILL_READAHEAD=2
llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -dev ROCm1 -ngl 99 --cpu-moe --moe-cache-mib <N> --moe-cache-cpu-share 0 -fa on -c 8192 -b 2048 -ub 2048 -t 8 -np 1 --spec-type draft-mtp --spec-draft-n-max 1
```

The measured server process was also pinned to 8 physical cores of a 16-core CPU (one thread per core), and the model was read from an NVMe SSD.

- `GGML_CUDA_DISABLE_GRAPHS=1` is inherited upstream llama.cpp functionality, not a CIE feature. CIE only measured its effect on this setup.
- `LLAMA_MOE_CACHE_DIRECT_IO=1` is upstream's direct I/O reader for host experts ([moe-cache.md](../moe-cache.md)); the read-ahead works only on that path.
- `LLAMA_MOE_CACHE_PREFILL_FILL=1` and `LLAMA_MOE_PREFILL_READAHEAD=2` are the experimental CIE features in [prefill-cache-fill.md](prefill-cache-fill.md) and [prefill-readahead.md](prefill-readahead.md). The read-ahead uses pinned host memory for staging (1024 MiB by default, `LLAMA_MOE_PREFILL_READAHEAD_MIB`); the measured process committed about 0.85 GiB more host memory than without it.

### Expert-cache profiles

| Profile | `--moe-cache-mib` | 7k-prompt device peak | Use |
|---|---|---|---|
| Equal memory | about 8820 | 13103 MiB | The configuration used for equal-device-memory comparisons. |
| Higher throughput | about 9800 | 14087 MiB | Faster decode after long prompts. It uses about 1 GiB more device memory than the equal-memory profile; do not compare it with other engines as if the memory were equal. |
| Context growth | below 9800 | lower | Use a smaller cache if the context will be grown at run time ([context-resize.md](context-resize.md)) or if other programs need device memory. Each token of context costs about 25 KiB of device memory with this model. |

With the 9800 MiB cache and the context grown from 8192 to 16384 tokens, the measured device peak was 14289 MiB: only 47 MiB under the 14336 MiB budget of that run. That is not enough headroom for a general setting. A larger context, a longer prompt, another driver or other programs on the GPU can need more. No cache size here is a guaranteed safe ceiling: measure the peak of your own longest prompt at your largest context size, and leave a margin.

Memory figures are sampled peaks of the server process, not enforced limits.

## Automated by the memory plan (v0.5.0-alpha.1)

With `LLAMA_MEM_BUDGET_MIB` and `LLAMA_MEM_PHASE_REUSE=1`, the unified memory plan makes the graphs-off choice of this page at load on an HIP discrete GPU and credits the graph memory to the expert cache ([phase-memory.md](phase-memory.md)). That is configuration G applied by the plan, not a further saving: expect the same memory and the same speed as setting `GGML_CUDA_DISABLE_GRAPHS=1` yourself and giving the cache the memory.

## Limits

- Measured on one GPU model, one OS and one model. With graphs off, every kernel launch is issued individually. On other backends, GPUs or batch shapes this can be slower; compare on your machine.
- Why graph capture holds the memory was not established. It is consistent with the graphs keeping the memory pool's temporary buffers alive.
- Prompts of 2048 tokens and shorter gain little prefill from these settings.
- The runs were short (first requests on a fresh server, medians of 3). Sustained throughput, thermals and long-running memory behaviour were not qualified.
