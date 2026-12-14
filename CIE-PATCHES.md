# CIE patch inventory

CIE = upstream llama.cpp at a pinned commit + the patches below, as separate logical commits on top of it. Nothing else in the tree differs from upstream except the documentation files listed at the end.

**Upstream base:** [`ggml-org/llama.cpp@a48159cd9903ccaaa585f393ec086a0a921d89b5`](https://github.com/ggml-org/llama.cpp/commit/a48159cd9903ccaaa585f393ec086a0a921d89b5) (2026-12-12)

| # | Commit (subject; see `git log` from the upstream base for SHAs) | Files changed | Purpose | Depends on | Tests | Disposition |
|---|---|---|---|---|---|---|
| 1 | ggml-cuda : opt-in graph re-instantiation instead of graph update (GGML_CUDA_GRAPH_REINSTANTIATE) | `ggml/src/ggml-cuda/ggml-cuda.cu` | Availability mitigation for an access violation in the HIP runtime on ROCm 6.4 / Windows (see docs/cie/hip-graph-reinstantiate.md) | none | crash-replay harness on RX 6800 XT (hardware, not in CI) | opt-in; candidate for upstream |
| 2 | llama : resize the MoE expert cache of a live context (llama_moe_cache_resize) | `include/llama.h`, `src/CMakeLists.txt`, `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-moe-resize.cpp`, `src/llama-moe-resize.h`, `tests/CMakeLists.txt`, `tests/test-moe-resize.cpp` | `llama_moe_cache_resize()` / `llama_moe_cache_info()` | none | `test-moe-resize` (no device); live resize qualification on RX 6800 XT | opt-in (experimental API) |
| 3 | server : runtime MoE expert-cache control endpoint (opt-in, token, ceiling) | `common/arg.cpp`, `common/common.h`, `tests/test-server-component.cpp`, `tools/server/CMakeLists.txt`, `tools/server/README.md`, `tools/server/server-context.cpp`, `tools/server/server-context.h`, `tools/server/server-moe-cache.h`, `tools/server/server-task.h`, `tools/server/server.cpp` | `GET/POST /moe-cache` behind `--endpoint-moe-cache`, token + ceiling | 2 | `test-server-component` (endpoint request checks, CPU); live qualification | opt-in (off by default) |
| 4 | llama : keep the most valuable MoE cache experts across a resize | `src/llama-moe-cache.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-resize.cpp`, `src/llama-moe-resize.h`, `src/llama-context.cpp`, `src/llama-context.h`, `tests/test-moe-resize.cpp`, `docs/cie/moe-cache-resize.md`, `README.md` | warm start of the rebuilt cache: the experts with the highest recency/frequency count are refilled from the host copy; `LLAMA_MOE_RESIZE_KEEP=0` turns it off | 2 | `test-moe-resize` (selection and slot assignment, no device); live check with `LLAMA_MOE_RESIZE_VERIFY=1` | applies only to a resize; experimental |
| 5 | docs : Cassiopeia Inference Engine distribution files | `README.md`, `CIE-PATCHES.md`, `CHANGELOG.md`, `SECURITY.md`, `THIRD_PARTY_NOTICES.md`, `docs/cie/hip-graph-reinstantiate.md`, `docs/cie/moe-cache-resize.md`, `docs/llama.cpp-README.md`, `docs/llama.cpp-SECURITY.md`, `scripts/build-hip-windows.ps1`, `scripts/cie-moe-cache-demo.ps1` | distribution identity, build and usage docs | none | none | distribution only, never upstreamed |

The file lists are the files changed by each commit. Together they are the complete set of differences from the upstream base; check with `git diff --stat a48159cd9903ccaaa585f393ec086a0a921d89b5 v0.1.0-alpha.1`.

## Relationship to upstream work

- **MoE expert cache:** upstream PR #29887 added the cache and PR #33963 moved its lookup into the graph; both are merged and are part of the pinned base. CIE only adds the runtime resize. (PR #34056, which proposed automatic sizing at load, was closed without merging and is not part of CIE or of the base.)
- **Runtime release/restore:** upstream issue #34172 and PR #34224 (another contributor, open at the time of this release) propose releasing and restoring the cache at runtime. CIE shares its gate name (`--endpoint-moe-cache`) and route, but the APIs differ: #34224 proposes `{"action":"release"|"restore"}`, CIE takes `{"mib":N}`. CIE adds arbitrary sizes, a token, a ceiling and the HIP qualification. If upstream merges an equivalent, patches 2-3 will be rebased onto it, keeping only what upstream lacks, or dropped.
- **HIP graphs:** upstream issue #33673 has a comment by PeterSoder describing similar symptoms (a HIP crash with variable MTP verify batches on ROCm, Radeon AI PRO R9700) and a workaround that re-instantiates the graph when its topology changes. The commenter inferred the faulting call from A/B behaviour. CIE does not claim this is the same fault. CIE will contribute its reproduction data there rather than a competing PR, and will drop patch 1 once upstream has an equivalent. The CUDA precedent for re-instantiating is upstream PR #31284 (cluster dimensions).

## Maintenance rules

1. Rebase the series onto a newer upstream commit, rather than merging upstream into it. Keep one commit per feature.
2. When upstream provides an equivalent, verify parity on the tested hardware, then drop or slim the patch, and record that here.
3. Experimental features stay opt-in. Nothing in this series changes inference behaviour unless its flag or variable is set. The server registers both `/moe-cache` routes by default; their handlers return HTTP 501 until the endpoint is enabled. Separately, the build script `scripts/build-hip-windows.ps1` disables upstream's prebuilt web UI download by default.
