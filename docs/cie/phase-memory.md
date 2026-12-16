# Phase-dependent memory and hardware-aware planning

Status: **experimental**, opt-in. Added in `v0.5.0-alpha.1`. The graph decision, the restore reserves and the plan's host numbers live inside the unified memory plan ([unified-memory.md](unified-memory.md)): they need `LLAMA_MEM_BUDGET_MIB`, and with `LLAMA_MEM_PHASE_REUSE` unset (or `0`) and no host consumer (`LLAMA_MOE_HOST_TIER_MIB`, `LLAMA_KV_HOST_MIB`) the engine behaves exactly as in `v0.4.0-alpha.1` (the new plan fields are all zero, so every number of the plan is unchanged). The host ceiling `LLAMA_MEM_HOST_BUDGET_MIB` is read by the host ledger of the process and does not need the plan; unset, there is no ceiling.

## Where the device memory goes, by phase

| Phase | Device memory | Kind |
|---|---|---|
| load | model weights, KV cache, draft (MTP) context, expert cache | permanent (the cache is expensive to rebuild: it starts empty) |
| load / reserve | compute buffer per context (sized by the worst-case prompt graph, never shrinks) | permanent buffer, temporary use; rebuilt on every context or cache resize |
| prefill | expert uploads into the scheduler scratch inside the compute buffer; pinned host staging (host) | temporary |
| prefill / decode / verify | backend pool (`ggml_cuda_pool_leg` on HIP without VMM keeps freed temporaries) and captured HIP graphs, one per distinct graph shape | retained by the backend; appears after the first long prompt; about 1.9 GiB at 7000 tokens with MTP on an RX 6800 XT |
| MTP draft | the draft context's own compute buffer (516 MiB at `-ub 512`, next to 538 MiB of the target) | permanent, idle most of the time |
| context growth | new memory module built next to the old one | transient peak |
| cache resize | old cache released, scheduler released, new cache, scheduler reserved again | transient, cache empty afterwards |

## What this adds

### 1. Graphs: held back, or turned off and given to the cache (`LLAMA_MEM_PHASE_REUSE=1`)

Captured graphs keep device memory that the plan cannot see before the first long prompt. With the opt-in and a budget the plan decides, **at load, before the first graph is computed** (the switch of the backend, `GGML_CUDA_DISABLE_GRAPHS`, is read once, at the warm-up):

| Device | `LLAMA_MEM_GRAPHS=auto` (default) |
|---|---|
| HIP on a discrete GPU (the measured case, [performance-configuration.md](performance-configuration.md)) | graphs **off** (the same kernels, `GGML_CUDA_DISABLE_GRAPHS=1` set by the server), the estimate is credited to the expert cache |
| CUDA, or HIP on an integrated GPU (not measured) | graphs stay on, nothing is held unless `LLAMA_MEM_GRAPH_MIB` is set |
| Vulkan, Metal, CPU | nothing to recover |

`LLAMA_MEM_GRAPHS=on` keeps the graphs and the plan holds the estimate back from the limit; `off` forces them off. An operator who already set `GGML_CUDA_DISABLE_GRAPHS` is respected: the plan does not set it again, and credits nothing unless `LLAMA_MEM_GRAPH_MIB` is given (the budget was sized with the graphs off).

`LLAMA_MEM_GRAPH_MIB` is the estimate (default **1900** on the measured device, 0 elsewhere). The plan keeps three numbers apart, all in `GET /moe-cache` `mem_plan.phase`:

- **requested** `graph_requested_mib`: the estimate;
- **reserved** `graph_reserved_mib` / `graph_held_mib`: what the limit holds back while the graphs are on; it is released only against what the backend reports as allocated for captured graphs (`graph_captured_mib`; no backend reports it yet, so it is kept; `graph_observed_mib` is the growth of the untracked memory since the start, shown only);
- **credited** `graph_credit_mib`: added to the preferred size of the expert cache (`cache_pref`, and to the ceiling if the cache was at it). At start the cache (empty) is grown to it through the normal plan transaction (`last_transaction.kind` `phase_credit`), as far as the plan says it fits, within the margin and the free memory of the device. The saving is **cache capacity**, not a counter: read it in `cache_mib` and in the device free memory.

**This is configuration G made automatic, not a new saving.** The decision runs the same kernels as `GGML_CUDA_DISABLE_GRAPHS=1` and gives the same memory to the expert cache that [performance-configuration.md](performance-configuration.md) describes for that setting; what it adds is that the plan makes the choice at load, counts it in the budget and reports it, so an operator who budgets with `LLAMA_MEM_BUDGET_MIB` does not have to set the variable and size the cache by hand. Compared with configuration G set by hand the expected saving is zero (measured at the same budget against the graphs left on: the expert cache grew from 8816 to 9522 MiB and the graph memory observed fell from 2161 to 278 MiB; a side-by-side run against `GGML_CUDA_DISABLE_GRAPHS=1` set by hand was not made, see [v0.5-qualification.md](v0.5-qualification.md)).

The credit is an estimate from one measurement; check `graph_observed_mib` and the device peak after your longest prompt, and set `LLAMA_MEM_GRAPH_MIB` to your own figure. Keep the margin at 512 MiB or more.

### 2. Shared compute buffers of the draft context: removed (deferred)

The port of upstream d316259b1 (the draft context allocating its graphs in the compute buffers of its target) is **not part of this release**: the allocator and the scheduler (`ggml/`) are those of `v0.4.0-alpha.1` again, and `LLAMA_SHARE_COMPUTE_BUFFERS` does nothing (`LLAMA_MEM_PHASE_REUSE` no longer turns sharing on). It was removed after review, and may come back in a later release, because the reviews kept finding defects that come from CIE replacing the scheduler of a context on every live resize and relocation, which upstream never does: a draft kept pointers to a freed or replaced target (the MTP state source, the DFlash `ctx_other`), the scheduler pool is counted without atomics so every teardown, resize and status read of one context had to be serialized with its siblings, a draft that decodes while the KV cache of its target is parked reserves a pool of its own, nested sharing (a draft of a draft) was not covered, and the allocator change added a heap allocation to every ordinary allocator. Each fix opened another path; the saving (one compute buffer instead of two) is not worth a default-path difference. The memory plan counts the compute buffer of each context, as before.

### 3. Memory domains and capabilities (for the host tier and the host-resident KV)

`llama_mem_caps` (`src/llama-mem-caps.h`) is read from the device type and properties, never from a name: `GPU` is discrete memory, `IGPU` is unified memory (one pool shared by the device and the host); it also carries total and free memory, host buffer, async, events and buffer-from-host-pointer support, and the backend name.

The plan has a host domain: `host_budget` (`LLAMA_MEM_HOST_BUDGET_MIB`, 0 = none) and a reservation per consumer (`LLAMA_MEM_HOST_EXPERT_TIER`, `LLAMA_MEM_HOST_KV`, `LLAMA_MEM_HOST_STAGING`) reported with `llama_mem_plan_host_set` (server: `mem_plan_set_host`), granted with `llama_mem_plan_host_request`. On a **discrete** GPU the host reservations count against the host budget only. On a **unified** device they count against the one budget together with the device bytes, once: the limit is lowered by them, and they are counted as tracked memory so that they do not reappear in the untracked device memory. `reclaimable` is a reported entry for device bytes that their owner can give back (it is never counted as free).

## What is not done

The upstream commit f8b2ea0be (prefill scratch used as expert cache during decode) is **not** ported: it keeps its state in the cache object and assumes the scheduler is never rebuilt, which CIE does on every live resize (stale banks would give silent wrong experts), and it needs its own plan entry. Also not part of this release: a heterogeneous CPU share (`--moe-cache-cpu-share`) stays numerically unqualified, and the plan makes no decision about it.

## Tests

`test-mem-plan` (no device: decisions, UMA single budget, host grants, the host ledger and its charges, refusal paths unchanged, everything off equal to v0.4), `test-kv-relocate` (the host budget refuses a relocation). These are CPU tests; the GPU measurements are in [v0.5-qualification.md](v0.5-qualification.md).

## The consumers in the plan (host expert tier, host-resident KV)

Each observation of the plan reads what the consumers hold and reports it to the host domain; nothing is read unless the consumer exists (`LLAMA_MOE_HOST_TIER_MIB`, `LLAMA_KV_HOST_MIB`), so without them the numbers are those of before.

- **Host expert tier** (read from the ledger): the capacity of the tier is the host reservation `expert_tier_mib` (once per model: a draft context on the same model does not add it again).
- **KV on the host tier** (`llama_kv_tier_host_bytes`, `restore_bytes` of `llama_kv_tier_info`): the host bytes of the target and of the draft context are the reservation `kv_mib`. The plan's `kv_mib` stays the device part. The device bytes that a restore needs (`restore_bytes`) are **reserved on the device while the KV is on the host** (`kv_restore_reserved_mib`): the limit is lowered by them, so a cache request, the idle regrow of the cache and a capacity growth get exactly the room they got with the KV on the device, and the bytes that a demand restore needs can never be taken. A capacity change restores the layers first and builds the new module next to them, so the module at another capacity is estimated from the whole KV (device and host), and the peak is the restored old module plus the new one.
- On a **unified** pool the host expert tier is charged once, inside the single budget (no double counting); it is only useful when the experts are read with direct I/O, see [host-tier.md](host-tier.md). Both the host copy of a KV relocation and the restore reserve count against the one budget (a restore holds the host copy and the new device buffers together); on a discrete GPU the host copy counts against `LLAMA_MEM_HOST_BUDGET_MIB` only.
- The relocation itself is not asked of the plan: a move of KV to the host is the caller's decision (`llama_kv_relocate`), the plan only keeps the numbers right afterwards (the next observation).

## Review fixes (the host ceiling and the plan)

- **Scratch for the restore.** While the KV cache is on the host tier, and after a restore until the reservation of the scheduler has succeeded (`reserve_pending`), the limit also holds the compute buffers that the next decode reserves again (`compute_resume_reserved_mib`), next to the KV bytes of the restore. The reference is not lowered while it is held.
- **Host ceiling.** `LLAMA_MEM_HOST_BUDGET_MIB` is enforced where the host memory is allocated, from one ledger of the process (`src/llama-mem-host.h`, never destroyed): the check and the entry are one step under the ledger mutex (two contexts cannot both pass), the expert tier is clamped to what the budget leaves before it allocates, and a relocation of KV to the host is refused when the host copy and the other consumers would exceed it. A charge is given back after the buffers it counts are freed (the cache and the tier hold it as a member that is destroyed last). The plan reads the expert tier from the ledger (once per model, also when the cache of a context was resized to 0 and the slab stays). Unset: no ceiling.
- **Unified pool.** The host reservations (tier, host KV) count in full against the budget. Nothing of them is taken out of the device memory reading unless the backend says that its reading includes host allocations (`llama_mem_caps::host_in_reading`, false for every backend: the Vulkan reading is its own heap): the plan can then count some bytes twice, never hide usage.
- **Graph reserve.** The growth of the untracked device memory does not release the reserve (another process also makes it grow): only `graph_captured_mib` does, which a backend would report (none does yet), so the reserve is kept while the graphs are on.
