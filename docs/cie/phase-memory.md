# Phase-dependent memory and hardware-aware planning

Status: **experimental**, opt-in. Everything here lives inside the unified memory plan ([unified-memory.md](unified-memory.md)): it needs `LLAMA_MEM_BUDGET_MIB`, and with `LLAMA_MEM_PHASE_REUSE` unset (or `0`) the engine behaves exactly as in `v0.4.0-alpha.1` (the new plan fields are all zero, so every number of the plan is unchanged).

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
- **reserved** `graph_reserved_mib` / `graph_held_mib`: what the limit holds back while the graphs are on; it is released as the untracked device memory grows (`graph_observed_mib`, measured from the start of the plan), so the memory is never counted twice;
- **credited** `graph_credit_mib`: added to the preferred size of the expert cache (`cache_pref`, and to the ceiling if the cache was at it). At start the cache (empty) is grown to it through the normal plan transaction (`last_transaction.kind` `phase_credit`), as far as the plan says it fits, within the margin and the free memory of the device. The saving is **cache capacity**, not a counter: read it in `cache_mib` and in the device free memory.

The credit is an estimate from one measurement; check `graph_observed_mib` and the device peak after your longest prompt, and set `LLAMA_MEM_GRAPH_MIB` to your own figure. Keep the margin at 512 MiB or more.

### 2. Shared compute buffers of the draft context (upstream d316259b1)

With `LLAMA_SHARE_COMPUTE_BUFFERS=1` (or `LLAMA_MEM_PHASE_REUSE=1` with a budget) the draft (MTP) context allocates its graphs in the compute buffers of the target: one buffer instead of two. The plan sees it as one `compute` (the child reports none). Upstream shares by default and never replaces the target's scheduler; CIE replaces it on every context or cache resize, so the port adds: before a scheduler that has children is replaced or freed, its children release their graphs and scheduler (they attach to the new scheduler at their next reserve, otherwise they would keep the old buffers alive next to the new ones); a child that cannot attach builds its own scheduler; the target can be freed before the draft; null schedulers are tolerated. Off by default.

### 3. Memory domains and capabilities (for the host tier and the host-resident KV)

`llama_mem_caps` (`src/llama-mem-caps.h`) is read from the device type and properties, never from a name: `GPU` is discrete memory, `IGPU` is unified memory (one pool shared by the device and the host); it also carries total and free memory, host buffer, async, events and buffer-from-host-pointer support, and the backend name.

The plan has a host domain: `host_budget` (`LLAMA_MEM_HOST_BUDGET_MIB`, 0 = none) and a reservation per consumer (`LLAMA_MEM_HOST_EXPERT_TIER`, `LLAMA_MEM_HOST_KV`, `LLAMA_MEM_HOST_STAGING`) reported with `llama_mem_plan_host_set` (server: `mem_plan_set_host`), granted with `llama_mem_plan_host_request`. On a **discrete** GPU the host reservations count against the host budget only. On a **unified** device they count against the one budget together with the device bytes, once: the limit is lowered by them, and they are counted as tracked memory so that they do not reappear in the untracked device memory. `reclaimable` is a reported entry for device bytes that their owner can give back (it is never counted as free).

## What is not done

The upstream commit f8b2ea0be (prefill scratch used as expert cache during decode) is **not** ported: it keeps its state in the cache object and assumes the scheduler is never rebuilt, which CIE does on every live resize (stale banks would give silent wrong experts), it excludes the shared draft buffers, and it needs its own plan entry. See the worker report for the reconciliation.

## Tests

`test-mem-plan` (no device: decisions, UMA single budget, host grants, refusal paths unchanged, everything off equal to v0.4), `test-alloc` (ggml shared buffers), `test-llama-archs --shared-compute` (CPU, every architecture: a draft with `ctx_other` decodes like an unshared one across a resize of the target, a resize of the draft, a shrink, and the target freed first). No GPU test was run by the author.

## The consumers in the plan (host expert tier, host-resident KV)

Each observation of the plan reads what the consumers hold and reports it to the host domain; nothing is read unless the consumer exists (`LLAMA_MOE_HOST_TIER_MIB`, `LLAMA_KV_HOST_MIB`), so without them the numbers are those of before.

- **Host expert tier** (`llama_moe_cache::host_tier_bytes`, published as `host_tier_bytes` in `llama_moe_cache_info`): the capacity of the tier is the host reservation `expert_tier_mib` (once per model: a draft context on the same model does not add it again).
- **KV on the host tier** (`llama_kv_tier_host_bytes`, `restore_bytes` of `llama_kv_tier_info`): the host bytes of the target and of the draft context are the reservation `kv_mib`. The plan's `kv_mib` stays the device part. The device bytes that a restore needs (`restore_bytes`) are **reserved on the device while the KV is on the host** (`kv_restore_reserved_mib`): the limit is lowered by them, so a cache request, the idle regrow of the cache and a capacity growth get exactly the room they got with the KV on the device, and the bytes that a demand restore needs can never be taken. A capacity change restores the layers first and builds the new module next to them, so the module at another capacity is estimated from the whole KV (device and host), and the peak is the restored old module plus the new one.
- On a **unified** pool both the host copy and the restore reserve count against the one budget (a restore holds the host copy and the new device buffers together); on a discrete GPU the host copy counts against `LLAMA_MEM_HOST_BUDGET_MIB` only.
- The relocation itself is not asked of the plan: a move of KV to the host is the caller's decision (`llama_kv_relocate`), the plan only keeps the numbers right afterwards (the next observation).

## Review fixes (the compute buffers, the host ceiling, the plan)

- **Lifetime of a draft that was detached** (sharing on only). A resize of the target detaches its draft from the compute buffers but the draft still has the target as `ctx_other`: the target keeps a list of every context made with it (`ctx_dependents`, attached or not), and when it is freed it clears their `ctx_parent` and `cparams.ctx_other`; a draft that reads the state of its target (an assistant, DFlash, Eagle3) is then refused (decode, encode, resizes return an error), it does not crash. The registration is made with the capacity reserved first and rolled back if it fails (a failed constructor leaves nothing in the target).
- **One context of a family at a time** (sharing on only). Decode, encode, the resizes, the relocation, the synchronization and the destruction of a context of a family (a target and its drafts) hold one recursive lock (taken from the start of a constructor to the end of its unwinding too), and a decode first waits for the work that another context of the family left in the shared buffers. The scheduler of a context is released under that lock. With sharing off (the default) there is no mutex and no list of drafts: nothing is allocated or shared between contexts that was not before. A shared draft is refused (`LLAMA_KV_TIER_REFUSED`) while the KV cache of its target is parked on the host, instead of reserving a pool of its own.
- **Relocation of the KV cache** releases the scheduler through the same path as a resize: a draft that shares the compute buffers lets go of the old ones.
- **Scratch for the restore.** While the KV cache is on the host tier, and after a restore until the reservation of the scheduler has succeeded (`reserve_pending`), the limit also holds the compute buffers that the next decode reserves again (`compute_resume_reserved_mib`), next to the KV bytes of the restore. The reference is not lowered while it is held.
- **Duplicate buffer types in the allocator.** Buffer ids that use one buffer type share one buffer; freeing, growing or failing to grow it sets all of them, so a failed grow leaves no id with a freed pointer.
- **Host ceiling.** `LLAMA_MEM_HOST_BUDGET_MIB` is enforced where the host memory is allocated, from one ledger of the process (`src/llama-mem-host.h`, never destroyed): the check and the entry are one step under the ledger mutex (two contexts cannot both pass), the expert tier is clamped to what the budget leaves before it allocates, and a relocation of KV to the host is refused when the host copy and the other consumers would exceed it. Unset: no ceiling.
- **Unified pool.** The host reservations (tier, host KV) count in full against the budget. Nothing of them is taken out of the device memory reading unless the backend says that its reading includes host allocations (`llama_mem_caps::host_in_reading`, false for every backend: the Vulkan reading is its own heap): the plan can then count some bytes twice, never hide usage.
- **Graph reserve.** The growth of the untracked device memory does not release the reserve (another process also makes it grow): only `graph_captured_mib` does, which a backend would report (none does yet), so the reserve is kept while the graphs are on.
