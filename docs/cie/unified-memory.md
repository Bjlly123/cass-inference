# Unified memory plan (expert cache and context capacity)

Status: **experimental**, off unless `LLAMA_MEM_BUDGET_MIB` is set to a positive value in the environment of the server. Unset, empty, `0` or a negative value leave it off, and the server then behaves as before and `GET /moe-cache` has no `mem_plan` member. It builds on the live expert-cache resize ([moe-cache-resize.md](moe-cache-resize.md)) and the live context-capacity resize ([context-resize.md](context-resize.md)).

## What problem it solves

On a GPU the expert cache and the KV memory of the context draw on the same device memory. Each of the two resizes works alone: the context resize (and `LLAMA_CTX_AUTOGROW=1`) grows the KV memory without looking at the cache, so a growth can run into the end of the device memory (a past run reached 14289 MiB against a 14336 MiB budget), and a cache resize can take memory that the next growth of the context needs. The memory plan is one model of the device memory that both consult:

- a context growth that does not fit next to the cache **first shrinks the cache** (to what the plan computes), then grows the context, and the conversation (the KV state) is kept;
- `POST /moe-cache {"mib": N}` that would not fit next to the context is **granted at a smaller size**, with the reason in the answer;
- when the server has been idle, a capacity that is not used is **given back** (the context shrinks) and the cache grows again, with hysteresis so that it does not oscillate.

It is a **planning model, not an enforcement**. The operating system and the driver allocate; the plan only refuses or reshapes the requests that its numbers say would not fit. It does not limit what the process allocates elsewhere (a larger batch, another slot, the driver itself). The memory that the process uses and that the library does not report (the runtime, the driver, a multimodal projector) is not in `fixed`; see "What the numbers are" and the margin below.

## Enabling it

| Variable | Default | Meaning |
|---|---|---|
| `LLAMA_MEM_BUDGET_MIB` | unset (off) | The budget, in MiB, for the device memory of this process (a planning target, not a strict ceiling: see Limitations). A positive value turns the plan on; unset, empty, `0` or a negative value leave it off. A positive value with a configuration that the plan does not support stops the server at start (see [Unsupported configurations](#unsupported-configurations-refused-at-start)). |
| `LLAMA_MEM_MARGIN_MIB` | 256 | Kept free below the budget. A plan never plans a peak above `budget - margin`. |
| `LLAMA_MEM_CACHE_MIN_MIB` | 0 | The floor of the expert cache: the plan never shrinks the cache below it. A growth that would need less is refused (`REFUSE_FLOOR`) or limited to a smaller size. |
| `LLAMA_MEM_TRANSIT_MIB` | - | Removed: the plan does not support the upload stream, and without it the cache has no transit buffer. |
| `LLAMA_MEM_SLACK_MIB` | 128 | Extra memory counted in the transient of a resize, for the compute buffers that are reserved again. |
| `LLAMA_MEM_COMPUTE_GROW_PCT` | 25 | Until a growth has been measured, this percentage of the compute buffers is assumed to grow in proportion to the capacity (they are not assumed to stay the same size). After the first growth the measured slope is used. |
| `LLAMA_MEM_SHRINK_EXTRA_MIB` | 64 | A cache that is shrunk to make room for a capacity change goes this much below what the numbers allow, so that a few MiB of drift in what is observed afterwards do not fail the check. |
| `LLAMA_MEM_MIN_STEP_MIB` | 64 | A cache request that is clamped to less than this much above the installed size is not carried out: the same over-budget request repeated by a controller does not rebuild (and empty) the cache. |
| `LLAMA_MEM_UNACCOUNTED_MIB` | unset | The device memory in use that the library does not track (the runtime, the driver, pools, the context of the backend), in MiB. Unset: it is read from the devices at every observation (what the devices report in use, less the tracked buffers). `0` leaves it out. |
| `LLAMA_MEM_USE_DEVICE_FREE` | 1 | `0`: ignore the free memory that the devices report, and use the budget alone. By default the free memory is a second limit (the process uses what it uses now plus what is free, less the margin). |
| `LLAMA_MEM_GROW_PCT` | 200 | Automatic growth goes to this percentage of the capacity of a pool (200 = twice), or to what the request needs if that is more, within the ceiling. The size that is built is the largest one in `[needed, wanted]` that fits. |
| `LLAMA_MEM_GROW_STEP` | 0 | Automatic growth is also at least this many tokens per pool more than the capacity. |
| `LLAMA_MEM_IDLE` | 1 | `0`: no idle path. |
| `LLAMA_MEM_SHRINK_BELOW_PCT` | 25 | The idle path shrinks the capacity only when the cells in use (their peak over the dwell) are below this percentage of it. |
| `LLAMA_MEM_SHRINK_HEADROOM_PCT` | 200 | and then to this percentage of the cells in use (never below the launch capacity, and at most half of the capacity). |
| `LLAMA_MEM_DWELL_S` | 60 | The server must have been idle, and the occupancy low, for this long. |
| `LLAMA_MEM_COOLDOWN_S` | 30 | Minimum time since the last transaction before the idle path acts. |
| `LLAMA_MEM_CACHE_REGROW` | 1 | `0`: the cache is not grown again when memory is given back. |
| `LLAMA_MEM_REGROW_MIN_MIB` | 256 | The idle path grows the cache again only for at least this much. |

The ceiling for the capacity is that of the context resize (`LLAMA_CTX_RESIZE_MAX`, default the launch `-c`), the ceiling for the cache is `--moe-cache-max-mib`: a cache size is never granted above it, whatever raised it (for example the floor). Automatic growth needs `LLAMA_CTX_AUTOGROW=1` as before; the idle path shrinks the capacity only when it is on (otherwise the capacity could not come back by itself), and gives the cache back either way. Explicit requests (`POST {"n_ctx": N}`) go through the plan with or without it.

Opt-in extensions of the plan (added in `v0.5.0-alpha.1`): `LLAMA_MEM_PHASE_REUSE=1` with `LLAMA_MEM_GRAPHS` (`auto`, `on`, `off`) and `LLAMA_MEM_GRAPH_MIB` decide whether the captured HIP graphs are kept or turned off and their memory given to the expert cache (the automation of configuration G, not a new saving), and the plan carries the host-memory numbers and the restore reserves of the host expert tier and of a KV cache relocated to the host. Without `LLAMA_MEM_PHASE_REUSE` and without those host consumers the plan is exactly that of `v0.4.0-alpha.1`. `LLAMA_MEM_HOST_BUDGET_MIB` is the ceiling of the host memory of those consumers; it is enforced by a ledger of the process where the memory is allocated, whether or not `LLAMA_MEM_BUDGET_MIB` is set. See [phase-memory.md](phase-memory.md), [host-tier.md](host-tier.md) and [kv-tiers.md](kv-tiers.md).

## What the numbers are

All sizes are device bytes summed over the devices of the process (buffer types that are not host memory). The state keeps four kinds apart:

- **requested**: the budget, the margin, the cache floor, the size of the cache the operator last asked for (`cache_pref`, what the idle path gives back up to), the launch and the ceiling capacity;
- **observed**: read from the library after every step: model tensors and compute buffers (`llama_get_memory_breakdown`), the expert cache per device (`llama_moe_cache_info`), the memory module of the target and of the draft context (`llama_context_resize_info`), the free memory of the devices. `fixed` is what is left (model tensors on the device, the draft model, other context buffers);
- **estimated**: the memory module at another capacity (anchored at the observed size, with the slope in bytes per token: linear at first, measured from two sizes after the first resize, so that a part that does not depend on the capacity is left out), the compute buffers at another capacity, and the peaks;
- **reserved**: the margin.

`GET /moe-cache` has a `mem_plan` member with `budget_mib`, `margin_mib`, `limit_mib`, `in_use_mib` (what the plan counts), `unaccounted_mib`, `device_used_mib` and `device_free_mib` (what the devices report, for the whole device), `headroom_mib`, `fixed_mib`, `compute_mib`, `cache_mib`, `cache_pref_mib`, `kv_mib`, `kv_draft_mib`, `n_ctx`, `cells_in_use`, `peak_estimate_mib`, `generation` (counts the transactions that resized something) and `last_transaction` (kind, verdict, plan text, status, reason, the cache and capacity before and after, `latency_us`, the planned and the observed memory, the rollback if there was one).

- **not tracked**: `unaccounted` is the device memory in use beyond the buffers that the library tracks. It is part of the plan (counted with `fixed` in every peak and in the steady state), so that the limit is checked against the real device usage. The devices report it for the whole device, not per process, so other processes on the device are in it (the conservative reading); on a device used by this process alone it matches the process. It is read from every device that holds a buffer of the target or of the draft context, at steady state only (before a transaction and after it, not between its steps: memory that a step released and the backend still holds in a pool would otherwise be counted as untracked and cancel the release that the next check is about). A pool that the backend keeps after a resize raises it once and it then stays at that value (the same configuration plans the same sizes in every grow and shrink cycle; a growth and a shrink do not ratchet the cache down); it is conservative while the pool is not reused. `mem_plan.unaccounted_mib` and `unaccounted_init_mib` (the first reading) are in `GET /moe-cache`.

The transient of each operation follows what the library does:

- **context resize**: the new memory module is built while the old one exists, the old compute buffers are released before the new ones are reserved. Peak = old module + new module + the larger of the old and the new compute buffers, with the cache as it is;
- **cache resize**: the old cache is released before the new one is built. Peak = the larger of the two caches, then the compute buffers are reserved again.

## The transaction

For a capacity change that needs room (all of this runs on the server task loop, between two decodes, serialized with every other resize and with decode):

1. Plan: the largest capacity in `[needed, wanted]` for which the cache can stay at or above its floor, and the cache size that this needs (`cache_pre`). Verdicts: `GO`, `GO_AFTER_CACHE_SHRINK`, `REFUSE_FLOOR` (it would fit only with a cache below the floor), `REFUSE_NO_MEMORY` (it does not fit even with no cache), `REFUSE_SIZE`.
2. The library check of the capacity resize (`llama_context_resize_ctx_check`, also for the draft context) runs first: a refusal changes nothing and no cache step is wasted.
3. Cache step: `llama_moe_cache_resize(cache_pre)`, then the numbers are read again. If the observed memory does not leave room for the new capacity (the released bytes are not what the plan expected), the transaction stops here.
4. Capacity step: `llama_context_resize_ctx` (through the same code as `POST {"n_ctx"}`).
5. If the capacity step failed after the cache was shrunk: the cache is restored to its previous size **only as far as the plan says it fits** with the numbers read again (never above the budget). If it does not fit, the cache stays at the smaller size, which is safe, and the answer says so. If the context is lost (status -3 or below) the cache is not touched again.
6. Cache step after (idle path and explicit shrinks): the cache is grown again up to its preferred size, as far as the numbers read again allow. A cache that cannot use what it is given (all its experts are in) lowers the preferred size to what it holds, so that it is not asked again.
7. Commit: `generation + 1` when something was resized; the state and `last_transaction` are refreshed.

With the plan on, a refusal by the plan is final: a size that the plan refuses (above the ceiling, below the cells in use, not representable, does not fit) is never passed on to a resize that the plan has not checked against the budget. A growth that is refused, or that was planned and failed when it ran (for example an allocation failure), is not planned again for every decode step: it is held off for 5 s (a refusal) or 60 s (a failure of the library) while the state has not changed, so that an identical request does not shrink the cache, fail and rebuild it over and over.

A refusal by the plan is recorded in `last_transaction` (and logged), and the slot behaves as with a growth that failed: a prompt that does not fit gets the usual error, a generating slot context-shifts or stops at the limit.

## Unsupported configurations (refused at start)

A requested budget is never given up silently: a positive `LLAMA_MEM_BUDGET_MIB` together with the upload stream (`LLAMA_MOE_UPLOAD_STREAM` non-zero), idle sleep (`--sleep-idle-seconds`), more than one GPU (target and draft together) or a tensor split (`--split-mode tensor`) stops the server at start with an error that names the conflict and how to resolve it. The model instance exits with code 1 and serves nothing. Under the router (`--models-preset`, `--models-dir`), the router itself starts and the child instance that loads the model exits; a budget given only in the `env` of a router spawn request is filtered out by the router (with a warning) and does not apply. The upload stream and idle sleep are checked before the model is loaded; the devices are checked after the target and draft models are loaded (that is when they are known), before the first request. The errors start with:

| Configuration | Error |
|---|---|
| `LLAMA_MOE_UPLOAD_STREAM` non-zero | `LLAMA_MEM_BUDGET_MIB and LLAMA_MOE_UPLOAD_STREAM cannot be combined` |
| `--sleep-idle-seconds` (any value >= 0) | `LLAMA_MEM_BUDGET_MIB and --sleep-idle-seconds cannot be combined` |
| `--split-mode tensor` (a tensor-split device) | `LLAMA_MEM_BUDGET_MIB cannot be combined with a tensor split` |
| target and draft model together on more than one GPU (every device that is not the CPU counts: GPU, integrated GPU, accelerator), including a target on one GPU and a draft on another | `LLAMA_MEM_BUDGET_MIB cannot be used with more than one GPU` |

Without a positive budget none of these checks applies and these configurations behave as in `v0.3.0-alpha.1`. Hardware-tested refusals: the upload stream and idle sleep on one RX 6800 XT. The device refusals were tested only as configuration logic (`test-mem-plan`); no machine with two GPUs or a tensor split was used.

## At start

The first observation is taken before the server serves. If the memory in use is above the limit (a cache that was launched larger than the budget allows), the cache is shrunk to fit through the same cache resize (a plan transaction, `last_transaction.kind` `init_fit`, logged; a second pass follows if the untracked memory read after the rebuild is higher). The cache is never grown at start: the new size is bounded by the size that it was requested at, not by the bytes that it reports. If it fits only with a cache below its floor, or does not fit even with no cache (a budget below the fixed footprint), nothing is changed (the cache is never taken to 0 or below its floor at start, and not below one MiB; the log gives the reason and the real overrun), a warning is logged, and the plan stays on: it finds no room, so it refuses every growth of the capacity and of the cache.

## The idle path

When no slot has been processing for about a second, a timer posts a task to the server queue (nothing waits for the answer). The task acts only if the conditions hold:

- the server has been idle, and the cells in use below `LLAMA_MEM_SHRINK_BELOW_PCT` of the capacity, for `LLAMA_MEM_DWELL_S`, and the last transaction is older than `LLAMA_MEM_COOLDOWN_S`;
- the new capacity is `LLAMA_MEM_SHRINK_HEADROOM_PCT` of the cells in use (the largest use over the dwell), not below the capacity at launch, and at most half of the current one. A growth goes to at least twice, so a request that is one token larger than the capacity does not bring a shrink back, and a growth followed by a shrink cannot repeat for a conversation that stays about the same size;
- the cells that the smaller capacity must hold are bounded as the library does: the sum over the sequences with a shared pool, the largest sequence with a pool per sequence (each pool is padded on its own), and the largest prompt that the prompt cache has saved (also for an explicit `{"n_ctx"}` shrink, which is refused if that prompt would not fit);
- a shrink builds the smaller module while the larger exists, so when it does not fit the cache is shrunk first (within its floor) and given back afterwards.

Cost: a capacity change pauses generation for the resize (about 0.3 s in the measurement in [context-resize.md](context-resize.md)), and every cache change leaves the cache cold (its first tokens are slower, see [moe-cache-resize.md](moe-cache-resize.md)). A request that arrives during a resize waits for it.

## `POST /moe-cache`

- `{"mib": N}`: with the plan a growth is clamped to what fits at the current capacity, in whole MiB, and a request that is clamped to less than `LLAMA_MEM_MIN_STEP_MIB` above the installed size is not carried out. The answer has `plan: {requested_mib, granted_mib, clamped, reason, in_use_mib, budget_mib}`; `status` is 0 when nothing was resized. A shrink is granted down to the floor. The requested size becomes the size that the idle path gives back.
- `{"n_ctx": N}`: a growth goes through the plan (the size that is asked for is built or refused with the reason); a shrink gives the memory back to the cache. A request that the plan refuses before the library is called (it does not fit, including when the numbers read after the cache was shrunk do not leave room, or a shrink below the cells in use or the largest saved prompt) answers HTTP **409** (`conflict_error`) with the reason in `error.moe_cache.reason` and `refused_by_plan: true`; a failure of the library while the plan ran it stays 500. The answer has the usual members and `plan` with the state and `last_transaction`.
- The controller in `tools/cie/cie.ps1` is not changed: its requests are clamped by the server when they would not fit.

## Limitations

- On a unified-memory handheld (AMD APU, Vulkan, Linux), three of four runs with `LLAMA_MEM_BUDGET_MIB` set were slower than the same runs without it (up to 35 % lower decode), at the same expert cache size and with identical output. The cause is not established. On unified memory the plan is checked for correctness, not for speed.

- A planning model: the sums are device bytes of the buffers that the library reports plus `unaccounted` (what the devices report in use beyond them, read for the whole device). A growth of the memory that the devices do not show until later (the first use of a buffer) is not seen; the margin is for that. Measured on the reference setup: the first long prompt raised the device use by 320-370 MiB above the level at start (part of it, about 260 MiB, stays); with the cache at the most the plan allows at start (budget 13312 MiB), the sampled peak was 13305 MiB, 7 MiB under the budget. The plan is not a strict ceiling: when the cache is sized at the limit, set `LLAMA_MEM_MARGIN_MIB` to at least 512 (above the measured first-prompt growth).
- Not with the upload stream. If `LLAMA_MEM_BUDGET_MIB` is set to a positive value and `LLAMA_MOE_UPLOAD_STREAM` is set to a non-zero value, the server refuses to start (error: `LLAMA_MEM_BUDGET_MIB and LLAMA_MOE_UPLOAD_STREAM cannot be combined`) before it loads the model: a requested budget is never given up silently for an experimental feature. The stream's transit buffer is set up, resized and lost by the library on its own terms, which the plan cannot know before a rebuild; four review rounds of an accounting for it kept finding failure cases, so the combination is not supported in this release.
- One GPU only. If the target and the draft model together use more than one device, or a tensor-split (`META`) device (every device that is not the CPU counts: GPU, integrated GPU, accelerator), a positive `LLAMA_MEM_BUDGET_MIB` makes the server refuse to start (see [Unsupported configurations](#unsupported-configurations-refused-at-start)); multi-GPU planning is not implemented. Tested as configuration logic only. A multimodal projector on another GPU (`--mmproj-device`) is not checked: its memory is not in the plan.
- A rollback counts the compute buffers at their last known size (a context whose scheduler was lost reports none), because the cache rebuild reserves them again. Known bias, on the safe side: if the backend keeps the memory of a lost scheduler in a pool, it can be counted twice (as untracked memory and as the scheduler), and the restored cache can be smaller than it could be, never larger.
- The draft context's memory is estimated at the draft's own padded capacity.
- `GET /moe-cache` is built from two published pieces (the snapshot and the cumulative `stats`) read under two separate locks: a resize between the two reads can show the cache size of before with counters of after.
- The memory module is split from the cache by what each context reports; a KV cache that is kept on the host (`-nkvo`) is not counted as device memory only to the extent that the context reports device buffers for it.
- The first growth over-estimates the size of the new module (linear in the capacity); after the first resize the slope is measured from two sizes.
- Only the cache and the capacity of the target and the draft context are planned. A transfer or staging buffer other than the transit buffer of the upload stream is not known to the plan; the margin is for it.
- The idle path needs the timer thread; a positive budget with idle sleep (`--sleep-idle-seconds`) is refused at start.
- After a cache shrink the plan credits all that was released as free for the check before the capacity step. A backend that keeps released buffers in a pool that the new KV allocation cannot reuse would make that peak higher than planned. Not seen on HIP (the cache buffers go back to the driver), but not excluded for other backends; the observation after the transaction records the difference.
- A failed cache regrow after a capacity shrink lowers `cache_pref` to the size that was reached (pre-existing): the idle path does not retry the requested size until the operator requests a cache size again.
- An idle regrow of a cache that holds all experts but reports a few hundred MiB less than it was requested at can repeat the same request every idle tick (the library answers "same size"; the cache is not rebuilt). It is harmless, and not suppressed unless the gap is large enough to be seen as saturation.
- Hardware-tested on one GPU only (RX 6800 XT, HIP, one slot; see [Measured on the reference setup](#measured-on-the-reference-setup)). On CPU the planner and the transaction driver are tested with mocked library calls; the CPU-only build has no device expert cache.
- The idle path gives context capacity back only when nothing that is kept needs it. The idle reclamation below was measured with `--cache-ram 0`; with the default host-RAM prompt cache (`--cache-ram`, 8 GiB) a saved prompt longer than the smaller capacity blocks the shrink, so the context may never contract.

## Measured on the reference setup

RX 6800 XT (16 GiB), HIP SDK 6.4.2 on Windows, Qwen4-35B-A3B UD-Q4_K_XL with `--cpu-moe`, configuration G of [performance-configuration.md](performance-configuration.md), one slot, `--cache-ram 0`, `LLAMA_CTX_AUTOGROW=1`, `LLAMA_MEM_BUDGET_MIB=13312`, `LLAMA_KV_GROW_INPLACE=1`:

- Start at 4096 tokens with an expert cache of 8797 MiB (about 8.6 GiB); device memory in use 12612 MiB.
- A conversation that outgrew the context grew it to 8192 and then 16384 tokens; before each growth that did not fit the expert cache was shrunk first. A shrink below the conversation answered HTTP 409. After the idle dwell the context went back to 4096 tokens and the cache to its launch size (device memory in use 12871 MiB after each idle return). Three such cycles in one process; sampled device peak 12980 MiB.
- Correctness was checked on the continuation turns of that conversation only: turns t1-t3 in all three cycles and t4 in the first were identical to a reference server started at 16384 tokens with the same requests and settings. A fresh conversation started after a cycle was not compared. This is not a claim that output is identical in every configuration.
- With the cache launched at the largest size the budget allows (fitted from 9300 to 9169 MiB at start), the sampled peak was 13305 MiB, 7 MiB under the budget: hence the recommended `LLAMA_MEM_MARGIN_MIB` of at least 512 near the limit.

Failure behaviour of a context growth (production fault hook `LLAMA_CTX_RESIZE_FAIL`, simulated failures on the same GPU):

- **Live rollback**: a failure before the old memory is given up (for example a layer that cannot be allocated during a growth in place) puts the old capacity back with the conversation kept; the next completion was identical to the reference.
- **Invalidated-context refusal**: a failure after the old memory is given up leaves the context without memory (status -4). The server stays up and answers completions with HTTP 500 until a resize succeeds; it never served an answer from a broken context in these tests. (HTTP 409 is the answer to a size the plan refuses or to busy slots; a library failure is 500. A failed rollback of a draft context can also report -4 while both contexts keep memory at different sizes; the slots are then capped at the smaller capacity.)
- **Explicit reconstruction**: a resize request (`POST /moe-cache {"n_ctx": N}`) rebuilds the context; the conversation state is lost and must be sent again. After a resize to 4096 the next completion was identical to the reference.
- **Automatic reconstruction** is not implemented: an operator or controller must send the resize.

## How to test it

CPU only, from a build with the tests:

- `test-mem-plan`: the planner (sizes, transients, exact budget edges to the MiB, floor and no-memory refusals, the draft memory, the free-memory limit, cache requests, rollback, hysteresis including a one-token growth loop) and the transaction driver with mocked library calls (the order of the steps, a failing pre step, a refused check, a failing capacity step with and without room to restore the cache, a lost context, drift in the observed numbers, a cache that cannot use what it is given, generation counts).
- `test-ctx-resize`, `test-moe-resize`, `test-llama-archs --ctx-resize`: unchanged, they cover the libraries that the plan calls.

On a GPU, with a model that keeps its experts in host memory (`--cpu-moe` or `-ot`), a cache (`--moe-cache-mib`), `--endpoint-moe-cache`, `LLAMA_MOE_CACHE_TOKEN`, `LLAMA_CTX_AUTOGROW=1`, `LLAMA_CTX_RESIZE_MAX`, `LLAMA_MEM_BUDGET_MIB`:

1. start at a small `-c` with a large cache; `GET /moe-cache` shows `mem_plan` with `headroom_mib` small;
2. send a prompt that does not fit: the log shows `memory plan autogrow: go after the expert cache is shrunk`, `GET` shows the larger `n_ctx`, a smaller `cache_mib`, and `last_transaction.rollback` absent; the conversation continues with its prompt cache;
3. `POST {"mib": <large>}`: `plan.clamped` is true with the reason, and a repeated request answers `status` 0;
4. wait for the dwell: the idle path shrinks the capacity and the cache grows again (`generation` counts it);
5. failure path on a throw-away server: `LLAMA_CTX_RESIZE_FAIL=alloc` makes the capacity step fail after the cache was shrunk: `last_transaction.rollback` shows the restore.
