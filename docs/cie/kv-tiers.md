# KV tiers: relocating the KV cache between the device and the host

Status: **experimental**, off unless `LLAMA_KV_HOST_MIB` is set. Added in `v0.5.0-alpha.1`.

## What it is

The K and V tensors of a layer of the KV cache can be moved, as whole per-layer tensors, from the buffer type the layer was created on (the GPU) to a bounded allocation in host memory, and moved back later. While a layer is on the host its device buffer is **freed**, so the memory is available for other uses (a larger expert cache, another process, a larger context capacity). Moving is byte-exact: the type, shape, layer number, cells, positions and sequence ids are kept, and the next decode after a restore gives the same logits as a context that never moved.

It is a **capacity mechanism for idle periods and memory pressure**, not a way to run a context that does not fit.

Measured in one test configuration (RX 6800 XT, HIP, Qwen4-35B-A3B UD-Q4_K_XL; `-c 32768`, `-ub 2048`, 2 to 3 cycles per run): moving the KV cache to the host freed 800 MiB of KV cache and about 1224 MiB of compute buffers on the device (2024 MiB in all; the scheduler is released with the move, see Behaviour), and the continuation after the restore was identical to that of a server that never moved. A restore that cannot get device memory was not provoked on the GPU (Windows let the allocation succeed); that refusal is covered by the CPU tests with injected failures only. See [v0.5-qualification.md](v0.5-qualification.md) for the restore time and the memory-plan numbers.

## What it is not

- It is **not KV paging**: no block table, no per-token or per-block residency, no page faults. The unit is a whole layer.
- It is **not streamed attention**: attention does not read host-resident KV over PCIe while the layer is "on the host". A decode first brings every layer back to the device (demand restore). While the KV is on the host nothing is generated.
- Context resizing and in-place growth (`docs/cie/context-resize.md`) change the *size* of the cache; this changes *where its bytes live*. They are separate features that share the per-layer buffer layout.

## Use

Environment (read when the context is created):

| Variable | Meaning |
|---|---|
| `LLAMA_KV_HOST_MIB=<MiB>` | turns the feature on; it is also the bound of the host tier (for each cache; a hybrid model with an indexer cache has two). Unset or 0: off, the engine behaves as v0.4. It makes the KV cache use one buffer per layer (as `LLAMA_KV_GROW_INPLACE` does); `LLAMA_KV_GROW_INPLACE` is not required. |
| `LLAMA_KV_RELOCATE_VERIFY=1` | every move reads both sides back and compares before the old tensors are freed (one more read of each layer) |
| `LLAMA_KV_RELOCATE_POISON=1`, `LLAMA_KV_RELOCATE_FAIL=<stage>[:<n>]` | test hooks (overwrite the old bytes before they are freed; make layer `n` of a call fail at `alloc`, `copy` or `verify`) |

Library (`include/llama.h`):

- `llama_kv_relocate(ctx, LLAMA_KV_TIER_HOST | LLAMA_KV_TIER_DEVICE, layers, n_layers)`: `layers` are model layer numbers (NULL or 0 = every layer that has KV). Returns 1 moved, 0 nothing to do, -1 refused or failed with nothing changed, -2 failed with some layers on the host tier (the context is refused until restored; the host copy is kept; a later call or the next decode finishes the job).
- `llama_kv_tier_info(ctx)`: JSON (`enabled`, `layers`, `layers_host`, `on_host`, `device_bytes`, `host_bytes`, `host_max_bytes`, `restore_bytes`, `to_host`, `to_device`, `demand_restores`, `failed`, `last_us`, `last_bytes`, `last_error`). Safe to read from another thread.
- `llama_kv_tier_host_bytes(ctx)`, `llama_kv_tier_device_bytes(ctx)`: the bytes of the KV cache on each tier, for the memory plan.

Server (needs `--endpoint-moe-cache`, the control token, and `LLAMA_KV_HOST_MIB` at startup; otherwise the key is not looked at and the request gets the v0.4 refusal):

```
POST /moe-cache   {"kv_tier": "host"}                       all layers to the host tier
POST /moe-cache   {"kv_tier": "device"}                     all layers back
POST /moe-cache   {"kv_tier": "host", "layers": [3, 7]}     only these model layers
```

The answer has `status` (as above), `reason`, `before`, `after` (the `kv_tiers` object) and `busy`. A request while a slot is processing is refused with 409. `GET /moe-cache` has a new key `kv_tiers` (the same object). The draft context (multi-token prediction) follows the target when no `layers` are given and it has tiers; if it cannot, the target goes back.

## Behaviour

- **Between decodes only.** The caller serializes it with `llama_decode`, `llama_context_resize_ctx` and `llama_moe_cache_resize` (the server does, on its task loop).
- **Order.** The graph results and the scheduler are released first (their compute buffers go too, so the device memory freed on the GPU is the KV *plus* the compute buffers; `kv_tiers.device_bytes`/`host_bytes` give the KV part alone). Then layer by layer: allocate the target tensors, copy every byte, optionally verify, swap, free the old ones. A move to the host that fails is put back layer by layer; a restore that fails keeps the remaining layers on the host with their host copy.
- **Restore on demand (default).** If any layer is on the host, `llama_decode`/`llama_encode` restore everything first and reserve the compute buffers; if that fails (the device has no room, or the reservation fails: it then stays pending), the decode returns `LLAMA_KV_TIER_REFUSED` (-1000, distinct from -1 "invalid batch") and **nothing is decoded**: the context stays refused but recoverable (free device memory, for example shrink the expert cache, and restore; the host copy is still there). A decode never runs on a partly restored cache.
- **Context resize while on the host:** `llama_context_resize_ctx` restores first; if the restore fails the resize is refused and nothing changes.
- **State functions** (`llama_state_*`, prompt cache) work on the host tier as on the device (the host tier is ordinary tensors on the CPU buffer type). On-device checkpoints (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`) are refused while a layer is on the host tier, and a relocation drops the ones that exist (the tensors they were taken from are replaced): loading one then fails cleanly.
- **Pending reservation.** A tier move releases the compute buffers; until a reservation succeeds (`kv_tiers.reserve_pending`) every decode and encode contains a failed reservation and returns `LLAMA_KV_TIER_REFUSED`, not only the one that restored the layers. The reservation is tried before anything else of the context is touched. `llama_kv_relocate(DEVICE)` finishes a pending reservation even when nothing moves; the server does it before it builds a batch. `kv_tiers.checkpoints` counts the on-device checkpoints that are kept.
- **Guard.** Whether decode must restore is derived from the state of the memory on every exit of a move, exceptions included. A rollback puts back exactly the layers that the failed call moved (`kv_tiers.last_layers` lists the layers the last call moved), never layers that were parked before.
- **Sizes.** The host bound is checked against what the host allocator takes for the layers; `restore_bytes` is what the layers take on their home buffer type (the allocator there can pad differently), both with checked arithmetic.
- **Server.** A request that arrives while the KV is on the host tier restores it before any batch is built; if that fails the waiting requests get an error and their slots, cached prompts and cells are left as they are. `GET /moe-cache` has `kv_tiers` only on a server started with `LLAMA_KV_HOST_MIB`.
- **Memory plan.** With `LLAMA_MEM_BUDGET_MIB` set, the unified memory plan ([phase-memory.md](phase-memory.md)) knows about the relocation: `llama_kv_tier_host_bytes()` is the host reservation `kv_mib`, and while `on_host` is true the plan reserves on the device the bytes of the restore (`kv_tiers.restore_bytes`, `kv_restore_reserved_mib`) and the compute buffers that the next decode reserves again (`compute_resume_reserved_mib`), so a cache request, the idle regrow of the cache or a capacity growth cannot take the room that the restore needs. Without the plan (no `LLAMA_MEM_BUDGET_MIB`), nothing reserves it: an expert cache grown into the freed bytes can make the restore fail (recoverable as above). With `LLAMA_MEM_HOST_BUDGET_MIB` set, a relocation that would take the host copy and the other host consumers over the ceiling is refused.

## Limits

- Memory types: plain KV cache, hybrid (attention cache; the recurrent state is small and stays on the device), hybrid with an indexer cache. iSWA, DSA, MSA, DSV4 and hybrid-iswa memories, several streams, shared cells and a cache viewed by another context (`ctx_other`) are refused with a reason.
- The host tier uses ordinary (pageable) host memory: the transfer speed is that of a pageable copy; pinned memory would be faster (not done).
- One restore is a whole-cache copy plus a scheduler reserve: seconds on a large cache, not a per-request cost. Meant for idle periods.
- The unit test (`tests/test-kv-relocate.cpp`) runs on the CPU backend: there "device" and "host" are both host memory, so it proves bytes and logic, not that device memory is released. The release was measured on the device (free memory before and after) on one machine only; a second unified-memory system was not available.
- `llama_moe_cache_resize` while the KV is on the host reserves the scheduler with that KV on the CPU buffer type (as `--no-kv-offload` does); that path is not tested.
