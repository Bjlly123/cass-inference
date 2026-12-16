# Context capacity resize

Status: **experimental**, off unless the endpoint is enabled (`--endpoint-moe-cache`) or the library function is called. Added in `v0.3.0-alpha.1`. It is the same idea as the expert cache resize ([moe-cache-resize.md](moe-cache-resize.md)), applied to the memory of the context (the KV cache and the other per-token state).

## What it does

The memory of a context (KV cache, recurrent state, indexer cache of the models that have one) is sized for the whole `-c` when the context is created. With a large `-c` that memory is allocated even when conversations are short, and on a GPU it comes out of what could be the expert cache. The resize changes the capacity of a live context, in tokens, and keeps what is in the memory.

Library (experimental, `include/llama.h`):

- `llama_context_resize_ctx(ctx, n_ctx)`: resize. Returns 1 resized, 0 already this size, -1 refused or the new memory could not be created (nothing changed), -2 failed after the swap and the old capacity is back with its state. -3 (old capacity back but empty) and -4 (no memory) belonged to an earlier design that released the old memory first; the library does not return -3, and -4 is left for an unexpected error that would leave the context without memory (with `LLAMA_KV_GROW_INPLACE` also when the way back of a failed growth cannot allocate, see "Growth in place"; without it no test reaches it). A caller should still treat -3 and -4 as a lost state.
- `llama_context_resize_ctx_check(ctx, n_ctx)`: what the resize would do, without touching anything (1, 0 or -1).
- Handles returned by `llama_get_memory()` before a resize that returns 1, -2, -3 or -4 are invalid afterwards: get the handle again (after -4 the context has no memory until the next resize, and `llama_get_memory()` returns null; a saved handle must not be used). After 0 and -1 the memory is the one the handle points to.
- `llama_context_resize_info(ctx)`: JSON with the state of the context (usable, `n_ctx`, `n_ctx_seq`, memory bytes, counters, last error).

`n_ctx` is the total in tokens, as `-c` is, rounded up to a multiple of 256; with one KV pool per sequence it is split among the sequences.

How it runs (between two decodes, after waiting for the backend):

1. The state of every sequence that has cells is written to a host buffer.
2. The new memory is created at the new size through the same code as at startup, and the state of each sequence is read into it, while the old memory, the cached graph results and the scheduler are untouched. If this fails (the device has no room, or the state does not fit), nothing has changed: -1.
3. The cached graph results and the scheduler are released, the new memory takes over, and the scheduler graphs are reserved again for the new size.
4. Only when that has worked is the old memory freed.

So the old and the new memory **exist together** for a moment: the peak on the device is the old memory plus the new memory plus the compute buffers reserved for the new size (the old compute buffers are released before the reserve); the host copy is held in host memory. A grow or a shrink on a device with little free memory can therefore fail at step 2 (-1, nothing lost) where a resize that released the old memory first would have fitted.

If the reserve in step 3 fails, the old memory, which was never released, takes over again with its state and its compute buffers are reserved again (-2). If that reserve fails too, the memory and its state are the old ones and the next decode reserves the compute buffers (which fails in the same way if the device has no room).

## Server

`POST /moe-cache` with `{"n_ctx": N}`, behind the same flag, token and header as the cache resize (`--endpoint-moe-cache`, `LLAMA_MOE_CACHE_TOKEN`, `X-Moe-Cache-Token`). The body carries `n_ctx` or `mib`, not both. It is serialized with the cache resize by the server's task queue, so the two never run at the same time.

| Item | Behaviour |
|---|---|
| Ceiling for growth | `LLAMA_CTX_RESIZE_MAX` (tokens, at most 4294967295). Default and minimum: the `-c` of the launch, which means no growth. A request above it: HTTP 403. The ceiling is also checked on the size that is built (the request rounded up to a multiple of 256, and to a multiple of the pool size without a unified pool): a request at or below the ceiling that rounds up above it is refused with HTTP 500, `status` -1 and a reason that names the rounded size. Shrinking is always allowed down to what is in use. |
| Smallest size | `n_batch` (default 2048), because causal attention needs a batch to fit. Below it the resize is refused. |
| Busy slots | Refused while any slot is processing: HTTP **409** (`conflict_error`), `status` -1, and `busy: true` in `error.moe_cache`. Nothing has changed; retry when the server is idle. |
| Draft context | The draft context for speculative decoding (including multi-token prediction) is checked first, the target is resized, then the draft. If the draft fails, the target is put back. If the target cannot be put back either, the two contexts are left at different sizes: this is reported as `status` -4 with `state_lost` true and a reason that names both sizes, and the slots use the smaller size until a later resize makes the two equal. `draft` in the answer has the draft's result. |
| Success | `n_ctx`, the capacity of every slot (`n_ctx_slot`) and the prompt cache limit are updated. |
| `state_lost` | `true` if a state could not be kept. Every slot that was processing a request then ends with a server error (it must not go on from an empty context), the prompt caches of the slots are cleared and the next request evaluates its prompt again. The library no longer returns the results that lose a state, so in practice this is the defensive path and the draft-then-target failure above. |
| Answer | `{"ctx_resize": true, "status": S, "reason": "...", "state_lost": false, "busy": false, "slots_processing": N, "n_ctx": N, "n_ctx_slot": N, "before": {...}, "after": {...}, "draft": {...}}` |
| Status | `GET /moe-cache` also returns `"context": {usable, n_ctx, n_ctx_seq, n_seq_max, kv_unified, memory_bytes, resizes, failed, last_us, last_before_bytes, last_after_bytes, last_state_bytes, last_error}` and `"context_draft"` when there is a draft context. |
| Errors | 501 endpoint off, 403 token or ceiling, 400 bad body (both fields, `n_ctx` not an integer of at least 1), 409 a slot is processing (nothing changed), 500 refused or failed (`error.moe_cache.status` and `error.moe_cache.reason` say which; this includes the refusals of the next section and a size that rounds up above the ceiling). |

Example:

```
curl -s -X POST http://127.0.0.1:8080/moe-cache -H "X-Moe-Cache-Token: <token>" -H "Content-Type: application/json" -d "{\"n_ctx\": 16384}"
```

### Automatic growth (opt-in)

`LLAMA_CTX_AUTOGROW=1` (default off), with `LLAMA_CTX_RESIZE_MAX` above the launch size. When a request does not fit in the capacity (its prompt plus `n_predict` plus 1 at the start, or the next token while it is generating), the server grows the context to the larger of twice the capacity and what is needed, when no other slot is processing. The target is bounded by the ceiling rounded down to a size that can be built, and by what one slot can hold at most (the smaller of the training context of the model and `--kv-unified-per-slot`): the server does not grow when the slot is already at that cap, because a larger capacity would not give it more room. The endpoint flag is not needed for this.

If the growth is refused (cap, ceiling, another slot busy, one of the refusals below) or fails, behaviour is as without the variable: a prompt that does not fit gets the usual error, a slot that is generating does a context shift when shifting is on, and with `--no-context-shift` it ends like a normal stop at the context limit (`stop_type` `limit`, `truncated` true, a normal final response), not with the "context shift is disabled" error. If the attempt loses the state, the slot ends with a server error (see `state_lost`).

## Memory cost

The memory of the context is about 25 KiB (KV 20 KiB and indexer 5 KiB per token, plus 2.5 KiB per token for the draft context of multi-token prediction; the recurrent state, 66 MiB, does not depend on the capacity) per token for the reference model; it depends on the model (layers, heads, cache types, recurrent and indexer state). A resize needs, for its duration, the host buffer that holds the state of the sequences (the size of the cells in use) and, on the device, **both** the old and the new memory (the new one is built before the old one is freed, so that a failure leaves the old one intact), plus the compute buffers reserved again for the new size. The old memory is freed when the reserve has worked. The device peak is therefore not measured separately (it is the old plus the new memory of the context, plus the compute buffers); after the resize it is the new memory alone.

## Growth in place (`LLAMA_KV_GROW_INPLACE`, experimental, off by default)

This is **incremental growth of the capacity of a live context**. It is not KV streaming, not paging, and not a host-resident KV cache: the whole KV cache stays on the device it was on, attention reads it exactly as before, and nothing is moved between the device and the host except what the next paragraph says. It only changes how the memory is rebuilt when the capacity grows, to lower the transient peak of the resize.

With `LLAMA_KV_GROW_INPLACE=1` in the environment of the process when the context is created, the KV cache is allocated as one buffer for each layer instead of one buffer for each buffer type (the total is the same). A later grow of the capacity (`llama_context_resize_ctx`, `POST /moe-cache` with `n_ctx`, auto-grow) then does not create a second whole memory module and does not write the state of the sequences to the host. After the pending updates have been applied (the same first step as the rebuild, so a pending shift is applied before anything moves; a deferred copy between streams only exists with several streams, which use the rebuild), the cache is changed one layer at a time:

1. the new K and V tensors of the layer, with the new number of cells, are allocated in a buffer of their own, on the buffer type of the old layer, and cleared (the padding must not hold NaNs);
2. the cells that the old layer holds are copied into the new one (a prefix copy for K, and for V when flash attention is on; the transposed V of a context without flash attention stores each embedding row as `kv_size` consecutive cells, so its rows move: that layer goes through host staging buffers of at most 16 MiB (a block of rows at a time, a row larger than that in pieces) into the new layout);
3. the layer points to the new tensors and the old buffer is freed;
4. when all layers are done, the cell metadata (positions, sequences, shifts) is extended, keeping what it holds, and the scheduler reserves the compute buffers for the new size.

The peak of the memory module during the grow is the **new memory plus one layer of the old size** (the last layer is replaced when all the others already have the new size), instead of the old plus the new memory of the rebuild: the saving is the old memory minus one layer, not the whole new memory. The compute buffers are released before, and reserved after, in both paths, so they are not part of the difference. The recurrent state of a hybrid model does not depend on the capacity and is not touched (the rebuild allocates it twice for a moment). The host copy of the state is not made, except the staging blocks of the transposed V.

What it covers: a growth of the capacity of a plain KV cache and of the attention cache (and the indexer cache, which has the same size) inside a hybrid memory, with one KV stream (`--kv-unified`, or one sequence) and unquantized K and V (a quantized cache is not tested and uses the rebuild). Everything else uses the rebuild described above, with a log line `LLAMA_KV_GROW_INPLACE: not used (<reason>), the memory is rebuilt`: a shrink or the same size, several streams, a quantized K or V cache, a memory type that has no in-place change (sliding-window caches, other cache types), a cache that another cache views (the mirrored caches of a draft context), a context created without the variable. A shrink is always a rebuild.

Failures. The new layer cannot be allocated: the layers already swapped are put back by the inverse change (a layer at the old size is allocated and the prefix is copied back), the call returns -1 and the context is as it was (the compute buffers are reserved again). The compute buffers of the new size cannot be reserved: the same inverse change, -2, the old capacity is back with its state, as before. If the inverse change cannot allocate a layer either, or any exception comes out of the memory while layers are being changed (which could leave layers of different sizes), the memory is dropped and the context ends as the rebuild's unexpected error does, `-4` with no memory (`usable` false in `llama_context_resize_info`), and the next resize makes it usable again, empty. This last case needs an allocation to fail at the moment the same memory was just freed, and is only exercised by the test hook. `LLAMA_CTX_RESIZE_FAIL` accepts in addition `growN` (N at least 1: the allocation of layer N + 1 fails, counted over the attention cache and then the indexer cache of a hybrid memory: -1, the N layers already swapped, and for a hybrid memory the attention cache, are put back) `throwN` (as `growN`, but the cache throws an exception after N layers were swapped: the memory is dropped, -4), and `growback` (the reserve fails and the way back cannot allocate its first layer: -4); `reserve` and `reserve2` work as before and now exercise the inverse change.

`llama_context_resize_info` and `GET /moe-cache` (`context`) have two more fields: `kv_grow_inplace` (true if the last resize that worked changed the memory in place) and `last_peak_bytes` (an estimate of the device memory of the memory module at the peak of that resize, from the tensor sizes: the new memory plus the largest layer of the old size in place, the old plus the new memory for the rebuild; the compute buffers are not in it). The log of a resize in place prints the same estimate next to the rebuild's.

Estimate for the reference model (Qwen4-35B-A3B hybrid, f16 KV, 10 full-attention layers of 40, about 2 KiB of K and V and 0.5 KiB of indexer per token and layer, 66 MiB of recurrent state, from the per-token sizes above, not measured): a growth from 4096 to 8192 tokens peaks at about 274 MiB in place against 432 MiB for the rebuild, and from 8192 to 16384 at about 482 MiB against 732 MiB (memory module only, without the compute buffers and the host copy of the rebuild).

Not covered: speed on a device (the layer copies are device copies through the backend, which was only exercised on the CPU), the HIP and CUDA paths of the copy between two buffers (the backend's own `cpy_tensor`), memory types that were not tested with the variable, a context with several streams, a draft context that views the cache of its target.

## Correctness

- The state of each sequence is moved with the per-sequence state functions that the library already uses to save and restore a sequence, so the continuation after a resize keeps the state of a context created at the new size (the CPU test compares the logits with a tolerance, nmse <= 1e-6; on the reference GPU setup the continuation was byte-identical, which is not promised for every model or backend): the conversation, the recurrent state and the indexer cache are all part of that state. The whole-memory state is not used because for some models (compressed caches) it is not independent of the capacity; the per-sequence state is.
- Cells are placed again in order (compacted); the rollback snapshots of a recurrent state are not kept (the current state is restored). With several sequences the order of the cells in the memory changes, so the result is bit-exact only for a context with a single contiguous sequence.
- A resize that would lose or change state is refused before anything is touched (the library answers -1, the server HTTP 500 with the reason):
  - a size below what the sequences use (their highest position + 1, summed over the sequences when the KV pool is shared), below `n_batch`, or zero;
  - a model without memory or loaded without allocation, a context with an initialized optimizer, or a context whose memory is shared with another one (the draft context of an assistant model);
  - **rope factors**: a model with long and short rope factors picks them by whether the per-sequence capacity is above the original training context. A resize that moves the capacity across that size, in either direction, would make later keys use other factors than the cached ones, so it is refused (a resize on the same side of it is fine);
  - **shared cells**: when two or more sequences hold cells and a cell belongs to more than one of them (a prompt copied into several sequences, for example with `n_cmpl`), the per-sequence copy would expand it and the copy back might not fit, so it is refused. A memory type that cannot tell counts as shared; a recurrent memory does not;
  - **sliding-window cache**: when the model has a sliding-window cache that is not full size (`swa_full` off), its size does not follow the capacity, and its state is not proven to round-trip, so it is refused. With `swa_full` on (the library default) the window cache is full size and resizing works.
- The ceiling of the server is applied after rounding (see the table).
- The new memory is built and given the state before the old one is released, so a failure to allocate or to take the state changes nothing (-1), and a failure to reserve the compute buffers puts the old memory back with its state (-2). Without `LLAMA_KV_GROW_INPLACE` the library no longer produces a context that is empty or has no memory after a failed resize.
- A fix that comes with it: a batch object kept a pointer to the memory module from the time it was created, which the resize destroys; the batch now asks the context for the memory at each use.
- A debug switch, `LLAMA_CTX_RESIZE_FAIL`, makes every resize fail at one step while it is set, to exercise the way back. Off when unset; for a throw-away server only. `alloc`: the new memory cannot be allocated (-1, the context is unchanged, `state_lost` false). `reserve` (or `1`): the compute buffers of the new memory cannot be reserved (-2, the old memory is back with its state). `reserve2` (or `2` and above): the same, and the compute buffers of the old memory cannot be reserved on the way back either (-2; the next decode reserves them). The earlier values that gave -3 and -4 no longer exist (the values `grow1`, `grow2`, ... and `growback` of the growth in place are described in its section).

## Limitations

- `/props` and `/v1/models` still report the capacity from the launch; `infill` uses the same stale value. The resize itself and `GET /moe-cache` report the real one.
- A resize is refused while any slot is processing (HTTP 409). Auto-grow waits for the other slots; a request that outgrows the capacity while another slot is busy fails or context-shifts as before, or, with `--no-context-shift`, stops at the limit.
- Models with long and short rope factors cannot be resized across their original training context; models with a sliding-window cache are refused unless `swa_full` is on; contexts whose sequences share cells are refused.
- A model whose tokens share a position (images with 2-D positions) can pass the check and then fail to take the state into a smaller memory; that is refused at the allocation step (-1, nothing changed).
- The padded-size refusal (a request below the ceiling that rounds up above it) answers HTTP 500, not 403.
- A draft context that shares the memory of the target (an assistant model) is refused; the owner of both must resize them together.
- The server paths for a lost state (slots ended with an error) and for a draft resize that fails followed by a target rollback that fails are reviewed, not exercised: the library no longer produces a lost state, and the draft path needs a draft or multi-token-prediction model. The rollback of the target when only the draft's resize fails is likewise reviewed, not exercised.
- After the second reserve failure (`reserve2`) the context has no scheduler until the next decode; only the decode path is tested.
- `n_batch` and `n_ubatch` are not recomputed from the new capacity (the clamp to `n_ctx` made at creation stays).
- `LLAMA_CTX_RESIZE_FAIL` is read by the production library, not only by a test build.
- `llama_get_memory()` handles taken before a resize that returns 1, -2, -3 or -4 are invalid (after -4 there is no memory until the next resize).
- The pause: generation is stopped while the state is copied out and back. The duration is 0.29 s for a grow from 4096 to 16384 tokens and 0.28 s for a shrink from 16384 to 8192, with about 3000 tokens in use (reference model and machine).
- Hardware qualification (RX 6800 XT, HIP 6.4 on Windows, Qwen4-35B-A3B UD-Q4_K_XL with `--cpu-moe`, direct I/O from an NVMe SSD, `-ub 2048`, fresh server, first request, multi-token prediction on): a conversation grown from 4096 to 16384 tokens between two turns continued byte-identically to a server started at 16384, with the same prompt-cache reuse; the refusals answered as documented (403 ceiling and token, 500 for a shrink below the cells in use); 10 grow and shrink cycles left the process memory within a few MiB and the device memory unchanged; auto-grow from 2048 to 4096 gave the reference output. Not exercised on the GPU: the interaction with the expert cache resize, and the failure paths.

## How to test it

CPU only (no device, no GPU), from a build with the tests:

- `test-ctx-resize`: sizes, verdicts and their texts (including the rope, sliding-window and shared-cell refusals), no model.
- `test-llama-archs --ctx-resize`: for every architecture, grow, same size, shrink, refusals (sliding-window cache, rope factors, shared cells), the injected failures (`alloc`, `reserve`, `reserve2`) and the recovery, with the logits compared with an untouched context of the final size. A single `common_batch` is kept across the resizes, which fails on a library without the batch fix.
- `test-llama-archs` (no option): regression check of the batch change.
- `LLAMA_KV_GROW_INPLACE=1 test-llama-archs --ctx-resize`: the same test with the growth in place. It also injects a layer that fails after the first was swapped (`grow1`, and `grow2`, which for a hybrid memory fails in the indexer cache), a way back that fails (`growback`) and a cache that throws after one or two layers (`throw1`, `throw2`: the context must end without memory and recover), grows a context without flash attention (transposed V), and prints which architectures grew in place and which were rebuilt; `reserve`, `reserve2` and `alloc` of the existing steps now go through the in-place path and its inverse. The logits are compared with a context made at the final size, as above.

With a server, one model and the token and ceiling set (`LLAMA_MOE_CACHE_TOKEN`, `LLAMA_CTX_RESIZE_MAX`, `--endpoint-moe-cache`):

1. Identity: start at a small `-c`, send a first turn of about 3000 tokens (greedy, fixed seed, prompt cache on), grow, send a second turn that continues it. A reference server started at the large `-c` gets the same two turns. The second turn must be byte-identical and `timings.cache_n` must be equal (the cache survived, only the new tokens were evaluated).
2. Memory: the `llama_kv_cache: ... size = X MiB` lines and `memory_resize: ... memory A -> B MiB` in the log; B - A must match the KV difference. After shrinking back, device memory returns to the first value within a few MiB.
3. Repeat: 20 grow and shrink cycles with a short completion between them. `context.failed` stays 0, `context.resizes` counts the cycles, and process and device memory do not drift.
4. Refusals: a shrink below the cells in use or below `n_batch` returns 500 with `status` -1 and changes nothing; above the ceiling 403; the same size `status` 0. With two or more slots holding a shared prompt (`n_cmpl` above 1) a resize returns `status` -1 with a reason that says the sequences share cells. A resize sent while a request is generating returns 409 with `busy` true. A request that rounds up above the ceiling (for example `LLAMA_CTX_RESIZE_MAX=10000`, `n_ctx` 10000) returns 500 and the reason names the rounded size; the rounded size itself (9984) is accepted.
5. Draft: with speculative decoding on, the answer has `draft`, `GET /moe-cache` has `context_draft`, both change together and the draft still accepts tokens afterwards.
6. Auto-grow: `LLAMA_CTX_AUTOGROW=1`, small `-c`, a prompt that does not fit: the log shows `context resize to N tokens`, the answer is identical to the reference. Without the variable the old refusal. With `--no-context-shift` and a ceiling below what the request needs, the request ends with `stop_type` `limit` and `truncated` true (a normal stop), and the same when the growth fails (step 7, `alloc`): no HTTP 500.
7. Rollback on a throw-away server (the variable stays set for every resize of that server run, so use one server per value):
   - `LLAMA_CTX_RESIZE_FAIL=alloc`: HTTP 500, `status` -1, `state_lost` false, the context unchanged and the next completion identical.
   - `LLAMA_CTX_RESIZE_FAIL=reserve`: `status` -2, the state kept, the next completion identical to a run without the resize; then, on a server started without the variable, a grow works.
   - `LLAMA_CTX_RESIZE_FAIL=reserve2`: `status` -2, the next completion reserves the compute buffers and works.
   - The old values `2` and `3` that gave -3 and -4 no longer mean that: `-3` and `-4` are never expected.
8. Real out of memory: ask for a size whose new memory does not fit next to the old one. Expect `status` -1 (the new memory could not be allocated, nothing changed) or -2 (the reserve failed, the old memory is back), never -3 or -4, and a working next completion.

See also [unified-memory.md](unified-memory.md): with `LLAMA_MEM_BUDGET_MIB` set, the server plans this resize together with the expert cache (a growth that does not fit shrinks the cache first).
