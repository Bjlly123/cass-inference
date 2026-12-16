# Elastic MoE expert cache (runtime resize)

Status: **experimental** (CIE `v0.1.0-alpha.1`). Off by default. Tested only on one Windows HIP setup (see the README).

## What it does

Upstream llama.cpp can keep a fixed-size cache of MoE experts on the GPU (`--moe-cache-mib N`) while the full expert weights stay in host memory or are streamed from disk. The size is chosen when the context is created.

CIE adds `llama_moe_cache_resize(ctx, bytes)`. It rebuilds that cache at a new size on a live context:

1. Waits for the backend (`llama_synchronize`).
2. Releases, in this order: the cached graph results, the backend scheduler (its compute buffers), then the expert cache's device buffers. The old and the new cache never exist at the same time.
3. Allocates a new cache of the requested size through the same code path that `--moe-cache-mib N` uses at startup, then reserves the scheduler graphs again.
4. The model weights and the KV cache are not touched, so every conversation stays loaded.

Generation is paused while this runs. If step 3 fails (for example, the allocation fails), CIE releases again and rebuilds the **previous** size. If that also fails, it tries to run **without** a cache; the graph then reads experts from host memory, which upstream already supports. If even that fails, the context reports `usable: false` and cannot decode until a later resize succeeds. The library returns `-1` on failure, and the HTTP error includes the resulting `after` snapshot when available: check `requested_bytes`, `cache_bytes` and `usable` to see the resulting state. Restoration is best effort.

The new cache starts empty, and the first tokens after a resize are slower while it refills. An **experimental, opt-in** warm start (`LLAMA_MOE_RESIZE_KEEP=1`, see below) fills it with the most valuable experts of the old one instead; in our one measurement the gain was small and the resize took about a second longer.

### Warm start (experimental, off by default)

Status: **experimental, off unless `LLAMA_MOE_RESIZE_KEEP=1` is set in the environment of the process.** Measured once, on one machine (Windows, HIP, RX 6800 XT class, direct I/O on, cache share 0, 7168 MiB <-> 3072 MiB, 3 cycles per arm, 128 greedy tokens): the tokens after a shrink were identical to those of a fresh server at the new size, with and without the warm start; after a shrink a replayed prompt was +0.5 to +1.5 % faster (10.38-10.43 vs 10.24-10.26 tokens/s) and a new prompt was the same within the noise (10.54-10.68 vs 10.58-10.62); after a grow the first request with a new prompt was +3 to +5 % faster (18.83-18.88 vs 17.90-18.29 tokens/s) and a replayed prompt was equal; the resize itself took 1.31-2.08 s instead of 0.29-1.00 s. A first-request speed-up of 10 % or more was the goal and was **not** reached, so it stays off. These numbers are single samples on one setup, not a promise.

A cache slot holds the exact bytes of one expert of one layer, copied from the model's host copy. A resize therefore keeps the identity of the experts and the statistics that rank them, not their bytes:

1. Before the release, the engine records which experts are in the cache and, for every expert, its combined recency and frequency count and last use (about 13 bytes per expert, no expert bytes).
2. After the new cache is allocated, for each device group it picks the experts with the highest decayed count, as many as the new slots, uploads them from the host copy with the same code that uploads a miss, and restores the statistics and the recency order. Shrinking keeps the best experts, growing keeps all of them and leaves the extra slots empty (they fill on demand). A resize to 0 keeps the record for the next resize.
3. The old and the new device buffers still never exist together. Extra host memory is the record only. The upload moves refill work from the first decodes into the resize: the resize takes longer (`last_us` in `/moe-cache`) and the first tokens are slightly faster (see the measurement above).

If the fill fails, the devices are waited for, all lookup state is reset and the cache starts empty (never half filled); the resize still succeeds.

| Variable | Meaning |
|---|---|
| `LLAMA_MOE_RESIZE_KEEP` | `1` (or any nonzero number) turns the experimental warm start on. Unset, empty or `0`: off, the rebuilt cache starts empty. Read at each resize. |
| `LLAMA_MOE_RESIZE_VERIFY` | `1`: debug check. Hashes the old cache bytes on the device before the release (slow), then reads each kept expert back from the new cache and compares it with the host bytes and with that hash. Logs `seed check: kept=N tensors checked=N mismatches=M`. |

A cache is only allocated for experts that are held in host memory. With a model that has none, a resize allocates no cache, although rebuilding the scheduler can still allocate compute buffers.

## Library API

```c
// [EXPERIMENTAL] bytes split among devices like --moe-cache-mib; 0 removes the cache.
// Call between decodes only. Returns 1 resized, 0 same size, -1 refused or failed.
int32_t      llama_moe_cache_resize(struct llama_context * ctx, size_t size);
// [EXPERIMENTAL] JSON: requested and allocated bytes, per-device cache and compute bytes, resize counters, last duration.
const char * llama_moe_cache_info  (struct llama_context * ctx);
```

Refused, with return -1 and nothing changed:
- the context was created without a MoE cache;
- a training optimizer is initialized on the context (`llama_opt_init`);
- a nonempty `LLAMA_MOE_CACHE_TRACE` blocks cache rebuilds (a rebuild would truncate the trace file). On a usable context that supports resizing and has no active optimizer, requesting the current target still returns 0.

If even the cache-less state cannot be set up after a failure, the context reports `"usable": false` in `llama_moe_cache_info` and `llama_decode` returns an error until a later resize succeeds.

The string returned by `llama_moe_cache_info` is valid until the next call on the same context. The library API has no ceiling and no token: those belong to the server endpoint.

## Server endpoint

| Flag / variable | Meaning |
|---|---|
| `--endpoint-moe-cache` (or `LLAMA_ARG_ENDPOINT_MOE_CACHE`) | Enables `GET/POST /moe-cache`. The routes are always registered; while this is off they answer 501. The flag name follows upstream PR #34224. |
| `LLAMA_MOE_CACHE_TOKEN` (environment) | Required for POST. Read once at startup. Requests must send it in `X-Moe-Cache-Token`. With no token (or an empty one) every POST is refused with 403. |
| `--moe-cache-max-mib N` (or `LLAMA_ARG_MOE_CACHE_MAX_MIB`) | Largest size, in MiB, that a POST may request. `0` or omitted: the launch `--moe-cache-mib`. It caps POST targets only: it does not limit the launch size or the library API, and it does not limit how often resizes are requested. |

- `GET /moe-cache` returns the state JSON from a snapshot that the server keeps, so polling does not queue a task or wait for decoding (it can briefly wait while the snapshot is being refreshed). The snapshot is taken after the model loads, after every resize and when the context is destroyed. Compute-buffer figures can be out of date between those points. GET never wakes or loads a model.
- `POST /moe-cache` with body `{"mib": N}`: N is a whole number of MiB from 0 up to the ceiling. The request returns after the resize has been processed. It is queued as a server task and runs between two decode steps, so requests that are generating continue across it. Several POSTs are applied one after another, in queue order.
- `--endpoint-moe-cache` cannot be combined with idle sleep. The server refuses to start if `--sleep-idle-seconds` is 0 or more (0 is already invalid on its own). `-1`, the default, is accepted.
- In router mode both routes answer 501 locally and are not forwarded. Call the model's own instance.

### Responses

| HTTP | When |
|---|---|
| 501 | The endpoint is not enabled (GET or POST), or the server is a router. |
| 403 | POST on an enabled instance with no token configured at startup, a missing or wrong request token, or a valid integer above the ceiling. The token is checked before the JSON body is parsed. A cross-origin or (for a router child) browser request can also get 403 before the handler. |
| 400 | Authorized POST whose body is not valid JSON, is not an object, has no `mib`, or has a `mib` that is not a whole number, is negative, or is too large for this build. |
| 503 | The model is still loading (any method), the resize task found no model loaded, or the server's result queue shut down before the result was delivered. In the last case the resize may already have been applied: check with GET. |
| 401 | Your `--api-key`, if you set one, is missing or wrong. It applies to GET and POST. POST additionally needs the cache token. |
| 200 | GET: `{"loaded": true, "moe_cache": {...}}`. POST: `{"status": 1 or 0, "slots_processing": n, "before": {...}, "after": {...}}`, where `status` 1 means resized and 0 means the cache already had that size. |
| 500 | POST that reached the library and failed or was refused (not capable, optimizer active, rebuild with a nonempty `LLAMA_MOE_CACHE_TRACE`, allocation failure). The body is `{"error": {"code": 500, "message": ..., "type": "server_error", "moe_cache": {"status": -1, "slots_processing": n, "before": {...}, "after": {...}}}}`. Read `after` for the state the context was left in. Other unexpected errors use the ordinary `{"error": {...}}` form. |

For 501, 403, 400 and 401, and for 503 while loading or with no model, nothing is changed or allocated.

### Reading the numbers

- `requested_bytes`: the configured target currently installed on the context. Check it alongside `cache_bytes` and `usable` after a failed resize.
- `cache_bytes` and `cache_mib`: what is allocated, in total. Slots hold whole experts, so this differs from the request. The total also includes small host and staging buffers: in the 2048 MiB example in the README, the ROCm cache buffer is about 2046 MiB and the CPU buffer 64 MiB, which together make the 2110 MiB reported.
- `devices`: one row per backend, with `cache_bytes` and `compute_bytes` (the scheduler's compute buffers, which are separate from the cache). The cache rows can add up to less than the total, because some host and staging buffers appear only in the total.
- `resizes`, `failed`, `last_us`, `last_before_bytes`, `last_after_bytes`: counters and the last resize. `last_us` is the time inside the engine; an HTTP client sees slightly more.
- `capable` and `usable`: whether the context has a cache that can be resized, and whether it can currently decode.

## Measured behaviour

See the Verification section of the README for the numbers measured on this release. They are single samples on one machine.

## Known limitations

These are known and are not fixed in this release. For live resizing, use a standalone (non-router) `llama-server` instance.

- **Backlog can delay generation.** The server's main loop handles all queued tasks before it advances generation. A sustained backlog of authorized resize requests can therefore keep generation from advancing. The qualification ran two simultaneous POSTs, not a sustained load. Only token holders can create such a backlog.
- **Order is the order of enqueue.** Resizes run in the order they enter the task queue. Concurrent requests can reach the queue in a different order from the one in which the client sent them.
- **A snapshot can be wrong after a telemetry failure.** If building the state JSON fails (for example, out of memory), the library publishes `{"capable": false, "usable": false, "error": ...}` even if the context is healthy. A GET can then show that until the next refresh.
- **A completed resize can be misreported.** If a logging exception happens after the new cache is installed, or the result cannot be delivered, the client can see a failure for a resize that was applied. After any error, read the state with GET before retrying.
- **Router-managed children.** A direct resize of a child that a router manages does not update the router's memory figures, which it reported when the child became ready, so they go stale. A direct call to a child also bypasses the router's API key. Children reject browser requests. An external allocator should use its own measurements.
- **Direct I/O and a replaced model file.** With direct I/O the cache reopens the model file by its path at every rebuild and accepts it if the size matches. If the file was replaced by another file of the same size while the server runs, the rebuilt cache (and the warm-start fill) can read the other file's bytes. Do not replace a model file under a running server.
- A failed rebuild can leave the context without a cache or, rarely, unusable (see above). Restoration of the previous size is best effort.

## Not included

- No automatic policy. CIE never resizes by itself: an operator or a controller decides.
- No coordination with an external resource manager. The ceiling is fixed at launch.
- No prefetch of experts that were not in the cache: growing leaves the added slots empty.

See also [unified-memory.md](unified-memory.md): with `LLAMA_MEM_BUDGET_MIB` set, a cache growth that does not fit next to the context capacity is clamped, and a context growth can shrink the cache first.
