# Host expert tier

An opt-in, bounded tier of host memory between the device expert cache and the direct I/O reader of the MoE cache. Off by default: with `LLAMA_MOE_HOST_TIER_MIB` unset (or 0) no tier object exists and the engine behaves as v0.4.0-alpha.1.

## Why

With direct I/O (`LLAMA_MOE_CACHE_DIRECT_IO`, chosen automatically when the unpinned mmap'd experts exceed 1.2x the free RAM) every expert that is not in the device cache is read from the SSD again for every batch and every decode miss, because direct I/O bypasses the page cache. The tier keeps a bounded part of the experts that were read, in host memory that the process owns, so that the next request finds them without touching the SSD.

## Use

```
LLAMA_MOE_HOST_TIER_MIB=12288          tier of 12 GiB of host memory (allocated once, never grows)
LLAMA_MOE_HOST_TIER_POLICY=lru|fill    lru (default): the least recently used expert is replaced; fill: nothing is replaced, the tier keeps what it filled first
LLAMA_MOE_HOST_TIER_VERIFY=1           compare every expert admitted to the tier and every expert taken from it with the model mapping (slow, for tests); LLAMA_MOE_PREFILL_READAHEAD_VERIFY=1 turns it on too
                                       a mismatch counts verify_bad, drops the tier's content and stops its use (the tier is disabled for the model)
LLAMA_MOE_HOST_TIER_MAX_BATCH=1024     tokens (default 1024, 0 = no cap): the tier serves the hits of the ubatches of up to this many tokens (decode, small prefill); a larger
                                       ubatch is planned and read exactly as without a tier (the v0.4 read-ahead path: its SSD reads overlap the device, a foreground copy from the tier
                                       does not), but what it reads is still admitted, so a large prefill fills the tier for the next requests
```

The cap is per context and is read when the cache is created; a value that is not a number logs a warning and uses the default. The decision is one check (`llama_moe_host_tier::serves_batch`) at the points that ask the tier for a hit: the copy callback of a large ubatch (`tier_copy`), the read-ahead plan that leaves tier-held experts out of its reads (and the pins it takes), and the decode upload; a ubatch above the cap pins and counts nothing. Above the cap the reader also cuts its pieces exactly as without a tier (at the 2 MiB slot, not at expert boundaries) and admits the whole experts that a completed piece holds; an expert that straddles two pieces is not admitted by that read. Whether a ubatch is served is decided from `ubatch.n_tokens`, which the context gives the cache before the graph runs (`set_ubatch_tokens`) and which is cleared when the graph ends, not from the rows that a copy callback sees (a model that crops the rows of its last layer, as qwen3moe does, does not change it). With a verification mode, a piece that the verification rejected makes its file read from the mapping for the life of the cache (one atomic flag per file, allocated with the reader, so recording it allocates nothing; the foreground reads of that file that are queued but not started are skipped and uploaded from the mapping; the upload transit is bypassed only for requests of that file) (the same reaction as to a rejected staged range); without one, nothing of this runs and a range that no read-ahead run contains falls back to the immediate read, as in v0.4. The ubatch size is the token count of the graph being copied.

It needs direct I/O to be on for the experts (the log line `reading the uploaded experts with direct I/O` appears); otherwise it logs `no host expert tier` and does nothing (then the page cache plays that role). It is counted in host memory, not device memory: size it with the free RAM in mind (the process also pins the read-ahead arenas and the slots, see `moe-cache` documentation). The memory plan reads the bytes from `llama_moe_cache::host_tier_bytes()`; the tier is not in `memory_breakdown()`.

Log at creation: `host expert tier: N MiB of host memory (P pages of 32 KiB), LRU, for T expert tensors (G GiB of experts read with direct I/O)`.

## What it does

- The unit is one expert of one expert tensor, keyed by its address in the model mapping. Storage is a pool of 32 KiB pages; an expert takes as many pages as it needs, so experts of different quantizations share the pool without waste.
- Admission: every read that finishes through the direct I/O reader (large-batch reads in the foreground, decode misses, the re-read of a seed after a resize) and every read-ahead extent admits the whole experts that it holds, on the read threads, before the staging slot or the arena can be reused. With the tier on, the pieces of a foreground read end at the end of an expert (no expert is cut between two pieces); the pieces of a read-ahead run are cut at 2 MiB as before, and an expert that spans two of them is admitted by whichever piece finishes last. Partial experts (the 512-byte pad of an extent) are never admitted.
- Use: the copy of a large ubatch (`sched_copy_experts`) and the decode miss path ask the tier before they read. An expert that the tier holds is copied into a pinned staging slot by the read threads (a host memcpy) and uploaded from the slot, exactly as a read expert is: one copy to the slot, one upload, no read of the SSD. The read-ahead leaves these experts out of its extents (as it does for the device cache) and pins them until the tensor is copied, so that the plan and the copy agree.
- Eviction: LRU among the entries that are not pinned. An entry that is being copied is pinned. If every entry is pinned, or the policy is `fill`, an expert that does not fit is simply not admitted. The tier never exceeds its capacity.
- Not in the bound: the tier's own bookkeeping (about 0.15 % of its size: the page chain and one entry record per page) and the 64 MiB of slots, which exist without the tier.
- The tier belongs to the model and is created once, under a lock: its size, policy and verification are those of the first context that asks; a second context with other values logs it and uses the tier as it is.
- Without `LLAMA_MOE_HOST_TIER_MIB` the report has no `host_tier` object and no `*_tier` keys (only the additive `reads` object).
- The tier belongs to the model: a resize of the expert cache keeps it and its content (the new cache re-reads the seed from it).
- Bytes are exact: the tier stores what the reader read and returns the same bytes; `LLAMA_MOE_HOST_TIER_VERIFY=1` checks that against the mapping. A read that fails admits nothing and disables direct I/O exactly as before.
- A tier that cannot be built (an allocation fails while it is set up) is not an error: the context logs `no host expert tier` and runs as v0.4; the shared tier is published to the model only after its setup succeeded.
- A range that the verification rejects is uploaded from the mapping, it is not read a second time, and it does not turn direct I/O off for the files of the context (the tier is disabled, as before). A tier piece is submitted with the tier locked against `disable()`: it is either submitted before the tier is disabled or uploaded from the mapping.
- `ssd_read_bytes` of a phase keeps its meaning (the aligned size of the pieces that were read). In `reads`, `ssd_read_bytes` is the bytes that the read calls returned = `read_used` + `read_unused_readahead` + `read_padding_align` + `read_retry_discarded` (a retry at an aligned offset returns some bytes twice; that overlap is neither padding nor use).

## Counters to compare between arms

`us_ssd_wait` now also includes the wait for tier copies (they run on the same read threads); compare it with `us_slot_wait` and `us_readahead_wait`, and `ssd_read_bytes` / `reads.*`. `ssd_reads` does not reach zero with a warm tier: the 512-byte pad after a run of held experts is still read (one aligned read each). The tier hits are copied in the foreground at callback time, so they do not overlap the compute the way read-ahead reads do: a hit costs a host copy plus an upload, a read-ahead read costs nothing on the critical path when it is early.

## Reports

`GET /moe-cache` (in `stats`): `host_tier` {`policy`, `verify`, `capacity_bytes`, `used_bytes`, `entries`, `hits`, `misses`, `hit_bytes`, `fills`, `fill_bytes`, `evictions`, `evict_bytes`, `rejected`, `verify_bad`}, and per phase `uploads_tier` / `bytes_tier`. `hits` and `misses` count experts that were not in the device cache: found in the tier, and read. The counters follow `stats_reset`. `reads` (see [telemetry.md](telemetry.md)) has `host_tier_hit_bytes` per phase and `host_tier_fill_bytes`, `host_tier_evict_bytes`.

## Limits and what is measured

- Measured here: only on a CPU build, and only the tier class (storage, bound, LRU order, pins, eviction, regions, where a piece of a read may end, byte identity of a MODEL of the read path with the tier on and off, 8 threads, the two policies), in `test-moe-host-tier`. The reader, the read-ahead integration and the speed have never run: the cache cannot be created without a device. A failed read is untested (the code admits nothing when a read fails and leaves the disabling of direct I/O as it was).
- Decode: with unpinned mmap'd experts (the direct I/O case) the device cannot look up in the graph (`supports_in_graph` needs the experts in the device's host buffer type), so decode misses go through the host plan and the reader and the tier serves them. Check the log for `look up and fill the cache within the graph`: if it appears for these layers, ubatches of up to 8 tokens bypass the tier (`LLAMA_MOE_CACHE_IN_GRAPH=0` forces the host path).
- Pageable memory: the tier is ordinary host memory. A hit costs one host memcpy into a pinned slot (8 read threads) before the upload; if that copy is slower than the SSD read it replaces, the tier loses. A tier larger than the free RAM pages itself out.
- A scan evicts itself: a prefill reads the layers in order, so with LRU a tier smaller than what one batch reads is emptied before the next batch returns to a layer and hits nothing. `fill` keeps a fixed part instead. Choose the tier size and policy from the `host_tier` counters.
- Not served by the tier: experts of tensors that are pinned in place (`pins`), the in-graph lookup of ubatches of up to 8 tokens (the device fills misses from host memory itself), experts larger than a 2 MiB slot, and everything after a failed direct read.
- One device: like the read-ahead, the integration assumes the experts are read for one device. Several devices work but share the tier.
