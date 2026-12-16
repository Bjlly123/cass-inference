# Host expert tier

Status: **experimental**, off unless `LLAMA_MOE_HOST_TIER_MIB` is set. Added in `v0.5.0-alpha.1`.

An opt-in, bounded tier of host memory between the device expert cache and the direct I/O reader of the MoE cache. With `LLAMA_MOE_HOST_TIER_MIB` unset (or 0) no tier object exists and the engine behaves as `v0.4.0-alpha.1`.

## Why

With direct I/O (`LLAMA_MOE_CACHE_DIRECT_IO`, chosen automatically when the unpinned mmap'd experts exceed 1.2x the free RAM) every expert that is not in the device cache is read from the SSD again for every batch and every decode miss, because direct I/O bypasses the page cache. The tier keeps a bounded part of the experts that were read, in host memory that the process owns, so that the next request finds them without touching the SSD.

## What to expect, and what it costs

- **Extra host memory.** The tier is `LLAMA_MOE_HOST_TIER_MIB` MiB of host memory, allocated once and never grown, plus about 0.15 % of its size of bookkeeping. The device memory is unchanged. The process also pins the read-ahead arenas and the 64 MiB of read slots, which exist without the tier. Size it with the free RAM in mind: a tier larger than the free RAM pages itself out. With `LLAMA_MEM_HOST_BUDGET_MIB` set, the tier is clamped to what the host budget leaves (see below).
- **Benefit: decode and short prompts, at equal device memory.** Experts that were read once are found in host memory by the next request, so the physical reads of the SSD fall and decode and short-prompt prefill are faster. Measured (RX 6800 XT, Qwen4-35B-A3B UD-Q4_K_XL, tier 12 GiB, equal device memory, n=3, text identical in every run): decode +16 to +20 % after a warm, 7000-token, 2048-token-after-7000 or 300-token prompt (+6 % for the first request after start, when the expert cache is cold), 300-token prefill +27 % and time to first token -21 %, whole requests (time to first token plus 128 tokens) 4 to 18 % shorter and a five-request sequence 7.7 % shorter, SSD reads 10 to 85 % lower; the process used 12.3 GB more private host memory for the 12 GiB tier and the host CPU rose by 1 point. The tables are in [v0.5-qualification.md](v0.5-qualification.md).
- **Cost: large prefill.** A hit is a host copy into a pinned slot in the foreground followed by the upload; a read-ahead read is overlapped with the compute of the device. For a large prefill the read-ahead is the faster path. `LLAMA_MOE_HOST_TIER_MAX_BATCH` keeps the ubatches above a size on the read-ahead path (below). Measured on the same setup: without the cap the 7000-token prefill was 9.0 % slower and a 2048-token prefill after it 10.2 % slower than without a tier; with the default cap 1024 they are +0.4 % and +1.1 % and a second, different 2048-token prompt on a warm expert cache is -0.1 % (no regression), and the decode benefit is kept. The cap re-reads large-batch experts from the SSD, so it gives up part of the read reduction of a large prefill (7000 tokens: 30.1 GB read with the cap against 10.0 GB without it; 42.6 GB without a tier). Tables: [v0.5-qualification.md](v0.5-qualification.md).
- **No claim at equal total resources.** The comparison that was made is equal *device* memory with the tier's host memory added. There is no claim that the tier beats spending the same host memory on something else, or a machine with that much more RAM.

## Use

```
LLAMA_MOE_HOST_TIER_MIB=12288          tier of 12 GiB of host memory (allocated once, never grows)
LLAMA_MOE_HOST_TIER_POLICY=lru|fill    lru (default): the least recently used expert is replaced; fill: nothing is replaced, the tier keeps what it filled first
LLAMA_MOE_HOST_TIER_VERIFY=1           compare every expert admitted to the tier and every expert taken from it with the model mapping (slow, for tests); LLAMA_MOE_PREFILL_READAHEAD_VERIFY=1 turns it on too
                                       a mismatch counts verify_bad, drops the tier's content and stops its use (the tier is disabled for the model)
LLAMA_MOE_HOST_TIER_MAX_BATCH=1024     tokens (default 1024, 0 = no cap): the tier serves the hits of the ubatches of up to this many tokens (decode, small prefill); a larger
                                       ubatch is planned and read exactly as without a tier (the v0.4 read-ahead path), but what it reads is still admitted, so a large prefill fills the tier
```

It needs direct I/O to be on for the experts (the log line `reading the uploaded experts with direct I/O` appears); otherwise it logs `no host expert tier` and does nothing (then the page cache plays that role). The policy, the size and the verification are fixed by the first context of the model that asks. The tier is not in `memory_breakdown()`; the memory plan reads it from the host ledger (`llama_moe_cache::host_tier_bytes()`).

Log at creation: `host expert tier: N MiB of host memory (P pages of 32 KiB), LRU, for T expert tensors (G GiB of experts read with direct I/O)`, and, with a cap, `the host tier serves ubatches of up to N tokens, larger ones read as without it`. If the host budget clamps the size: `the host expert tier is limited to X MiB (N MiB requested) by the host memory budget`.

## The batch cap (`LLAMA_MOE_HOST_TIER_MAX_BATCH`)

- The cap is per context and is read when the cache is created. A value that is not a number logs a warning and uses the default (1024). 0 turns the cap off (the tier serves every size).
- The decision is one function (`llama_moe_host_tier::serves_batch`), asked where the tier is consulted for a hit: the copy callback of a large ubatch, the read-ahead plan that leaves tier-held experts out of its reads (and the pins it takes), and the decode upload. A ubatch above the cap takes no hit, takes no pin and counts no hit or miss.
- It is decided from `ubatch.n_tokens`, which the context gives the cache before the graph runs and which is cleared when the graph ends. It is not taken from the rows that a copy callback sees, so a model that crops the rows of its last layer (qwen3moe does) cannot change it in the middle of a graph.
- Above the cap the reader also cuts its pieces exactly as without a tier (at the 2 MiB slot, not at expert boundaries) and admits the whole experts that a completed piece holds; an expert that straddles two pieces is not admitted by that read.
- The cap only matters when the ubatch size (`-ub`) is above it: with `-ub 512` nothing is capped at the default, and with `-ub 2048` (the measured setup) every ubatch of a prompt of 2048 tokens or more is above it. At `-ub 512` the tier also speeds up prefill (+9 to +16 % on 2048- and 7000-token prompts, one run per arm; see the qualification page).

## What it does

- The unit is one expert of one expert tensor, keyed by its address in the model mapping. Storage is a pool of 32 KiB pages; an expert takes as many pages as it needs, so experts of different quantizations share the pool without waste.
- Admission: every read that finishes through the direct I/O reader (large-batch reads in the foreground, decode misses, the re-read of a seed after a resize) and every read-ahead extent admits the whole experts that it holds, on the read threads, before the staging slot or the arena can be reused. For the ubatches that the tier serves, the pieces of a foreground read end at the end of an expert (no expert is cut between two pieces); the pieces of a read-ahead run are cut at 2 MiB as before, and an expert that spans two of them is admitted by whichever piece finishes last. Partial experts (the 512-byte pad of an extent) are never admitted.
- Use: the copy of a large ubatch (`sched_copy_experts`) and the decode miss path ask the tier before they read. An expert that the tier holds is copied into a pinned staging slot by the read threads (a host memcpy) and uploaded from the slot, exactly as a read expert is: one copy to the slot, one upload, no read of the SSD. The read-ahead leaves these experts out of its extents (as it does for the device cache) and pins them until the tensor is copied, so that the plan and the copy agree.
- Eviction: LRU among the entries that are not pinned. An entry that is being copied is pinned. If every entry is pinned, or the policy is `fill`, an expert that does not fit is simply not admitted. The tier never exceeds its capacity.
- The tier belongs to the model and is created once, under a lock: a second context with other values logs it and uses the tier as it is. A resize of the expert cache keeps the tier and its content (the new cache re-reads the seed from it).
- Bytes are exact: the tier stores what the reader read and returns the same bytes; `LLAMA_MOE_HOST_TIER_VERIFY=1` checks that against the mapping.
- A tier that cannot be built (an allocation fails while it is set up) is not an error: the context logs `no host expert tier` and runs as without it; the shared tier is published to the model only after its setup succeeded.
- With a verification mode, a range that fails the comparison is uploaded from the mapping and not read a second time; the tier is disabled, and the file of the range is read from the mapping for the life of the cache (one atomic flag per file, allocated when the tier is published; queued reads of that file that have not started are skipped). A tier piece is submitted with the tier locked against `disable()`: it is either submitted before the tier is disabled or uploaded from the mapping. Without a tier the record of rejected files is the one of `v0.4.0-alpha.1`. Known limit: a read thread may still read a shard once after a mismatch was detected and before the file is flagged; its bytes are never uploaded.
- A read that fails admits nothing and disables direct I/O exactly as before.

## The host memory budget

`LLAMA_MEM_HOST_BUDGET_MIB` (see [phase-memory.md](phase-memory.md)) is a ceiling for the host memory of the consumers of the process (the tier and the KV cache on the host). The tier asks the ledger before it allocates: it is clamped to what the other consumers leave, and if nothing is left no tier is built (a warning says so). Unset: no ceiling.

## Counters to compare between arms

`us_ssd_wait` also includes the wait for tier copies (they run on the same read threads); compare it with `us_slot_wait` and `us_readahead_wait`, and `ssd_read_bytes` / `reads.*`. `ssd_reads` does not reach zero with a warm tier: the 512-byte pad after a run of held experts is still read (one aligned read each). The tier hits are copied in the foreground at callback time, so they do not overlap the compute the way read-ahead reads do: a hit costs a host copy plus an upload, a read-ahead read costs nothing on the critical path when it is early.

## Reports

`GET /moe-cache` (in `stats`): `host_tier` {`policy`, `verify`, `capacity_bytes`, `used_bytes`, `entries`, `hits`, `misses`, `hit_bytes`, `fills`, `fill_bytes`, `evictions`, `evict_bytes`, `rejected`, `verify_bad`}, and per phase `uploads_tier` / `bytes_tier`. `hits` and `misses` count experts that were not in the device cache: found in the tier, and read. The counters follow `stats_reset`. Without `LLAMA_MOE_HOST_TIER_MIB` the report has no `host_tier` object and no `*_tier` keys (only the additive `reads` object). `reads` (see [telemetry.md](telemetry.md)) has `host_tier_hit_bytes` per phase and `host_tier_fill_bytes`, `host_tier_evict_bytes`. In `reads`, `ssd_read_bytes` is the bytes that the read calls returned = `read_used` + `read_unused_readahead` + `read_padding_align` + `read_retry_discarded`; the `ssd_read_bytes` of a phase keeps its meaning (the aligned size of the pieces that were read).

## Limits and what is measured

- Measured: the tier class on the CPU (storage, bound, LRU order, pins, eviction, regions, where a piece of a read may end, byte identity of a model of the read path with the tier on and off, 8 threads, the two policies, failure injection, the cap decision), in `test-moe-host-tier`. The reader, the read-ahead integration and the speed were run on one machine (RX 6800 XT, Windows, HIP): [v0.5-qualification.md](v0.5-qualification.md).
- Decode: with unpinned mmap'd experts (the direct I/O case) the device cannot look up in the graph (`supports_in_graph` needs the experts in the device's host buffer type), so decode misses go through the host plan and the reader and the tier serves them. Check the log for `look up and fill the cache within the graph`: if it appears for these layers, ubatches of up to 8 tokens bypass the tier (`LLAMA_MOE_CACHE_IN_GRAPH=0` forces the host path).
- Pageable memory: the tier is ordinary host memory. A hit costs one host memcpy into a pinned slot (8 read threads) before the upload; if that copy is slower than the SSD read it replaces, the tier loses.
- A scan evicts itself: a prefill reads the layers in order, so with LRU a tier smaller than what one batch reads is emptied before the next batch returns to a layer and hits nothing. `fill` keeps a fixed part instead. Choose the tier size and policy from the `host_tier` counters.
- Not served by the tier: experts of tensors that are pinned in place (`pins`), the in-graph lookup of ubatches of up to 8 tokens (the device fills misses from host memory itself), experts larger than a 2 MiB slot, and everything after a failed direct read.
- **Not for unified-memory or mmap-read systems.** The tier is fed only by direct I/O reads. Where the filesystem refuses direct I/O the engine falls back to mmap and the tier stays empty but still holds its memory (seen on a handheld PC with an AMD APU (unified memory, 32 GB, Linux, Vulkan)). Do not enable `LLAMA_MOE_HOST_TIER_MIB` on a unified-memory device or wherever the experts are read through mmap. On a unified-memory device the memory plan charges the tier once, inside the single budget, so there is no double counting, but the memory is still spent.
- One device: like the read-ahead, the integration assumes the experts are read for one device. Several devices work but share the tier. The upload stream stays incompatible with a positive `LLAMA_MEM_BUDGET_MIB`.
