# Expert-cache and transfer counters

Status: **always on**, read-only. Added after `v0.3.0-alpha.1`. Applies to a context with an expert cache (`--moe-cache-mib`). The counters change no output and no behaviour of the cache; they are a few integer additions per copy callback and never log.

## What it counts

Two phases are kept apart:

- **prompt**: the large-ubatch copy path (the copy callback of the scheduler, one call per expert tensor of a layer). Hits and misses are counted per expert tensor of a layer, so a layer with gate, up and down experts adds three per expert; the ratio is the hit rate. Bytes are exact.
- **decode**: the slot-map path of the small ubatches (generation and short prompt chunks). Hits and misses are counted per distinct expert of a layer per ubatch. When the device looks up and fills the cache inside the graph, the device only reports totals, so those lookups have no per-layer counts (the totals and the evictions are still counted).

Each phase has:

| Field | Meaning |
| --- | --- |
| `hits`, `misses` | experts found in the cache, and not found |
| `cpu_misses` | decode: misses computed on the CPU (`--moe-cache-cpu-share`), not uploaded |
| `evictions` | cached experts replaced by a miss (decode) |
| `fill_slots`, `fill_bytes` | prompt: experts put into empty slots after a prefill batch (`LLAMA_MOE_CACHE_PREFILL_FILL`) |
| `uploads_d2d`, `bytes_d2d` | runs of experts copied from the cache on the device, and their bytes |
| `uploads_direct`, `bytes_direct` | pieces read with direct I/O in the foreground and uploaded |
| `uploads_mmap`, `bytes_mmap` | uploads from the mapping of the model; in decode also what the device reads from host memory within the graph |
| `uploads_staged`, `bytes_staged` | uploads from the read-ahead staging buffer |
| `ssd_reads`, `ssd_read_bytes` | direct I/O reads of the SSD (foreground and read-ahead), bytes as aligned for the device, so slightly more than the bytes uploaded |
| `readahead_planned_bytes`, `readahead_used_bytes` | bytes read ahead and bytes of them that were uploaded; the difference is wasted prefetch |
| `readahead_jobs`, `readahead_late` | read-ahead jobs released, and uploads that had to wait for a read-ahead read |
| `us_gap` | prompt: microseconds between copy callbacks (what the device computes plus what the scheduler waits for) |
| `us_ssd_wait`, `us_slot_wait`, `us_readahead_wait` | microseconds waiting for an SSD read, for an earlier upload to free a staging slot, and for a read-ahead read |
| `layers`, `layer_hit_rate_min`, `layer_hit_rate_mean`, `layer_hit_rate_max`, `layer_hit_rate_worst` | the layers with counts, and the spread of their hit rates (the three worst layers with their rate) |

At the top level: `cache` (a cache exists), `cache_resizes` (successful expert-cache resizes of the context) and `context_resizes` (successful context-capacity resizes).

`reads` (top level, after `decode`, additive) says what became of the bytes that the SSD reads RETURNED, for `prompt`, `decode` and `seed` (the re-upload of a seed file or of a resized cache, which the other counters do not include). Its `ssd_read_bytes` is the bytes that the read calls returned in all (the phase's own `ssd_read_bytes` above keeps its meaning: the aligned size of the pieces that were read), and it is split into `read_used` (read and uploaded: the foreground pieces and the read-ahead extent bytes that a callback uploaded) + `read_unused_readahead` (extent bytes that were read ahead and never uploaded: speculative reads of the next layer, jobs released unused, the 512 bytes of padding an extent carries when the next expert is a cache hit, a range that the callback did not take from the job, bytes of a read that the verification rejected) + `read_padding_align` (the alignment of the direct I/O: the skew before the first byte and the round-up after the last, per piece in the foreground, per run in the read-ahead) + `read_retry_discarded` (a read that returned less than asked continues at an aligned offset and returns some bytes a second time). `read_cancelled` is planned read-ahead bytes that no thread had started when the job was released or the graph ended; it was never read and is not part of the sum. A read that failed is in none of them.

With the host tier on ([host-tier.md](host-tier.md)) the report also has `stats.host_tier` (capacity, use, hits, misses, fills, evictions, rejections, verification failures) and, per phase, `uploads_tier` and `bytes_tier`; without it none of those keys exists.

The counters of a cache that a resize releases are kept and added to those of the new one, so they are cumulative over the life of the context. A resize to no cache keeps them and `cache` is false. Times only cover what the copy callbacks measure, not the whole time of a phase. Uploads of the scale tensors of a layer are not in the byte counts, and the uploads of a seed (`LLAMA_MOE_CACHE_SEED_FILE`, a resize that keeps experts) are not counted.

Decode lookups that the device makes within the graph (no host-side plan) are taken from two device counters after each synchronized decode (`llama_synchronize` or reading the logits); a caller that decodes and never synchronizes sees them late, and their per-layer counts do not exist (totals only). `evictions` of those lookups are derived (misses minus the slots that were empty), the host-planned path counts them exactly.

## Reading them

- Server: `GET /moe-cache` (needs `--endpoint-moe-cache`) has a `"stats"` object next to `"moe_cache"` and `"context"`. It is the state after the last synchronized decode.
- Server: `GET /moe-cache` also has a `"kv_tiers"` object with the KV tier state (`enabled`, `layers`, `layers_host`, `on_host`, `device_bytes`, `host_bytes`, `host_max_bytes`, `restore_bytes`, `to_host`, `to_device`, `demand_restores`, `failed`, `last_us`, `last_bytes`, `last_error`); library: `llama_kv_tier_info(ctx)`. See `kv-tiers.md`.
- Library: `llama_moe_cache_stats(ctx)` returns the same JSON; it can be called from any thread, one caller at a time (the string is valid until the next call). `llama_moe_cache_stats_reset(ctx)` sets the counters to zero; call it between decodes, like `llama_moe_cache_resize` (after the results of the last decode were read, i.e. after `llama_synchronize`; otherwise the device lookups of that decode are counted after the reset). The resize counts (`cache_resizes`, `context_resizes`) are lifetime counts and are not reset.
- Limits: the device-side lookups of the decode phase are read from the device after a synchronized decode; a decode whose output buffer had to grow synchronizes before its graph, so its lookups are published with the next decode. The snapshot is also published after every expert-cache or context resize. The per-layer counts are dropped (the totals are kept) if their vectors cannot grow.
- Large-ubatch profile: `LLAMA_MOE_PREFILL_PROFILE=1` still logs one line per large batch; it reads the same per-graph counters, which are folded into the totals after each graph.

## Cost

Per copy callback of a large batch: a handful of integer additions and the clock reads that the profile already made (one per callback, and around each wait). The test `test-moe-stats` measures about 2.5 ns for the increments of one callback. After each synchronized decode the context reads two counters of the device per cache group (when it looked up within the graph, the device is idle then, so the read does not wait) and copies the totals under a mutex for the threads that report them; the copy of the totals of a 48-layer model is timed in the same test (see its output, a few microseconds). The reader now also reads the clock around each wait in the foreground reads (before, only with the profile on). The two device reads were not timed on a GPU.
