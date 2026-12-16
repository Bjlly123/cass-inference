# MoE cache seed file (warm start at launch)

Status: **experimental**, off unless an environment variable names a file. Builds on the warm start of a resize ([moe-cache-resize.md](moe-cache-resize.md)).

## What it does

The first requests after a start pay for an empty expert cache: every expert the model selects is a miss and is uploaded from host memory or disk. A **seed file** records which experts were in the cache of an earlier run, per layer, best first. A new run that points at the file fills its cache with the best of them before the first decode, using the same upload code as a miss and the same prepare, upload, commit steps as the resize warm start.

The file holds no expert bytes and no statistics (a few tens of KiB: the ids in rank order, one record per cached layer), so seeding is lossless: the bytes always come from the model that is loading. A file made for a different model of the same shape cannot corrupt anything, it only seeds the wrong experts, which cost some upload time and are evicted as usual.

## Use

| What | How |
|---|---|
| Name the file | Set `LLAMA_MOE_CACHE_SEED_FILE=<path>` in the environment of `llama-server` (or any program using the library). Read when a context with a cache is created. |
| Load | Automatic at creation, if the file exists. A missing file is not an error (first run). A file made for another model or cache layout, a truncated or damaged file, or an upload failure logs a warning and leaves the cache empty. Loading never fails the creation of the context. |
| Save (server) | With `--endpoint-moe-cache` and the control token: `POST /moe-cache` with the body `{"save_seed": true}` writes the cache's current state to the file named in the environment. The request carries no path, so it cannot write anywhere else. Without `LLAMA_MOE_CACHE_SEED_FILE` the request is refused. The answer is `{"status": 1, "save_seed": true, "seed_bytes": N, ...}`; `status` -1 is an error response. |
| Save (library) | `int64_t llama_moe_cache_save_seed(ctx, path)`: bytes written, or -1. Call between decodes. The file is written under a temporary name and renamed. |
| Check | `LLAMA_MOE_RESIZE_VERIFY=1` also compares every seeded slot with the host bytes after the load and logs `seed check: kept=N tensors checked=N mismatches=M`. |

The log line `MoE cache seeded from <file>: N experts, X MiB, T ms` reports what was loaded. The load happens before the first request, so it lengthens the start by T.

## Measured (v0.5.0-alpha.1)

The seed file of `v0.2.0-alpha.1` is a recovered capability: this release documents it as one and measures it again. With a seeded cache, a cold 2048-token prefill was **37.5 % faster** than with an empty cache (593.4 against 431.4 tokens/s with an 8820 MiB cache on the RX 6800 XT, n=2, same executable, the seed file made from a different text than the prompt; the server was ready about 2 s later because the start-up read 8.9 GB instead of 1.0 GB). The decode speed of the first request after a seeded start is lower than after an unseeded warm fill (see `LLAMA_MOE_CACHE_PREFILL_FILL=2` in [prefill-cache-fill.md](prefill-cache-fill.md), which did not close that gap). The file stays opt-in.

## What a file is made for

The file records the number of layers, the layers whose experts the cache holds and the type and shape of those experts, not the size of the cache. A file made with a 7168 MiB cache seeds a 6144 MiB cache (the best-ranked experts that fit are kept), and a bigger cache keeps all of them. A different quantization, expert count or layer count makes the identity differ and the file is refused. A different fine-tune of the same shape is not detected.

## Format

Little endian: `"CIES"`, u32 version (2), u32 `n_identity`, u64 identity words, u32 layers, then per layer `i32 il, u32 count, u32 expert[count]` (best first), then a u64 FNV-1a hash of everything before it.

The file stores **no counts and no times**. When it is loaded, the new cache gets fresh, valid statistics made from the rank alone: the expert at rank r is treated as last used r + 1 tokens ago with the use count of an expert that was just filled. So nothing in the file can put the cache in an invalid state (no count or time is read from it). The loader checks the hash first, then the identity, that every layer is a cached layer of this model, that every expert id exists, and that no layer and no expert in a layer appears twice, and it refuses the whole file otherwise. It never reads outside the file or allocates more than the file can hold. Files are not portable to a big-endian host (refused by the check).

When a cache is smaller than the file, the experts with the lowest ranks across the layers are kept (ties go to the lower layer).

## Saving

The seed path must be plain ASCII (ASCII paths only): a name with other bytes is refused, for loading as well as saving (with a warning, or an error from the save), because Windows opens a narrow name in the process code page and the writer in UTF-8, which would be different files. The file is written to a new file with a short, fixed-pattern name in the same directory (`.moe-seed-<process id>-<random>.tmp`, not derived from the destination's name, so a long destination name cannot make it too long), created exclusively (it never opens an existing file or a link), written, flushed and closed with every step checked, and then moved over the destination (`MoveFileEx` with replace on Windows, `rename` elsewhere). On POSIX the file is created with mode 0666 and the process umask applies, as for any ordinary file. On any failure the new file is removed and the save reports an error. On Windows the replace is not guaranteed atomic, so a process that opens the destination during the replace can find no file and start with an empty cache, which is the safe fallback. The endpoint body is parsed as ordinary JSON, so a body that repeats a key is read with the last value.

## Calling it from a program

`llama_moe_cache_save_seed` and `llama_moe_cache_resize` must not run at the same time as each other or as `llama_decode` on the same context: the caller serializes them. A save that overlaps a resize can use a cache that the resize is releasing. The server does this through its task queue, so `POST /moe-cache` is safe.

## Where the file goes

Point `LLAMA_MOE_CACHE_SEED_FILE` at a directory that only the server's account writes to and owns. On Windows, if the account may create files in the directory but not delete them, a save whose final replace fails cannot remove its temporary file and leaves a `.moe-seed-*.tmp` file behind; each failed save can leave another.

## Limits

- A read that never returns (a failing disk or share) blocks a save, a load and the cleanup after a failed one without limit, as it blocks any other read of an expert; there is no timeout.
- Measured for `v0.5.0-alpha.1` (see below): the effect on a cold 2048-token prefill. The longer start (the load time T in the log line) is not part of that figure.
- Only experts that were resident when the file was saved are seeded, ranked by their decayed use count at save time; the counts themselves are not kept, so a load starts every expert with the same count and the cache re-learns the real ones.
- The saved state is what the cache holds when the request arrives, not a long-run average: save after a representative warm-up.
- A seed file that was saved by one run is read by the next. Nothing updates it automatically; saving is an explicit request.
