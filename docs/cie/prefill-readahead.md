# Large-batch expert read-ahead and prefill profile

Status: **experimental**, off unless an environment variable is set. Added in `v0.3.0-alpha.1`. Applies only to the direct I/O path for experts that live in host memory (`--cpu-moe` or `--n-cpu-moe`, with `--moe-cache-mib`). Builds on the expert cache and its direct I/O reader ([../moe-cache.md](../moe-cache.md)).

## What it does

When a prompt is processed in large batches, the engine copies the experts that a batch selects to the GPU one expert tensor at a time (gate, up, down of each layer). For each tensor the order is: the GPU finishes the previous tensor, the host reads the selected experts from the model file and uploads them, then the GPU computes with them. While the host reads, the GPU is idle. While the GPU computes, the host is idle. The reads are the disk-bound part.

The read-ahead moves the reads into the compute window. While the GPU computes with tensor k, background threads read the experts of the next tensors into pinned host memory (staging). When the copy callback of the next tensor asks for its experts, an upload that finds its bytes already in staging is issued from there, and the host does not wait for the disk.

Two levels:

- **Level 1**: the other tensors of the same layer (their exact experts: the batch has already chosen them).
- **Level 2**: also the first tensor of the next layer. The next layer's experts are not known yet at that point, so the read-ahead reads every expert of that tensor that is not in the cache, and some of those reads are wasted.

The upload itself, the stream, the destination buffer and the expert cache are unchanged. The scheduler is not changed: the read-ahead sits in the cache's copy callback.

A **profile** switch prints one log line per large batch with the time spent between the copies (GPU compute and the scheduler's wait), reading back the selected expert ids, issuing the copies, waiting for the disk and for staging slots, and the bytes that came from the cache, from direct I/O, from the mapping and from the read-ahead. It is for finding where a prompt's time goes and is independent of the read-ahead.

## When it applies

All of these must hold, otherwise nothing is read ahead and the upload path is the one it was without the variable:

- Direct I/O for the experts is on (`LLAMA_MOE_CACHE_DIRECT_IO`, see [../moe-cache.md](../moe-cache.md)); the read-ahead uses the same reader and the same alignment rules.
- One cache device. With several devices a warning is logged and the read-ahead is off.
- The batch has at least 64 tokens and selects experts at least twice per expert on average (level 1). The next-layer read of level 2 needs at least 256 tokens and about eight selections per expert.
- Experts that are pinned are not read ahead.
- Decode and small batches never touch it.

## Variables

All are read when the context is created. Defaults are off.

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_PREFILL_PROFILE` | off | `1` logs one INFO line per large batch (`moe prefill profile: ...`). With the profile on, the end of each batch waits for the last uploads, which adds a small stall; do not use it for timing. |
| `LLAMA_MOE_PREFILL_READAHEAD` | 0 | `1` = level 1, `2` = level 2 (and level 1). Other values are clamped to 0..2. |
| `LLAMA_MOE_PREFILL_READAHEAD_MIB` | 1024 | The pinned staging budget in MiB. |
| `LLAMA_MOE_PREFILL_READAHEAD_VERIFY` | off | `1` compares every staged upload with the mapping before it is issued. Reads the whole mapping: slow, for correctness runs only. |

At load the log says `setup_prefill_env: read-ahead of the large-batch uploads, level N: J jobs of X MiB of pinned memory`. If staging could not be allocated, or the budget is too small, a `no read-ahead ...` warning is logged and the run is the same as without the variable.

## Memory cost

The staging memory is **pinned host memory**, allocated once at load and held for the life of the context. It is split into jobs. A job holds the experts of one expert tensor and is sized for the largest expert tensor of the model plus 8 MiB for alignment. The number of jobs is the budget divided by that size, at most 4; with fewer than 2 the read-ahead is off. So the memory in use is `jobs x (largest expert tensor + 8 MiB)`, at most the budget. For the model and cache of the reference setup it is 4 jobs of 218 MiB, 872 MiB (the private memory of the process rose by about 0.85 GiB). The read-ahead depth is the number of jobs minus one tensors ahead.

Pinned memory is not pageable: it counts against the memory that the operating system and other programs can use. Lower `LLAMA_MOE_PREFILL_READAHEAD_MIB` (for example to two jobs' worth) on a machine that is short of RAM, or leave the read-ahead off.

Eight reader threads run while a batch is processed. They are idle between batches.

## Correctness

The read-ahead only moves bytes; it never changes which bytes are uploaded to which slot.

- An upload is served from staging only if the range it needs lies **inside an extent that was read from the same address of the same model mapping**. Anything else is read as before. So the bytes in the destination are the file's bytes at the same offsets whatever was planned. A wrong plan costs time (wasted reads, uploads that wait), not correctness.
- Each read has a state (read, failed, cancelled). A failed or cancelled read is never served; the upload falls back to the normal read.
- A staging job is reused only after its reads have finished and, if an upload was issued from it, after an event recorded on the stream after that upload has completed. Reads that have not started are cancelled when the graph ends, when the graph call throws (the cancel runs while the stack unwinds, and cannot throw), or when direct I/O stops being usable.
- With `LLAMA_MOE_PREFILL_READAHEAD_VERIFY=1` every staged range is compared with the mapping before it is issued. On a difference the upload is made from the mapping, the file is marked bad, nothing more is read ahead from it, and an error naming "staged bytes" is logged. The line `read-ahead verify: N uploads compared with the mapping, 0 different` is printed when the read-ahead object is destroyed, that is when the context is destroyed: **on a clean shutdown only**. A server that is killed prints nothing, so stop it normally before looking for the line. (If the read-ahead is switched off after a failure, the line is printed at that moment, with the counts so far.)
- A file that was rejected is remembered by the direct reader, not by the read-ahead. If the read-ahead later fails and is switched off, the plain reader still reads nothing from a rejected file through direct I/O: those ranges go through the mapping. The foreground retry of a range that was already queued checks the rejected files again when it runs, so a rejection found by a later range is seen by an earlier queued one.
- Failure paths (thread or event creation failing, an error in the middle of a copy) switch the read-ahead off and keep the plain reader.
- The queue of pending uploads gives its storage back after each flush, so the next tensor does not allocate it again.

The output of the model is therefore expected to be **byte-identical** with and without the variable, for greedy sampling.

## Limitations

- The host-to-device copy of each tensor still happens after the GPU finished the previous tensor and reuses the same destination buffer, so only the disk reads overlap with compute, not the copies. If the compute window is shorter than the read time, the read-ahead can only hide part of it.
- Level 2 reads experts speculatively: some of those reads are not used. The profile line reports the read and the uploaded bytes; the difference is the waste.
- Only the direct I/O path is covered. Experts uploaded from the mapping (direct I/O off) are not read ahead.
- Developed for one platform (Windows, HIP, one AMD GPU). Hardware qualification: on the reference setup the output text was byte-identical to the read-ahead off on 300-, 2048- and 7000-token prompts, and `llama-perplexity` with the read-ahead and the fill on gave a KL divergence of exactly 0 and 100 % top-1 agreement against the same build without them (2 chunks of 8192 tokens), with `LLAMA_MOE_PREFILL_READAHEAD_VERIFY=1` reporting 68,881 uploads compared with the mapping, 0 different.
- The speed effect is on the reference setup (RX 6800 XT, HIP 6.4 on Windows, Qwen4-35B-A3B UD-Q4_K_XL with `--cpu-moe`, direct I/O from an NVMe SSD, `-ub 2048`, fresh server, first request, median of 3) 357 -> 412 tokens/s for a 2048-token prompt and 325 -> 385 for 7000 tokens on the first request, 539 -> 660 for a repeated 2048-token prompt; with `=1` there was no gain on 7000 tokens (317), and the prefill profile switched on takes the gain away. It depends on the disk, the cache size and how many experts the prompt selects.

## How to test it

Use the same command for every arm, a fresh server for each measurement, and a prompt of a few thousand tokens as the first request (a cold cache and a cold page cache are the case this is for).

1. Baseline: no variables except `LLAMA_MOE_CACHE_DIRECT_IO=1`.
2. Profile only: add `LLAMA_MOE_PREFILL_PROFILE=1`. Look at the `moe prefill profile:` line. The output must be the same as the baseline, and the speed within noise of it.
3. Level 1 and level 2: `LLAMA_MOE_PREFILL_READAHEAD=1`, then `=2`, without the profile for timing. Check the load line shows the level and the jobs.
4. Correctness: `LLAMA_MOE_PREFILL_READAHEAD=2 LLAMA_MOE_PREFILL_READAHEAD_VERIFY=1`, then stop the server cleanly (the line is printed when the context is destroyed; a killed server prints nothing) and check the line says `0 different` and that no error mentions "staged bytes". A rejection path cannot be reached without a modified model file, so the remembered-rejection behaviour is checked by reading the code only.
5. Compare the generated token ids of every arm with the baseline's (greedy, fixed seed, no prompt cache). They must be identical. Repeat the baseline to see how much two baseline runs differ on your setup.
6. On the profile line, `read-ahead` MiB divided by (`direct I/O` + `read-ahead`) is the share of the upload bytes that came from staging. A share near zero while jobs are created means the plan does not match the order in which the tensors are copied.

The read-ahead and its planner also have a test harness that exercises the same code against a fake backend; it is not part of the repository.
