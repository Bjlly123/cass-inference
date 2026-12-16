# Warm fill of the MoE expert cache after a long prompt

Status: **experimental**, off unless `LLAMA_MOE_CACHE_PREFILL_FILL` is `1` (or `2`, added in `v0.5.0-alpha.1`). Added in `v0.3.0-alpha.1`. Builds on the expert cache ([../moe-cache.md](../moe-cache.md)); it is the same idea as the seed file ([moe-cache-seed.md](moe-cache-seed.md)) and the resize warm start ([moe-cache-resize.md](moe-cache-resize.md)), driven by the prompt that was just processed.

## What it does

The expert cache keeps the experts used in generation. A batch of more than 32 tokens (prompt processing) uploads the experts it uses to a scratch copy and reads the cache, but never puts anything in it, so a long prompt does not push out what generation needs. The consequence is that after a long prompt the cache holds only what the last few tokens of the prompt looked up (the server usually ends a prompt with a batch of a few tokens, which goes through the normal path), and the first generated tokens miss the cache often and pay for uploads.

With `LLAMA_MOE_CACHE_PREFILL_FILL=1`, a large batch also writes the experts it used most into the **empty** slots of the cache. The copy is made on the device, from the scratch copy the batch already has, so no extra read from disk or host memory is made. The first tokens of generation then find those experts in the cache.

Per layer:

1. The experts of the batch are ranked. The experts used by the last `LLAMA_MOE_CACHE_PREFILL_LAST` tokens of the batch (default 128) rank first, then the uses over the whole batch.
2. The layer may hold up to its share of the slots: the slots of its group divided by the layers of the group, times `LLAMA_MOE_CACHE_PREFILL_SHARE` percent (default 100). The share keeps the first layers from taking all the free slots.
3. The experts that are not already resident are copied into empty slots, taken in order from the front of the free list; neighbouring experts get neighbouring slots and are copied in one run.
4. After the last tensor of the layer is copied, the plan is committed: the slot map, the use counts and the free list are updated as for a normal fill. Until then the written slots are not visible to any lookup.

## When it applies

- The batch selected experts for more than 32 tokens (the same limit as the cache's own large-batch path). The last layer of a batch keeps only the output tokens and goes through the normal path, so it is not filled.
- The cache is not in CPU-share mode (`--moe-cache-cpu-share` above 0): the fill is turned off and a warning is logged at start.
- `LLAMA_MOE_CACHE_TRACE` is not set (the trace is for a cache simulator): the fill is turned off with a warning.
- The device that computes the batch is the device of the cache group, and the host and device lookup state agree.
- Only empty slots are written. A cache that is already full is not changed. With a prompt of several large batches the first batch takes the layer's share, so the cache is warmed from the first batch of the prompt, not from its last.

## Variables

All are read when the context is created.

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_PREFILL_FILL` | off | `1`: write empty slots only. `2`: also replace seeded experts that nothing used since the seed file (see below). Any other value (`0`, a negative number, text) is off. |
| `LLAMA_MOE_CACHE_PREFILL_SHARE` | 100 | Percent of its share of the slots that a layer may hold after the fill (0..100). Lower values leave room for the experts that generation selects. |
| `LLAMA_MOE_CACHE_PREFILL_LAST` | 128 | The experts of this many tokens at the end of the batch rank first. |
| `LLAMA_MOE_CACHE_PREFILL_FILL_VERIFY` | off | `1` compares, before the next graph runs and for the last fill at exit, the bytes of every filled slot on the device with the host expert and checks that the slot map is consistent. Slow (synchronous reads of every slot): for correctness runs only. |

Log lines (INFO):

- At start: `large batches fill empty slots (LLAMA_MOE_CACHE_PREFILL_FILL=1), up to P% of the share of a layer, the last N tokens rank first`.
- For a graph that filled or dropped something: `prefill fill: N experts in L layers (D plans dropped, U slots written but unpublished), X MiB copied on the device, T ms to issue` (`T` is the host time to issue the copies, not the GPU time). **The line is not printed by the batch that filled: it is printed at the start of the next graph**, which is usually the small batch that ends the prompt (after the "created context checkpoint" line, if the server logs one). A search that stops at the end of the large batch, or one that only looks at the exit summary of a server that was killed, will not find it.
- With verify, before that line: `prefill fill check: slots=S tensors checked=C mismatches=M state errors=E`.
- At a clean exit (the context is destroyed), a total, which includes the fill of the last graph: `prefill fill: N experts in L layer fills (D plans dropped, U slots written but unpublished), X MiB copied on the device`, and with verify `, K published slots checked, no mismatch` (followed by `(the slots written but unpublished are not checked)` when U is above 0), or `, CHECK FAILED`, or `, CHECK INCOMPLETE: ...` if a published slot was not checked. A server that is killed prints no exit summary.

`U`, slots written but unpublished: a plan that is given up after at least one of its tensors was copied has written experts into empty slots that were never put in the slot map. Nothing refers to those slots, so they cannot be read and cost only the copy; they are counted, and they are not checked by the verify mode, which is why the summary says "published slots".

## Replace mode (`LLAMA_MOE_CACHE_PREFILL_FILL=2`, opt-in, target not met)

A cache that was filled from a seed file ([moe-cache-seed.md](moe-cache-seed.md)) has no empty slots, so the fill of `=1` can take nothing and the first generated tokens miss the experts that the prompt made hot. With `=2`, the experts that the plan wants and that get no empty slot replace **seeded** experts of the same layer that the plan does not want and that nothing has used since the seed, the least valuable first. A seeded expert that a large batch copied from the device cache since the seed counts as used (those copies do not move the use counters, so the cache records them separately in this mode). The replaced experts leave the lookup when the plan is made, before any copy, so a plan that is given up leaves empty slots only.

- Without a seed file, and after a cache resize, `=2` behaves exactly as `=1`. The bookkeeping that tells seeded experts apart is allocated only for `=2`, and before the seed is applied (an allocation failure means the seed is not applied).
- Measured on the reference setup with a seed file (RX 6800 XT, `v0.4.0-alpha.1`, n=3): the first request decoded at 23.5 tokens/s with the seed against 26.9 without, which is what `=2` was made to close. With `=2` on `v0.5.0-alpha.1` (n=2, same executable) the first request decoded at 24.0 tokens/s against 23.34 with `=1` (+2.8 %, below the 5 % margin) and 26.7 for the unseeded request; the target (within 3 % of the unseeded speed) was not met, and 1408 seeded experts were replaced with 0 byte mismatches. See [v0.5-qualification.md](v0.5-qualification.md).
- It is correct (bytes, slot map) but not recommended: leave it off unless you measure a gain on your own model and cache size.

## Memory cost

No extra memory: the experts are copied inside the cache that already exists, from a buffer the batch already holds. The cost is device time and bandwidth: up to the whole cache is copied on the device once per prompt (the size of the cache, device to device), and the fill is issued on the same stream as the batch. The time is about 10 ms to issue the copies for a 2048- or 7000-token prompt on the reference setup; the prompt itself got faster, because the later batches of a long prompt hit the filled slots (7000 tokens 325 -> 411 tokens/s).

## Correctness

The fill moves bytes that the batch already uploaded; it does not decide which expert the model uses.

- **Same bytes.** A filled slot holds the bytes of one expert tensor of one layer copied from the device copy of that tensor, which the callback has just uploaded. The scale rows of a model with per-expert scales are written to the same slots from the host copy, as a normal fill does.
- **Bound to the ids it was planned from, compared exactly.** The plan for a layer is made at its first tensor from the selected expert ids, and keeps a copy of them (token by token). A later tensor of the layer is filled only if it has the same number of experts used and of tokens and **every** selected expert id is equal to the planned one (compared through the tensor's own strides). There is no hash, so no collision case. If they differ, or a tensor is seen twice, the layer is given up before any copy of that callback: no more copies for it, nothing published, and it is counted as a dropped plan.
- **Empty slots only.** A plan never overwrites a slot that holds an expert. A plan that is given up leaves bytes only in slots that no lookup structure refers to; those slots are counted as "written but unpublished" (see the log lines).
- **Ordering.** The copies are issued after the uploads of the batch, on the same stream. The next graph follows them, and the device copy is overwritten only by later splits, which are also ordered after the fill.
- **Visible only when complete.** The slot map and the statistics are updated after the last tensor of the layer, after checking again that every slot is still empty and no planned expert became resident.
- **Verify mode** checks the result bytewise (see above). It checks the slots that were published; it does not check the slots that a given-up plan wrote (they are not published, and are reported as "written but unpublished").

The output of the model is therefore expected to be **byte-identical** with and without the fill, for greedy sampling; only which experts are resident, and hence the speed of the first generated tokens, changes.

## Limitations

- The ranking is a prior: equal shares per layer and recency from the last tokens. Experts that are filled start with the use count of a freshly filled expert, so they are the first to be evicted if generation does not use them. `LLAMA_MOE_CACHE_PREFILL_SHARE` lowers the amount.
- A prompt of several large batches is warmed from its first batch (empty slots only).
- With a cache that is already full or nearly full the fill does nothing or little.
- Not combinable with `--moe-cache-cpu-share` or `LLAMA_MOE_CACHE_TRACE` (off).
- A layer is given up (and counted) when a tensor selects other experts than the plan, a tensor repeats, the plan is no longer valid when it is committed, or the graph or the layer ends before the last tensor of the plan. A plan that is dropped before its first copy costs nothing; one that is dropped later leaves written but unpublished slots, which hold no usable expert until they are filled again.
- The last layer of a large batch (and a layer group that is a single layer) is not filled: its selected experts are cut to the output rows. A large batch whose layer falls back to the original weights because of the group capacity is not filled either. The layer stays cold; nothing else changes.
- The layer budget counts the experts that are already resident even if the batch does not want them, so the fill can write somewhat fewer experts than the share allows (a constant deficit of about 13 experts per layer was seen when the cache had been used by an earlier warm-up). That is conservative, not wrong.
- Only the cache group of one device has been exercised. A cache split over several devices plans per group and per device; that is not tested.
- The effect on the first generated tokens is on the reference setup (RX 6800 XT, HIP 6.4 on Windows, Qwen4-35B-A3B UD-Q4_K_XL with `--cpu-moe`, direct I/O from an NVMe SSD, `-ub 2048`, fresh server, first request, median of 3, 8622 MiB cache) 32.6 -> 40.6 tokens/s after a 300-token prompt, 22.4 -> 25.8 after 2048 and 24.9 -> 27.9 after 7000. With a smaller cache the gain is smaller: the first request cannot be faster than a warm cache of the same size, and for this model a warm cache of 8000 MiB decodes a 2048-token prompt at 23.6 tokens/s. Whether a long prompt really leaves the cache mostly empty on a given model depends on the server's batching; check the `ubatch <= 8` hit rate in the exit log.
- Hardware qualification: with `LLAMA_MOE_CACHE_PREFILL_FILL_VERIFY=1` on 300-, 2048- and 7000-token prompts, 3286 to 3363 slots and about 10,000 tensors per prompt were compared with the host bytes, 0 mismatches, 0 plans dropped; the output text was byte-identical to the fill off in every run.

## How to test it

Fresh server for every arm, one request, then stop the server (the exit log prints the cache statistics).

1. Baseline: no `LLAMA_MOE_CACHE_PREFILL_*` variable. Prompt of about 2000 tokens, greedy (`temperature` 0, fixed `seed`), no prompt cache, a few hundred generated tokens. Record the text and the cache statistics in the exit log.
2. Fill: `LLAMA_MOE_CACHE_PREFILL_FILL=1`, same request. Check the start line and one `prefill fill:` line per graph that filled (printed at the start of the next graph, see the log lines), with 0 dropped plans and 0 slots written but unpublished for a model of the usual shape. The text must be byte-identical to the baseline.
3. Verify: add `LLAMA_MOE_CACHE_PREFILL_FILL_VERIFY=1`. Expect `mismatches=0 state errors=0` after each fill, and at a clean exit `K published slots checked, no mismatch` (stop the server cleanly; a killed server prints no summary). A `LLAMA_MOE_CACHE_PREFILL_FILL` value of `0`, `2` or `-1` must behave as off: no start line, no `prefill fill:` line.
4. Prompt lengths: repeat with a short prompt (about 300 tokens) and a long one (several large batches).
5. `LLAMA_MOE_CACHE_PREFILL_SHARE=50` and `75`, and `LLAMA_MOE_CACHE_PREFILL_LAST=32` and `512`, if the first result is positive.
6. With `--moe-cache-cpu-share` set, the start must log that the fill is off and no `prefill fill:` line may appear.
7. Compare the speed of the first generated tokens and the `ubatch <= 8` hit rate in the exit log with the baseline; compare the prompt time too (the fill adds device time to the prompt).
