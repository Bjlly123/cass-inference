# Upload stream: copying the read-ahead experts to the device during the compute

Status: **experimental, off by default, not recommended.** Off unless `LLAMA_MOE_UPLOAD_STREAM=1` is set, and only effective together with the large-batch read-ahead ([prefill-readahead.md](prefill-readahead.md)). Needs a device with events and a second stream on the same device (HIP and CUDA have them). Measured on one machine: a modest prefill gain (+2.8 % on a fresh server, +0.7 to +1.8 % with a warm cache), decode 3-5.3 % slower at equal memory, slower cancellation of a long prompt; it did not meet its targets (30 % less exposed transfer time, 15 % faster 2048-token prefill). It is not a general performance improvement. With `LLAMA_MEM_BUDGET_MIB` set to a positive value the server refuses to start ([unified-memory.md](unified-memory.md)).

## What it is for

The read-ahead moves the SSD reads of the next expert tensors into the compute window of the current one. The host-to-device copy of an expert tensor still happens after the device has finished the previous tensor: the scheduler gives each host-weight matrix multiply its own device copy, the memory of that copy is reused by the next one, and the scheduler waits for the device before it calls the copy callback. So the device is idle while the callback issues the copies and waits for them, and no copy over the bus overlaps a compute. On the reference setup (a 2044-token batch, 40 layers) that was about 1 s per batch of copies serialized with about 2.8 s of compute.

The upload stream moves the copy over the bus into the compute window too:

- A second backend instance on the device (a second stream) belongs to an **uploader thread**. As the read-ahead reads of the next tensors complete, the uploader copies their experts from the pinned staging memory into a bounded **transit buffer on the device**, in segments of 4 MiB, while the device computes the current tensor. The uploader works in the order of the copies: the tensor with the lowest position first.
- The copy callback of the next tensor copies the experts that are in the transit buffer into the device copy **on the device** (device to device, a few milliseconds for a whole tensor), on the stream of the compute, after an event wait. Everything that is not in the transit buffer (not uploaded yet, no slot, a failed read) takes the path it took without the variable: the read-ahead staging memory, then the direct I/O reader, then the mapping.

Only data movement changes. The bytes in the device copy are the bytes of the model file at the same offsets, whichever path they came by.

## Why a thread, and why a transit buffer

The host thread that calls the copy callbacks is blocked in the scheduler's wait for the device while the device computes, so only another thread can issue copies during the compute. The transit buffer is needed because the device copy of the next tensor shares its memory with the one that the running compute reads; the transit buffer is separate memory.

## Microbenchmark (the gate for this design)

`tests/test-upload-overlap.cpp` times, on one device, a host-to-device copy on a second backend instance against a compute on the first (a chain of large F16 or Q4_K matrix multiplies of 18 to 31 ms), with event-based completion. On an RX 6800 XT (PCIe 4.0 x16, HIP 6.4, Windows), pinned source memory:

| copy | compute | alone (copy, compute) | both, two streams | both, same backend |
|---|---|---|---|---|
| 128 MiB | Q4_K, 31 ms | 5.1 ms, 31.1 ms | 31.4 ms (overlap 0.94) | 36.1 ms (0.04) |
| 256 MiB | Q4_K, 31 ms | 9.7 ms, 31.2 ms | 31.3 ms (0.99) | 41.0 ms (-0.02) |
| 256 MiB | F16, 19 ms | 9.6 ms, 19.1 ms | 18.4 ms (1.07) | 28.9 ms (-0.03) |

(overlap = (t_copy + t_compute - t_both)/min(t_copy, t_compute); 1 means the shorter one is hidden completely.) The pinned copy runs at about 25 GB/s and is fully hidden by a compute on another stream; on the same backend instance it is serialized. A copy from pageable memory is not hidden at all (overlap 0.0 to 0.3) and runs at about 13 to 15 GB/s: **the staging memory must be pinned**, which it is. Waiting for the copy's event on the compute stream and then copying 256 MiB device to device takes 1.4 ms on top of the compute. Issuing the copy from another thread while the first thread is blocked in the synchronization of the compute stream (what the uploader does) hides it as well: with a 35 ms Q4_K compute, 128 and 256 MiB copies in one piece or in 2 MiB pieces overlap by 0.98.

## Variables

All are read when the context is created. The default is off.

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_UPLOAD_STREAM` | off | `1` turns the upload stream on. Needs `LLAMA_MOE_PREFILL_READAHEAD=1` or `=2`, direct I/O and one device; otherwise a warning is logged and nothing changes. |
| `LLAMA_MOE_UPLOAD_TRANSIT_MIB` | two read-ahead jobs, at most 512 | The size of the transit buffer on the device, in MiB, in slots of 4 MiB. Fewer than two slots (below 8 MiB) means no upload stream. A buffer smaller than one tensor serves a part of each tensor and the rest takes the old path. |

At load the log says `setup_prefill_env: upload stream: transit buffer of N slots of 4 MiB = X MiB of device memory`. If the buffer or its stream cannot be had, `no upload stream` is logged and the run is the same as with the read-ahead alone.

## Memory cost

The transit buffer is **device memory**, allocated once at load and held for the life of the context (and reported by `memory_breakdown()`). With the default it is about two expert tensors (about 420 MiB for the reference model: two tensors of about 210 MiB). It comes out of the same device memory as the expert cache: for an equal-memory comparison, lower `--moe-cache-mib` by the logged size. The staging memory is the pinned memory of the read-ahead and is unchanged. The memory measuring pass of the context (the one that allocates no memory) does not create the read-ahead, so it does not include the transit buffer or the staging memory.

## State of a transit slot

```
free ---(uploader takes it, once the reads of the segment are done)---> uploading
uploading ---(copy from the staging memory issued, event ev_up recorded)---> ready
ready ---(the copy callback copies it out after waiting for ev_up on the compute stream)---> served
served ---(the stream of the uploads waits for ev_cons, recorded after the copy out; then the uploader takes it again)---> uploading
ready ---(its job is released without having served it: the bytes were never visible)---> free   [counted as wasted]
```

The protocol relies on one property of the device runtime: **an event wait follows the record of the event that was current when the wait was issued** (CUDA semantics), because the event of a slot is recorded again each time the slot is reused, while a wait on the older record may still be pending on the other stream; and every record and wait on one event goes through one in-order stream (`ev_up` is recorded on the upload stream only, `ev_cons` on the compute stream only), and a wait is always issued after the record it must follow. This was measured on the reference setup (HIP 6.4, Windows): `tests/test-upload-overlap --rerecord` issues a wait on an event whose record is done, then records the event again behind 8 long uploads; the waiting stream was released after the compute (33.6 ms) while the second record completed at 77 to 92 ms. If a runtime did not have this property, the symptom would be a copy out that runs before its upload completed; run the verify arm (below) on any new runtime.

A segment is identified by its job (the expert tensor), its run of experts and its offset in the run; the copy out copies only the bytes of the range that the callback asked for, so experts that the batch did not select (level 2 reads the next layer before its selection is known) are never copied into the device copy. A staging arena is not reused before the uploads from it are done: its job waits for the event of every slot it uploaded, and for the uploader's segments in flight. Shutdown, a copy that ends by an exception, switching direct I/O off and a failed read all end with every upload into the transit buffer or from the staging memory synchronized before the memory is freed.

## Counters

The prefill profile line gets `| transit: served X MiB, uploaded Y MiB, wasted Z MiB, wait N ms` when the upload stream is on, and the cumulative statistics (`GET /moe-cache`, [telemetry.md](telemetry.md)) get `transit_bytes`, `transit_uploaded_bytes`, `transit_wasted_bytes` and `us_transit_wait`. Served bytes are not counted again as staged or direct bytes (as for the other sources they include the up to 512 bytes of padding that a run of experts copies after its last expert, which are file bytes that the compute may read but ignores); `uploaded = served + wasted` once the jobs are released. A share of served bytes near zero while uploads happen means the uploader is not ahead of the copies (the reads are late or the transit is too small).

## Verification

`LLAMA_MOE_PREFILL_READAHEAD_VERIFY=1` also reads back every range that was copied out of the transit buffer and compares it with the mapping (slow: for correctness runs). On a difference the range is uploaded from the mapping, the file is marked bad and no longer staged, and an error naming "transit bytes" is logged; the count is in the `read-ahead verify` line at shutdown.

## Measured result (experimental)

On the reference setup (RX 6800 XT, HIP 6.4, Windows, Qwen4-35B-A3B UD-Q4_K_XL with `--cpu-moe`, configuration G, `LLAMA_MOE_PREFILL_READAHEAD=2`), at **equal total memory** (the expert cache made 416 MiB smaller to pay for the transit buffer), fresh server, first request, three runs per arm in counterbalanced order, generated text identical:

| | without | with the upload stream |
|---|---|---|
| prefill, 2048-token prompt | 428 t/s | 440 t/s (+2.8 %) |
| prefill, 7000-token prompt | 499 t/s | 503 t/s |
| decode after a 300-token prompt | 36.6 t/s | 35.5 t/s (the cache is 416 MiB smaller) |

Prefill profile of the 2048-token prompt: the time between the copy callbacks (device compute plus what the scheduler waits for) fell from 3211 ms to 2383 ms, so the host-to-device copy is hidden behind the compute as designed (the callback's wait for the uploader was 0.4 ms); but the wait for the read-ahead reads rose from 985 ms to 1660 ms: with the copies hidden, the SSD (about 16.5 GB read for one 2048-token prefill on a fresh server, whose expert cache is still empty) is the bound. The gain is therefore small on this setup, and the feature stays experimental and off by default. It needs direct I/O and the read-ahead; without them there is no transit.

With a warm expert cache (later requests on the same server: the cache serves about 8.5 GB of a 2048-token batch and the SSD reads 9.0-9.7 GB), at equal total memory, three runs per arm in counterbalanced order, output identical: prefill of a 2048-token prompt 667.5 -> 677.8 t/s (+1.5 %), 7000-token prompt 577.4 -> 581.3 (+0.7 %), decode 4.5-5.3 % slower. The compute and the exposed upload are then the larger part of a batch again, but the stream still gains less than 2 %.

## Limitations

- Only the direct I/O path with the read-ahead is covered, on one device.
- The transit buffer holds what the reads have finished and the uploader has copied: if the SSD is slower than the compute, the uploads of a tensor are as late as its reads, and the callback finds the segment missing and takes the old path.
- Level 2 uploads speculative segments of the next layer (about 10 % are never used, they count as wasted and cost bus bandwidth, which the compute does not need).
- Measured on one machine only (the tables above). The cancellation of a long prompt is slower with the stream on (the next request answered after 2.2-3.5 s instead of 0.2-2.3 s).
