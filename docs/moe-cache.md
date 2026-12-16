# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |

With the CUDA backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. This is used without a CPU share and not with mmap'd experts, also when they are pinned in place; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

### Large batches: profile and read-ahead

A large batch (prompt processing) copies the experts of each expert tensor after the device has finished the previous one: the device waits while the host reads and uploads the experts, then the host waits while the device computes. Two variables, both off by default, measure and shorten that:

- `LLAMA_MOE_PREFILL_PROFILE=1` logs one line per large batch (`moe prefill profile: ...`): the time between the copies (device compute plus the wait for it), the time to read back the selected experts, to issue the copies, and in the direct I/O reader waiting for the disk (`ssd wait`) and for the staging slots, the share of the experts that the batch selects, and the bytes copied from the cache, read with direct I/O, uploaded from the mapping and from the read-ahead.
- `LLAMA_MOE_PREFILL_READAHEAD=1` reads the experts of the other expert tensors of the layer into pinned memory while the device computes the current one, so that their uploads come from RAM. `=2` also reads the first tensor of the next layer (all its experts that are not in the cache, before the batch has selected them). It needs direct I/O and one device, applies to batches of at least 64 tokens (256 for the next layer), and does not change what is uploaded: an upload is served from the read-ahead only if its bytes are in an extent that was read from the same place of the model file, and is read as before otherwise.
- `LLAMA_MOE_PREFILL_READAHEAD_MIB=N` is the pinned memory of the read-ahead (default 1024, 4 buffers of one expert tensor at most, at least 2 needed).
- `LLAMA_MOE_PREFILL_READAHEAD_VERIFY=1` compares every staged upload with the mapping before it is issued (for tests: it reads the whole mapping); the result line is printed when the context is destroyed, so only on a clean shutdown.
- `LLAMA_MOE_UPLOAD_STREAM=1` (with the read-ahead) uploads the read experts of the next tensors to a transit buffer on the device from a second stream while the device computes the current tensor, so that the copy of the next tensor copies them on the device instead of over the bus. `LLAMA_MOE_UPLOAD_TRANSIT_MIB=N` is the size of that device buffer (default two expert tensors, at most 512). See [cie/upload-stream.md](cie/upload-stream.md).

## Filling the cache after a long prompt

A batch of more than 32 tokens (prompt processing) uploads the experts it uses and reads the cache, but never puts them in it, so that the experts used in generation stay. After a long prompt the cache holds only what the last few tokens of the prompt looked up, and the first tokens of the generation miss often.

`LLAMA_MOE_CACHE_PREFILL_FILL=1` (default: off; only the value 1 turns it on, `0`, `2` and negative values are off) puts the most used experts of each layer of a large batch into the empty slots of the cache, by copying them on the device from the copy the batch already has, so the generation starts with a warm cache. The experts of the last `LLAMA_MOE_CACHE_PREFILL_LAST` tokens of the batch (default 128) rank first, then the uses in the batch. A layer fills up to its share of the slots (the slots of its group divided by the layers of the group, `LLAMA_MOE_CACHE_PREFILL_SHARE` sets the percentage, default 100), and never evicts a slot that holds an expert. With a prompt of several large batches, the first batch fills the share, so the cache is warmed from the first batch. The fill is off with `--moe-cache-cpu-share` and for batches of up to 32 tokens.

`LLAMA_MOE_CACHE_PREFILL_FILL_VERIFY=1` compares the bytes of every filled slot on the device with the host experts before the next graph (and at exit for the last one), and logs the number of mismatches and of slots written and checked (slots that a given-up plan wrote but never published are counted separately and not checked). The line of a fill is printed at the start of the next graph, not by the batch that filled. The fill is a copy of the bytes: the output does not change.

## Picking the arguments

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.
