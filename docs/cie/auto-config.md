# Automatic memory configuration and elastic control (`tools/cie/cie.ps1`)

Status: **experimental**, Windows only (Windows PowerShell 5.1, no admin rights, nothing to install). Written against the runtime resize in [moe-cache-resize.md](moe-cache-resize.md). The logic is covered by tests that use a mock server (no GPU); at the time of writing it has **not** been run against a real GPU build. Treat the first runs as experiments and read the explanation it prints.

## What problem it solves

With `--cpu-moe` the expert weights stay in host memory and a GPU **expert cache** (`--moe-cache-mib`) holds the hot ones. A bigger cache is faster, but the GPU memory a server really uses is more than the cache: non-expert weights, KV cache, compute buffers (also for a speculative draft context), backend and driver overhead, and transient peaks. A formula that adds these up in advance has been too optimistic by about 1 to 2 GiB in our own attempts. So this tool does not estimate. It **measures, then resizes**:

1. start the server with a small cache (default 1024 MiB), the control endpoint on, a random per-launch token and a ceiling derived from the budget;
2. run a warm-up that exercises the peak, and **sample** the server process's dedicated GPU memory while it runs;
3. grow the cache by `(budget - sampled peak - margin) * 0.9` with `POST /moe-cache`, warm up again, measure again;
4. shrink if the new measurement is over budget; repeat until the measurement is inside the budget and the remaining headroom is smaller than the minimum growth step.

It then prints what it measured and why it chose the cache size it did.

## The budget is a sampled target, not an enforced limit

- The figure compared to `-VramBudgetMiB` is the **dedicated GPU memory of the server process (and its child processes) on one adapter**, read from the Windows counter `\GPU Process Memory(pid_<pid>_*)\Dedicated Usage`. It is labelled SAMPLED everywhere.
- It is a lower bound of the true peak: the counter is read every 250 ms during the warm-up, so a transient shorter than that is invisible. The safety margin (`-MarginMiB`, default 768) is the allowance for that, for a longer prompt than the warm-up one, and for memory the counter does not show. It is not a guarantee.
- Nothing stops the process from using more later (a longer context in use, another slot, the driver). The tool does not cap the server; it only chooses the cache size. The launch ceiling `--moe-cache-max-mib` (default `budget - margin`) caps what the endpoint may be told to grow to, nothing else.
- Other processes' memory is never assumed to be reclaimable and the tool never touches other processes. It only stops the process tree that it started itself.
- **Mapping a device to an adapter.** Windows does not tell which counter LUID belongs to `ROCm0`, `ROCm1`, etc. The tool passes `-dev <name>` to the server (from `-Device`, or the `-dev` in `-ServerArgs`) and measures the adapter where the started process then holds the most dedicated memory (or `-AdapterLuid` if given); a few hundred MiB that the process may hold on another adapter are ignored. With exactly one GPU in use this is unambiguous; that is why several GPUs are refused.
- The adapter is the LUID where the server holds the most memory (or `-AdapterLuid`). Windows does not expose which LUID is `ROCm0` or `ROCm1`, so on a machine with several GPUs check the adapter it reports (`doctor` lists every adapter with its LUID and current use).

## Commands

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools\cie\cie.ps1 doctor [-Model model.gguf] [-Server llama-server.exe]
powershell -NoProfile -ExecutionPolicy Bypass -File tools\cie\cie.ps1 run -Model model.gguf -VramBudgetMiB 12288 -Auto [-Elastic] [-DryRun] [-Device ROCm1] [-UBatch 2048] [-Mtp] [-ServerArgs "raw args"]
```

Always try `-DryRun` first: it prints the exact server command line, the ceiling and the plan, and starts nothing.

### `doctor`

Prints each GPU (name, LUID, dedicated VRAM from the DirectX registry key, memory in use now), CPU cores, RAM, the HIP runtime and the model size. For the DLL check it reads the import tables (PE headers, no extra tools) of every `.dll`/`.exe` in the server directory, then the imports of `hipblas.dll`/`amdhip64*.dll`, and looks for each in the server directory, System32, `%HIP_PATH%\bin`, `C:\Program Files\AMD\ROCm\*\bin` and `PATH`. A HIP build normally needs `hipblas.dll`, `rocblas.dll` (plus the `rocblas\library` kernel directory) and `amdhip64_*.dll`. If one is missing it says so and what to do (install the AMD HIP SDK, then open a new shell). A `llama-server` that exits at start with code `0xC0000135` means a DLL such as `hipblas.dll` is not on `PATH`. `run` prepends the HIP SDK `bin` directory to `PATH` for the child process only. Exit code 1 if a problem was found.

### `run`

| Parameter | Meaning |
|---|---|
| `-Model`, `-VramBudgetMiB` | required |
| `-Auto` | the closed loop above. Without it, give a fixed `-CacheMiB`; the tool still warms up once and says whether the sample is over budget |
| `-Elastic` | after auto-sizing, run the controller until Ctrl+C or the stop file |
| `-Context` (8192), `-Parallel` (1), `-UBatch` (server default 512), `-Device`, `-Mtp` | the first-class server options. `-Mtp` adds `--spec-type draft-mtp --spec-draft-n-max 1`. `-Parallel 1` is pinned because the server default is 4 slots sharing one unified KV |
| `-ServerArgs "..."` | any other llama-server arguments, as one string (PowerShell 5.1 has no `--` separator). `-c`, `-np`, `-ub`, `-dev`, `--spec-type` there replace the first-class ones. `--port`, `--host`, `-m`, `--cpu-moe`, `--moe-cache-*`, `--endpoint-moe-cache` are refused: the tool owns them. Partial parameter names such as `-c` are ambiguous in PowerShell, so use `-ServerArgs "-c 8192"` |
| `-InitialCacheMiB` (1024), `-CacheMaxMiB` (budget - margin), `-MarginMiB` (768), `-MinGrowMiB` (128), `-MaxIterations` (6), `-WarmupDecode` (48) | auto-sizing |
| `-Port` (8080), `-Server`, `-LogDir`, `-StartTimeoutSec` (900), `-AdapterLuid` | plumbing. `-Server` defaults to `$env:CIE_SERVER`, then `build-hip\bin\llama-server.exe`, then `PATH` |
| `-HostWsCapGiB N` (off), `-CacheRamMiB N` (not passed) | host-memory options, see [Host memory options](#host-memory-options) |
| `-Detach`, `-OnExit stop\|leave`, `-StopFile` | what happens at the end: stop the server (default), or leave it running and write the token to `<LogDir>\token.txt` |

The server is started with `--cpu-moe --moe-cache-mib <initial> --moe-cache-max-mib <ceiling> --endpoint-moe-cache --host 127.0.0.1 --no-webui -ngl 99`. The token is a random 48-hex-character value that is put in the child's environment (`LLAMA_MOE_CACHE_TOKEN`) and sent as `X-Moe-Cache-Token`; it never appears on a command line. The server is started through `cmd.exe /c` with its output redirected to `<LogDir>\server.out.log` and `server.err.log` (so a detached server does not keep a caller's output pipe open); the processes that the tool stops are the ones it started and their descendants, matched by PID and start time. The tool refuses to start if the port is already in use (otherwise it would measure a different server).

### Stopping

Every stop path (end of `-MaxRunSec`, Ctrl+C, the stop file, an error, an infeasible budget) kills only the processes this script started (the `cmd.exe` launcher and the server below it, held as process objects so that a reused PID can not be hit) and then **waits for them to exit**: up to 30 s, then it kills the same PID again and waits again. It then waits up to 15 s until the GPU counters no longer list those PIDs, because the driver frees the VRAM shortly after the exit. The log says how long each exit took (`server pid N exited (code C) X s after the stop request`) and a `stop` line is added to `decisions.jsonl`. The script therefore does not return while the server is still alive, so the next job on the GPU does not find the card busy. With `-OnExit leave` or `-Detach` nothing is stopped.

### Host memory options

Both are optional and off by default. They address host (CPU) memory growth with `--moe-cache-cpu-share` and the prompt cache; the figures below are single runs on one machine (HIP build, one 35B-A3B MoE model, `--moe-cache-cpu-share 1.0`, 25 distinct 2048-token requests, `-np 1`), not guarantees.

- **`-HostWsCapGiB N`** (Windows). Right after the server starts, a hard working-set maximum of N GiB (minimum 256 MiB) is applied to the server process with `SetProcessWorkingSetSizeEx` and `QUOTA_LIMITS_HARDWS_MAX_ENABLE` (through `Add-Type` P/Invoke; no admin rights needed for a process of the same user). The result or the failure is logged and a failure does not stop the run. This is an OS limit on **resident pages** (the working set), not a commit limit: it bounds how much physical RAM the process keeps, and mapped expert pages that are over the cap are refaulted from the file cache when needed. In the measurement, with the cap at 16 GiB the working set stayed at 16.0 GiB over the 25 requests, the growth of private commit was 0.01 GiB, and decode ran at 27.0 tokens/s against 26.5 uncapped. The cap is set once, on the process that exists at that time (and re-checked after the server is healthy); it is not a bound on VRAM and it is not enforced by this tool: the OS enforces it, and a cap smaller than what the model needs makes the server page heavily.
- **`-CacheRamMiB N`** is passed to the server as `--cache-ram N` (the server's prompt cache in host RAM; its default is 8192 MiB, and without this option nothing is passed). Measured private commit growth per distinct request: +0.22 GiB with the default 8 GiB prompt cache; +0.04 GiB with `--cache-ram 0` uncapped; +0.001 GiB with `--cache-ram 0` and the working-set cap. The cost of 0 is that no prompt is reused across requests. Do not also pass `--cache-ram` in `-ServerArgs`.

### The warm-up

Each warm-up sends `-Parallel` requests of a prompt of `ubatch + 64` tokens (counted with `POST /tokenize`), `cache_prompt: false` (so the prompt is really processed again every time) and `-WarmupDecode` generated tokens, using whatever speculative settings the server was started with. It checks that the server really evaluated at least one full ubatch and warns if it did not (for example because `-Context` is too small). The sampled figure is the maximum over the run plus one reading right after.

### Exit codes of `run`

0 success, 1 a usage or configuration error (a message is printed), 2 refused or infeasible (several GPUs without `-Device`, a budget that cannot hold the model, a failed auto-size), 3 an internal or runtime error (the server did not start, or the measurement is not plausible). In every non-zero case after the server was started, the process it started is stopped and waited for.

### Failure handling

- **Implausible measurement.** The fixed cost is the sampled dedicated-memory peak minus the expert cache that the server holds **on the GPU**: the sum of the per-device `cache_bytes` of `GET /moe-cache`, not its `cache_mib` total (that total also counts staging and host buffers, which are not in dedicated GPU memory). If the result is negative, or larger than the whole adapter, the sampled counter does not describe this server, and the tool prints `INTERNAL ERROR`, stops the server and exits with 3 instead of continuing (fail closed). If the server reports no per-device GPU cache bytes at all, the run stops with exit 3 too (the aggregate `cache_mib` is never used instead). A negative value means the cache does not appear resident in dedicated GPU memory: for example it, or part of it, spilled to shared memory under memory pressure, or the counter is of another adapter. The remedy is to free VRAM or use a smaller `-VramBudgetMiB` (a smaller cache) and run again. A value above the adapter points to the wrong adapter or to a server on several GPUs. A fixed cost above the budget but within the card is not an error: it is an infeasible budget (exit 2).

- The server exits during start: the exit code and the last log lines are printed; `0xC0000135` gets the HIP hint, a log that mentions an allocation failure gets an out-of-memory hint.
- Infeasible budget: when the measurement is over budget the cache is resized to 0 and measured again. If it still does not fit, the tool prints `INFEASIBLE` with the measured fixed cost, stops the process tree **it started** (never anything else) and exits with code 2. Lower `-Context` or `-UBatch`, drop `-Mtp`, or raise the budget.
- A grow that the engine fails (the context keeps the previous size, see the resize document): the failed size is treated as too big, the working ceiling is lowered halfway and the loop continues.
- After any HTTP error the cache state is read again with `GET /moe-cache`; a resize can be applied even when its answer was lost.

## `-Elastic`

A controller loop that follows free VRAM on the adapter, using only the server's own cache. It exists because the cache can be resized while the server is generating: the resize runs between two decode steps, so requests in flight continue.

**Prior art.** Strata (MIT licensed, third party) has a VRAM-pressure guard in one of its engines that polls the GPU every 500 ms, takes the smallest headroom of several sources, uses a low/target/high hysteresis (192/352/512 MiB), waits a dwell before giving memory back and stays quiet for a period after pressure, with a cap on reclaims. The elastic expert cache in its main engine (`--vram-elastic`) is CUDA-only in the version we read. This controller follows the same general shape (poll, pessimistic headroom, hysteresis, dwell, quiet period, cap) but is our own code with our own numbers, and it works on HIP with live slots.

**Headroom sources.** `free = adapter dedicated total - max(adapter counter, sum of all process counters)`. Both come from WDDM performance counters (`\GPU Adapter Memory(luid)\Dedicated Usage` and the sum of `\GPU Process Memory(pid_*_luid)\Dedicated Usage` on that LUID), read together with one `ReadCategory` call each, so a poll costs about 20 ms after the first. The larger usage (the smaller headroom) wins, and both are logged. The two figures can differ by hundreds of MiB (the process sum can count memory the adapter counter does not); the controller deliberately takes the pessimistic one. Strata's guard also reads the driver's free-memory query and DXGI `QueryVideoMemoryInfo`. They are not used here: the first needs a GPU context in the controller's own process, and the second reports a budget and the usage of the calling process only, which is not the allocator in our case (the controller is a separate process from the server) and would need COM interop in PowerShell 5.1. Adding them would only lower the measured headroom further. The adapter total comes from the DirectX registry key, not from a live query.

- **Shrink** when `free < -LowWaterMiB`: by `deficit + -ShrinkPadMiB` (256), at most `-MaxStepMiB` (2048), not more often than `-ShrinkIntervalSec` (5 s). If the cache is already 0 it only logs that nothing is left to release: other processes' memory is not ours to reclaim. Shrinks are never blocked by the grow cap.
- **Ceiling.** The controller may only give back what it took: its ceiling is the cache that auto-sizing just measured (or the launch size without `-Auto`), never the larger launch ceiling. Otherwise it would grow into the margin as soon as free VRAM was plentiful.
- **A failed poll** (a counter read or an HTTP error) is logged and retried; after 30 failures in a row the loop ends and leaves the server as it is.
- **Grow** only after `free >= -HighWaterMiB` has held continuously for `-DwellSec`, not more often than `-MinIntervalSec`, and at most `-MaxGrowsPerHour` (20) times per rolling hour. The step is `min(max step, free - high-water, ceiling - current, budget - margin - own usage)`, so the grow itself leaves free at the high-water mark, still above the low-water mark (hysteresis band), and never passes the launch ceiling or the budget. A step smaller than `-ElasticMinGrowMiB` (256) is skipped. Free dropping under high-water restarts the dwell, which is also the quiet period after pressure.
- Every poll and every resize is appended as a JSON line to `<LogDir>\decisions.jsonl` (`event`, `action`, `reason`, `free_mib`, `adapter_used_mib`, `adapter_counter_mib`, `process_sum_mib`, `own_mib`, `other_mib`, `cache_requested_mib`, `target_mib`, the HTTP result of a resize). The auto-sizing iterations are logged there too.
- It stops on Ctrl+C, when the stop file (default `<LogDir>\stop`) appears, when the server exits, or after `-MaxRunSec`. It then stops the server unless `-OnExit leave` was given; the controller itself never kills anything else.

### Defaults for a 16 GiB card, and why (all are parameters)

| Parameter | Default | Reason |
|---|---|---|
| `-PollSec` | 1 | A poll is cheap (about 20 ms). One second is below the time a desktop application needs to allocate a few GiB, and a resize itself takes a few hundred ms, so polling faster than that would not act faster |
| `-LowWaterMiB` | 1024 | About 6 % of the card. The controller reacts one poll plus one rebuild late, so the low-water mark must cover an allocation burst of that length plus the driver's own slack. The number is a judgment, not a measurement; tune it for the workloads that share the card |
| `-HighWaterMiB` | 3072 | A band of 2 GiB above the low-water mark. A grow stops at high-water, so one grow step (at most 2 GiB) can not drive free below low-water |
| `-ShrinkPadMiB` | 256 | Takes the deficit plus a little extra so one shrink usually ends the pressure instead of needing a second rebuild |
| `-DwellSec` | 30 | Growing makes the cache empty again and slows decoding for a while, so growth must be sure the other workload is gone. Shorter dwells make it chase brief spikes |
| `-MinIntervalSec` / `-ShrinkIntervalSec` | 30 / 5 | Grows are rate-limited hard, shrinks (protective) only enough that one request is not repeated |
| `-MaxStepMiB` | 2048 | Bounds how long one rebuild can take and how much is released or claimed at once |
| `-MaxGrowsPerHour` | 20 | A cap against a workload that pulses forever |

## Known limits of the controller

- It can only release its own cache. If another process takes more than the cache holds, free VRAM stays low and the controller logs it each time; nothing else is touched.
- The controller reacts after the other process has allocated. If that allocation fails because our cache still held the memory, the other process sees an out-of-memory error; the low-water mark is the only protection against that, and it is not a guarantee.
- A resize rebuilds the scheduler buffers and the cache, and the cache starts empty, so decoding is slower for a while after every resize.

## Tests

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools\cie\tests\test-auto-config.ps1
```

They start `tools/cie/tests/mock-llama-server.ps1` (an `HttpListener` on 127.0.0.1 that implements `/health`, `/moe-cache` with token and ceiling, `/tokenize`, `/completion`), inject a fake VRAM reader that is a function of the mock's state, and a fake clock for the elastic loop. They cover growth to the budget, starting over budget, a cache that costs more VRAM than requested, an infeasible budget, a failed grow, 403/500 handling, adapter choice, the elastic decision table (hysteresis, dwell, rate limits, ceiling, budget) and a two-workload elastic run. The test script also starts `cie.ps1 run` as a child process against a stand-alone copy of the mock behind a `.cmd` stub (start failure, missing counters, token delivery through the environment, `-Detach`), with `CIE_TEST_FAKE_OWN_MIB` standing in for the counters (a test hook). They also check that the process is gone when `cie.ps1` returns, that the working-set cap is read back from the OS on the started process, and that `--cache-ram` reaches the server. They do not test the Windows counters (beyond reading them in `doctor`), the real server or any GPU.

## Limitations

- **One GPU per instance.** `-Auto` and `-Elastic` budget and measure exactly one GPU. Without `-Device`, llama-server splits the model and the expert cache over all of its GPUs, and one adapter's counter would not describe the process. So when `-Auto` or `-Elastic` is used without `-Device` (and without `-dev` in `-ServerArgs`) and more than one GPU is visible, the tool refuses before starting anything (exit code 2) and lists the devices; `-Device` naming several GPUs is refused too. The list comes from `llama-server --list-devices` (which initializes the GPU backend but loads no model); a `-DryRun` does not start the server and lists the Windows GPU adapters instead. A fixed-size run (no `-Auto`, no `-Elastic`) is held to the one-device rule below, but may opt in to several GPUs with `-AllDevices`. If a started server still turns out to use several GPUs (`GET /moe-cache` lists more than one GPU backend), `-Auto` and `-Elastic` stop with an internal error (exit 3, the server is stopped).

- **One visible GPU per launched server (every mode).** `cie.ps1 run` never starts `llama-server` on a machine with more than one visible GPU unless one GPU was chosen, and it then makes that GPU the **only one the server can see**: the child process gets `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` set to that physical GPU and `-dev ROCm0` (the renumbered device). Anything else a `-ServerArgs` value might name (a draft model on `-devd ROCm1`, `-ot ...=ROCm1`) then fails at server start instead of reaching another GPU. The run output (`devices: ...`) and `decisions.jsonl` (event `launch`) report the child's value. The mapping: the probe's `ROCm<N>` is index N among the visible devices, so the child value is element N of the parent's `HIP_VISIBLE_DEVICES` (or `CUDA_VISIBLE_DEVICES`) list when the parent already restricts the devices, otherwise N. A parent `ROCR_VISIBLE_DEVICES`, or differing HIP and CUDA lists, cannot be mapped and is refused.
  - *Discovery rule.* A live launch needs the answer of `llama-server --list-devices`, run directly (no `cmd.exe`, one process, output read asynchronously, 40 s timeout; on a timeout the process and anything below it is killed and waited for, and if that cannot be verified the run ends with exit 3): it must exit 0, print the `Available devices:` header and nothing but device rows after it. With `-Device`, that name must be in the list. Without `-Device`, the list must show **exactly one GPU** (BLAS, AMX, Accelerate, CPU and RPC rows are not GPUs; any other name counts as one). A header without rows, an unparsed line, a timeout or a non-zero exit refuse the launch (exit 2: "name a device with -Device"). The Windows adapter list is never used for a live launch. A `-DryRun` does not start the server: it uses the Windows adapters for its report only, says that this is not authoritative and refuses without `-Device` unless Windows lists exactly one adapter.
  - *Supported scope.* One chosen HIP (`ROCm<n>`) or CUDA (`CUDA<n>`) GPU per server, masked by `HIP_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES`. If the complete device list shows any other GPU-class device (Vulkan, SYCL, Metal, OpenCL, anything not on the non-GPU list CPU, BLAS, Accelerate, AMX, ZenDNN, OpenVINO, KleidiAI) or an RPC device, the launch is refused (exit 2): use `-AllDevices` or start `llama-server` yourself. In that mode `-ServerArgs` options that place something on a device are refused too (`-devd`, `--device-draft`, `-ot`, `--override-tensor`, `-otd`, `--override-tensor-draft`, `--rpc`, `-mmproj-device`, any option whose name contains `device` or `override-tensor`, also as `--x=y`): the `-dev` that the launcher adds is the only device option the server sees. **Limitation:** a `-ServerArgs` value equal to such an option name (for example `--alias "-devd"`) is treated as the option. A probe that exits with a Windows loader status (for example `0xC0000135`, a missing DLL) is an internal error, exit 3 ("llama-server could not start"), as is a probe that cannot be stopped or whose child processes cannot be enumerated and verified gone.
  - *No parent mask.* In isolation mode a `HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES` that is already set in the environment is refused (exit 2): unset it and choose the GPU with `-Device`; the launcher sets the mask itself, and the child mask is the probe's device index (a masked list would renumber the devices differently on Windows). *Model source only via `-Model`:* `-ServerArgs` options that name a model source (`-m`, `--model`, `-mu`, `--model-url`, `-hf`, `-hfr`, `--hf-repo`, `-hff`, `--hf-file`, `-dr`, `--docker-repo`) or turn on the server's router mode (anything starting `--models`, `--no-models`, and `--service-sock`; also as `--x=y`) are refused (exit 2), because a router's child servers take their own `HIP_*`/`CUDA_*` environment. A probe whose wait fails or whose child processes cannot be listed and verified gone is an internal error (exit 3); the descendants are listed again after the kill. Option names are compared after `_` is turned into `-` and in lower case, as the server reads them. Limitation: the probe is `llama-server --list-devices` started directly, which starts no child processes; a process started by a child after that child was killed would not be found by the second listing.
  - *-AllDevices.* The explicit opt-in for a plain run to use several GPUs (alone, or with `-Device "ROCm0,ROCm1"`): no isolation. It is refused (exit 2) with `-Auto` or `-Elastic`.
  - *-ServerArgs.* Every `-dev`/`--device` (also `-dev=X`, `--device=X`) is taken out of `-ServerArgs`; `cie.ps1` passes the one validated `-dev` itself. Two selectors, or one that differs from `-Device`, are refused. **Limitation:** the split is by token, so a value that equals a device option name (for example `--alias "-dev"`) is treated as a selector (and refused, because the next token is not a device).
  - *No shell metacharacters.* The server is launched through `cmd.exe` (it does the log redirection). A model path, `-ServerArgs` value, server path or log directory containing `&`, `|`, `<`, `>`, `^`, `%` or a double quote is refused with exit 2, nothing started.
  - *After the start,* `-Auto` and `-Elastic` check that `GET /moe-cache` shows at most one GPU backend in use (the same name rule: BLAS/CPU rows never count); otherwise they stop the server and exit with 3.
  - *Test hooks.* The `CIE_TEST_*` environment variables (fake device list, fake VRAM counters, probe timeout) act only when the hidden `-TestHooks` switch is given; otherwise they are ignored.
  - *Exactly one selector reaches the server.* Every `-dev`/`--device` (also `-dev=X`, `--device=X`) is taken out of `-ServerArgs`, and `cie.ps1` adds one `-dev <name>` itself. Two selectors in `-ServerArgs`, or one that differs from `-Device`, are refused (exit 2). The name must be one that `llama-server --list-devices` reports; when the server was not asked (dry run, failed probe) it must look like `ROCm1` (`^[A-Za-z]+[0-9]+$`). So `-ServerArgs "--alias -dev --log-disable"` and `"-dev ROCm0 --device ROCm0,ROCm1"` start nothing.
  - *Discovery must be authoritative when no device is named.* The probe is `llama-server --list-devices` (it initializes the GPU backend, loads no model; the only thing that runs before the decision; `doctor` starts no server). The launch goes ahead only if the probe exited 0 and printed its device list with at most one GPU, or (dry run, or the probe failed) Windows lists exactly one GPU adapter. A probe that fails, times out (40 s) or prints nothing parseable never lets a launch through when Windows does not list exactly one adapter: the tool refuses (exit 2) and says why. `HIP_VISIBLE_DEVICES` is honoured by the probe. A dry run counts the Windows adapters and ignores that variable.
  - *Only GPUs count.* BLAS, AMX, Accelerate, CPU and RPC entries of the device list are not GPUs; any other name is counted as one.
  - *A timed-out probe is stopped completely.* The probe runs behind `cmd.exe`; on timeout (and on any other exit path) the launcher and every process below it are killed and waited for. If something would not exit, the tool refuses to start.
  - *After the start,* `-Auto` and `-Elastic` check that `GET /moe-cache` shows at most one GPU backend in use; otherwise they stop the server and exit with 3.

- Sampling, not enforcement; see above. The margin is a default, not a proof: raise it when a workload has long prompts or many slots.
- Peak coverage depends on the warm-up resembling real use. A prompt longer than `-Context` allows, more concurrent slots than `-Parallel`, or a different speculative setting later can use more memory than was measured.
- Windows only. The counters are read by their English names; on a localized Windows the process counter may not be found and the tool then says so.
- The cache starts empty after each resize, so decode speed right after a resize is not representative.
