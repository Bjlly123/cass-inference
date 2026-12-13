# Security policy (Cassiopeia Inference Engine)

## Reporting a vulnerability

Use GitHub private vulnerability reporting: open this repository's Security tab and choose **Report a vulnerability** (https://github.com/bjlly123/cass-inference/security/advisories/new).

Please report vulnerabilities in CIE's own changes (listed in [CIE-PATCHES.md](CIE-PATCHES.md)) privately through the channel above, and do not open a public issue. CIE is maintained by one person on a best-effort basis. Please allow up to 90 days before disclosing publicly.

If a vulnerability also affects upstream llama.cpp or ggml, report it to upstream according to [their security policy](https://github.com/ggml-org/llama.cpp/blob/master/SECURITY.md). Upstream's policy at the pinned revision is preserved in [docs/llama.cpp-SECURITY.md](docs/llama.cpp-SECURITY.md).

## Security posture of CIE's additions

| Topic | Behaviour |
|---|---|
| Network binding | Unchanged from upstream: `llama-server` binds to `127.0.0.1` unless you pass `--host` (or set `LLAMA_ARG_HOST`). |
| Expert-cache management endpoint | `GET/POST /moe-cache` are registered, but off by default: both answer 501 until you pass `--endpoint-moe-cache` (or set `LLAMA_ARG_ENDPOINT_MOE_CACHE`). |
| Authentication | **GET** (state only) needs no cache token: any caller that passes the server's normal request checks can read it. If you set `--api-key`, that applies to GET and POST like any other endpoint. **POST** additionally needs `LLAMA_MOE_CACHE_TOKEN` set in the server's environment, and a matching `X-Moe-Cache-Token` request header. The token is read once at startup (changing the environment later has no effect). Without a configured token every POST is refused. The token is independent of `--api-key`. |
| Token comparison | The comparison has no early exit on the first mismatching byte. It is not a constant-time guarantee: its running time depends on the lengths of the two values. |
| Resource ceiling | A POST above `--moe-cache-max-mib` is refused with 403, and nothing is allocated. The ceiling defaults to the launch `--moe-cache-mib`. It limits POST targets only, not the library API, the launch size, or how often resizes are requested. |
| Concurrency | Resizes are queued as server tasks and run one after another on the server's main loop, between decode steps. |
| Idle sleep, router mode | The server refuses to start with `--endpoint-moe-cache` together with idle sleep (`--sleep-idle-seconds` of 0 or more; `-1` is fine). In router mode the endpoint answers 501: call the instance that serves the model. A router child can be called directly, which bypasses the router's own API key. |
| Transport | The token is a reusable credential sent in a request header. The Windows build script (`scripts/build-hip-windows.ps1`) sets `LLAMA_OPENSSL=OFF`, so a server built with it has no TLS. For anything but loopback, put an external TLS terminator (for example a reverse proxy) in front of it. Avoid putting real tokens in command-line arguments that are logged, and avoid sending them through proxies that log headers. |
| Graph switch | `GGML_CUDA_GRAPH_REINSTANTIATE` changes how GPU graphs are refreshed in the CUDA/HIP backend (it is read once, and any value, including `0`, enables it). It is off by default. It is an availability mitigation for a crash observed in the HIP runtime, not a security feature. |

## Trust boundary and known risks

- **The local operator is trusted.** The token keeps other local users and stray scripts from resizing the cache, provided they cannot read the server's environment. It does not protect against code running as the same OS user, and it is not designed for multi-tenant use.
- **Denial of service.** A token holder can shrink the cache to 0 (generation keeps working, but is usually slower) or resize it repeatedly. Each resize pauses generation while the cache is rebuilt, and a sustained stream of resize requests can delay generation further. A failed rebuild can leave the cache gone or, rarely, the context unable to decode until a later resize succeeds. Do not hand the token to untrusted parties.
- **Growing again after a contraction** is allowed up to the launch ceiling. CIE cannot track an external allocator's later decisions. If another program is using memory that the cache gave up, an authorised grow can make allocations fail in that program, or in CIE. CIE attempts to restore the previous target. If it cannot restore that target, it tries to run without a cache. If that also fails, decoding can become unavailable.
- **Do not expose the server to untrusted networks.** If you must bind to a non-loopback address, use `--api-key`, an external TLS terminator and firewalling, and keep `--endpoint-moe-cache` off or reachable only by the operator.
- **Router-managed children.** Prefer a standalone instance for live resizing. See the known limitations in [docs/cie/moe-cache-resize.md](docs/cie/moe-cache-resize.md).
- **Model files are untrusted input**, exactly as in upstream llama.cpp. Only load GGUF files from sources you trust.
