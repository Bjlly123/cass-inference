// does a host-to-device upload on a second backend instance (a second stream of the same device) overlap a compute on the first one?
// a microbenchmark for the asynchronous expert transfers of the MoE cache, not a pass/fail test: it prints timings
// it uses only the ggml backend API, so it measures what the engine would use: two ggml_backend_dev_init on one device, pinned host memory from
// ggml_backend_dev_host_buffer_type, ggml_backend_tensor_set_async, ggml_backend_event_record/wait/synchronize and ggml_backend_graph_compute_async
//
// usage: test-upload-overlap [--list] [--bus <pci bus, two hex digits, for example 0e>] [--reps N] [--mib A,B,C] [--target-ms N]
// without --bus nothing is run (the device list is printed): it never picks a device by itself

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static bool same_bus(std::string a, std::string b) {
    std::transform(a.begin(), a.end(), a.begin(), [](unsigned char c) { return (char) tolower(c); });
    std::transform(b.begin(), b.end(), b.begin(), [](unsigned char c) { return (char) tolower(c); });
    return a == b;
}

struct stats {
    std::vector<double> v;
    void add(double x) { v.push_back(x); }
    double med() const { std::vector<double> s = v; std::sort(s.begin(), s.end()); return s.empty() ? 0.0 : s[s.size()/2]; }
    double min() const { return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end()); }
    double max() const { return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end()); }
    std::string str() const {
        char b[160];
        snprintf(b, sizeof(b), "med %8.2f  min %8.2f  max %8.2f ms", med(), min(), max());
        return b;
    }
};

// a graph of n independent matmuls of a weight matrix [k, m] with an activation [k, n_tok], to keep the device busy
struct workload {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    ggml_cgraph * gf = nullptr;
    ggml_backend_t backend = nullptr;
    int n_nodes = 0;

    bool build(ggml_backend_t be, ggml_type type, int n, int64_t k, int64_t m, int64_t n_tok) {
        backend = be;
        n_nodes = n;
        ggml_init_params ip = { ggml_tensor_overhead()*(size_t) (4*n + 16) + ggml_graph_overhead_custom(4*n + 16, false), nullptr, true };
        ctx.reset(ggml_init(ip));
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), type, k, m);
        ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n_tok);
        gf = ggml_new_graph_custom(ctx.get(), 4*n + 16, false);
        for (int i = 0; i < n; ++i) {
            ggml_build_forward_expand(gf, ggml_mul_mat(ctx.get(), w, x));
        }
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
        if (!buf) {
            return false;
        }
        ggml_backend_buffer_clear(buf.get(), 0);
        return true;
    }
};

int main(int argc, char ** argv) {
    std::string bus;
    int reps = 7;
    bool rerecord = false;
    double target_ms = 40.0;
    std::vector<int> mibs = { 64, 128, 256 };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bus" && i + 1 < argc) {
            bus = argv[++i];
        } else if (a == "--rerecord") {
            rerecord = true;
        } else if (a == "--reps" && i + 1 < argc) {
            reps = atoi(argv[++i]);
        } else if (a == "--target-ms" && i + 1 < argc) {
            target_ms = atof(argv[++i]);
        } else if (a == "--mib" && i + 1 < argc) {
            mibs.clear();
            std::string s = argv[++i];
            for (size_t p = 0; p < s.size(); ) {
                size_t q = s.find(',', p);
                mibs.push_back(atoi(s.substr(p, q == std::string::npos ? q : q - p).c_str()));
                if (q == std::string::npos) {
                    break;
                }
                p = q + 1;
            }
        }
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(d, &props);
        printf("device %zu: %s (%s) type %d id %s\n", i, ggml_backend_dev_name(d), props.description, (int) props.type, props.device_id ? props.device_id : "(none)");
        if (!bus.empty() && props.device_id != nullptr && props.type != GGML_BACKEND_DEVICE_TYPE_CPU) {
            const std::string id = props.device_id;
            // "0000:0e:00.0": the bus is the second field
            const size_t c1 = id.find(':');
            const size_t c2 = c1 == std::string::npos ? c1 : id.find(':', c1 + 1);
            if (c2 != std::string::npos && same_bus(id.substr(c1 + 1, c2 - c1 - 1), bus)) {
                dev = d;
            }
        }
    }
    if (dev == nullptr) {
        printf("no device selected (--bus %s)\n", bus.c_str());
        return 2;
    }
    {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        printf("SELECTED: %s (%s) pci %s, %zu MiB free of %zu MiB\n", ggml_backend_dev_name(dev), props.description, props.device_id, props.memory_free >> 20, props.memory_total >> 20);
        if (props.memory_free < (size_t) 1536 << 20) {
            printf("less than 1.5 GiB free, not running\n");
            return 3;
        }
    }

    ggml_backend_ptr be1(ggml_backend_dev_init(dev, nullptr)); // compute
    ggml_backend_ptr be2(ggml_backend_dev_init(dev, nullptr)); // upload
    if (!be1 || !be2) {
        printf("cannot create two backends\n");
        return 4;
    }
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (host_buft == nullptr) {
        printf("no pinned host buffer type\n");
        return 4;
    }

    const size_t max_bytes = (size_t) *std::max_element(mibs.begin(), mibs.end()) << 20;

    // device destination buffer: one I8 tensor, plus a second one for the device-to-device copy test
    ggml_init_params ip = { ggml_tensor_overhead()*8, nullptr, true };
    ggml_context_ptr dctx(ggml_init(ip));
    ggml_tensor * dst_a = ggml_new_tensor_1d(dctx.get(), GGML_TYPE_I8, (int64_t) max_bytes);
    ggml_tensor * dst_b = ggml_new_tensor_1d(dctx.get(), GGML_TYPE_I8, (int64_t) max_bytes);
    ggml_backend_buffer_ptr dbuf(ggml_backend_alloc_ctx_tensors(dctx.get(), be1.get()));
    if (!dbuf) {
        printf("device buffer allocation failed\n");
        return 4;
    }

    ggml_backend_buffer_ptr pinned(ggml_backend_buft_alloc_buffer(host_buft, max_bytes));
    uint8_t * pin = pinned ? (uint8_t *) ggml_backend_buffer_get_base(pinned.get()) : nullptr;
    std::vector<uint8_t> pageable(max_bytes);
    if (pin == nullptr) {
        printf("pinned allocation failed\n");
        return 4;
    }
    memset(pin, 0x5a, max_bytes);
    memset(pageable.data(), 0xa5, max_bytes);

    ggml_backend_event_ptr ev_up(ggml_backend_event_new(dev));
    ggml_backend_event_ptr ev_c(ggml_backend_event_new(dev));
    if (!ev_up || !ev_c) {
        printf("no events\n");
        return 4;
    }

    printf("pinned %zu MiB, pageable %zu MiB, device buffer 2 x %zu MiB, reps %d\n", max_bytes >> 20, max_bytes >> 20, max_bytes >> 20, reps);

    // warm up the upload path, compute path and the lazily created streams
    ggml_backend_tensor_set_async(be2.get(), dst_a, pin, 0, 16 << 20);
    ggml_backend_synchronize(be2.get());
    ggml_backend_tensor_set_async(be1.get(), dst_a, pin, 0, 16 << 20);
    ggml_backend_synchronize(be1.get());

    // an event that is recorded again after a wait on it was issued: does the wait follow the record that was current when it was issued, or the latest one?
    // stream 1: compute, then a wait on ev (issued while ev's record is done); stream 2: long uploads, then ev is recorded again (issued after the wait)
    // about the compute time: the wait captured the earlier record; about the upload time: it follows the latest one (the slot protocol of the engine relies on the first)
    if (rerecord) {
        workload wl;
        if (!wl.build(be1.get(), GGML_TYPE_Q4_K, 8, 4096, 4096, 2048)) {
            printf("workload allocation failed\n");
            return 4;
        }
        ggml_backend_graph_compute_async(be1.get(), wl.gf);
        ggml_backend_synchronize(be1.get());
        printf("\n=== re-recorded event: the wait of stream 1 after a compute, ev recorded again on stream 2 after long uploads ===\n");
        for (int r = 0; r < 6; ++r) {
            ggml_backend_tensor_set_async(be2.get(), dst_a, pin, 0, 16 << 20);
            ggml_backend_event_record(ev_up.get(), be2.get());
            ggml_backend_event_synchronize(ev_up.get()); // record 1 is done
            const double t0 = now_ms();
            ggml_backend_graph_compute_async(be1.get(), wl.gf);
            ggml_backend_event_wait(be1.get(), ev_up.get()); // follows record 1
            ggml_backend_tensor_copy_async(be1.get(), be1.get(), dst_a, dst_b);
            for (int k = 0; k < 8; ++k) {
                ggml_backend_tensor_set_async(be2.get(), dst_a, pin, 0, max_bytes);
            }
            ggml_backend_event_record(ev_up.get(), be2.get()); // record 2, done after about 8 x the upload time
            ggml_backend_synchronize(be1.get());
            const double t1 = now_ms() - t0;
            ggml_backend_event_synchronize(ev_up.get());
            const double t2 = now_ms() - t0;
            printf("  rep %d: stream 1 done after %.2f ms, record 2 done after %.2f ms\n", r, t1, t2);
        }
        return 0;
    }

    for (int variant = 0; variant < 2; ++variant) {
        const ggml_type type = variant == 0 ? GGML_TYPE_F16 : GGML_TYPE_Q4_K;
        const int64_t k = 4096, m = 4096, n_tok = 2048;
        workload wl;
        // calibrate the number of matmuls for the target time
        int n = 4;
        double t = 0;
        for (int tries = 0; tries < 4; ++tries) {
            wl = workload();
            if (!wl.build(be1.get(), type, n, k, m, n_tok)) {
                printf("workload allocation failed\n");
                return 4;
            }
            ggml_backend_graph_compute_async(be1.get(), wl.gf);
            ggml_backend_synchronize(be1.get());
            const double t0 = now_ms();
            ggml_backend_graph_compute_async(be1.get(), wl.gf);
            ggml_backend_synchronize(be1.get());
            t = now_ms() - t0;
            if (t >= 0.7*target_ms && t <= 1.4*target_ms) {
                break;
            }
            n = std::max(1, (int) (n*target_ms/std::max(t, 0.1)));
        }
        printf("\n=== compute: %d x matmul %s [%lld x %lld] x [%lld x %lld], %.2f ms alone (calibration) ===\n", n, ggml_type_name(type), (long long) m, (long long) k, (long long) k, (long long) n_tok, t);

        for (int mib : mibs) {
            const size_t bytes = (size_t) mib << 20;
            struct mode { const char * name; const uint8_t * src; size_t chunk; };
            const mode modes[] = {
                { "pinned, one copy     ", pin,             bytes },
                { "pinned, 2 MiB chunks ", pin,             (size_t) 2 << 20 },
                { "pageable, one copy   ", pageable.data(), bytes },
            };
            for (const mode & md : modes) {
                stats sa, sb, sc, sd, se, sw, sf, si;
                // the upload of the bytes on a backend, in chunks
                auto issue_upload = [&](ggml_backend_t be) {
                    for (size_t off = 0; off < bytes; off += md.chunk) {
                        ggml_backend_tensor_set_async(be, dst_a, md.src + off, off, std::min(md.chunk, bytes - off));
                    }
                };
                for (int r = 0; r < reps + 1; ++r) {
                    const bool warm = r == 0; // the first repetition is dropped
                    double t0;
                    // (a) upload alone on stream 2, completion by event
                    t0 = now_ms();
                    issue_upload(be2.get());
                    ggml_backend_event_record(ev_up.get(), be2.get());
                    ggml_backend_event_synchronize(ev_up.get());
                    const double ta = now_ms() - t0;
                    // (b) compute alone on stream 1
                    t0 = now_ms();
                    ggml_backend_graph_compute_async(be1.get(), wl.gf);
                    ggml_backend_synchronize(be1.get());
                    const double tb = now_ms() - t0;
                    // (c) both at once: upload on stream 2 (event), compute on stream 1
                    t0 = now_ms();
                    issue_upload(be2.get());
                    ggml_backend_event_record(ev_up.get(), be2.get());
                    ggml_backend_graph_compute_async(be1.get(), wl.gf);
                    ggml_backend_synchronize(be1.get());
                    ggml_backend_event_synchronize(ev_up.get());
                    const double tc = now_ms() - t0;
                    // (d) both on the same backend instance
                    t0 = now_ms();
                    issue_upload(be1.get());
                    ggml_backend_graph_compute_async(be1.get(), wl.gf);
                    ggml_backend_synchronize(be1.get());
                    const double td = now_ms() - t0;
                    // (e) as (c), then the compute stream waits for the upload event and copies the bytes device to device (the transit use)
                    t0 = now_ms();
                    issue_upload(be2.get());
                    ggml_backend_event_record(ev_up.get(), be2.get());
                    ggml_backend_graph_compute_async(be1.get(), wl.gf);
                    ggml_backend_event_wait(be1.get(), ev_up.get());
                    ggml_backend_tensor_copy_async(be1.get(), be1.get(), dst_a, dst_b);
                    ggml_backend_synchronize(be1.get());
                    const double te = now_ms() - t0;
                    // the same copy alone
                    t0 = now_ms();
                    ggml_backend_tensor_copy_async(be1.get(), be1.get(), dst_a, dst_b);
                    ggml_backend_synchronize(be1.get());
                    const double tw = now_ms() - t0;
                    // (f) as the engine does it: another thread issues the upload on stream 2 while this thread is blocked in the synchronization of the compute
                    // stream; si is when the other thread was done issuing (after the start), sf the whole
                    std::atomic<bool> go{false};
                    std::atomic<double> t_issued{0.0};
                    std::thread th([&] {
                        while (!go.load()) { std::this_thread::yield(); }
                        std::this_thread::sleep_for(std::chrono::milliseconds(1)); // this thread is in the synchronization by now
                        issue_upload(be2.get());
                        ggml_backend_event_record(ev_up.get(), be2.get());
                        t_issued = now_ms();
                    });
                    t0 = now_ms();
                    ggml_backend_graph_compute_async(be1.get(), wl.gf);
                    go = true;
                    ggml_backend_synchronize(be1.get());
                    th.join();
                    ggml_backend_event_synchronize(ev_up.get());
                    const double tf = now_ms() - t0;
                    const double ti = t_issued.load() - t0;
                    if (!warm) {
                        sa.add(ta); sb.add(tb); sc.add(tc); sd.add(td); se.add(te); sw.add(tw); sf.add(tf); si.add(ti);
                    }
                }
                // overlap = (t_a + t_b - t_c) / min(t_a, t_b), 1 = the shorter one is hidden completely, 0 = serialized
                const double ov_c = (sa.med() + sb.med() - sc.med())/std::min(sa.med(), sb.med());
                const double ov_d = (sa.med() + sb.med() - sd.med())/std::min(sa.med(), sb.med());
                printf("\n-- %d MiB, %s (chunk %zu KiB), GB/s alone %.1f --\n", mib, md.name, md.chunk >> 10, bytes/1073741824.0/(sa.med()/1000.0));
                printf("  (a) upload alone, stream 2          %s\n", sa.str().c_str());
                printf("  (b) compute alone, stream 1         %s\n", sb.str().c_str());
                printf("  (c) both, two streams               %s   overlap %.2f\n", sc.str().c_str(), ov_c);
                printf("  (d) both, same backend (one stream) %s   overlap %.2f\n", sd.str().c_str(), ov_d);
                printf("  (e) (c) + event wait + D2D copy     %s   (D2D alone %.2f ms)\n", se.str().c_str(), sw.med());
                printf("  (f) other thread issues, this one blocked in the sync  %s   overlap %.2f   (issued after %.2f ms med)\n", sf.str().c_str(),
                    (sa.med() + sb.med() - sf.med())/std::min(sa.med(), sb.med()), si.med());
                printf("  raw (a):"); for (double x : sa.v) printf(" %.2f", x);
                printf("\n  raw (b):"); for (double x : sb.v) printf(" %.2f", x);
                printf("\n  raw (c):"); for (double x : sc.v) printf(" %.2f", x);
                printf("\n  raw (d):"); for (double x : sd.v) printf(" %.2f", x);
                printf("\n  raw (e):"); for (double x : se.v) printf(" %.2f", x);
                printf("\n  raw (f):"); for (double x : sf.v) printf(" %.2f", x);
                printf("\n");
                fflush(stdout);
            }
        }
    }
    return 0;
}
