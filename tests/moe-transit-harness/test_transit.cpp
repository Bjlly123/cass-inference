// CPU-only test of the read-ahead and the upload stream (transit buffer) of the MoE cache, no device and no model: the real reader, read-ahead and
// planner code of llama-moe-cache.cpp (extracted by extract.py) against a fake device whose streams are threads that run their queued operations
// late and in random time, with events between the streams, a real file, a real mapping and real unbuffered reads.
// Every range that a copy callback uploads is compared with the mapping by a fake compute operation that runs on the stream of the compute after the copy,
// so a byte that is not there yet when the compute starts, or that was overwritten by a later upload, is a mismatch.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#include <fcntl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-moe-cache.h"

#define LLAMA_LOG_INFO(...)  do { if (g_verbose) printf("  [log] " __VA_ARGS__); } while (0)
#define LLAMA_LOG_WARN(...)  do { if (g_verbose) printf("  [warn] " __VA_ARGS__); } while (0)
#define LLAMA_LOG_ERROR(...) do { if (g_verbose) printf("  [ERROR] " __VA_ARGS__); } while (0)

static bool g_verbose = false;

// ---- fake device: streams are threads -----------------------------------------------------------------------------------------------------
struct ggml_backend_event {
    std::mutex m;
    std::condition_variable cv;
    uint64_t issued = 0; // records issued
    uint64_t done   = 0; // the last record that ran
};

struct fake_op {
    int kind = 0; // 0 = copy, 1 = record, 2 = wait, 3 = host function (a compute)
    char * dst = nullptr;
    const void * src = nullptr;
    size_t n = 0;
    ggml_backend_event * ev = nullptr;
    uint64_t seq = 0;
    std::function<void()> fn;
};

struct ggml_backend_device { int x; };
struct ggml_backend_buffer_type { int x; };
struct ggml_backend_buffer { void * base; size_t size; };

static ggml_backend_device      g_dev;
static ggml_backend_buffer_type g_buft_host, g_buft_dev;
static std::atomic<int> g_events_live{0};
static std::atomic<int> g_bufs_live{0};
static std::atomic<int> g_backends_live{0};
static std::atomic<int> g_free_violations{0}; // a buffer was freed while a queued or running operation still used it
static std::atomic<int> g_event_fail_after{0};
static std::atomic<int> g_throw_copy_at{0};
static std::atomic<int> g_thrown{0};
static std::atomic<int> g_throw_after_copy_at{0}; // the n-th next device-to-device copy is queued, then throws (a consumer copy in flight when the abort path runs)
static std::atomic<int> g_throw_up_wait_at{0};    // the n-th next event wait on a backend other than the compute stream throws (before it is queued)
static std::atomic<int> g_throw_up_record_at{0};  // the n-th next event record on a backend other than the compute stream throws (after the upload was queued)
static std::atomic<bool> g_throw_up_sync{false};  // a synchronization of a backend other than the compute stream throws once
static ggml_backend * g_compute_be = nullptr;   // the n-th next device-to-device copy throws (a failure between queueing a copy out and registering it)
static std::atomic<bool> g_fail_probe{false}; // a 4 KiB allocation fails (the uploader thread's check of the device)
static int g_up_jitter = 150; // the delay of the operations of the stream of the uploads, in microseconds at most

// a delay of the fake device that does not depend on the 15 ms timer of Windows
static void spin_us(size_t us) {
    const auto t0 = std::chrono::steady_clock::now();
    while ((size_t) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count() < us) {
        std::this_thread::yield();
    }
}

struct ggml_backend {
    std::mutex m;
    std::condition_variable cv;
    std::deque<fake_op> q;
    bool busy = false;
    bool quit = false;
    int cur_kind = -1; ggml_backend_event * cur_ev = nullptr; uint64_t cur_seq = 0;
    char * cur_dst = nullptr; const void * cur_src = nullptr; size_t cur_n = 0;
    std::thread th;
    std::mt19937 rng;
    int jitter_us;

    ggml_backend(int seed, int jitter) : rng(seed), jitter_us(jitter) { th = std::thread([this] { loop(); }); }
    ~ggml_backend() {
        { std::lock_guard<std::mutex> l(m); quit = true; }
        cv.notify_all();
        th.join();
    }
    void exec(fake_op & op) {
        if (jitter_us > 0 && (jitter_us > 1000 || rng() % 3 == 0)) { spin_us(rng() % jitter_us); }
        switch (op.kind) {
            case 0: memcpy(op.dst, op.src, op.n); break;
            case 1: { std::lock_guard<std::mutex> l(op.ev->m); op.ev->done = std::max(op.ev->done, op.seq); op.ev->cv.notify_all(); } break;
            case 2: { std::unique_lock<std::mutex> l(op.ev->m); op.ev->cv.wait(l, [&] { return op.ev->done >= op.seq; }); } break;
            case 3: op.fn(); break;
        }
    }
    void loop() {
        std::unique_lock<std::mutex> lk(m);
        for (;;) {
            cv.wait(lk, [&] { return quit || !q.empty(); });
            if (q.empty()) { return; }
            fake_op op = std::move(q.front());
            q.pop_front();
            busy = true; cur_kind = op.kind; cur_ev = op.ev; cur_seq = op.seq; cur_dst = op.dst; cur_src = op.src; cur_n = op.n;
            lk.unlock();
            exec(op);
            lk.lock();
            busy = false; cur_dst = nullptr; cur_src = nullptr; cur_n = 0;
            cv.notify_all();
        }
    }
    void push(fake_op op) {
        { std::lock_guard<std::mutex> l(m); q.push_back(std::move(op)); }
        cv.notify_all();
    }
    void drain() {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return q.empty() && !busy; });
    }
};

static std::mutex g_reg_m;
static std::vector<ggml_backend *> g_live;
static ggml_backend * g_compute = nullptr; // the stream of the compute, for the event helpers of the test

static void drain_all() {
    std::vector<ggml_backend *> v;
    { std::lock_guard<std::mutex> l(g_reg_m); v = g_live; }
    for (auto * b : v) { b->drain(); }
}

extern "C" {
ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t) { return &g_dev; }
ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t) { return &g_buft_host; }
ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t) { return &g_buft_dev; }
ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t, const char *) {
    static std::atomic<int> seed{100};
    auto * b = new ggml_backend(seed++, g_up_jitter);
    g_backends_live++;
    std::lock_guard<std::mutex> l(g_reg_m);
    g_live.push_back(b);
    return b;
}
void ggml_backend_free(ggml_backend_t b) {
    b->drain();
    { std::lock_guard<std::mutex> l(g_reg_m); g_live.erase(std::find(g_live.begin(), g_live.end(), b)); }
    delete b;
    g_backends_live--;
}
ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t, size_t size) {
    if (g_fail_probe && size == 4096) { return nullptr; }
    g_bufs_live++;
    return new ggml_backend_buffer{ _aligned_malloc(size, 4096), size };
}
void ggml_backend_buffer_free(ggml_backend_buffer_t b) {
    // device work that still reads or writes the buffer when it is freed
    std::vector<ggml_backend *> v;
    { std::lock_guard<std::mutex> l(g_reg_m); v = g_live; }
    const char * lo = (const char *) b->base; const char * hi = lo + b->size;
    auto in = [&](const void * p, size_t n) { return p != nullptr && n > 0 && (const char *) p < hi && (const char *) p + n > lo; };
    for (auto * be : v) {
        std::lock_guard<std::mutex> l(be->m);
        if (be->busy && (in(be->cur_dst, be->cur_n) || in(be->cur_src, be->cur_n))) { g_free_violations++; }
        for (auto & op : be->q) { if (op.kind == 0 && (in(op.dst, op.n) || in(op.src, op.n))) { g_free_violations++; } }
    }
    _aligned_free(b->base); delete b; g_bufs_live--;
}
void * ggml_backend_buffer_get_base(ggml_backend_buffer_t b) { return b->base; }
size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t b) { return b->size; }
ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t) {
    if (g_event_fail_after > 0 && --g_event_fail_after == 0) { return nullptr; }
    g_events_live++; return new ggml_backend_event();
}
void ggml_backend_event_free(ggml_backend_event_t e) { delete e; g_events_live--; }
void ggml_backend_event_record(ggml_backend_event_t e, ggml_backend_t b) {
    if (b != g_compute_be && g_throw_up_record_at > 0 && --g_throw_up_record_at == 0) { g_thrown++; throw std::bad_alloc(); }
    uint64_t seq;
    { std::lock_guard<std::mutex> l(e->m); seq = ++e->issued; }
    fake_op op; op.kind = 1; op.ev = e; op.seq = seq;
    b->push(std::move(op));
}
void ggml_backend_event_wait(ggml_backend_t b, ggml_backend_event_t e) {
    if (b != g_compute_be && g_throw_up_wait_at > 0 && --g_throw_up_wait_at == 0) { g_thrown++; throw std::bad_alloc(); }
    uint64_t target;
    { std::lock_guard<std::mutex> l(e->m); target = e->issued; }
    if (target == 0) { return; }
    fake_op op; op.kind = 2; op.ev = e; op.seq = target;
    b->push(std::move(op));
}
void ggml_backend_event_synchronize(ggml_backend_event_t e) {
    std::unique_lock<std::mutex> l(e->m);
    const uint64_t target = e->issued;
    e->cv.wait(l, [&] { return e->done >= target; });
}
void ggml_backend_synchronize(ggml_backend_t b) {
    if (b != g_compute_be && g_throw_up_sync.exchange(false)) { g_thrown++; throw std::bad_alloc(); }
    b->drain();
}
void ggml_backend_tensor_set_async(ggml_backend_t b, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    if (offset + size > (size_t) t->nb[2]*t->ne[2]) { fprintf(stderr, "write out of bounds\n"); abort(); }
    fake_op op; op.kind = 0; op.dst = (char *) t->data + offset; op.src = data; op.n = size;
    b->push(std::move(op));
}
void ggml_backend_tensor_copy_async(ggml_backend_t, ggml_backend_t bd, const ggml_tensor * src, ggml_tensor * dst) {
    if (g_throw_copy_at > 0 && --g_throw_copy_at == 0) { g_thrown++; throw std::bad_alloc(); }
    if (src->nb[2]*src->ne[2] != dst->nb[2]*dst->ne[2] || src->ne[0] != dst->ne[0]) { fprintf(stderr, "copy of different layouts\n"); abort(); }
    fake_op op; op.kind = 0; op.dst = (char *) dst->data; op.src = src->data; op.n = (size_t) dst->nb[2]*dst->ne[2];
    bd->push(std::move(op));
    if (g_throw_after_copy_at > 0 && --g_throw_after_copy_at == 0) { g_thrown++; throw std::bad_alloc(); }
}
void ggml_backend_tensor_get(const ggml_tensor * t, void * data, size_t offset, size_t size) {
    drain_all();
    memcpy(data, (const char *) t->data + offset, size);
}
int64_t ggml_time_us(void) {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (int64_t) (c.QuadPart*1000000/f.QuadPart);
}
const char * ggml_backend_name(ggml_backend_t) { return "fake"; }
size_t ggml_nbytes(const ggml_tensor * t) { return (size_t) t->nb[2]*t->ne[2]; }
void ggml_abort(const char * file, int line, const char * fmt, ...) { fprintf(stderr, "abort %s:%d %s\n", file, line, fmt); abort(); }
}

// ---- llama_file / llama_model stubs ------------------------------------------------------------------------------------------------------
struct llama_file {
    HANDLE h; int fd; size_t sz;
    llama_file(const char * fname, const char *, bool) {
        h = CreateFileA(fname, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        fd = _open_osfhandle((intptr_t) h, _O_RDONLY);
        LARGE_INTEGER s; GetFileSizeEx(h, &s); sz = (size_t) s.QuadPart;
    }
    ~llama_file() { _close(fd); }
    size_t size() const { return sz; }
    int file_id() const { return fd; }
    size_t read_alignment() const { return 4096; }
    bool has_direct_io() const { return true; }
};
struct llama_model {
    struct mapping { std::string path; const void * addr; size_t size; };
    std::vector<mapping> maps;
    std::vector<mapping> get_mappings() const { return maps; }
};

void llama_moe_wait_done(std::mutex & mutex, std::condition_variable & cv, const std::vector<uint8_t> & state, const size_t & ready) {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [&] {
        const size_t n = std::min(ready, state.size());
        for (size_t i = 0; i < n; ++i) { if (state[i] == 0) { return false; } }
        return true;
    });
}

// ---- the real code ---------------------------------------------------------------------------------------------------------------------
#include "reader.inc"

struct pins_t { bool has(const ggml_tensor *) const { return false; } };

struct impl_t {
    struct binding { int32_t il; int32_t ip; };
    struct dev_t { ggml_backend_t backend; };
    struct lru_t { std::vector<int32_t *> slot_map; };
    struct group { int32_t id = 0; lru_t lru; int32_t n_slots = 0; struct { bool dev_newer = false; } dev; };
    struct layer { int32_t ig = -1; std::vector<ggml_tensor *> experts; };
    int32_t n_expert_used = 8;
    std::vector<dev_t> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings;
    pins_t pins;
    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
#include "members.inc"
#include "methods.inc"
};

// ---- the test ---------------------------------------------------------------------------------------------------------------------------
static int n_failed = 0;
#define CHECK(c) do { if (!(c)) { printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); n_failed++; } } while (0)

static const int    NL = 6, NIP = 3, NE = 96, NSLOT = 24;
static const size_t ES = 130000; // bytes of an expert, not a multiple of the alignment

struct fixture {
    std::string path;
    HANDLE hf = nullptr, hm = nullptr;
    uint8_t * map = nullptr;
    size_t fsize = 256ull*1024*1024;
    std::vector<ggml_tensor> w;                 // NL*NIP host tensors in the mapping
    ggml_tensor dst[2];                         // two device copies: the next tensor reuses the memory of the one before
    std::vector<uint8_t> dst_mem[2];
    std::vector<std::array<int32_t, NE>> slots; // per layer
    llama_model model;
    std::unique_ptr<ggml_backend> be;

    fixture() {
        char tmp[MAX_PATH]; GetTempPathA(MAX_PATH, tmp);
        path = std::string(tmp) + "transit_test_model.bin";
        {
            FILE * f = fopen(path.c_str(), "wb");
            std::mt19937_64 rng(42);
            std::vector<uint64_t> blk(1 << 17);
            for (size_t i = 0; i < fsize/(blk.size()*8); ++i) {
                for (auto & v : blk) { v = rng(); }
                fwrite(blk.data(), 8, blk.size(), f);
            }
            fclose(f);
        }
        hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        map = (uint8_t *) MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        model.maps.push_back({ path, map, fsize });
        w.resize(NL*NIP);
        for (int t = 0; t < NL*NIP; ++t) {
            ggml_tensor & x = w[t];
            memset(&x, 0, sizeof(x));
            x.ne[0] = 1; x.ne[1] = 1; x.ne[2] = NE; x.ne[3] = 1;
            x.nb[0] = 1; x.nb[1] = 1; x.nb[2] = ES; x.nb[3] = ES*NE;
            x.data = map + 1000003 + (size_t) t*(ES*NE + 7777);
            snprintf(x.name, sizeof(x.name), "blk.%d.exps.%d", t/NIP, t%NIP);
        }
        for (int i = 0; i < 2; ++i) {
            dst_mem[i].assign(ES*NE, 0xCD);
            dst[i] = w[0];
            dst[i].data = dst_mem[i].data();
        }
        slots.resize(NL);
        std::mt19937 rng(7);
        for (int il = 0; il < NL; ++il) {
            std::vector<int> ids(NE); for (int i = 0; i < NE; ++i) ids[i] = i;
            std::shuffle(ids.begin(), ids.end(), rng);
            slots[il].fill(NSLOT); // not cached
            int s = 0;
            while (s < NSLOT) {
                int e0 = ids[rng() % NE]; int len = 1 + rng() % 5;
                for (int k = 0; k < len && s < NSLOT && e0 + k < NE; ++k) {
                    if (slots[il][e0 + k] == NSLOT) { slots[il][e0 + k] = s++; }
                }
            }
        }
    }
    ~fixture() { UnmapViewOfFile(map); CloseHandle(hm); CloseHandle(hf); DeleteFileA(path.c_str()); }

    void setup(impl_t & m, int fail_event_after = 0) {
        be.reset(new ggml_backend(1, 200));
        g_compute = be.get();
        g_compute_be = be.get();
        { std::lock_guard<std::mutex> l(g_reg_m); g_live.push_back(be.get()); }
        m.devices.push_back({ be.get() });
        impl_t::group g; g.id = 0; g.n_slots = NSLOT;
        g.lru.slot_map.resize(NL);
        for (int il = 0; il < NL; ++il) { g.lru.slot_map[il] = slots[il].data(); }
        m.groups.push_back(g);
        m.layers.resize(NL);
        for (int il = 0; il < NL; ++il) {
            m.layers[il].ig = 0;
            for (int ip = 0; ip < NIP; ++ip) {
                m.layers[il].experts.push_back(&w[il*NIP + ip]);
                m.bindings[&w[il*NIP + ip]] = { il, ip };
            }
        }
        std::vector<ggml_backend_t> bes = { be.get() };
        m.reader = std::make_unique<moe_cache_reader>(model, bes);
        g_event_fail_after = fail_event_after;
        m.setup_prefill_env();
        g_event_fail_after = 0;
    }
    // after the impl is destroyed
    void teardown() {
        { std::lock_guard<std::mutex> l(g_reg_m); g_live.erase(std::find(g_live.begin(), g_live.end(), be.get())); }
        be->drain();
        be.reset();
    }
};

struct stats { size_t uploaded = 0, bad = 0, ranges = 0; std::atomic<size_t> bad_compute{0}; };

// one ubatch: the copy callback of every tensor in order, as llama_context::sched_copy_experts does it, then a fake compute on the stream of the compute
// that checks the bytes of every uploaded range against the mapping
// mode 0: the order of the layer (gate, up, down); 1: up before gate; 2: a random order within each layer and about 10 % of the tensors skipped;
// 3: layers 2 and 3 skipped; 4: layers in a random order of pairs (an earlier layer after a later one)
static std::vector<int> make_seq(int mode, std::mt19937 & rng) {
    std::vector<int> seq;
    for (int il = 0; il < NL; ++il) {
        if (mode == 3 && (il == 2 || il == 3)) { continue; }
        std::vector<int> ips = { 0, 1, 2 };
        if (mode == 1) { ips = { 1, 0, 2 }; }
        if (mode == 2) { std::shuffle(ips.begin(), ips.end(), rng); }
        for (int ip : ips) {
            if (mode == 2 && rng() % 10 == 0) { continue; }
            seq.push_back(il*NIP + ip);
        }
    }
    if (mode == 4) {
        for (size_t i = 0; i + 5 < seq.size(); i += 6) { std::swap_ranges(seq.begin() + i, seq.begin() + i + 3, seq.begin() + i + 3); }
    }
    return seq;
}

static std::atomic<int> g_progress{0};
static impl_t * g_cur_impl = nullptr;
static int g_abort_at = -1;                                  // the copy of this tensor (index in the sequence) ends with abort_copy
static int g_compute_us = 12000;                             // the fake compute takes between half of this and this long
static std::function<void(impl_t &, int)> g_hook;           // called after each copy

static void run_ubatch(fixture & fx, impl_t & m, int64_t n_tokens, double used_p, int stop_after, std::mt19937 & rng, stats & st, int mode = 0) {
    std::vector<bool> used(NE);
    int il_prev = -1;
    ggml_backend_t be = fx.be.get();
    const std::vector<int> seq = make_seq(mode, rng);
    for (int k = 0; k < (int) seq.size() && k < stop_after; ++k) {
        const int pos = seq[k];
        const int il = pos/NIP;
        ggml_tensor * w   = &fx.w[pos];
        ggml_tensor * dst = &fx.dst[k % 2];
        if (g_verbose) { printf("    tensor %d (pos %d)\n", k, pos); }
        g_progress++; g_cur_impl = &m;
        ggml_backend_synchronize(be); // the scheduler waits for the device before a copy
        if (il != il_prev) {
            for (int e = 0; e < NE; ++e) { used[e] = used_p >= 1.0 || (rng() % 1000) < used_p*1000; }
            il_prev = il;
        }
        memset(dst->data, 0xCD, ES*NE);
        m.ra_begin(w, used, n_tokens);
        const impl_t::binding & b = m.bindings.at(w);
        std::vector<std::pair<size_t, size_t>> expect; // uploaded ranges
        auto upload = [&](size_t off, size_t size) {
            m.uploads.push_back({ dst, off, (const uint8_t *) w->data + off, size });
            expect.emplace_back(off, size);
        };
        const int64_t n_expert = NE; const size_t expert_size = ES;
        for (int64_t first = 0; first < n_expert; ) {
            if (!used[first]) { first++; continue; }
            int64_t last = first;
            while (last + 1 < n_expert && used[last + 1]) { last++; }
            int64_t next = first;
            for (int64_t e = first; e <= last; ) {
                const int64_t n = m.cached_run(b, be, e, last);
                if (n == 0) { e++; continue; }
                if (next < e) { upload(next*expert_size, (e - next)*expert_size); }
                e += n; next = e;
            }
            const size_t offset  = next*expert_size;
            const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
            const size_t size    = (last + 1 - next)*expert_size + padding;
            if (size > 0) { upload(offset, size); }
            first = last + 1;
        }
        bool threw = false;
        try { m.reader->upload(be, m.uploads); } catch (const std::exception &) { threw = true; }
        m.uploads.clear();
        if (k == g_abort_at || threw) {
            m.abort_copy(be);
            CHECK(m.uploads.empty());
            if (m.ra && m.ra->tr_on) {
                CHECK(m.ra->tr_used.empty());
                std::lock_guard<std::mutex> lock(m.ra->mutex); // the uploader changes the slots
                for (auto & sl : m.ra->tr_slots) { CHECK(!sl.used_cb); CHECK(sl.state != 3 || sl.cons_rec); }
            }
        } else { m.ra_end(be); }
        if (g_hook) { g_hook(m, k); }
        // the compute, on the stream of the compute, after everything issued so far
        {
            fake_op op; op.kind = 3;
            const uint8_t * wd = (const uint8_t *) w->data;
            const uint8_t * dd = (const uint8_t *) dst->data;
            const bool skip_check = k == g_abort_at || threw;
            std::atomic<size_t> * bad = &st.bad_compute;
            const int us = g_compute_us/2 + (int) (rng() % std::max(1, g_compute_us/2));
            op.fn = [expect, wd, dd, bad, us, skip_check] {
                spin_us(us);
                if (skip_check) { return; }
                for (auto [off, size] : expect) { if (memcmp(dd + off, wd + off, size) != 0) { (*bad)++; } }
            };
            be->push(std::move(op));
            for (auto [off, size] : expect) { st.ranges++; st.uploaded += size; }
        }
    }
    // the end of the graph: the compute of the last tensor may still run
    m.ra_cancel();
    ggml_backend_synchronize(be);
}

struct totals { size_t staged = 0, direct = 0, mmap = 0, tr_served = 0, tr_up = 0, tr_wasted = 0, d2d = 0; int64_t late = 0; };
static void take(impl_t & m, totals & t) {
    t.staged += m.prof.bytes_staged; t.direct += m.prof.bytes_direct; t.mmap += m.prof.bytes_mmap;
    t.tr_served += m.prof.bytes_transit; t.tr_up += m.prof.bytes_tr_up; t.tr_wasted += m.prof.bytes_tr_wasted; t.late += m.prof.n_ra_late;
    m.prof.reset();
}

static void env(int level, bool verify, const char * transit_mib, bool stream = true) {
    _putenv_s("LLAMA_MOE_PREFILL_PROFILE", "1");
    _putenv_s("LLAMA_MOE_PREFILL_READAHEAD", level ? std::to_string(level).c_str() : "0");
    _putenv_s("LLAMA_MOE_PREFILL_READAHEAD_VERIFY", verify ? "1" : "0");
    _putenv_s("LLAMA_MOE_PREFILL_READAHEAD_MIB", "1024");
    _putenv_s("LLAMA_MOE_UPLOAD_STREAM", stream ? "1" : "0");
    _putenv_s("LLAMA_MOE_UPLOAD_TRANSIT_MIB", transit_mib);
}

static void leaks(const char * what) {
    if (g_events_live != 0 || g_bufs_live != 0 || g_backends_live != 0 || g_free_violations != 0) {
        printf("FAILED %s: events %d, buffers %d, backends %d, free violations %d\n", what, g_events_live.load(), g_bufs_live.load(), g_backends_live.load(), g_free_violations.load());
        n_failed++;
    }
}

// the main scenario: several ubatches of different expert density and order, with the transit of a given size
static void scenario(fixture & fx, const char * name, int level, bool verify, const char * transit_mib, int rounds, bool stream, bool expect_transit, double min_transit_share) {
    printf("scenario %s (level %d, transit %s MiB%s)\n", name, level, transit_mib, verify ? ", verify" : "");
    env(level, verify, transit_mib, stream);
    {
        impl_t m;
        fx.setup(m);
        CHECK(m.ra != nullptr);
        CHECK(expect_transit == (m.ra && m.ra->tr_on));
        std::mt19937 rng(123);
        stats st; totals t;
        const double dens[4] = { 0.8, 0.5, 0.97, 1.0 };
        for (int r = 0; r < rounds; ++r) {
            if (g_verbose) { printf("  round %d\n", r); }
            run_ubatch(fx, m, 2044, dens[r % 4], 1000, rng, st);
            m.ra_finish();
            take(m, t);
        }
        // an aborted ubatch, then a new one; a small ubatch in between, then a large one
        run_ubatch(fx, m, 2044, 0.8, 7, rng, st);
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        run_ubatch(fx, m, 8, 0.8, 1000, rng, st);
        run_ubatch(fx, m, 2044, 0.6, 1000, rng, st);
        m.ra_finish(); take(m, t);
        // the tensors of a layer in another order, skipped tensors and layers, an earlier layer after a later one
        for (int mode = 0; mode < 5; ++mode) {
            for (int r = 0; r < 4; ++r) {
                run_ubatch(fx, m, 2044, 0.8, 1000, rng, st, mode);
                m.ra_finish();
                take(m, t);
            }
        }
        const size_t all = t.staged + t.direct + t.mmap + t.tr_served;
        printf("  ranges %zu, uploaded %.1f MiB, compute mismatches %zu; from transit %.1f MiB (%.0f%%), staged %.1f, direct %.1f, mmap %.1f MiB; transit uploaded %.1f, wasted %.1f MiB; late waits %lld; verify %zu checked %zu bad\n",
            st.ranges, st.uploaded/1048576.0, st.bad_compute.load(), t.tr_served/1048576.0, 100.0*t.tr_served/std::max<size_t>(1, all), t.staged/1048576.0, t.direct/1048576.0, t.mmap/1048576.0,
            t.tr_up/1048576.0, t.tr_wasted/1048576.0, (long long) t.late, m.ra ? m.ra->n_checked : 0, m.ra ? m.ra->n_bad : 0);
        CHECK(st.bad_compute == 0);
        CHECK(st.ranges > 0);
        if (expect_transit) {
            CHECK(t.tr_served > 0);
            CHECK(t.tr_served >= min_transit_share*all);
            // every segment is uploaded at most once, and what was uploaded was either copied out or counted as wasted
            CHECK(t.tr_up == t.tr_served + t.tr_wasted);
        } else {
            CHECK(t.tr_served == 0 && t.tr_up == 0);
        }
        if (m.ra) { CHECK(m.ra->n_bad == 0); }
        // destroy with reads and uploads in flight: the ubatch leaves jobs behind
        run_ubatch(fx, m, 2044, 0.9, 5, rng, st);
    } // ~impl_t: the read-ahead (threads, events, transit buffer) before the reader
    fx.teardown();
    leaks(name);
}

// destruction right after a copy, with the uploader and the compute stream busy: nothing may use a freed buffer (the fake device counts it)
static void shutdown_in_flight(fixture & fx) {
    printf("scenario shutdown with uploads in flight\n");
    env(2, false, "64");
    for (int round = 0; round < 16; ++round) {
        {
            impl_t m; fx.setup(m);
            std::vector<bool> used(NE, true);
            ggml_backend_t be = fx.be.get();
            for (int k = 0; k < 3 + round % 3; ++k) {
                ggml_tensor * w = &fx.w[k]; ggml_tensor * dst = &fx.dst[k % 2];
                ggml_backend_synchronize(be);
                m.ra_begin(w, used, 2044);
                m.uploads.push_back({ dst, 0, (const uint8_t *) w->data, 40*ES });
                m.reader->upload(be, m.uploads); m.uploads.clear();
                m.ra_end(be);
                fake_op op; op.kind = 3; op.fn = [] { spin_us(3000); };
                be->push(std::move(op));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(round % 5)); // the uploader is somewhere in its work
        } // ~impl_t with the compute stream still busy and uploads in flight
        fx.teardown();
    }
    leaks("shutdown");
}

static void faults(fixture & fx) {
    printf("scenario faults\n");
    std::mt19937 rng(5);
    // 1. a copy that ends by an exception after copies out of the transit were issued: events recorded, nothing pending, later copies fine
    {
        env(2, false, "64");
        impl_t m; fx.setup(m); stats st;
        g_abort_at = 4;
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        g_abort_at = -1;
        CHECK(m.uploads.empty());
        CHECK(m.ra->tr_used.empty());
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        printf("  abort: ranges %zu, mismatches %zu\n", st.ranges, st.bad_compute.load());
        CHECK(st.bad_compute == 0);
        m.ra_finish(); fx.be->drain();
        m.ra.reset(); m.reader.reset();
        fx.teardown();
    }
    // 2. queued reads are dropped at the end of a graph, the uploader takes nothing more for its jobs
    {
        env(2, false, "64");
        impl_t m; fx.setup(m); stats st;
        run_ubatch(fx, m, 2044, 0.8, 5, rng, st);
        { std::lock_guard<std::mutex> lock(m.ra->mutex); CHECK(m.ra->queue.empty()); for (auto & j : m.ra->jobs) { CHECK(j.pos < 0 || j.tr_closed); } }
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        CHECK(st.bad_compute == 0);
        m.ra.reset(); m.reader.reset(); fx.teardown();
    }
    // 3. direct I/O switched off in the middle of a ubatch: queued reads dropped, uploads right, no transit use of what was dropped
    {
        env(2, false, "64");
        impl_t m; fx.setup(m); stats st;
        g_hook = [](impl_t & mm, int k) { if (k == 4) { mm.reader->ok = false; } };
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        g_hook = nullptr;
        printf("  direct I/O off: ranges %zu, mismatches %zu\n", st.ranges, st.bad_compute.load());
        CHECK(st.bad_compute == 0);
        m.ra.reset(); m.reader.reset(); fx.teardown();
    }
    // 4. a read failure: the reads of the next jobs fail, their segments are not uploaded, the uploads fall back to the plain reader (which goes to the mapping)
    {
        env(2, false, "64");
        impl_t m; fx.setup(m); stats st;
        g_hook = [](impl_t & mm, int k) { if (k == 6) { for (auto & f : mm.reader->files) { f.fd = INVALID_HANDLE_VALUE; } } };
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        g_hook = nullptr;
        printf("  read failure: ranges %zu, mismatches %zu, direct I/O %s\n", st.ranges, st.bad_compute.load(), m.reader->ok ? "still on" : "off");
        CHECK(st.bad_compute == 0);
        m.ra.reset(); m.reader.reset(); fx.teardown();
    }
    // 5. verify: a wrong byte in the transit buffer (a copy that went wrong) is found by the read-back, repaired from the mapping, and the file is no longer staged
    {
        env(1, true, "64");
        impl_t m; fx.setup(m); stats st;
        g_hook = [](impl_t & mm, int k) {
            if (k == 3) {
                std::this_thread::sleep_for(std::chrono::milliseconds(60)); // the reads and the uploads of the next tensors are done
                drain_all();
                for (auto & sl : mm.ra->tr_slots) {
                    if (sl.state == 2) { ((uint8_t *) mm.ra->tr_t.data)[(&sl - mm.ra->tr_slots.data())*moe_cache_readahead::tr_seg_size] ^= 0xFF; }
                }
            }
        };
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        g_hook = nullptr;
        printf("  verify: ranges %zu, mismatches %zu, n_bad %zu, bad files %zu\n", st.ranges, st.bad_compute.load(), m.ra->n_bad, m.reader->bad_files.size());
        CHECK(st.bad_compute == 0 && m.ra->n_bad > 0 && m.reader->bad_files.size() == 1);
        m.ra.reset(); m.reader.reset(); fx.teardown();
    }
    // 7. a failure between the queueing of a copy out of a slot and the end of the copy: the slot is fenced with ev_cons (state served), never freed unfenced
    {
        env(2, false, "64");
        impl_t m; fx.setup(m); stats st;
        for (int at : { 1, 3, 7 }) {
            g_throw_copy_at = at;
            run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
            g_throw_copy_at = 0;
        }
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        printf("  failed copy out: ranges %zu, mismatches %zu\n", st.ranges, st.bad_compute.load());
        CHECK(st.bad_compute == 0);
        CHECK(g_thrown == 3);
        m.ra_finish();
        m.ra.reset(); m.reader.reset(); fx.teardown();
        leaks("failed copy out");
    }
    // 7b. the copy out is queued and then the call throws: the copy is in flight when the abort path runs, its slot is fenced with ev_cons and written only after it
    {
        env(2, false, "64");
        impl_t m; fx.setup(m); stats st;
        g_thrown = 0;
        for (int at : { 1, 2, 5, 9 }) {
            g_throw_after_copy_at = at;
            run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
            g_throw_after_copy_at = 0;
        }
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        printf("  copy out queued then failed: ranges %zu, mismatches %zu, failures %d\n", st.ranges, st.bad_compute.load(), g_thrown.load());
        CHECK(st.bad_compute == 0);
        CHECK(g_thrown == 4);
        m.ra_finish();
        m.ra.reset(); m.reader.reset(); fx.teardown();
        leaks("copy out queued then failed");
    }
    // 7c. the uploader fails around its device operations: before the wait is queued (the slot's fence was cleared at the take), after the upload is queued (the
    // arena is in use), and when even the synchronization fails (the stream stops, the slot stays out of use); the output stays right
    {
        env(2, false, "64");
        impl_t m; fx.setup(m); stats st;
        g_thrown = 0;
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st); // slots are used and served: later uploads wait for fences
        g_throw_up_wait_at = 1;
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        g_throw_up_wait_at = 0;
        g_throw_up_record_at = 3;
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        g_throw_up_record_at = 0;
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        printf("  uploader failures: ranges %zu, mismatches %zu, failures %d\n", st.ranges, st.bad_compute.load(), g_thrown.load());
        CHECK(st.bad_compute == 0);
        CHECK(g_thrown >= 1);
        { std::lock_guard<std::mutex> lock(m.ra->mutex); CHECK(!m.ra->tr_failed); }
        // the unfenceable case: the record fails and then the synchronization of the upload stream fails
        g_throw_up_record_at = 2;
        g_throw_up_sync = true;
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        g_throw_up_record_at = 0;
        g_throw_up_sync = false;
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        bool failed;
        { std::lock_guard<std::mutex> lock(m.ra->mutex); failed = m.ra->tr_failed; }
        printf("  unfenceable failure: stream %s, mismatches %zu\n", failed ? "stopped" : "still running", st.bad_compute.load());
        CHECK(failed);
        CHECK(st.bad_compute == 0);
        m.ra_finish();
        m.ra.reset(); m.reader.reset(); fx.teardown();
        leaks("uploader failures");
    }
    // 8. the uploader thread cannot allocate on the device: no upload stream at all, the read-ahead works as before
    {
        env(2, false, "64");
        g_fail_probe = true;
        impl_t m; fx.setup(m); stats st;
        g_fail_probe = false;
        printf("  device probe fails: transit %s\n", m.ra && m.ra->tr_on ? "on" : "off");
        CHECK(m.ra != nullptr && !m.ra->tr_on && m.ra->up_be == nullptr);
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        CHECK(st.bad_compute == 0);
        m.ra.reset(); m.reader.reset(); fx.teardown();
        leaks("device probe");
    }
    // 6. the transit buffer or its events cannot be had: the read-ahead works as before
    {
        env(2, false, "64");
        impl_t m; fx.setup(m, 6); // the 6th event of the read-ahead fails: 4 are the events of its jobs, then the transit's
        stats st;
        printf("  event failure: transit %s\n", m.ra && m.ra->tr_on ? "on" : "off");
        run_ubatch(fx, m, 2044, 0.8, 1000, rng, st);
        CHECK(st.bad_compute == 0);
        m.ra.reset(); m.reader.reset(); fx.teardown();
        leaks("event failure");
    }
    leaks("faults");
}

static void watchdog() {
    int last = -1;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(30));
        const int now = g_progress.load();
        if (now == last) {
            printf("WATCHDOG: no progress for 30 s (progress %d)\n", now);
            if (g_cur_impl && g_cur_impl->ra) {
                auto & ra = *g_cur_impl->ra;
                for (size_t i = 0; i < ra.tr_slots.size(); ++i) { auto & sl = ra.tr_slots[i]; printf("  slot %zu state %d cons_rec %d up_rec %d wait_cons %d ev_cons issued %llu done %llu ev_up issued %llu done %llu\n", i, sl.state, sl.cons_rec, sl.up_rec, sl.wait_cons, (unsigned long long) sl.ev_cons->issued, (unsigned long long) sl.ev_cons->done, (unsigned long long) sl.ev_up->issued, (unsigned long long) sl.ev_up->done); }
                for (auto & j : ra.jobs) { printf("  job pos %lld busy %d closed %d seg_next %zu/%zu n_done %zu/%zu\n", (long long) j.pos, j.n_busy, j.tr_closed, j.seg_next, j.segs.size(), j.n_done, j.pieces.size()); }
                printf("  tr_failed %d tr_used %zu\n", ra.tr_failed, ra.tr_used.size());
                std::vector<ggml_backend *> v; { std::lock_guard<std::mutex> l(g_reg_m); v = g_live; }
                for (auto * b : v) {
                    std::lock_guard<std::mutex> l(b->m);
                    printf("  stream %p: queued %zu, busy %d, running kind %d", (void *) b, b->q.size(), b->busy, b->cur_kind);
                    if (b->busy && b->cur_kind == 2) { printf(" (wait for record %llu of event %p, done %llu, issued %llu)", (unsigned long long) b->cur_seq, (void *) b->cur_ev, (unsigned long long) b->cur_ev->done, (unsigned long long) b->cur_ev->issued); }
                    printf("\n");
                    for (auto & op : b->q) { if (op.kind == 2) { printf("    queued wait for record %llu of event %p (done %llu)\n", (unsigned long long) op.seq, (void *) op.ev, (unsigned long long) op.ev->done); } }
                }
            }
            fflush(stdout);
            _exit(3);
        }
        last = now;
    }
}

int main(int argc, char ** argv) {
    std::thread(watchdog).detach();
    setvbuf(stdout, nullptr, _IONBF, 0);
    for (int i = 1; i < argc; ++i) { if (std::string(argv[i]) == "-v") { g_verbose = true; } }
    fixture fx;
    scenario(fx, "read-ahead only, no upload stream", 2, false, "64", 3, false, false, 0.0);
    scenario(fx, "level 1, transit of 16 slots", 1, false, "64", 16, true, true, 0.0);
    scenario(fx, "level 2, transit of 16 slots", 2, false, "64", 16, true, true, 0.0);
    // the uploads are slow and late: only the events keep the copy out behind the upload
    g_up_jitter = 3000;
    scenario(fx, "level 2, slow upload stream", 2, false, "64", 8, true, true, 0.0);
    g_up_jitter = 150;
    scenario(fx, "level 2, transit of 3 slots (a tensor is more than 3 segments)", 2, false, "12", 12, true, true, 0.0);
    scenario(fx, "level 2, transit of 2 slots", 2, false, "8", 12, true, true, 0.0);
    scenario(fx, "level 2, transit of 1 slot: not set up", 2, false, "4", 3, true, false, 0.0);
    scenario(fx, "level 2, verify (read back every copy out of the transit)", 2, true, "64", 4, true, true, 0.0);
    faults(fx);
    shutdown_in_flight(fx);
    printf(n_failed ? "FAILED %d\n" : "ALL OK\n", n_failed);
    return n_failed != 0;
}
