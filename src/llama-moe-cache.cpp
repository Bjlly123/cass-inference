#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-host-tier.h"
#include "llama-moe-resize.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert
    uint64_t n_evict = 0;         // cached experts replaced by a miss, for the statistics

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.resize(n_slots);
        prev.resize(n_slots);
        next.resize(n_slots);
        list_of.resize(n_slots);
        crf.resize((size_t) n_layer*n_expert);
        last_use.resize((size_t) n_layer*n_expert);
        clock.resize(n_layer);
        clear();
        seen.assign(n_expert, 0);
    }

    // the state after init(), without allocating: no slot holds an expert (all in the first list), no expert is cached, no statistics
    // the slot maps keep their memory (the layers that have one read n_expert entries of it)
    void clear() {
        for (int32_t s = 0; s < n_slots; ++s) {
            key_of[s] = -1;
            prev[s]   = s - 1;
            next[s]   = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        std::fill(list_of.begin(), list_of.end(), 0);
        n_filled = 0;
        std::fill(crf.begin(), crf.end(), 0.0f);
        std::fill(last_use.begin(), last_use.end(), -1);
        std::fill(clock.begin(), clock.end(), 0);
        for (int32_t * slots : slot_map) {
            if (slots != nullptr) {
                std::fill(slots, slots + n_expert, empty);
            }
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // move slot s to the least recently used end (the head) of list c: where an emptied slot belongs
    void move_to_head(int32_t s, int c) {
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = -1;
        next[s] = head[c];
        if (head[c] >= 0) {
            prev[head[c]] = s;
        } else {
            tail[c] = s;
        }
        head[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
                n_evict++;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
        // a whole expert that the host tier holds: its entry, pinned for this range (the reader releases it), the bytes come from the tier and src is only where they would be
        uint32_t        tier_h = llama_moe_host_tier::none;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
        size_t          got = 0;      // set by the thread that read it: the bytes that the reads returned, in all the calls it took (a retry reads some bytes again)
        size_t          span = 0;     // set by it: the bytes from the start of the piece that the calls covered (got minus what the retries returned twice)
        uint8_t         rejected = 0; // set by it: the read succeeded and the verification rejected the bytes (they are not uploaded)
        size_t          part0 = 0;  // a piece of host tier experts: its parts in tier_parts (the slot gets their bytes, no read), n_parts = 0 for a read
        uint32_t        n_parts = 0;
    };

    // an expert of the host tier that a piece copies into its slot
    struct tier_part {
        uint32_t handle;
        size_t   size;
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the host expert tier (LLAMA_MOE_HOST_TIER_MIB), nullptr = off: the reads that finish are admitted to it, and ranges that hold a tier entry are copied from it
    llama_moe_host_tier * tier = nullptr;
    // pieces are cut at expert boundaries so that each expert is admitted by the read that holds it; off for the ubatches that the tier does not serve (above
    // LLAMA_MOE_HOST_TIER_MAX_BATCH): they read with the piece boundaries of a build without a tier and admit the whole experts that a completed piece holds
    bool tier_cut = true;
    std::vector<tier_part> tier_parts; // of the pieces of the current upload

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__)
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__)
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    // got: the bytes that the calls returned in all (a read that continues at an aligned offset returns some bytes twice; more than n_need if the file grew)
    static bool read_piece(const piece & p, size_t & got, size_t & span) {
        got  = 0;
        span = 0;
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t done = 0;
        size_t ret  = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            ret += (size_t) n;
            if (done + (size_t) n >= p.n_need) {
                got  = ret;
                span = std::min(p.size, done + (size_t) n);
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            bool res = true;
            size_t got = 0;
            size_t span = 0;
            uint8_t rej = 0;
            if (p.n_parts > 0) {
                res = copy_parts(p);
            } else if (p.src != nullptr && bad_flags && flag_bad(find(p.src, 1))) {
                // the file was rejected after this piece was queued: it is not read, its bytes are uploaded from the mapping (rej = 2: skipped, nothing was read)
                res = false;
                rej = 2;
            } else {
                res = read_piece(p, got, span);
                // with a verification mode, what was read is compared with the mapping before the piece can be published (its upload is not issued before)
                if (res && tier != nullptr && tier->verify && p.src != nullptr && memcmp(p.buf + p.skew, p.src, p.n) != 0) {
                    tier->count_verify_bad();
                    publish_bad(find(p.src, 1)); // the file is flagged at the detection: the queued reads of it are not started
                    tier->disable();
                    res = false;
                    rej = 1;
                }
                // the experts that the read holds entirely go to the tier, before the slot can be reused (the upload from it is not issued before the piece is marked read)
                if (res && tier != nullptr && p.src != nullptr) {
                    try {
                        res = admit_span(tier, p.src, p.buf + p.skew, p.n); // false: the bytes are not the mapping's, the piece failed and is uploaded from the mapping
                    } catch (...) {
                        // no room in memory for the bookkeeping: the experts are uploaded, not kept
                    }
                }
            }
            lock.lock();
            state[i] = res ? 1 : 2;
            pieces[i].got = got;
            pieces[i].span = span;
            pieces[i].rejected = rej;
            cv_done.notify_all();
        }
    }

    // the experts that lie entirely in the n bytes at src (a range of a mapping) whose bytes are at data, into the tier
    // false if a verification found that the bytes differ from the mapping (the tier is then disabled)
    static bool admit_span(llama_moe_host_tier * tier, const uint8_t * src, const uint8_t * data, size_t n) {
        llama_moe_host_tier::expert_ref first;
        const size_t n_exp = tier->whole_experts(src, n, first);
        for (size_t k = 0; k < n_exp; ++k) {
            const uint8_t * a = first.addr + k*first.size;
            if (tier->verify && memcmp(data + (a - src), a, first.size) != 0) {
                // what was read is not what the mapping holds: nothing from this file is kept, and what is kept of it is dropped
                tier->count_verify_bad();
                tier->disable();
                return false;
            }
            tier->admit(a, data + (a - src), first.size);
        }
        return true;
    }

    // a piece of tier experts: their bytes into the slot, one after the other (the entries are pinned by the caller)
    bool copy_parts(const piece & p) const {
        size_t off = 0;
        for (uint32_t k = 0; k < p.n_parts; ++k) {
            const tier_part & t = tier_parts[p.part0 + k];
            if (!tier->read(t.handle, p.buf + off, 0, t.size)) {
                return false; // not a pinned entry of this size: the piece is uploaded from the mapping
            }
            off += t.size;
        }
        if (tier->verify && memcmp(p.buf, p.src, off) != 0) {
            tier->count_verify_bad();
            tier->disable();
            LLAMA_LOG_ERROR("%s: the bytes of the host tier differ from the mapping, uploading from the mapping\n", __func__);
            return false;
        }
        return true;
    }

    // the counters of the large ubatch being copied, nullptr unless LLAMA_MOE_PREFILL_PROFILE is set
    llama_moe_prefill_profile * prof = nullptr;

    // set by the read-ahead: uploads the range from staging memory that holds its bytes and returns true, or returns false
    // it may serve a part of the range and add the rest, as ranges, to the last argument (then it returns true)
    std::function<bool(ggml_backend_t, const range &, std::vector<range> &)> staged;
    // called when upload() returns or throws after it may have served ranges: records when the uploads from the staging memory are done
    std::function<void(ggml_backend_t)> staged_fence;

    // files whose staged bytes differed from the mapping (read-ahead verification): nothing is read from them with direct I/O or staged any more,
    // their uploads come from the mapping, also after the read-ahead is switched off and for ranges that were queued before the file was rejected
    // owned here, not by the read-ahead, so that tearing the read-ahead down cannot forget a rejection; used only by the thread that issues the uploads
    // without a host tier this is the whole record, as it was (a set, used by the thread that issues the uploads only)
    std::unordered_set<const file *> bad_files;
    // with a host tier: one atomic flag per file, allocated when the tier is set up (set_flags, before the tier is published), so that recording a rejection allocates
    // nothing and cannot fail, and the read threads can look at it; bad_files is then not used
    std::unique_ptr<std::atomic<bool>[]> bad_flags;
    std::atomic<bool> any_bad_flag{false};

    // allocates the flags (may throw: called before anything is published)
    void set_flags() {
        if (bad_flags) {
            return;
        }
        auto flags = std::make_unique<std::atomic<bool>[]>(files.size());
        for (size_t i = 0; i < files.size(); ++i) {
            flags[i].store(false);
        }
        bad_flags = std::move(flags);
    }
    // the flag of a file, for the threads that read (false without flags)
    bool flag_bad(const file * f) const {
        return bad_flags && f != nullptr && any_bad_flag.load(std::memory_order_acquire) && bad_flags[(size_t) (f - files.data())].load(std::memory_order_acquire);
    }
    // publishes the rejection of f as soon as a read thread detects it (with flags only)
    void publish_bad(const file * f) noexcept {
        if (bad_flags && f != nullptr) {
            bad_flags[(size_t) (f - files.data())].store(true, std::memory_order_release);
            any_bad_flag.store(true, std::memory_order_release);
        }
    }
    bool any_bad() const {
        return bad_flags ? any_bad_flag.load(std::memory_order_acquire) : !bad_files.empty();
    }
    bool is_bad(const file * f) const {
        return bad_flags ? flag_bad(f) : bad_files.count(f) > 0;
    }

    // a file whose bytes differ from its mapping: nothing is staged from it, and the host tier (which may hold bytes of it) is dropped and no longer used
    void reject_file(const file * f) {
        if (bad_flags) {
            publish_bad(f); // allocates nothing
        } else {
            bad_files.insert(f);
        }
        if (tier != nullptr) {
            tier->disable();
        }
    }

    // the ranges of experts that the host tier holds (tier_h) are uploaded from it, the others as below
    // the pins of the tier entries of the ranges belong to this call from its start to its end, whichever way it ends: they are released here and tier_h is cleared,
    // so that the caller, which may hold the ranges afterwards, cannot release them again
    void upload(ggml_backend_t backend, std::vector<range> & all_ranges) {
        if (tier == nullptr) {
            upload_impl(backend, all_ranges, nullptr);
            return;
        }
        struct unpin {
            llama_moe_host_tier * tier;
            std::vector<range> & ranges;
            ~unpin() {
                for (range & r : ranges) {
                    if (r.tier_h != llama_moe_host_tier::none) {
                        tier->release(r.tier_h);
                        r.tier_h = llama_moe_host_tier::none;
                    }
                }
            }
        } guard{ tier, all_ranges };
        // a tier that was disabled (a file or an entry was found to differ from its mapping, possibly by another context) is not used by the uploads that were queued
        // before: their ranges are read like any other
        const bool off = tier->is_disabled();
        size_t n_hits = 0;
        for (const range & r : all_ranges) {
            n_hits += !off && r.tier_h != llama_moe_host_tier::none;
        }
        if (n_hits == 0) {
            upload_impl(backend, all_ranges, nullptr);
            return;
        }
        // copies of the ranges (the pins stay with all_ranges)
        std::vector<range> plain;
        std::vector<range> hits;
        plain.reserve(all_ranges.size() - n_hits);
        hits.reserve(n_hits);
        for (const range & r : all_ranges) {
            if (!off && r.tier_h != llama_moe_host_tier::none) {
                hits.push_back(r);
            } else {
                plain.push_back(r);
                plain.back().tier_h = llama_moe_host_tier::none; // the pin stays with all_ranges
            }
        }
        upload_impl(backend, plain, &hits);
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload_impl(ggml_backend_t backend, const std::vector<range> & all_ranges, const std::vector<range> * hits) {
        const bool pf = prof != nullptr;

        // the ranges whose bytes the read-ahead has read (or is reading) are uploaded from its staging memory, the others are read below
        std::vector<range> rest;
        const std::vector<range> * todo = &all_ranges;
        struct fence_guard {
            moe_cache_reader & r;
            ggml_backend_t     be;
            bool               on;
            ~fence_guard() {
                if (on && r.staged_fence) {
                    r.staged_fence(be);
                }
            }
        } fence{ *this, backend, (bool) staged && ok };
        if (staged && ok) {
            for (const range & r : all_ranges) {
                if (!staged(backend, r, rest)) {
                    rest.push_back(r);
                }
            }
            if (rest.empty() && (hits == nullptr || hits->empty())) {
                return;
            }
            todo = &rest;
        }
        const std::vector<range> & ranges = *todo;

        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                if (pf) {
                    prof->bytes_mmap += r.size;
                    prof->n_mmap++;
                }
            }
            if (hits != nullptr) {
                for (const range & r : *hits) {
                    ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                    if (pf) {
                        prof->bytes_mmap += r.size;
                        prof->n_mmap++;
                    }
                }
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr || is_bad(f)) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                if (pf) {
                    prof->bytes_mmap += r.size;
                    prof->n_mmap++;
                }
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                size_t n = std::min(r.size - done, slot_size - skew);
                if (tier != nullptr && tier_cut && n < r.size - done) {
                    n = tier->cut_at_expert(r.src + done, n); // no expert is cut between two pieces: each one is admitted by the read that holds it
                }
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        // the tier experts: consecutive ones of a tensor that go to consecutive bytes of the same destination share a slot, up to the size of a slot
        tier_parts.clear();
        if (hits != nullptr) {
            tier_parts.reserve(hits->size());
            for (size_t i = 0; i < hits->size(); ) {
                const range & r0 = (*hits)[i];
                if (const file * f = find(r0.src, r0.size); f != nullptr && is_bad(f)) {
                    // a file that was found to differ from its mapping: the queued hits of it come from the mapping
                    ggml_backend_tensor_set_async(backend, r0.dst, r0.src, r0.offs, r0.size);
                    if (pf) {
                        prof->bytes_mmap += r0.size;
                        prof->n_mmap++;
                    }
                    i++;
                    continue;
                }
                size_t total = 0;
                size_t j = i;
                while (j < hits->size() && total + (*hits)[j].size <= slot_size) {
                    const range & r = (*hits)[j];
                    if (j > i && (r.dst != r0.dst || r.offs != r0.offs + total || r.src != r0.src + total)) {
                        break;
                    }
                    tier_parts.push_back({ r.tier_h, r.size });
                    total += r.size;
                    j++;
                }
                if (j == i) {
                    // larger than a slot: the setup does not take such experts, but the bytes are still right if one gets here
                    ggml_backend_tensor_set_async(backend, r0.dst, r0.src, r0.offs, r0.size);
                    j = i + 1;
                } else {
                    piece p = {};
                    p.dst = r0.dst; p.dst_offs = r0.offs; p.src = r0.src; p.n = p.size = p.n_need = total;
                    p.part0 = tier_parts.size() - (j - i);
                    p.n_parts = (uint32_t) (j - i);
                    pieces.push_back(p);
                }
                i = j;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // every way out of this function (a throw from a log callback or an allocation included) waits for the reads that were handed to the workers:
        // they use pieces, state and the slots, which the next upload rebuilds and the destructor frees
        struct drain_on_exit {
            moe_cache_reader & r;
            ~drain_on_exit() { llama_moe_wait_done(r.mutex, r.cv_done, r.state, r.n_ready); }
        } drain_guard{ *this };

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    const int64_t t_slot = pf ? ggml_time_us() : 0;
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                    if (pf) {
                        prof->us_slot_wait += ggml_time_us() - t_slot;
                    }
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                const int64_t t_read = pf ? ggml_time_us() : 0;
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok && p.n_parts == 0 && p.rejected == 0) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
                if (pf) {
                    prof->us_read_wait += ggml_time_us() - t_read;
                }
            }
            // a piece of tier experts is submitted with the tier locked against disable(): either it is submitted before the tier is disabled, or the tier is seen disabled here
            // and the range is uploaded from the mapping (the lock is held until the upload is issued)
            std::shared_lock<std::shared_mutex> tier_lock;
            if (p.buf != nullptr && state[i] == 1 && p.n_parts > 0) {
                tier_lock = std::shared_lock<std::shared_mutex>(tier->submit_mutex);
                if (tier->is_disabled()) {
                    const std::lock_guard<std::mutex> lock(mutex);
                    state[i] = 2;
                }
            }
            if (p.buf != nullptr && state[i] == 2 && p.rejected == 1 && p.src != nullptr) {
                // the file of a rejected piece is not read with direct I/O again (see reject_file): the later pieces and uploads take it from the mapping
                if (const file * f = find(p.src, 1)) {
                    reject_file(f);
                }
            }
            if (p.buf != nullptr && state[i] == 2 && p.rejected == 1 && pf) {
                // a read that the verification rejected was read, and is not uploaded (the range is uploaded from the mapping below, not read again)
                const size_t span = std::max(p.span, p.skew + p.n);
                const size_t got  = std::max(p.got, span);
                prof->bytes_ssd_returned += got;
                prof->read_unused_readahead += p.n;          // the payload that was read and not used
                prof->read_padding_align += span - p.n;      // the alignment of the read
                prof->read_retry_discarded += got - span;
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                if (p.n_parts > 0) {
                    // from the tier: host memory to the slot, no read of the SSD
                    if (pf) {
                        prof->bytes_tier += p.n;
                        prof->n_tier++;
                    }
                } else {
                    bytes += p.n;
                    if (pf) {
                        prof->bytes_direct += p.n;
                        prof->n_direct++;
                        prof->n_ssd_reads++;
                        prof->bytes_ssd_read += p.size; // as before: the aligned size
                        const size_t span = std::max(p.span, p.skew + p.n);
                        const size_t got  = std::max(p.got, span);
                        prof->bytes_ssd_returned += got;
                        prof->read_used += p.n;
                        prof->read_padding_align += span - p.n;
                        prof->read_retry_discarded += got - span;
                    }
                }
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
                if (pf) {
                    prof->bytes_mmap += p.n;
                    prof->n_mmap++;
                }
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// reads the host experts of the next expert tensors of a large ubatch from the model files into pinned staging memory, before their copy starts
// the device copy of an expert tensor is reused by the next one, so its upload cannot start before the compute that reads the previous one is done,
// but the SSD read can run during that compute: the upload then comes from RAM, and the reads of the other tensors overlap it
// a job is the extents of one tensor in an arena of the staging buffer, read by its own threads, in the order they were planned
// an upload is served from a job only if the host bytes it uploads lie in an extent of the job (same mapping address), so what is staged and
// when it was planned cannot change the bytes that are uploaded
struct moe_cache_readahead {
    static constexpr int32_t n_threads = 8;

    struct run {
        const uint8_t * src;    // the extent in the mapping
        size_t          len;
        size_t          skew;   // of src in the aligned read
        size_t          off;    // of the aligned read in the arena
        size_t          piece0; // first piece of the extent
        // with the host tier: the whole experts of the extent (it starts at an expert), and the first of them in job::adm
        size_t          n_exp    = 0;
        size_t          exp_size = 0;
        size_t          exp_base = 0;
    };

    // LLAMA_MOE_UPLOAD_STREAM: a piece of a run of experts that is uploaded to the transit buffer in one copy
    struct seg {
        size_t  run;                // of the job
        size_t  off;                // in the run
        size_t  n;                  // bytes
        size_t  piece0;             // the pieces of the job that hold its bytes
        size_t  piece1;
        int32_t slot  = -1;         // of the transit buffer, once taken
        uint8_t state = 0;          // 0 = not uploaded, 1 = in a slot, 2 = done with: served or given up
    };

    struct job {
        int64_t             pos   = -1;      // of the tensor in the order of the large-batch copies, -1 if the job is free
        const ggml_tensor * w     = nullptr;
        uint8_t           * arena = nullptr;
        std::vector<run>    runs;
        std::vector<moe_cache_reader::piece> pieces;
        std::vector<uint8_t> state;          // of each piece: 0 = pending, 1 = read, 2 = failed or cancelled
        size_t n_taken = 0;
        size_t n_done  = 0;
        size_t planned = 0;                  // bytes of the extents
        size_t used    = 0;                  // of which uploaded
        size_t cancelled = 0;                // aligned bytes of the pieces that were dropped before a thread took them (with the mutex)
        std::vector<uint8_t> adm;            // with the host tier: of each whole expert of the runs, 1 once it was admitted (with the mutex)
        // with the host tier: the experts that were left out of the extents because the tier held them, pinned until the job is released, by expert; the copy of the
        // tensor takes exactly these from the tier, whatever the tier holds by then
        bool tier_planned = false;
        std::vector<std::pair<int64_t, uint32_t>> tier_plan;
        bool   queued  = false;              // has pieces that no thread has taken
        bool   issued  = false;              // an upload from the arena was issued since the job started
        bool   ev_rec  = false;              // ev was recorded after the uploads
        bool   unfenced = false;             // uploads from the arena were issued after the last record of ev
        ggml_backend_event_t ev = nullptr;   // done when the uploads from the arena are done
        std::vector<seg>    segs;            // with the transit: the segments of the runs in order, of run r from run_seg0[r]
        std::vector<size_t> run_seg0;
        size_t seg_next  = 0;                // the next segment the uploader takes
        int    n_busy    = 0;                // segments the uploader is issuing
        bool   tr_closed = false;            // nothing more is uploaded to the transit for it: its tensor is being or was copied
    };

    // the transit buffer on the device: slots of tr_seg_size bytes that the uploader fills from the arenas on its own stream and that the copy of a tensor
    // empties into the device copy with a device-to-device copy on the stream of the compute
    // a slot is free -> uploading (the uploader is issuing the copy) -> ready (the copy and its event ev_up are issued) -> served (the copy out of it is issued and
    // ev_cons is recorded after it on the stream of the compute) -> uploading again, after the uploader's stream has waited for ev_cons
    // ready -> free when the job is released without having served it (the bytes were never visible)
    static constexpr size_t tr_seg_size = 4ull*1024*1024;
    struct tr_slot {
        uint8_t state = 0;                   // 0 = free, 1 = uploading, 2 = ready, 3 = served
        job *   owner = nullptr;
        size_t  seg   = 0;                   // of the owner
        size_t  n     = 0;                   // bytes uploaded
        size_t  served = 0;                  // bytes copied out
        bool    up_rec    = false;           // ev_up was recorded after the upload
        bool    cons_rec  = false;           // ev_cons was recorded after the copy out
        bool    wait_cons = false;           // the upload must follow the copy out that ev_cons marks
        bool    waited    = false;           // the stream of the compute waits for ev_up
        bool    used_cb   = false;           // listed in tr_used
        ggml_backend_event_t ev_up   = nullptr;
        ggml_backend_event_t ev_cons = nullptr;
    };

    moe_cache_reader & rd;
    llama_moe_host_tier * tier = nullptr; // set by the cache after the construction: the reads that finish are admitted, the plans of the jobs are released to it
    ggml_backend_t backend;
    ggml_backend_buffer_ptr buf;
    uint8_t * base       = nullptr;
    size_t    arena_size = 0;
    size_t    align      = 1;
    bool      ok         = false;
    std::vector<job> jobs; // never resized after the constructor, the threads keep pointers to them
    job * cur = nullptr;   // the job of the tensor being copied
    llama_moe_prefill_profile * prof = nullptr;

    // LLAMA_MOE_PREFILL_READAHEAD_VERIFY: compare the staged bytes with the mapping before uploading them, for tests (it reads the mapping)
    bool   verify    = false;
    size_t n_checked = 0;
    size_t n_bad     = 0;

    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::deque<job *> queue;
    bool stop = false;

    // LLAMA_MOE_UPLOAD_STREAM
    bool tr_on   = false;
    bool tr_stop = false;
    bool tr_failed = false;                   // the uploader stopped after a failure that it could not fence: no slot is taken any more
    int  up_ready = 0;                        // the uploader thread: 0 = starting, 1 = it can use the device, -1 = it cannot
    ggml_backend_ptr        up_be;            // a second backend instance on the device: a second stream, used by the uploader thread only
    ggml_backend_buffer_ptr tr_buf;
    ggml_tensor             tr_t = {};        // the whole transit buffer as a tensor, the base of the views
    ggml_tensor             tv_src = {};      // views for the copies out of the transit, used by the thread of the copy callback only
    ggml_tensor             tv_dst = {};
    std::vector<tr_slot>    tr_slots;
    size_t                  tr_next = 0;
    std::vector<size_t>     tr_used;          // slots the current copy served from
    std::thread             up_thread;
    // counters, with the mutex; moved to the profile when a job is released
    size_t c_tr_up = 0;                       // bytes uploaded to the transit
    size_t c_tr_served = 0;                   // bytes copied out of it
    size_t c_tr_wasted = 0;                   // uploaded and never copied out

    moe_cache_readahead(moe_cache_reader & rd, ggml_backend_t backend, size_t arena_bytes, int32_t n_jobs) : rd(rd), backend(backend) {
        try {
            init(arena_bytes, n_jobs);
        } catch (...) {
            // no thread is left running and no event is kept: the caller sees ok = false and goes on with the plain reader
            shutdown();
            ok = false;
        }
    }

    void init(size_t arena_bytes, int32_t n_jobs) {
        for (const auto & f : rd.files) {
            align = std::max(align, f.align);
        }
        arena_size = GGML_PAD(arena_bytes, align);
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
        if (buft == nullptr || n_jobs < 1) {
            return;
        }
        buf.reset(ggml_backend_buft_alloc_buffer(buft, n_jobs*arena_size + align));
        uint8_t * p = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
        if (p == nullptr) {
            buf.reset();
            return;
        }
        base = (uint8_t *) GGML_PAD((uintptr_t) p, align);
        jobs.resize(n_jobs);
        for (int32_t i = 0; i < n_jobs; ++i) {
            jobs[i].arena = base + (size_t) i*arena_size;
            jobs[i].ev    = ggml_backend_event_new(dev);
            if (jobs[i].ev == nullptr) {
                // the arena cannot be reused without knowing when its uploads are done
                shutdown();
                return;
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        ok = true;
    }

    // stops and joins the threads that were started, frees the events
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        cv_done.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers.clear();
        shutdown_transit();
        // the backend may already be freed, the events belong to the device
        for (job & j : jobs) {
            if (j.ev) {
                if (j.ev_rec) {
                    ggml_backend_event_synchronize(j.ev);
                }
                ggml_backend_event_free(j.ev);
                j.ev = nullptr;
            }
        }
    }

    ~moe_cache_readahead() {
        if (verify) {
            LLAMA_LOG_INFO("%s: read-ahead verify: %zu uploads compared with the mapping, %zu different\n", __func__, n_checked, n_bad);
        }
        shutdown();
        // the tier belongs to the model and outlives this: the entries that the jobs still pin are released
        if (tier != nullptr) {
            for (job & j : jobs) {
                for (const auto & [e, h] : j.tier_plan) {
                    tier->release(h);
                }
                j.tier_plan.clear();
            }
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || !queue.empty(); });
            if (stop) {
                return;
            }
            job * j = queue.front();
            const size_t i = j->n_taken++;
            if (j->n_taken == j->pieces.size()) {
                queue.pop_front();
                j->queued = false;
            }
            const moe_cache_reader::piece p = j->pieces[i];
            lock.unlock();
            size_t got = 0;
            size_t span = 0;
            bool res = moe_cache_reader::read_piece(p, got, span);
            uint8_t rej = 0;
            // with a verification mode the bytes are compared with the mapping BEFORE the piece is published: no upload (arena, transit, tier) can use bytes that
            // were not compared, and a piece that fails is never ready
            if (res && tier != nullptr && tier->verify && !piece_matches(*j, i, p)) {
                tier->count_verify_bad();
                tier->disable();
                res = false;
                rej = 1;
            }
            lock.lock();
            j->state[i] = res ? 1 : 2;
            j->pieces[i].got = got;
            j->pieces[i].span = span;
            j->pieces[i].rejected = rej;
            std::vector<admit_item> adm; // the experts that this read completed
            if (res && tier != nullptr && !j->adm.empty()) {
                try {
                    collect_admit(*j, i, adm);
                } catch (...) {
                    adm.clear(); // no memory for the list: these experts are not kept
                }
            }
            if (!adm.empty()) {
                // the job is not released before this piece is counted as done: the arena stays as it is while the experts are copied out of it
                cv_done.notify_all();
                lock.unlock();
                for (const admit_item & a : adm) {
                    tier->admit(a.addr, a.data, a.size); // does not throw
                }
                lock.lock();
            }
            j->n_done++;
            cv_done.notify_all();
        }
    }

    struct admit_item {
        const uint8_t * addr; // of the expert in the mapping
        const uint8_t * data; // its bytes in the arena
        size_t          size;
    };

    // the bytes of the extent that piece i of the job holds, against the mapping (the job's runs do not change while it is in use)
    static bool piece_matches(const job & j, size_t i, const moe_cache_reader::piece & p) {
        size_t ri = 0;
        while (ri + 1 < j.runs.size() && j.runs[ri + 1].piece0 <= i) {
            ri++;
        }
        const run & rn = j.runs[ri];
        const size_t lo = (i - rn.piece0)*moe_cache_reader::slot_size; // of the piece in the aligned read of the run
        const size_t a  = std::max(lo, rn.skew);
        const size_t b  = std::min(lo + std::min(p.size, p.n_need), rn.skew + rn.len);
        return b <= a || memcmp(p.buf + (a - lo), rn.src + (a - rn.skew), b - a) == 0;
    }

    // with the mutex: the whole experts of the runs that piece i belongs to, whose pieces are all read and that were not admitted yet; marks them
    void collect_admit(job & j, size_t i, std::vector<admit_item> & out) {
        // the run of the piece: runs are in the order of their pieces
        size_t ri = 0;
        while (ri + 1 < j.runs.size() && j.runs[ri + 1].piece0 <= i) {
            ri++;
        }
        const run & rn = j.runs[ri];
        if (rn.n_exp == 0) {
            return;
        }
        const size_t slot = moe_cache_reader::slot_size;
        const size_t k    = i - rn.piece0;
        // the bytes of the piece in the coordinates of the extent
        const size_t lo = k*slot > rn.skew ? k*slot - rn.skew : 0;
        const size_t hi = (k + 1)*slot > rn.skew ? (k + 1)*slot - rn.skew : 0;
        if (hi <= lo) {
            return;
        }
        const size_t e0 = lo/rn.exp_size;
        const size_t e1 = std::min(rn.n_exp - 1, (hi - 1)/rn.exp_size);
        for (size_t e = e0; e <= e1 && e < rn.n_exp; ++e) {
            if (j.adm[rn.exp_base + e] != 0) {
                continue;
            }
            const size_t p0 = (rn.skew + e*rn.exp_size)/slot;
            const size_t p1 = (rn.skew + (e + 1)*rn.exp_size - 1)/slot;
            bool all = true;
            for (size_t q = p0; q <= p1 && all; ++q) {
                all = rn.piece0 + q < j.state.size() && j.state[rn.piece0 + q] == 1;
            }
            if (all) {
                j.adm[rn.exp_base + e] = 1;
                out.push_back({ rn.src + e*rn.exp_size, j.arena + rn.off + rn.skew + e*rn.exp_size, rn.exp_size });
            }
        }
    }

    job * find(int64_t pos) {
        for (job & j : jobs) {
            if (j.pos == pos) {
                return &j;
            }
        }
        return nullptr;
    }

    job * acquire() {
        return find(-1);
    }

    // starts reading the extents (addresses in the mappings, and their sizes) into the arena of j, the first ones that fit
    // returns false if there is nothing to read (or if the job could not be prepared: it is then free)
    // the job is published to the threads only after everything that can throw is done
    bool submit(job & j, int64_t pos, const ggml_tensor * w, const std::vector<std::pair<const uint8_t *, size_t>> & extents) {
        try {
            j.runs.clear();
            j.pieces.clear();
            j.planned = 0;
            j.used    = 0;
            j.cancelled = 0;
            j.n_taken = 0;
            j.n_done  = 0;
            j.issued  = false;
            size_t off = 0;
            for (const auto & [src, len] : extents) {
                const moe_cache_reader::file * f = rd.find(src, len);
                if (f == nullptr || len == 0 || rd.is_bad(f)) {
                    continue;
                }
                const size_t offs   = (size_t) (src - f->addr);
                const size_t skew   = offs & (f->align - 1);
                const size_t start  = offs - skew;
                const size_t n_read = GGML_PAD(skew + len, f->align);
                if (off + n_read > arena_size) {
                    break;
                }
                j.runs.push_back({ src, len, skew, off, j.pieces.size() });
                for (size_t done = 0; done < n_read; done += moe_cache_reader::slot_size) {
                    const size_t n = std::min(moe_cache_reader::slot_size, n_read - done);
                    j.pieces.push_back({ f->fd, start + done, n, std::min(n, f->size - (start + done)), f->align, j.arena + off + done, nullptr, 0, nullptr, 0, 0 });
                }
                j.planned += len;
                off = GGML_PAD(off + n_read, align);
            }
            if (j.pieces.empty()) {
                j.runs.clear();
                return false;
            }
            j.adm.clear();
            if (tier != nullptr) {
                // the whole experts of each extent, to be admitted to the tier as their reads finish
                size_t n_adm = 0;
                for (run & rn : j.runs) {
                    llama_moe_host_tier::expert_ref first;
                    const size_t n = tier->whole_experts(rn.src, rn.len, first);
                    if (n > 0 && first.addr == rn.src) {
                        rn.n_exp    = n;
                        rn.exp_size = first.size;
                        rn.exp_base = n_adm;
                        n_adm += n;
                    }
                }
                if (n_adm > 0) {
                    j.adm.assign(n_adm, 0);
                }
            }
            j.segs.clear();
            j.run_seg0.clear();
            j.seg_next  = 0;
            j.n_busy    = 0;
            j.tr_closed = false;
            if (tr_on) {
                for (size_t ri = 0; ri < j.runs.size(); ++ri) {
                    const run & rn = j.runs[ri];
                    j.run_seg0.push_back(j.segs.size());
                    for (size_t off = 0; off < rn.len; off += tr_seg_size) {
                        const size_t n = std::min(tr_seg_size, rn.len - off);
                        seg s;
                        s.run    = ri;
                        s.off    = off;
                        s.n      = n;
                        s.piece0 = rn.piece0 + (rn.skew + off)/moe_cache_reader::slot_size;
                        s.piece1 = rn.piece0 + (rn.skew + off + n - 1)/moe_cache_reader::slot_size;
                        j.segs.push_back(s);
                    }
                }
            }
            std::vector<uint8_t> state(j.pieces.size(), 0);
            {
                std::lock_guard<std::mutex> lock(mutex);
                queue.push_back(&j); // may throw: nothing is published yet
                j.state  = std::move(state);
                j.queued = true;
                j.pos    = pos;
                j.w      = w;
            }
        } catch (...) {
            // the uploader reads these under the mutex
            std::lock_guard<std::mutex> lock(mutex);
            j.runs.clear();
            j.pieces.clear();
            j.state.clear();
            j.adm.clear();
            j.segs.clear();
            j.run_seg0.clear();
            j.queued = false;
            j.pos    = -1;
            j.w      = nullptr;
            return false;
        }
        cv_work.notify_all();
        cv_done.notify_all(); // the uploader
        return true;
    }

    // ---- LLAMA_MOE_UPLOAD_STREAM ------------------------------------------------------------------------------------------------------------------

    // the transit buffer of bytes on the device and the uploader thread; false if it cannot be had (the read-ahead then works as without it)
    bool init_transit(size_t bytes) {
        try {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            const size_t n = bytes/tr_seg_size;
            if (!ok || n < 2) {
                return false;
            }
            up_be.reset(ggml_backend_dev_init(dev, nullptr));
            ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
            tr_buf.reset(up_be && buft ? ggml_backend_buft_alloc_buffer(buft, n*tr_seg_size) : nullptr);
            void * base = tr_buf ? ggml_backend_buffer_get_base(tr_buf.get()) : nullptr;
            if (base == nullptr) {
                shutdown_transit();
                return false;
            }
            tr_t = {};
            tr_t.type   = GGML_TYPE_I8;
            tr_t.buffer = tr_buf.get();
            tr_t.data   = base;
            tr_t.ne[0]  = (int64_t) (n*tr_seg_size);
            tr_t.ne[1]  = tr_t.ne[2] = tr_t.ne[3] = 1;
            tr_t.nb[0]  = 1;
            tr_t.nb[1]  = tr_t.nb[2] = tr_t.nb[3] = n*tr_seg_size;
            tr_slots.resize(n);
            tr_used.reserve(n); // a slot is listed once per copy: listing a slot cannot throw
            for (tr_slot & sl : tr_slots) {
                sl.ev_up   = ggml_backend_event_new(dev);
                sl.ev_cons = ggml_backend_event_new(dev);
                if (sl.ev_up == nullptr || sl.ev_cons == nullptr) {
                    shutdown_transit();
                    return false;
                }
            }
            tr_stop  = false;
            up_ready = 0;
            up_thread = std::thread([this] { uploader(); });
            {
                // the thread says whether it has the device; if it has not, nothing uses the stream
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return up_ready != 0; });
                if (up_ready < 0) {
                    lock.unlock();
                    shutdown_transit();
                    return false;
                }
            }
            tr_on = true;
            return true;
        } catch (...) {
            try {
                shutdown_transit();
            } catch (...) {
            }
            return false;
        }
    }

    size_t tr_bytes() const {
        return tr_buf ? ggml_backend_buffer_get_size(tr_buf.get()) : 0;
    }

    // the device bytes that the transit buffer of an upload stream has, from the bytes asked for (LLAMA_MOE_UPLOAD_TRANSIT_MIB, else twice the largest tensor of the experts, at most 512 MiB):
    // whole slots, 0 when there are fewer than two (the stream is not set up then); the one place of this formula, init_transit allocates what it gives
    static size_t transit_size(size_t arena, const char * env_tr) {
        const size_t big = (size_t) 512*1024*1024;
        size_t bytes = std::min(big, 2*(arena - 8*1024*1024));
        if (env_tr != nullptr && *env_tr != '\0') {
            bytes = (size_t) std::max(0, atoi(env_tr))*1024*1024;
        }
        const size_t n = bytes/tr_seg_size;
        return n >= 2 ? n*tr_seg_size : 0;
    }

    // stops the uploader, waits for the device work that uses the transit buffer and the arenas, frees the transit buffer and its events and the second backend
    void shutdown_transit() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            tr_stop = true;
        }
        cv_done.notify_all();
        if (up_thread.joinable()) {
            up_thread.join();
        }
        tr_on = false;
        // the stream of the uploads and the stream of the compute (through the events of the copies out) are done with the buffer
        if (up_be) {
            ggml_backend_synchronize(up_be.get());
        }
        for (tr_slot & sl : tr_slots) {
            if (sl.ev_up) {
                if (sl.up_rec) {
                    ggml_backend_event_synchronize(sl.ev_up);
                }
                ggml_backend_event_free(sl.ev_up);
            }
            if (sl.ev_cons) {
                if (sl.cons_rec) {
                    ggml_backend_event_synchronize(sl.ev_cons);
                }
                ggml_backend_event_free(sl.ev_cons);
            }
        }
        tr_slots.clear();
        tr_used.clear();
        tr_buf.reset();
        up_be.reset();
    }

    // the next segment to upload to the transit: of the open job with the lowest position (the order of the copies), the first one whose reads are done, when a slot is
    // free; takes the slot (the mutex is held)
    // a segment whose read is still pending is skipped, so that a slow read does not hold up the later ones; then one slot stays free for it
    bool pick(job *& jp, size_t & si, size_t & idx) {
        if (tr_failed) {
            return false;
        }
        for (;;) {
            job * best = nullptr;
            for (job & j : jobs) {
                if (j.pos >= 0 && !j.tr_closed && j.seg_next < j.segs.size() && (best == nullptr || j.pos < best->pos)) {
                    best = &j;
                }
            }
            if (best == nullptr) {
                return false;
            }
            job & j = *best;
            while (j.seg_next < j.segs.size() && j.segs[j.seg_next].state != 0) {
                j.seg_next++;
            }
            bool skipped = false;
            for (size_t i = j.seg_next; i < j.segs.size(); ++i) {
                seg & s = j.segs[i];
                if (s.state != 0) {
                    continue;
                }
                bool pending = false;
                bool failed  = false;
                for (size_t k = s.piece0; k <= s.piece1; ++k) {
                    pending = pending || j.state[k] == 0;
                    failed  = failed  || j.state[k] == 2;
                }
                if (failed) {
                    // a failed or cancelled read: the segment is not uploaded, its copy reads the arena path or the file
                    s.state = 2;
                    continue;
                }
                if (pending) {
                    skipped = true;
                    continue;
                }
                size_t n_free = 0;
                for (const tr_slot & sl : tr_slots) {
                    n_free += sl.state == 0 || sl.state == 3;
                }
                if (n_free == 0 || (skipped && n_free < 2)) {
                    return false;
                }
                for (size_t k = 0; k < tr_slots.size(); ++k) {
                    const size_t x = (tr_next + k) % tr_slots.size();
                    tr_slot & sl = tr_slots[x];
                    if (sl.state != 0 && sl.state != 3) {
                        continue;
                    }
                    sl.state     = 1;
                    sl.owner     = &j;
                    sl.seg       = i;
                    sl.n         = s.n;
                    sl.served    = 0;
                    sl.wait_cons = sl.cons_rec;
                    sl.cons_rec  = false;
                    sl.up_rec    = false;
                    sl.waited    = false;
                    sl.used_cb   = false;
                    s.slot  = (int32_t) x;
                    s.state = 1;
                    j.n_busy++;
                    tr_next = (x + 1) % tr_slots.size();
                    jp  = &j;
                    si  = i;
                    idx = x;
                    return true;
                }
            }
            if (skipped) {
                return false; // reads are pending: wait for them
            }
            j.seg_next = j.segs.size(); // nothing left in this job: the next one
        }
    }

    // the uploader thread: copies the segments whose reads are done from the arenas to the transit buffer, on its own stream, in the order they will be needed
    // it never waits for the stream of the compute on the host: a slot that was copied out is waited for on the device (ev_cons)
    void uploader() {
        // the calls of a device API act on the current device of the calling thread, which is the first device for a new thread: allocating a buffer on the device makes
        // it the current device of this thread (the backends set it in their buffer functions), as the thread that decodes has it
        // without it the thread must not use the stream: init_transit waits for the answer
        bool have_device = false;
        try {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_ptr probe(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), 4096));
            have_device = (bool) probe;
        } catch (...) {
        }
        if (!have_device) {
            LLAMA_LOG_WARN("%s: the upload stream thread could not allocate on the device, no upload stream\n", __func__);
        }
        std::unique_lock<std::mutex> lock(mutex);
        up_ready = have_device ? 1 : -1;
        cv_done.notify_all();
        if (!have_device) {
            return;
        }
        for (;;) {
            job * j = nullptr;
            size_t si = 0;
            size_t idx = 0;
            cv_done.wait(lock, [&] { return stop || tr_stop || pick(j, si, idx); });
            if (stop || tr_stop) {
                return;
            }
            tr_slot & sl = tr_slots[idx];
            const seg & s = j->segs[si];
            const run & rn = j->runs[s.run];
            const uint8_t * src = j->arena + rn.off + rn.skew + s.off;
            const size_t n = sl.n;
            const bool wait_cons = sl.wait_cons;
            lock.unlock();
            bool res = true;
            bool fenced = true; // the device work that was queued for this segment is known to be done, or none was queued
            try {
                if (wait_cons) {
                    ggml_backend_event_wait(up_be.get(), sl.ev_cons);
                }
                ggml_backend_tensor_set_async(up_be.get(), &tr_t, src, idx*tr_seg_size, n);
                ggml_backend_event_record(sl.ev_up, up_be.get());
            } catch (...) {
                res = false;
                // a device operation may have been queued before the failure: the slot is not written again, and the arena not reused, before they are done
                // the copy out that the slot was waiting for (its fence was cleared when the slot was taken) is waited for on the host, then the stream of the uploads
                try {
                    if (wait_cons) {
                        ggml_backend_event_synchronize(sl.ev_cons);
                    }
                    ggml_backend_synchronize(up_be.get());
                } catch (...) {
                    fenced = false;
                }
            }
            lock.lock();
            if (res) {
                sl.up_rec = true;
                sl.state  = 2;
                c_tr_up  += n;
            } else if (fenced) {
                sl.state = 0;
                sl.owner = nullptr;
                j->segs[si].state = 2;
            } else {
                // not even that could be done: the slot is kept out of use for good and the upload stream stops
                sl.state = 4;
                j->segs[si].state = 2;
                tr_failed = true;
                LLAMA_LOG_ERROR("%s: the upload stream failed and could not be fenced, it stops\n", __func__);
            }
            j->n_busy--;
            cv_done.notify_all();
            if (tr_failed) {
                return;
            }
        }
    }

    // after the copy of a job: the slots that it did not serve are free (their bytes were never visible), and the arena is not reused before the uploads from it are done
    void release_transit(job & j) {
        bool failed = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            failed = tr_failed;
        }
        if (failed && up_be) {
            // the uploader stopped after a failure: whatever it queued is done before the arena is used again
            try {
                ggml_backend_synchronize(up_be.get());
            } catch (...) {
            }
        }
        for (size_t i = 0; i < j.segs.size(); ++i) {
            const int32_t x = j.segs[i].slot;
            if (x < 0) {
                continue;
            }
            tr_slot & sl = tr_slots[x];
            // the last record of the event of the slot, whoever owns the slot now, follows this job's upload on the stream of the uploads (an event that was
            // never recorded is done)
            ggml_backend_event_synchronize(sl.ev_up);
            std::lock_guard<std::mutex> lock(mutex);
            if (sl.owner == &j && sl.seg == i) {
                if (sl.state == 2) {
                    c_tr_wasted += sl.n - sl.served;
                    sl.state = 0;
                }
                sl.owner = nullptr;
            }
        }
    }

    void flush_counters() {
        std::lock_guard<std::mutex> lock(mutex);
        if (prof) {
            prof->bytes_tr_up     += c_tr_up;
            prof->bytes_transit   += c_tr_served;
            prof->bytes_tr_wasted += c_tr_wasted;
        }
        c_tr_up = c_tr_served = c_tr_wasted = 0;
    }

    // the view of n bytes of the tensor t at offs, as a tensor of bytes that the device-to-device copy accepts
    static void byte_view(ggml_tensor & v, ggml_tensor * t, size_t offs, size_t n) {
        v = {};
        ggml_tensor * base = t->view_src != nullptr ? t->view_src : t;
        v.type     = GGML_TYPE_I8;
        v.buffer   = t->buffer;
        v.data     = (uint8_t *) t->data + offs;
        v.view_src = base;
        v.view_offs = (t->view_src != nullptr ? t->view_offs : 0) + offs;
        v.ne[0]    = (int64_t) n;
        v.ne[1]    = v.ne[2] = v.ne[3] = 1;
        v.nb[0]    = 1;
        v.nb[1]    = v.nb[2] = v.nb[3] = n;
    }

    // uploads r: the segments of it that are in the transit are copied from there on the device (after the event of their upload), the other parts of r come
    // from the arena, or are added to rest if the arena cannot serve them
    bool serve(ggml_backend_t be, const moe_cache_reader::range & r, std::vector<moe_cache_reader::range> & rest) {
        if (!tr_on || cur == nullptr || be != backend || r.size == 0 || cur->segs.empty() || (rd.bad_flags ? (rd.any_bad() && rd.is_bad(rd.find(r.src, r.size))) : rd.any_bad())) {
            return serve_arena(be, r);
        }
        job & j = *cur;
        size_t ri = 0;
        while (ri < j.runs.size() && !(r.src >= j.runs[ri].src && r.src + r.size <= j.runs[ri].src + j.runs[ri].len)) {
            ri++;
        }
        if (ri == j.runs.size()) {
            return serve_arena(be, r);
        }
        const run & rn  = j.runs[ri];
        const size_t a  = (size_t) (r.src - rn.src);
        const size_t end = a + r.size;
        const size_t seg_end = ri + 1 < j.run_seg0.size() ? j.run_seg0[ri + 1] : j.segs.size();

        size_t arena_lo = (size_t) -1; // the part of r that waits for the arena
        size_t arena_hi = 0;
        auto flush_arena = [&]() {
            if (arena_lo != (size_t) -1) {
                const moe_cache_reader::range sub{ r.dst, r.offs + (arena_lo - a), r.src + (arena_lo - a), arena_hi - arena_lo };
                if (!serve_arena(be, sub)) {
                    rest.push_back(sub);
                }
                arena_lo = (size_t) -1;
            }
        };
        for (size_t si = j.run_seg0[ri] + a/tr_seg_size; si < seg_end && j.segs[si].off < end; ++si) {
            seg & s = j.segs[si];
            const size_t lo = std::max(a, s.off);
            const size_t hi = std::min(end, s.off + s.n);
            int32_t x = -1;
            {
                const int64_t t0 = prof ? ggml_time_us() : 0;
                std::unique_lock<std::mutex> lock(mutex);
                if (s.state == 1 && s.slot >= 0) {
                    tr_slot & sl = tr_slots[s.slot];
                    cv_done.wait(lock, [&] { return sl.state != 1; }); // the uploader is issuing it: a moment
                    if (sl.state == 2 && sl.owner == &j && sl.seg == si) {
                        x = s.slot;
                    }
                }
                if (prof) {
                    prof->us_tr_wait += ggml_time_us() - t0;
                }
            }
            if (x < 0) {
                if (arena_lo == (size_t) -1) {
                    arena_lo = lo;
                }
                arena_hi = hi;
                continue;
            }
            flush_arena();
            tr_slot & sl = tr_slots[x];
            if (!sl.waited) {
                ggml_backend_event_wait(be, sl.ev_up);
                sl.waited = true;
            }
            const size_t n = hi - lo;
            const size_t dst_off = r.offs + (lo - a);
            // the slot is listed (tr_used has room for every slot) before its copy out is queued: whatever happens after, done() records ev_cons for it, and the
            // uploader does not write it before the stream of the uploads has waited for that record
            if (!sl.used_cb) {
                tr_used.push_back((size_t) x);
                sl.used_cb = true;
            }
            byte_view(tv_src, &tr_t, (size_t) x*tr_seg_size + (lo - s.off), n);
            byte_view(tv_dst, r.dst, dst_off, n);
            ggml_backend_tensor_copy_async(be, be, &tv_src, &tv_dst);
            sl.served += n;
            {
                std::lock_guard<std::mutex> lock(mutex);
                c_tr_served += n;
            }
            j.used  += n;
            j.issued = true;
            if (verify) {
                // the bytes that the device now holds against the mapping: the whole chain, reading back (slow)
                ggml_backend_synchronize(be);
                std::vector<uint8_t> back(n);
                ggml_backend_tensor_get(r.dst, back.data(), dst_off, n);
                n_checked++;
                if (memcmp(back.data(), r.src + (lo - a), n) != 0) {
                    n_bad++;
                    LLAMA_LOG_ERROR("%s: the transit bytes of %s differ from the mapping at offset %zu, size %zu, uploading from the mapping and no longer staging this file\n", __func__, j.w->name, dst_off, n);
                    if (const moe_cache_reader::file * f = rd.find(r.src, r.size)) {
                        rd.reject_file(f);
                    }
                    ggml_backend_tensor_set_async(be, r.dst, r.src + (lo - a), dst_off, n);
                    if (prof) {
                        prof->bytes_mmap += n; // the repair is an upload from the mapping
                        prof->n_mmap++;
                    }
                }
            }
        }
        flush_arena();
        return true;
    }

    // uploads r from the arena of the current job if the bytes of r are in one of its extents, false if not (or if their read failed)
    bool serve_arena(ggml_backend_t be, const moe_cache_reader::range & r) {
        if (be != backend || r.size == 0) {
            return false;
        }
        if (rd.any_bad()) {
            const moe_cache_reader::file * f = rd.find(r.src, r.size);
            if (f != nullptr && rd.is_bad(f)) {
                ggml_backend_tensor_set_async(be, r.dst, r.src, r.offs, r.size);
                if (prof) {
                    prof->bytes_mmap += r.size;
                    prof->n_mmap++;
                }
                return true;
            }
        }
        if (cur == nullptr) {
            return false;
        }
        job & j = *cur;
        const run * rn = nullptr;
        for (const run & x : j.runs) {
            if (r.src >= x.src && r.src + r.size <= x.src + x.len) {
                rn = &x;
                break;
            }
        }
        if (rn == nullptr) {
            // a range that spans several runs (the callback merged experts around one that the tier held, which was disabled since): the fallback is the immediate
            // read of the caller, as without a tier; only with a verification mode, and only for bytes that a piece already recorded as rejected, the range comes from
            // the mapping (nothing is waited for: a piece that is not done is not looked at)
            if (rd.tier == nullptr || !rd.tier->verify) {
                return false;
            }
            std::unique_lock<std::mutex> lock(mutex);
            bool rejected = false;
            for (const run & x : j.runs) {
                const uint8_t * lo = std::max(r.src, x.src);
                const uint8_t * hi = std::min(r.src + r.size, x.src + x.len);
                if (lo >= hi) {
                    continue;
                }
                const size_t xa  = x.skew + (size_t) (lo - x.src);
                const size_t xp0 = x.piece0 + xa / moe_cache_reader::slot_size;
                const size_t xp1 = x.piece0 + (xa + (size_t) (hi - lo) - 1) / moe_cache_reader::slot_size;
                for (size_t i = xp0; i <= xp1 && i < j.state.size(); ++i) {
                    rejected = rejected || (j.state[i] == 2 && j.pieces[i].rejected != 0);
                }
            }
            if (!rejected) {
                return false;
            }
            lock.unlock();
            ggml_backend_tensor_set_async(be, r.dst, r.src, r.offs, r.size);
            if (prof) {
                prof->bytes_mmap += r.size;
                prof->n_mmap++;
            }
            return true;
        }
        const size_t a  = rn->skew + (size_t) (r.src - rn->src);
        const size_t p0 = rn->piece0 + a / moe_cache_reader::slot_size;
        const size_t p1 = rn->piece0 + (a + r.size - 1) / moe_cache_reader::slot_size;
        {
            const int64_t t0 = prof ? ggml_time_us() : 0;
            bool late = false;
            std::unique_lock<std::mutex> lock(mutex);
            cv_done.wait(lock, [&] {
                for (size_t i = p0; i <= p1; ++i) {
                    if (j.state[i] == 0) {
                        late = true;
                        return false;
                    }
                }
                return true;
            });
            bool rejected = false;
            for (size_t i = p0; i <= p1; ++i) {
                rejected = rejected || (j.state[i] == 2 && j.pieces[i].rejected != 0);
            }
            if (rejected) {
                // bytes that the verification rejected: the range is uploaded from the mapping, it is not read again
                lock.unlock();
                ggml_backend_tensor_set_async(be, r.dst, r.src, r.offs, r.size);
                if (prof) {
                    prof->bytes_mmap += r.size;
                    prof->n_mmap++;
                }
                return true;
            }
            for (size_t i = p0; i <= p1; ++i) {
                if (j.state[i] != 1) {
                    return false;
                }
            }
            if (prof) {
                prof->us_stage_wait += ggml_time_us() - t0;
                prof->n_ra_late += late ? 1 : 0;
            }
        }
        if (verify) {
            n_checked++;
            if (memcmp(j.arena + rn->off + a, r.src, r.size) != 0) {
                n_bad++;
                LLAMA_LOG_ERROR("%s: the staged bytes of %s differ from the mapping at offset %zu, size %zu, uploading from the mapping and no longer staging this file\n", __func__, j.w->name, r.offs, r.size);
                if (const moe_cache_reader::file * f = rd.find(r.src, r.size)) {
                    rd.reject_file(f);
                }
                ggml_backend_tensor_set_async(be, r.dst, r.src, r.offs, r.size);
                if (prof) {
                    prof->bytes_mmap += r.size;
                    prof->n_mmap++;
                }
                return true;
            }
        }
        ggml_backend_tensor_set_async(be, r.dst, j.arena + rn->off + a, r.offs, r.size);
        j.used    += r.size;
        j.issued   = true;
        j.unfenced = true;
        if (prof) {
            prof->bytes_staged += r.size;
            prof->n_staged++;
        }
        return true;
    }

    // records, on the stream of the uploads, when the uploads issued from the arena of the current job are done: the arena is not reused before
    // called on every way out of the copy of a tensor, with or without an error
    void fence(ggml_backend_t be) {
        if (cur != nullptr && cur->unfenced) {
            ggml_backend_event_record(cur->ev, be);
            cur->ev_rec   = true;
            cur->unfenced = false;
        }
    }

    // after the copy of a tensor
    void done(ggml_backend_t be) {
        fence(be);
        job * j = cur;
        cur = nullptr;
        if (!tr_used.empty()) {
            // the copies out of the transit are issued: the slots may be uploaded again once the stream of the uploads has waited for these events
            for (size_t idx : tr_used) {
                ggml_backend_event_record(tr_slots[idx].ev_cons, be);
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                for (size_t idx : tr_used) {
                    tr_slot & sl = tr_slots[idx];
                    sl.cons_rec = true;
                    sl.used_cb  = false;
                    sl.state    = 3;
                    c_tr_wasted += sl.n - sl.served;
                    sl.owner->segs[sl.seg].state = 2;
                }
            }
            tr_used.clear();
        }
        if (j != nullptr && tr_on) {
            // the segments of this tensor that were not copied out are of no use any more (its job is closed): their slots are free for the next tensor
            // the arena is still not reused before the uploads from it are done, see release_transit
            std::lock_guard<std::mutex> lock(mutex);
            for (size_t i = 0; i < j->segs.size(); ++i) {
                const int32_t x = j->segs[i].slot;
                if (x >= 0 && tr_slots[x].owner == j && tr_slots[x].seg == i && tr_slots[x].state == 2) {
                    tr_slot & sl = tr_slots[x];
                    c_tr_wasted += sl.n - sl.served;
                    sl.state = 0;
                    sl.owner = nullptr;
                    j->segs[i].state = 2;
                }
            }
        }
        if (tr_on) {
            cv_done.notify_all();
            flush_counters();
        }
    }

    // takes the reads that no thread has started off the queue, without waiting
    void cancel_queued() {
        std::unique_lock<std::mutex> lock(mutex);
        for (job & j : jobs) {
            j.tr_closed = true; // the graph is over: nothing more goes to the transit for its jobs
            if (j.pos >= 0 && j.queued) {
                queue.erase(std::find(queue.begin(), queue.end(), &j));
                for (size_t i = j.n_taken; i < j.pieces.size(); ++i) {
                    j.state[i] = 2;
                    j.cancelled += j.pieces[i].size;
                }
                j.n_done += j.pieces.size() - j.n_taken;
                j.n_taken = j.pieces.size();
                j.queued  = false;
            }
        }
        cv_done.notify_all();
        lock.unlock();
        flush_counters(); // the transit counters of the graph that ends, into its profile
    }

    // waits for the reads and the uploads of j, cancels the reads that did not start
    void release(job & j) {
        if (j.pos < 0) {
            return;
        }
        {
            std::unique_lock<std::mutex> lock(mutex);
            if (j.queued) {
                queue.erase(std::find(queue.begin(), queue.end(), &j));
                for (size_t i = j.n_taken; i < j.pieces.size(); ++i) {
                    j.state[i] = 2;
                    j.cancelled += j.pieces[i].size;
                }
                j.n_done += j.pieces.size() - j.n_taken;
                j.n_taken = j.pieces.size();
                j.queued  = false;
            }
            j.tr_closed = true;
            cv_done.wait(lock, [&] { return j.n_done == j.pieces.size() && j.n_busy == 0; });
        }
        release_transit(j);
        if (j.ev_rec) {
            ggml_backend_event_synchronize(j.ev);
            j.ev_rec = false;
        }
        j.unfenced = false;
        if (tier != nullptr && tier->verify) {
            // a piece that the verification rejected: its file is no longer staged or read with direct I/O for the life of the cache (a bounded set: one entry per file), so a
            // later callback of any size gets the bytes from the mapping and does not read them again
            for (size_t ri = 0; ri < j.runs.size(); ++ri) {
                const run & rn = j.runs[ri];
                const size_t p_end = ri + 1 < j.runs.size() ? j.runs[ri + 1].piece0 : j.pieces.size();
                for (size_t i = rn.piece0; i < p_end && i < j.state.size(); ++i) {
                    if (j.state[i] == 2 && j.pieces[i].rejected != 0) {
                        if (const moe_cache_reader::file * f = rd.find(rn.src, 1)) {
                            rd.reject_file(f);
                        }
                    }
                }
            }
        }
        if (tier != nullptr) {
            for (const auto & [e, h] : j.tier_plan) {
                tier->release(h);
            }
        }
        j.tier_plan.clear();
        j.tier_planned = false;
        if (prof) {
            // the aligned bytes of the pieces that were read, split into the bytes of the extents and the bytes that the alignment added (the skew before the
            // first byte of an extent, the round-up after its last); what the callbacks uploaded from the job is read_used, the rest of the extent bytes was read for nothing
            size_t extent_read = 0;
            size_t padding     = 0;
            size_t discarded   = 0;
            size_t returned    = 0;
            for (size_t ri = 0; ri < j.runs.size(); ++ri) {
                const run & rn = j.runs[ri];
                const size_t p_end = ri + 1 < j.runs.size() ? j.runs[ri + 1].piece0 : j.pieces.size();
                for (size_t i = rn.piece0; i < p_end && i < j.state.size(); ++i) {
                    // a piece that the verification rejected was read: it counts, and since nothing was uploaded from it its bytes are unused
                    const bool read_ok = j.state[i] == 1;
                    if (!read_ok && !(j.state[i] == 2 && j.pieces[i].rejected != 0)) {
                        continue;
                    }
                    const size_t span = std::max(j.pieces[i].span, j.pieces[i].n_need);   // the bytes from the start of the piece that the calls covered (at the end of a file less than the aligned size)
                    const size_t lo = (i - rn.piece0)*moe_cache_reader::slot_size; // of the piece in the aligned read of the run
                    const size_t a  = std::max(lo, rn.skew);
                    const size_t b  = std::min(lo + span, rn.skew + rn.len);
                    const size_t ov = b > a ? b - a : 0;
                    const size_t got = std::max(j.pieces[i].got, span); // what the calls returned in all: a retry at an aligned offset returns some bytes twice
                    extent_read += ov;
                    padding     += span - ov;
                    discarded   += got - span;
                    returned    += got;
                    if (read_ok) {
                        prof->n_ssd_reads++;
                        prof->bytes_ssd_read += j.pieces[i].size; // as before: the aligned size
                    }
                }
            }
            const size_t used = std::min(j.used, extent_read);
            prof->read_used += used;
            prof->read_unused_readahead += extent_read - used;
            prof->read_padding_align += padding;
            prof->read_retry_discarded += discarded;
            prof->bytes_ssd_returned += returned;
            prof->read_cancelled += j.cancelled;
            prof->bytes_ra_planned += j.planned;
            prof->bytes_ra_used    += j.used;
            prof->n_ra_jobs++;
        }
        flush_counters();
        if (cur == &j) {
            cur = nullptr;
        }
        std::lock_guard<std::mutex> lock(mutex); // the uploader looks at pos, segs and state
        j.pos = -1;
        j.w   = nullptr;
        j.runs.clear();
        j.adm.clear();
        j.pieces.clear();
        j.state.clear();
        j.segs.clear();
        j.run_seg0.clear();
        j.seg_next = 0;
    }

    void release_all() {
        for (job & j : jobs) {
            release(j);
        }
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
            int64_t tele_counts[2] = {}; // the same at the last time the statistics took them (a download or stats_refresh_device)
            int32_t tele_filled = 0;     // slots that hold an expert at that time, or when the host last uploaded its state
        } dev;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    // LLAMA_MOE_CACHE_PREFILL_FILL=1: a large batch puts the experts that it used the most into empty slots of the cache, see prefill_fill
    bool    prefill_mode   = false;
    bool    prefill_replace = false; // LLAMA_MOE_CACHE_PREFILL_FILL=2: when a layer has no empty slot left, a fill may replace SEEDED experts that nothing has used since the seed
    std::vector<int64_t> seed_clock; // [n_layer] the layer clock right after a seed file was loaded, -1 (or empty) for layers no seed file filled
    std::vector<std::vector<uint8_t>> seed_hit; // [n_layer][n_expert] FILL=2: a large batch copied the expert from the device cache since the seed
                                                // (those copies do not move last_use, so last_use alone would call a used seeded expert unused)
    bool    prefill_verify = false; // LLAMA_MOE_CACHE_PREFILL_FILL_VERIFY: compare the bytes of the filled slots with the host experts before the next graph
    int32_t prefill_share  = 100; // LLAMA_MOE_CACHE_PREFILL_SHARE: percent of its share of the slots (slots of the group / layers of the group) that a layer may hold after a fill
    int32_t prefill_last   = 128; // LLAMA_MOE_CACHE_PREFILL_LAST: the experts of this many tokens at the end of a batch rank first

    struct prefill_plan {
        bool valid = false;                     // a plan for layer il exists (or, with dead, the layer is given up for this graph)
        bool dead  = false;                     // the layer is given up: its callbacks copy nothing
        int32_t il = -1;
        uint32_t done = 0;                      // bit ip: tensor ip of the layer is copied to its slots
        std::vector<int32_t> ids;               // the selected experts the plan was made from, token by token, and their shape
        int64_t ids_n_used   = 0;
        int64_t ids_n_tokens = 0;
        std::vector<moe_cache_lru::fill> fills; // by expert, all in empty slots
    } pf_plan;

    struct prefill_stats {
        size_t  layers   = 0; // layers filled
        size_t  experts  = 0; // experts put in a slot, visible in the lookup state
        size_t  dropped  = 0; // plans that were given up, nothing of them is visible
        size_t  unpublished = 0; // slots that the copies of a given up plan wrote, empty slots that no lookup refers to
        size_t  bytes    = 0; // copied on the device
        int64_t us       = 0; // time to issue the copies
        size_t  replaced = 0; // experts taken out of the cache to make room for a fill (LLAMA_MOE_CACHE_PREFILL_FILL=2)
    } pf_graph, pf_total;
    std::vector<std::pair<int32_t, int32_t>> pf_touched; // (group, slot) of the fills of this graph that are not checked yet
    size_t pf_written  = 0; // slots made visible
    size_t pf_checked  = 0; // slots whose bytes were compared (LLAMA_MOE_CACHE_PREFILL_FILL_VERIFY)
    size_t pf_mismatch = 0;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_HOST_TIER_MIB: the host expert tier, nullptr = off; it belongs to the model (the next cache of the same model, after a resize, finds it with its content);
    // declared before the reader and the read-ahead, whose threads use it, so that it is freed after them
    std::shared_ptr<llama_moe_host_tier> host_tier;
    std::unordered_set<const ggml_tensor *> tier_ok; // the expert tensors whose experts the tier may hold: read with direct I/O, an expert fits a slot

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;

    // LLAMA_MOE_PREFILL_PROFILE: counters of the large ubatch being copied
    // always collected, the large ubatch being copied: folded into tele.prompt after each graph (stats_end_graph)
    llama_moe_prefill_profile prof;
    bool prof_on = false; // LLAMA_MOE_PREFILL_PROFILE: also logged

    // cumulative counters, see llama_moe_stats; the decode phase takes the transfer counters of decode_prof, the reader and the slot uploads count into it
    llama_moe_stats tele;
    llama_moe_prefill_profile decode_prof;
    llama_moe_prefill_profile seed_prof; // the uploads of a seed are not transfers of a prompt or of the decode: their counters go here, nobody reads them
    struct seed_scope {
        impl & c;
        llama_moe_prefill_profile * old;
        explicit seed_scope(impl & c) : c(c), old(c.reader ? c.reader->prof : nullptr) {
            if (c.reader) {
                c.reader->prof = &c.seed_prof;
            }
        }
        ~seed_scope() {
            if (c.reader) {
                c.reader->prof = old;
            }
        }
    };
    llama_moe_prefill_profile * fill_prof = nullptr; // counts the uploads of upload_fills that do not go through the reader, set while the slot path runs
    uint64_t tele_cb_hits = 0; // experts copied from the cache by the current copy callback, see stats_prompt_tensor
    size_t   tele_fill_experts = 0, tele_fill_bytes = 0; // pf_total + pf_graph at the last reset

    // LLAMA_MOE_PREFILL_READAHEAD: 0 = off, 1 = read ahead the other tensors of the layer, 2 = also the first tensor of the next layer
    // after the reader: it uses the files of the reader
    std::unique_ptr<moe_cache_readahead> ra;
    int32_t ra_level = 0;
    size_t  tr_expected = 0; // the device bytes of the transit buffer of an upload stream that this cache would have when it is set up, see llama_moe_cache::transit_expected
    std::vector<const ggml_tensor *> ra_order; // the host experts of the layers in order, a layer's tensors together (in any order within the layer)
    std::unordered_map<const ggml_tensor *, int64_t> ra_pos;
    std::vector<std::vector<int64_t>> ra_layer_pos; // positions in ra_order of each layer
    std::vector<int32_t> ra_layer_of;          // layer of each position
    std::unordered_set<int64_t> ra_seen;       // positions copied by the current ubatch
    int32_t ra_last_il = -1;                   // layer of the previous copy
    size_t  ra_first_k = 0;                    // index in its layer of the tensor that a layer copies first (learned, the same in every layer)
    int64_t ra_cur    = -1; // position of the tensor being copied, -1 if there is no read-ahead for it
    int32_t ra_il     = -1;
    int64_t ra_tokens = 0;
    // the tokens of the ubatch whose experts are copied (0 outside a graph), and the cap of the tier for it (LLAMA_MOE_HOST_TIER_MAX_BATCH): a larger ubatch takes no hit from the tier
    int64_t tier_tokens    = 0;
    int64_t tier_max_batch = llama_moe_host_tier::default_max_batch;
    bool tier_serves() const {
        return llama_moe_host_tier::serves_batch(tier_max_batch, tier_tokens);
    }
    // the ubatch whose experts are copied has n tokens (0 = none): the reader cuts its pieces at expert boundaries only for a ubatch that the tier serves
    // set by the context from the size of the ubatch BEFORE the graph runs (llama_context::process_ubatch) and cleared when the graph ends: the callbacks see the rows
    // that a model keeps in its last layers (qwen3moe crops to the output rows), which are not the size of the ubatch and must not change what the tier serves
    void set_tier_tokens(int64_t n) {
        tier_tokens  = n;
        if (reader) {
            reader->tier_cut = tier_serves();
        }
    }
    std::vector<bool> ra_used; // the experts the ubatch selects in layer ra_il

    // a ubatch reads ahead if it has at least ra_min_tokens tokens and selects experts at least ra_min_sel times per expert of the layer
    static constexpr int64_t ra_min_tokens  = 64;
    static constexpr int64_t ra_min_sel     = 2;
    // and reads the next layer ahead before its selection is known with at least ra_spec_tokens tokens and ra_spec_sel selections per expert
    static constexpr int64_t ra_spec_tokens = 256;
    static constexpr int64_t ra_spec_sel    = 8;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        if (const char * v = getenv("LLAMA_MOE_CACHE_PREFILL_FILL"); v != nullptr && *v != '\0') {
            prefill_mode    = atoi(v) == 1 || atoi(v) == 2; // 1: empty slots only, 2: also replace seeded experts that nothing used since the seed
            prefill_replace = atoi(v) == 2;
        }
        if (const char * v = getenv("LLAMA_MOE_CACHE_PREFILL_FILL_VERIFY"); v != nullptr && *v != '\0') {
            prefill_verify = atoi(v) != 0;
        }
        if (const char * v = getenv("LLAMA_MOE_CACHE_PREFILL_SHARE"); v != nullptr && *v != '\0') {
            prefill_share = std::clamp(atoi(v), 0, 100);
        }
        if (const char * v = getenv("LLAMA_MOE_CACHE_PREFILL_LAST"); v != nullptr && *v != '\0') {
            prefill_last = std::max(1, atoi(v));
        }
        if (prefill_mode && trace != nullptr) {
            prefill_mode = false; // the trace is for a simulator of the cache, which does not fill it from a large batch
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_PREFILL_FILL is off with LLAMA_MOE_CACHE_TRACE\n", __func__);
        }
        if (prefill_mode && n_zero > 0) {
            // with a CPU share, which expert is a miss, and so where it is computed, depends on how full the cache is
            prefill_mode = false;
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_PREFILL_FILL is off with a CPU share\n", __func__);
        }
        if (prefill_mode) {
            LLAMA_LOG_INFO("%s: large batches fill empty slots%s (LLAMA_MOE_CACHE_PREFILL_FILL=%d), up to %d%% of the share of a layer, the last %d tokens rank first%s\n", __func__,
                prefill_replace ? " and replace seeded experts that nothing used since the seed" : "", prefill_replace ? 2 : 1,
                prefill_share, prefill_last, prefill_verify ? ", verified" : "");
        }
        if (!prefill_mode) {
            prefill_replace = false;
        }

        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with a CPU share (the CPU needs the misses)
        // or Hadamard-folded experts, and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        const bool in_graph = n_zero == 0 && trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (!in_graph || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            const int64_t n_expert = g.ref[0]->ne[2];
            const int64_t n_layer  = layers.size();
            const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
            ggml_context * ctx = (g.dev.ctx = init_ctx(6)).get();
            g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
            g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
            g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
            g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
            g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
            g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
            for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                    { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
                ggml_format_name(t, "moe_cache.%zu.%s", ig, name);
            }
            if (!supports_in_graph(g)) {
                g.dev = {};
                continue;
            }
            device & d = devices[g.id];
            g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
            g.dev.ok  = true;
            if (no_alloc) {
                d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
            } else {
                ggml_backend_buffer_clear(g.dev.buf.get(), 0);
                d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
                const std::vector<float> tables = moe_cache_lru::device_tables();
                ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
            }
            ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph\n", __func__, g.layers.size(), (int) max_in_graph);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
            setup_host_tier(model);
            setup_prefill_env();
        }
    }

    // LLAMA_MOE_HOST_TIER_MIB=N: a tier of N MiB of host memory for the experts that the direct I/O reader reads, see docs/cie/host-tier.md
    // an optional feature: whatever goes wrong while it is set up (an allocation) leaves the cache without a tier, never fails the creation of the context
    void setup_host_tier(const llama_model & model) {
        try {
            setup_host_tier_impl(model);
        } catch (...) {
            // nothing is published when the setup throws (see setup_host_tier_impl): the context goes on without a tier
            tier_ok.clear();
            host_tier.reset();
            if (reader) {
                reader->tier = nullptr;
            }
            try {
                LLAMA_LOG_WARN("%s: no host expert tier, its setup failed (memory)\n", __func__);
            } catch (...) {
            }
        }
    }

    void setup_host_tier_impl(const llama_model & model) {
        const char * env = getenv("LLAMA_MOE_HOST_TIER_MIB");
        const long long mib = env != nullptr && *env != '\0' ? atoll(env) : 0;
        if (mib <= 0) {
            return;
        }
        if (!reader) {
            LLAMA_LOG_WARN("%s: no host expert tier, the experts are not read with direct I/O (the page cache serves them)\n", __func__);
            return;
        }
        size_t n_tensors = 0;
        size_t tier_experts_bytes = 0;
        for (const layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            for (const ggml_tensor * w : l.experts) {
                if (!pins.has(w) && w->nb[2] <= moe_cache_reader::slot_size && w->ne[2] > 0) {
                    tier_ok.insert(w);
                    n_tensors++;
                    tier_experts_bytes += ggml_nbytes(w);
                }
            }
        }
        if (tier_ok.empty()) {
            LLAMA_LOG_WARN("%s: no host expert tier, no expert tensor is read with direct I/O\n", __func__);
            return;
        }
        const size_t bytes = (size_t) mib*1024*1024;
        // the tier of a model is created once and published under a mutex; its size, policy and verification are fixed by the context that creates it,
        // another context that asks for something else gets the tier as it is (and says so)
        const char * env_verify = getenv("LLAMA_MOE_HOST_TIER_VERIFY");
        const char * env_ra_verify = getenv("LLAMA_MOE_PREFILL_READAHEAD_VERIFY");
        // the read-ahead verification rejects a file whose reads differ from the mapping: with it, what is admitted is compared with the mapping first
        const bool verify = (env_verify != nullptr && atoi(env_verify) != 0) || (env_ra_verify != nullptr && atoi(env_ra_verify) != 0);
        // LLAMA_MOE_HOST_TIER_POLICY: lru (default) replaces the least recently used expert; fill never replaces: a prefill walks the layers in order, so a tier
        // that is smaller than what a batch reads is emptied by the LRU before the next batch comes back to a layer (it hits nothing), while fill keeps a fixed part of it
        const char * env_policy = getenv("LLAMA_MOE_HOST_TIER_POLICY");
        const bool lru = !(env_policy != nullptr && strcmp(env_policy, "fill") == 0);
        bool max_batch_valid = true;
        tier_max_batch = llama_moe_host_tier::parse_max_batch(getenv("LLAMA_MOE_HOST_TIER_MAX_BATCH"), &max_batch_valid);
        if (!max_batch_valid) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_HOST_TIER_MAX_BATCH is not a number of tokens, using %lld\n", __func__, (long long) tier_max_batch);
        }
        static std::mutex tier_mutex;
        std::shared_ptr<llama_moe_host_tier> t;
        // the messages are made under the lock and logged after it: a log callback may create another context, which takes the lock too
        std::vector<std::pair<bool, std::string>> notes; // (is a warning, text)
        auto note = [&](bool warn, const char * fmt, auto... args) {
            char buf[512];
            snprintf(buf, sizeof(buf), fmt, args...);
            notes.emplace_back(warn, buf);
        };
        auto flush_notes = [&]() noexcept {
            for (const auto & [warn, text] : notes) {
                try {
                    if (warn) {
                        LLAMA_LOG_WARN("%s: %s\n", __func__, text.c_str());
                    } else {
                        LLAMA_LOG_INFO("%s: %s\n", __func__, text.c_str());
                    }
                } catch (...) {
                }
            }
        };
        bool use = false;
        {
            std::lock_guard<std::mutex> lock(tier_mutex);
            t = model.moe_host_tier;
            bool created = false;
            bool usable  = true;
            if (!t) {
                // the host ceiling of the process (LLAMA_MEM_HOST_BUDGET_MIB): the tier is clamped to what the other host consumers leave, before it allocates
                // reserved in the ledger of the process under its mutex before the slab is allocated (a placeholder owner, given back once the tier has registered itself or failed)
                struct placeholder { const void * o; ~placeholder() { llama_mem_host::set(o, LLAMA_MEM_HOST_OWNER_EXPERT_TIER, 0); } } placeholder_{ this };
                size_t grant = (size_t) llama_mem_host::reserve_upto(this, LLAMA_MEM_HOST_OWNER_EXPERT_TIER, bytes);
                if (grant < bytes) {
                    note(true, "the host expert tier is limited to %.0f MiB (%lld MiB requested) by the host memory budget (LLAMA_MEM_HOST_BUDGET_MIB)", grant/1024.0/1024.0, mib);
                    if (grant/llama_moe_host_tier::page_size == 0) {
                        note(true, "no host expert tier, the host memory budget leaves no room for it");
                        usable = false;
                    }
                }
                if (usable) {
                    t = std::make_shared<llama_moe_host_tier>(grant, lru, verify); // does not throw: a failure leaves it not ok
                    if (!t->ok()) {
                        note(true, "no host expert tier, %lld MiB of host memory could not be allocated", (long long) mib);
                        usable = false;
                    }
                    created = true;
                }
            } else if (!t->usable_for(verify)) {
                // this context wants every admission and hit compared with the mapping, and the tier of the model was built without that: it is not used by this context
                note(true, "the host expert tier of this model was created without verification, this context asks for it and does not use the tier");
                usable = false;
            } else if (t->capacity() != bytes/llama_moe_host_tier::page_size*llama_moe_host_tier::page_size || t->evicting != lru || t->verify != verify) {
                note(true, "this model already has a host expert tier of %.0f MiB (%s%s), it is kept as it is",
                    t->capacity()/1024.0/1024.0, t->evicting ? "LRU" : "fill", t->verify ? ", verify" : "");
            }
            if (usable) {
                for (const ggml_tensor * w : tier_ok) {
                    if (!t->add_region((const uint8_t *) w->data, (size_t) w->ne[2], w->nb[2])) {
                        note(true, "a region of experts of %s overlaps another, it does not use the host tier", w->name);
                    }
                }
                note(false, "host expert tier: %.0f MiB of host memory (%zu pages of %zu KiB), %s, for %zu expert tensors (%.2f GiB of experts read with direct I/O)%s",
                    t->capacity()/1024.0/1024.0, t->capacity()/llama_moe_host_tier::page_size, llama_moe_host_tier::page_size/1024, t->evicting ? "LRU" : "fill (no eviction)", n_tensors,
                    tier_experts_bytes/1024.0/1024.0/1024.0, t->verify ? ", verify" : "");
                if (tier_max_batch > 0) {
                    note(false, "the host tier serves ubatches of up to %lld tokens, larger ones read as without it (LLAMA_MOE_HOST_TIER_MAX_BATCH)", (long long) tier_max_batch);
                }
                reader->set_flags(); // the last allocation (may throw: nothing is published yet)
                // everything that can fail is done: from here nothing throws (assignments of shared and plain pointers)
                if (created) {
                    model.moe_host_tier = t;
                }
                host_tier = t;
                reader->tier = t.get();
                use = true;
            }
        }
        if (!use) {
            tier_ok.clear();
            host_tier.reset();
        }
        flush_notes();
    }

    // the entry that the copy of expert e of w takes from the tier, pinned for one range (the reader releases it), or none
    // with a read-ahead job for w that was planned with the tier, the experts that it left out of its reads are the ones taken, whatever the tier holds now
    uint32_t tier_take(const ggml_tensor * w, int64_t e, bool count_miss, bool use_plan) {
        if (!host_tier || tier_ok.count(w) == 0 || !tier_serves()) {
            return llama_moe_host_tier::none; // no tier, or a ubatch above LLAMA_MOE_HOST_TIER_MAX_BATCH: not consulted, nothing counted
        }
        const size_t es = w->nb[2];
        uint32_t h = llama_moe_host_tier::none;
        const moe_cache_readahead::job * j = use_plan && ra && ra->cur != nullptr && ra->cur->w == w && ra->cur->tier_planned ? ra->cur : nullptr;
        if (j != nullptr) {
            const auto it = std::lower_bound(j->tier_plan.begin(), j->tier_plan.end(), e, [](const std::pair<int64_t, uint32_t> & a, int64_t x) { return a.first < x; });
            if (it != j->tier_plan.end() && it->first == e && !host_tier->is_disabled()) {
                h = it->second;
                host_tier->pin_again(h);
            }
        } else {
            h = host_tier->acquire((const uint8_t *) w->data + (size_t) e*es, es);
        }
        if (h != llama_moe_host_tier::none) {
            host_tier->count_hit(es);
        } else if (count_miss) {
            host_tier->count_miss();
        }
        return h;
    }

    // the pin that tier_take returns, until it is given to uploads (which the upload or drop_uploads then releases): whatever throws in between releases it
    struct pin_guard {
        llama_moe_host_tier * tier;
        uint32_t              h;
        ~pin_guard() {
            if (tier != nullptr && h != llama_moe_host_tier::none) {
                tier->release(h);
            }
        }
        void give() { h = llama_moe_host_tier::none; }
    };

    // queues a range that holds a pin (see pin_guard): the caller gives the pin up when this returns
    void queue_hit(const moe_cache_reader::range & r) {
        uploads.push_back(r);
    }

    // the experts from e on that the tier holds and the device cache does not, queued as ranges that the reader uploads from the tier; how many
    int64_t tier_copy(ggml_backend_t backend, const binding & b, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        if (!host_tier || !reader || !reader->ok || tier_ok.count(w) == 0) {
            return 0;
        }
        const size_t es = w->nb[2];
        int64_t n = 0;
        for (; e + n <= last; ++n) {
            if (n > 0 && cached_run(b, backend, e + n, e + n) > 0) {
                break; // the device cache copies it
            }
            const uint32_t h = tier_take(w, e + n, n == 0, true);
            if (h == llama_moe_host_tier::none) {
                break;
            }
            pin_guard pin{ host_tier.get(), h };
            queue_hit({ dst, (size_t) (e + n)*es, (const uint8_t *) w->data + (size_t) (e + n)*es, es, h });
            pin.give();
        }
        return n;
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        drop_uploads();
        for (group & g : groups) {
            download(g);
        }
        if (prefill_verify && !pf_touched.empty()) {
            // the fills of the last graph, no graph has run since
            try {
                prefill_check();
            } catch (const std::exception & e) {
                LLAMA_LOG_WARN("llama_moe_cache: prefill fill check failed: %s\n", e.what());
            }
        }
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), 4, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 4;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                if (ggml_backend_buffer_get_type(w->buffer) != buft_host ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, bindings.at(w).cached, assign))) {
                    return false;
                }
            }
        }
        return true;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));

            g.dev.tele_filled = lru.n_filled; // what the host filled is not an eviction of the device
            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // the statistics of the lookups that the device made within the graphs since the last time: hits, misses and evictions
    // the device reads the missing experts from host memory, and every miss fills a slot that is empty (n_filled grows) or evicts an expert
    void tele_dev(group & g, const int64_t counts[2], int32_t n_filled, size_t expert_bytes) {
        const int64_t n_hit  = std::max<int64_t>(0, counts[0] - g.dev.tele_counts[0]);
        const int64_t n_miss = std::max<int64_t>(0, counts[1] - g.dev.tele_counts[1]);
        const int64_t n_new  = std::max<int64_t>(0, (int64_t) n_filled - g.dev.tele_filled);
        tele.decode.hits       += (uint64_t) n_hit;
        tele.decode.misses     += (uint64_t) n_miss;
        tele.decode.evictions  += (uint64_t) std::max<int64_t>(0, n_miss - n_new);
        tele.decode.n_mmap     += (uint64_t) n_miss;
        tele.decode.bytes_mmap += (uint64_t) n_miss*expert_bytes;
        g.dev.tele_counts[0] = counts[0];
        g.dev.tele_counts[1] = counts[1];
        g.dev.tele_filled    = n_filled;
    }

    // the lookups within the graphs only reach the host in download(), which runs when a graph that does not look up on the device follows (or a snapshot):
    // during a generation the statistics would stand still. This reads the counters of the device (two small reads, the device is idle: call it after the
    // synchronization that follows a decode) and takes what is new, without changing the lookup state
    void stats_refresh_device() {
        for (group & g : groups) {
            if (!g.dev.ok || !g.dev.dev_newer || g.dev.clock == nullptr) {
                continue;
            }
            int64_t counts[2];
            ggml_backend_tensor_get(g.dev.clock, counts, g.lru.clock.size()*sizeof(int64_t), sizeof(counts));
            if (counts[0] == g.dev.tele_counts[0] && counts[1] == g.dev.tele_counts[1]) {
                continue;
            }
            // n_filled follows the lists in the lru tensor, see upload()
            int32_t n_filled = g.dev.tele_filled;
            const size_t offs = ((size_t) 4*g.n_slots + 2*moe_cache_lru::n_class)*sizeof(int32_t);
            if (offs + sizeof(int32_t) <= ggml_nbytes(g.dev.lru)) {
                ggml_backend_tensor_get(g.dev.lru, &n_filled, offs, sizeof(n_filled));
            }
            size_t expert_bytes = 0;
            for (const ggml_tensor * t : g.ref) {
                expert_bytes += t->nb[2];
            }
            tele_dev(g, counts, n_filled, expert_bytes);
        }
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[2];
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        stats_small.hits   += counts[0] - g.dev.counts[0];
        stats_small.misses += counts[1] - g.dev.counts[1];
        stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;
        tele_dev(g, counts, lru.n_filled, expert_bytes);
        g.dev.counts[0] = counts[0];
        g.dev.counts[1] = counts[1];
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots;
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    // the experts of the host tensor w that a large ubatch copies from the cache, starting at expert e and up to expert last, as consecutive slots of the cache
    // 0 if expert e is not copied: not in the cache, or the cache is not read from the host (see copy_experts)
    int64_t cached_run(const binding & b, ggml_backend_t backend, int64_t e, int64_t last) const {
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        if ((size_t) b.il >= g.lru.slot_map.size()) {
            return 0;
        }
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }
        return n;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const int64_t n = cached_run(b, backend, e, last);
        if (n == 0) {
            // not in the device cache: the host tier may have it (the callback then does not read it)
            return host_tier && backend == devices[groups[layers[b.il].ig].id].backend ? tier_copy(backend, b, w, dst, e, last) : 0;
        }
        const group & g = groups[layers[b.il].ig];
        const int32_t * slots = g.lru.slot_map[b.il];
        if (prefill_replace && (size_t) b.il < seed_hit.size() && (size_t) (e + n) <= seed_hit[b.il].size()) {
            std::fill(seed_hit[b.il].begin() + e, seed_hit[b.il].begin() + e + n, (uint8_t) 1);
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);
        prof.bytes_d2d += ggml_nbytes(src_view);
        prof.n_d2d++;
        tele_cb_hits += n;
        tele.prompt.add_layer(b.il, n, 0);

        return n;
    }

    // LLAMA_MOE_PREFILL_PROFILE and LLAMA_MOE_PREFILL_READAHEAD, see llama_moe_cache::prefill_profile and readahead_begin
    void setup_prefill_env() {
        const char * env_prof = getenv("LLAMA_MOE_PREFILL_PROFILE");
        prof_on = env_prof != nullptr && atoi(env_prof) != 0;
        if (reader) {
            reader->prof = &prof;
        }

        const char * env_ra = getenv("LLAMA_MOE_PREFILL_READAHEAD");
        ra_level = env_ra != nullptr && *env_ra != '\0' ? std::clamp(atoi(env_ra), 0, 2) : 0;
        if (ra_level == 0 || !reader) {
            if (const char * env_up = getenv("LLAMA_MOE_UPLOAD_STREAM"); env_up != nullptr && atoi(env_up) != 0) {
                LLAMA_LOG_WARN("%s: no upload stream, it needs the read-ahead (LLAMA_MOE_PREFILL_READAHEAD) and direct I/O for the experts\n", __func__);
            }
            return;
        }
        if (reader->stages.size() != 1) {
            LLAMA_LOG_WARN("%s: no read-ahead of the large-batch uploads, it supports one device\n", __func__);
            return;
        }

        // the order of the copies of a graph: the layers, and in a layer the tensors of the cache
        size_t max_bytes = 0;
        for (const layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            for (const ggml_tensor * w : l.experts) {
                if (!pins.has(w)) {
                    ra_pos[w] = (int64_t) ra_order.size();
                    ra_layer_pos.resize(layers.size());
                    ra_layer_pos[&l - layers.data()].push_back((int64_t) ra_order.size());
                    ra_layer_of.push_back((int32_t) (&l - layers.data()));
                    ra_order.push_back(w);
                    max_bytes = std::max(max_bytes, ggml_nbytes(w));
                }
            }
        }
        if (ra_order.empty()) {
            return;
        }

        // an arena holds the experts of one tensor, plus the alignment of the reads of each run of experts
        const char * env_mib = getenv("LLAMA_MOE_PREFILL_READAHEAD_MIB");
        const size_t budget  = (size_t) std::max(0, env_mib != nullptr && *env_mib != '\0' ? atoi(env_mib) : 1024)*1024*1024; // bytes
        const size_t arena   = max_bytes + 8*1024*1024;
        const int32_t n_jobs = (int32_t) std::min<size_t>(4, budget/arena);
        if (n_jobs < 2) {
            LLAMA_LOG_WARN("%s: no read-ahead of the large-batch uploads, %zu MiB of staging memory is below two jobs of %.1f MiB\n", __func__, budget/1024/1024, arena/1024.0/1024.0);
            return;
        }
        try {
            ra = std::make_unique<moe_cache_readahead>(*reader, reader->stages.begin()->first, arena, n_jobs);
        } catch (...) {
            ra.reset();
        }
        if (!ra || !ra->ok) {
            LLAMA_LOG_WARN("%s: no read-ahead of the large-batch uploads, no pinned buffer or no events\n", __func__);
            ra.reset();
            return;
        }
        ra->prof = &prof;
        ra->tier = host_tier.get();
        const char * env_verify = getenv("LLAMA_MOE_PREFILL_READAHEAD_VERIFY");
        ra->verify = env_verify != nullptr && atoi(env_verify) != 0;
        reader->staged = [this](ggml_backend_t be, const moe_cache_reader::range & r, std::vector<moe_cache_reader::range> & rest) {
            return ra != nullptr && ra->serve(be, r, rest);
        };
        reader->staged_fence = [this](ggml_backend_t be) {
            if (ra != nullptr) {
                ra->fence(be);
            }
        };
        LLAMA_LOG_INFO("%s: read-ahead of the large-batch uploads, level %d: %d jobs of %.1f MiB of pinned memory\n", __func__, ra_level, n_jobs, ra->arena_size/1024.0/1024.0);

        // LLAMA_MOE_UPLOAD_STREAM=1: the read experts go to the device on a second stream while the compute runs, through a transit buffer on the device
        if (const char * env_up = getenv("LLAMA_MOE_UPLOAD_STREAM"); env_up != nullptr && atoi(env_up) != 0) {
            const size_t tr_bytes = moe_cache_readahead::transit_size(arena, getenv("LLAMA_MOE_UPLOAD_TRANSIT_MIB"));
            tr_expected = tr_bytes;
            if (ra->init_transit(tr_bytes)) {
                prof.transit = true;
            }
            if (!ra->tr_on) {
                LLAMA_LOG_WARN("%s: no upload stream, the transit buffer of %zu MiB or its stream could not be set up\n", __func__, tr_bytes/1024/1024);
            } else {
                LLAMA_LOG_INFO("%s: upload stream: transit buffer of %zu slots of %zu MiB = %zu MiB of device memory\n", __func__, ra->tr_slots.size(), moe_cache_readahead::tr_seg_size/1024/1024, ra->tr_bytes()/1024/1024);
            }
        }
    }

    // the experts of the host tensor w that a large ubatch uploads: (address in the mapping, bytes) of each run of experts that are used and not copied from
    // the cache, with the padding the copy callback adds after the last expert of a run of used experts (see llama_context::sched_copy_experts)
    // used = nullptr: all the experts are taken as used, for a tensor whose ubatch has not selected its experts yet
    // with a tier, plan gets (expert, entry) of the used experts that the tier holds, pinned, in order of the expert: they are left out of the extents (as the experts of the
    // device cache are), and the caller keeps the pins until the copy of the tensor is done
    void ra_extents(const ggml_tensor * w, const std::vector<bool> * used, ggml_backend_t backend, std::vector<std::pair<const uint8_t *, size_t>> & out,
            std::vector<std::pair<int64_t, uint32_t>> * plan = nullptr) {
        const auto it = bindings.find(w);
        if (it == bindings.end() || pins.has(w)) {
            return;
        }
        const binding & b = it->second;
        const int64_t n_expert    = w->ne[2];
        const size_t  expert_size = w->nb[2];
        const size_t  pad         = std::min<size_t>(expert_size, 512);
        const uint8_t * data      = (const uint8_t *) w->data;

        int64_t start = -1; // of the run of used experts that are not in the cache
        auto close = [&](int64_t last) {
            if (start >= 0) {
                out.emplace_back(data + start*expert_size, (last + 1 - start)*expert_size + (last < n_expert - 1 ? pad : 0));
                start = -1;
            }
        };
        auto is_used = [&](int64_t e) { return used == nullptr || (*used)[e]; };
        std::vector<uint32_t> th; // the entries of the tier, none for the experts that it does not hold
        if (plan != nullptr && host_tier && tier_ok.count(w) > 0) {
            th.assign(n_expert, llama_moe_host_tier::none);
            for (int64_t e = 0; e < n_expert; ++e) {
                if (is_used(e) && cached_run(b, backend, e, e) == 0) {
                    const uint32_t h = host_tier->acquire(data + e*expert_size, expert_size);
                    if (h != llama_moe_host_tier::none) {
                        try {
                            plan->emplace_back(e, h);
                        } catch (...) {
                            host_tier->release(h); // the plan owns the pins that it lists
                            throw;
                        }
                        th[e] = h;
                    }
                }
            }
        }
        auto is_hit  = [&](int64_t e) { return cached_run(b, backend, e, e) > 0 || (!th.empty() && th[e] != llama_moe_host_tier::none); };
        for (int64_t e = 0; e < n_expert; ++e) {
            if (is_used(e) && !is_hit(e)) {
                if (start < 0) {
                    start = e;
                }
                continue;
            }
            close(e - 1);
            // the padding after a run of used experts that ends with an expert copied from the cache
            if (used != nullptr && e > 0 && !is_used(e) && is_used(e - 1) && is_hit(e - 1)) {
                out.emplace_back(data + e*expert_size, pad);
            }
        }
        close(n_expert - 1);
    }

    // at the end of a graph: reads that nobody started are dropped whatever the profile setting, the others finish and are released by the next ubatch
    void ra_cancel() {
        set_tier_tokens(0);
        if (ra) {
            ra->cancel_queued();
        }
    }

    // the copy of a tensor was left by an exception: its pending uploads are dropped, the uploads already issued from the staging memory get their fence
    // queued ranges that will not be uploaded: the tier entries that they pin are released
    void drop_uploads() noexcept {
        if (host_tier) {
            for (const moe_cache_reader::range & r : uploads) {
                if (r.tier_h != llama_moe_host_tier::none) {
                    host_tier->release(r.tier_h);
                }
            }
        }
        uploads.clear();
    }

    void abort_copy(ggml_backend_t backend) {
        drop_uploads();
        if (ra) {
            ra->done(backend);
        }
        ra_cur = -1;
    }

    // an error in the read-ahead (an allocation): it is switched off, the plain reader goes on
    void ra_fail(ggml_backend_t backend) noexcept {
        try {
            drop_uploads();
            if (ra) {
                ra->done(backend);
                ra->release_all();
                ra.reset();
            }
            if (reader) {
                reader->staged       = nullptr;
                reader->staged_fence = nullptr;
            }
        } catch (...) {
        }
        ra_cur = -1;
    }

    void ra_finish() {
        if (ra) {
            const int64_t t0 = prof_on ? ggml_time_us() : 0;
            ra->release_all();
            if (prof_on) {
                prof.us_ra_plan += ggml_time_us() - t0;
            }
        }
        ra_seen.clear();
        ra_last_il = -1;
        ra_cur     = -1;
    }

    void ra_begin(const ggml_tensor * w, const std::vector<bool> & used, int64_t n_tokens) {
        ra_cur = -1;
        if (!ra) {
            return;
        }
        ra->cur = nullptr;
        if (!reader || !reader->ok) {
            // direct I/O was disabled: nothing more is read ahead, what is queued is dropped
            ra->cancel_queued();
            return;
        }
        const int64_t t_begin = prof_on ? ggml_time_us() : 0;
        struct timer {
            int64_t & acc;
            int64_t   t0;
            bool      on;
            ~timer() {
                if (on) {
                    acc += ggml_time_us() - t0;
                }
            }
        } t_guard{ prof.us_ra_plan, t_begin, prof_on };
        const auto itp = ra_pos.find(w);
        const auto itb = bindings.find(w);
        if (itp == ra_pos.end() || itb == bindings.end()) {
            return;
        }
        const int64_t pos = itp->second;
        const int32_t il  = itb->second.il;
        if (n_tokens < ra_min_tokens || n_tokens*n_expert_used < ra_min_sel*(int64_t) used.size()) {
            ra->release_all();
            ra_seen.clear();
            ra_last_il = -1;
            return;
        }
        // an earlier layer, or a tensor that was already copied, starts a new ubatch: what was read ahead was planned for the previous one
        // the tensors of a layer may come in any order, they are matched by what they are, not by when they come
        if (il < ra_last_il || ra_seen.count(pos) > 0) {
            ra->release_all();
            ra_seen.clear();
        }
        if (il != ra_last_il) {
            // the first tensor copied in this layer
            const auto & lp = ra_layer_pos[il];
            ra_first_k = (size_t) (std::find(lp.begin(), lp.end(), pos) - lp.begin());
        }
        ra_seen.insert(pos);
        ra_last_il = il;
        // the uploads of the tensors copied before are done: the scheduler synchronized the device before this copy
        for (auto & j : ra->jobs) {
            if (j.pos >= 0 && (j.issued || ra_layer_of[j.pos] < il)) {
                ra->release(j);
            }
        }
        auto * j = ra->find(pos);
        if (j != nullptr && j->w != w) {
            ra->release(*j);
            j = nullptr;
        }
        ra->cur   = j;
        if (j != nullptr) {
            // its tensor is copied now: nothing more is uploaded to the transit for it
            std::lock_guard<std::mutex> lock(ra->mutex);
            j->tr_closed = true;
        }
        ra_cur    = pos;
        ra_il     = il;
        ra_tokens = n_tokens;
        ra_used   = used;
    }

    void ra_end(ggml_backend_t backend) {
        if (!ra || ra_cur < 0) {
            return;
        }
        const int64_t t_end = prof_on ? ggml_time_us() : 0;
        struct timer {
            int64_t & acc;
            int64_t   t0;
            bool      on;
            ~timer() {
                if (on) {
                    acc += ggml_time_us() - t0;
                }
            }
        } t_guard{ prof.us_ra_plan, t_end, prof_on };
        ra->done(backend);
        if (!reader || !reader->ok) {
            ra->cancel_queued();
            ra_cur = -1;
            return;
        }

        // the other tensors of the layer are read for the experts the ubatch selects; the first tensor of the next layer, if the batch is large enough, for all
        // the experts that are not in the cache: its ubatch has not selected them yet, that wastes reads (see the profile) but they are done during the compute
        std::vector<std::pair<int64_t, bool>> todo; // position, speculative
        for (int64_t p : ra_layer_pos[ra_il]) {
            if (ra_seen.count(p) == 0 && ra->find(p) == nullptr) {
                todo.emplace_back(p, false);
            }
        }
        if (ra_level >= 2 && ra_tokens >= ra_spec_tokens && ra_tokens*n_expert_used >= ra_spec_sel*(int64_t) ra_used.size()) {
            for (size_t il = ra_il + 1; il < ra_layer_pos.size(); ++il) {
                if (!ra_layer_pos[il].empty()) {
                    const int64_t p = ra_layer_pos[il][std::min(ra_first_k, ra_layer_pos[il].size() - 1)];
                    if (ra->find(p) == nullptr) {
                        todo.emplace_back(p, true);
                    }
                    break;
                }
            }
        }
        for (const auto & [pos, spec] : todo) {
            auto * j = ra->acquire();
            if (j == nullptr) {
                break;
            }
            std::vector<std::pair<const uint8_t *, size_t>> extents;
            // the pins on the experts that the tier holds go to the job; if it is not started they are released
            struct plan_guard {
                llama_moe_host_tier * t;
                std::vector<std::pair<int64_t, uint32_t>> v;
                ~plan_guard() {
                    if (t != nullptr) {
                        for (const auto & p : v) {
                            t->release(p.second);
                        }
                    }
                }
            } plan{ host_tier.get(), {} };
            // a ubatch above the cap of the tier plans and reads as without a tier
            const bool use_tier = host_tier && tier_serves();
            ra_extents(ra_order[pos], spec ? nullptr : &ra_used, backend, extents, use_tier ? &plan.v : nullptr);
            if (!extents.empty() && ra->submit(*j, pos, ra_order[pos], extents)) {
                j->tier_planned = use_tier;
                j->tier_plan    = std::move(plan.v);
                plan.v.clear();
            }
        }
        ra_cur = -1;
    }

    // post-prefill warm fill
    // a large batch reads the cache but never fills it (see get_slot_map), so the experts of a long prompt leave the cache as it was, usually empty at the start of the generation
    // with LLAMA_MOE_CACHE_PREFILL_FILL=1, after all the experts that a large batch uses in a layer are in the copy dst of the scheduler, the most used of them are copied
    // on the device into empty slots of the cache, and the lookup state is changed as a fill of a small ubatch would: crf, last use, the lists, the slot map
    // - only empty slots are written, never a slot that holds an expert, so the experts that the generation uses stay and a plan that is given up leaves nothing behind
    // - the slots of a group are shared by its layers, so a layer fills up to the slots of the group divided by its layers (minus what it holds)
    // - ranking: the experts of the last LLAMA_MOE_CACHE_PREFILL_LAST tokens of the batch first (the generation routes like the end of the prompt), then by the uses in the batch
    // - one plan per layer, made at its first tensor from the selected experts of that tensor; each tensor copies its experts to the planned slots (the callbacks of a layer
    //   come one after the other) and the lookup state changes only after the last tensor is copied, so no half-filled slot is visible
    // - a tensor whose selected experts are not those of the plan (the experts uploaded to its dst are the ones it selects), a tensor seen twice, or a plan that
    //   does not get all its tensors before the next layer or graph: the layer is given up, nothing is copied for it and nothing is published
    // - the copies follow the uploads of the large batch on the stream of the device (call after flush_uploads), and the next graph follows the copies
    void prefill_fill(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, const int32_t * ids, int64_t n_used, int64_t n_tokens, size_t stride_used, size_t stride_token) {
        if (!prefill_mode) {
            return;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        const binding & b = it->second;
        layer & l = layers[b.il];
        group & g = groups[l.ig];
        // the ubatches of up to max_batch tokens look up the cache (get_slot_map); a smaller one that gets here could not (the cache is too small for it) and does not fill
        if (n_tokens <= max_batch || backend != devices[g.id].backend || g.dev.dev_newer || g.lru.slot_map[b.il] == nullptr || n_used <= 0 || b.ip >= 32) {
            return; // the host does not know the cache if a graph looked it up on the device
        }
        const int64_t t0 = ggml_time_us();

        if (!pf_plan.valid || pf_plan.il != b.il) {
            // the first tensor of a layer; the plan before it, if it was not finished, is given up
            prefill_give_up();
            prefill_make_plan(g, b.il, ids, n_used, n_tokens, stride_used, stride_token);
        } else if (!pf_plan.dead) {
            // a later tensor of the layer: its dst has the experts that it selects, which must be exactly the ones that the plan was made from
            bool same = !(pf_plan.done >> b.ip & 1) && pf_plan.ids_n_used == n_used && pf_plan.ids_n_tokens == n_tokens;
            for (int64_t t = 0; same && t < n_tokens; ++t) {
                for (int64_t k = 0; same && k < n_used; ++k) {
                    same = pf_plan.ids[t*n_used + k] == ids[t*stride_token + k*stride_used];
                }
            }
            if (!same) {
                prefill_give_up();
            }
        }
        if (pf_plan.dead) {
            pf_graph.us += ggml_time_us() - t0;
            return;
        }

        const std::vector<moe_cache_lru::fill> & fl = pf_plan.fills;
        ggml_tensor * bank = g.banks[b.ip];
        for (size_t i = 0; i < fl.size();) {
            size_t n = 1;
            while (i + n < fl.size() && fl[i + n].expert == fl[i].expert + (int32_t) n && fl[i + n].slot == fl[i].slot + (int32_t) n) {
                n++;
            }
            ggml_reset(ctx_views.get());
            ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  fl[i].expert*dst->nb[2]);
            ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], fl[i].slot*bank->nb[2]);
            ggml_backend_view_init(src_view);
            ggml_backend_view_init(dst_view);
            ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
            pf_graph.bytes += ggml_nbytes(dst_view);
            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                if (ggml_tensor * scale_bank = g.scale_banks[b.ip][k]) {
                    const int64_t rows = g.scale_rows[b.ip][k];
                    const size_t scale_size = rows*sizeof(float);
                    ggml_backend_tensor_set_async(backend, scale_bank, l.scales[b.ip][k].data() + fl[i].expert*rows, fl[i].slot*scale_size, n*scale_size);
                    pf_graph.bytes += n*scale_size;
                }
            }
            i += n;
        }
        pf_plan.done |= 1u << b.ip;

        if (pf_plan.done == (1u << l.experts.size()) - 1) {
            prefill_commit(g, b.il);
        }
        pf_graph.us += ggml_time_us() - t0;
    }

    // which experts of layer il get which empty slots: reads the lookup state, changes nothing
    void prefill_make_plan(group & g, int32_t il, const int32_t * ids, int64_t n_used, int64_t n_tokens, size_t stride_used, size_t stride_token) {
        moe_cache_lru & lru = g.lru;
        const int32_t n_expert = lru.n_expert;

        pf_plan.valid = true;
        pf_plan.dead  = false;
        pf_plan.il    = il;
        pf_plan.done  = 0;
        pf_plan.fills.clear();

        std::vector<int32_t> n_all(n_expert, 0);
        std::vector<int32_t> n_last(n_expert, 0);
        const int64_t first_last = std::max<int64_t>(0, n_tokens - prefill_last);
        pf_plan.ids_n_used   = n_used;
        pf_plan.ids_n_tokens = n_tokens;
        pf_plan.ids.resize((size_t) (n_used*n_tokens));
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t k = 0; k < n_used; ++k) {
                const int32_t e = ids[t*stride_token + k*stride_used];
                GGML_ASSERT(e >= 0 && e < n_expert);
                pf_plan.ids[t*n_used + k] = e;
                n_all[e]++;
                n_last[e] += t >= first_last;
            }
        }
        std::vector<int32_t> order;
        for (int32_t e = 0; e < n_expert; ++e) {
            if (n_all[e] > 0) {
                order.push_back(e);
            }
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t c) {
            if (n_last[a] != n_last[c]) {
                return n_last[a] > n_last[c];
            }
            return n_all[a] != n_all[c] ? n_all[a] > n_all[c] : a < c;
        });

        const int32_t * slots = lru.slot_map[il];
        const int32_t share = (int32_t) ((int64_t) g.n_slots*prefill_share/100/(int64_t) g.layers.size());
        int32_t n_resident = 0;
        for (int32_t e = 0; e < n_expert; ++e) {
            n_resident += slots[e] < g.n_slots;
        }

        // the experts of the layer that this batch wants resident, the ones that are not are to be filled (only experts that the batch selects)
        const size_t n_want = std::min<size_t>(order.size(), (size_t) share);
        std::vector<int32_t> need;
        for (size_t i = 0; i < n_want; ++i) {
            if (slots[order[i]] >= g.n_slots) {
                need.push_back(order[i]);
            }
        }

        // empty slots are at the head of the first list: take them from there
        const size_t n_budget = (size_t) std::max(0, share - n_resident);
        std::vector<int32_t> empty_slots;
        for (int32_t s = lru.head[0]; s >= 0 && empty_slots.size() < std::min(need.size(), n_budget) && lru.key_of[s] < 0; s = lru.next[s]) {
            empty_slots.push_back(s);
        }
        // LLAMA_MOE_CACHE_PREFILL_FILL=2: a cache filled from a seed file has no empty slots, so the fill of the first prompts could not take the experts that the
        // generation is about to use (measured: first-request decode 23.5 instead of 26.9 t/s). The wanted experts that got no empty slot then replace SEEDED
        // experts of this layer that nothing has used since the seed (last use before the seed clock) and that this plan does not want, the least valuable first
        // (the score of victim(): age over 2^class). Without a seed file, or once the seeded experts were used, this changes nothing: =2 is then =1.
        // The replaced experts leave the lookup NOW, before any copy: a plan that is given up leaves empty slots, never a slot that the lookup maps to bytes of
        // another expert. The later tensors of this layer copy from the lookup state of their own callback, so they upload a replaced expert instead of reading
        // its old slot; the read-ahead of the other tensors is planned after this callback (readahead_end) and so reads them too.
        if (prefill_replace && empty_slots.size() < need.size() && (size_t) il < seed_clock.size() && seed_clock[il] >= 0) {
            std::vector<uint8_t> wanted(n_expert, 0);
            for (size_t i = 0; i < n_want; ++i) {
                wanted[order[i]] = 1;
            }
            std::vector<std::pair<double, int32_t>> vict; // (score, expert)
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t key = lru.make_key(il, e);
                const bool hit_since_seed = (size_t) il < seed_hit.size() && (size_t) e < seed_hit[il].size() && seed_hit[il][e];
                if (slots[e] < g.n_slots && !wanted[e] && lru.last_use[key] < seed_clock[il] && !hit_since_seed) {
                    const int64_t age = lru.clock[il] - lru.last_use[key];
                    vict.emplace_back(std::ldexp((double) age, -lru.class_of(key)), e);
                }
            }
            std::sort(vict.begin(), vict.end(), [](const auto & a, const auto & c) { return a.first != c.first ? a.first > c.first : a.second < c.second; });
            const size_t n_rep = std::min(need.size() - empty_slots.size(), vict.size());
            int32_t * smap = lru.slot_map[il];
            for (size_t i = 0; i < n_rep; ++i) {
                const int32_t e = vict[i].second;
                const int32_t s = smap[e];
                smap[e] = lru.empty;
                lru.key_of[s] = -1;
                lru.n_filled--;
                lru.move_to_head(s, 0); // an empty slot, where the scans for empty slots look
                empty_slots.push_back(s);
            }
            if (n_rep > 0) {
                g.dev.host_newer = true;
                pf_graph.replaced += n_rep;
            }
        }
        need.resize(empty_slots.size());

        // consecutive experts get consecutive slots where there are any, and are copied together
        std::sort(empty_slots.begin(), empty_slots.end());
        std::sort(need.begin(), need.end());
        for (size_t i = 0; i < need.size(); ++i) {
            pf_plan.fills.push_back({ need[i], empty_slots[i] });
        }
    }

    // the plan is given up: what its copies wrote is in empty slots that no lookup refers to, and the layer copies nothing more in this graph
    void prefill_give_up() {
        if (pf_plan.valid && !pf_plan.dead && pf_plan.done != 0) {
            pf_graph.dropped++;
            pf_graph.unpublished += pf_plan.fills.size();
        }
        pf_plan.dead = true;
    }

    // all the tensors of the plan are copied: the experts are in their slots (the next graph follows the copies on the stream), make them visible
    void prefill_commit(group & g, int32_t il) {
        moe_cache_lru & lru = g.lru;
        int32_t * slots = lru.slot_map[il];

        // what the plan saw is still the state (nothing else changes the cache between the tensors of a layer): if not, publish nothing
        for (const auto & f : pf_plan.fills) {
            if (lru.key_of[f.slot] >= 0 || slots[f.expert] < g.n_slots) {
                prefill_give_up();
                return;
            }
        }
        for (const auto & f : pf_plan.fills) {
            const int32_t key = lru.make_key(il, f.expert);
            lru.n_filled++;
            lru.use(il, key); // as a fill of a ubatch: the CRF is at least 1
            lru.key_of[f.slot] = key;
            slots[f.expert]    = f.slot;
            lru.move(f.slot, lru.class_of(key));
            pf_touched.emplace_back((int32_t) (&g - groups.data()), f.slot);
        }
        if (!pf_plan.fills.empty()) {
            g.dev.host_newer = true;
            pf_graph.layers++;
            pf_graph.experts += pf_plan.fills.size();
            pf_written += pf_plan.fills.size();
        }
        pf_plan.valid = false;
    }

    // before a graph is computed: report and check the fills of the previous one, drop a plan that was not completed
    void begin_graph() {
        if (!prefill_mode) {
            return;
        }
        prefill_give_up();
        pf_plan.valid = false;
        pf_plan.dead  = false;
        if (pf_graph.experts == 0 && pf_graph.dropped == 0 && pf_graph.replaced == 0) {
            return;
        }
        if (prefill_verify && !pf_touched.empty()) {
            prefill_check();
        }
        LLAMA_LOG_INFO("llama_moe_cache: prefill fill: %zu experts in %zu layers (%zu replaced, %zu plans dropped, %zu slots written but unpublished), %.2f MiB copied on the device, %.1f ms to issue\n",
            pf_graph.experts, pf_graph.layers, pf_graph.replaced, pf_graph.dropped, pf_graph.unpublished, pf_graph.bytes/1024.0/1024.0, pf_graph.us/1000.0);
        pf_total.replaced += pf_graph.replaced;
        pf_total.layers  += pf_graph.layers;
        pf_total.experts += pf_graph.experts;
        pf_total.dropped += pf_graph.dropped;
        pf_total.unpublished += pf_graph.unpublished;
        pf_total.bytes   += pf_graph.bytes;
        pf_total.us      += pf_graph.us;
        pf_graph = {};
        pf_touched.clear();
    }

    // the bytes of every slot that was filled and not checked yet, on the device, against the host experts; and that the lookup state agrees with the slots
    // the lookup state is the state at the fill: no graph has run since (see begin_graph, and the destructor)
    void prefill_check() {
        std::sort(pf_touched.begin(), pf_touched.end());
        pf_touched.erase(std::unique(pf_touched.begin(), pf_touched.end()), pf_touched.end());
        for (const auto & d : devices) {
            ggml_backend_synchronize(d.backend);
        }
        size_t checked = 0;
        size_t mismatch = 0;
        size_t state = 0;
        std::vector<uint8_t> buf;
        for (const auto & [ig, s] : pf_touched) {
            const group & g = groups[ig];
            const int32_t key = g.lru.key_of[s];
            if (key < 0) {
                mismatch++; // a filled slot that is empty
                continue;
            }
            const int32_t il = g.lru.key_layer(key);
            const int32_t e  = g.lru.key_expert(key);
            const layer & l  = layers[il];
            state += g.lru.slot_map[il][e] != s;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const size_t size = l.experts[ip]->nb[2];
                buf.resize(size);
                ggml_backend_tensor_get(g.banks[ip], buf.data(), (size_t) s*size, size);
                bool same = memcmp(buf.data(), (const uint8_t *) l.experts[ip]->data + (size_t) e*size, size) == 0;
                for (int c = 0; c < LLAMA_MOE_CACHE_SCALE_COUNT; ++c) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][c]) {
                        const int64_t rows = g.scale_rows[ip][c];
                        std::vector<float> sc(rows);
                        ggml_backend_tensor_get(scale_bank, sc.data(), (size_t) s*rows*sizeof(float), rows*sizeof(float));
                        same = same && memcmp(sc.data(), l.scales[ip][c].data() + (size_t) e*rows, rows*sizeof(float)) == 0;
                    }
                }
                checked++;
                mismatch += !same;
            }
        }
        // every resident expert of every group is in the slot that the slot map says, and the count of filled slots is right
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            int32_t n = 0;
            for (int32_t s = 0; s < g.n_slots; ++s) {
                const int32_t key = g.lru.key_of[s];
                if (key >= 0) {
                    n++;
                    state += g.lru.slot_map[g.lru.key_layer(key)][g.lru.key_expert(key)] != s;
                }
            }
            state += n != g.lru.n_filled;
        }
        pf_checked  += pf_touched.size();
        pf_mismatch += mismatch + state;
        LLAMA_LOG_INFO("llama_moe_cache: prefill fill check: slots=%zu tensors checked=%zu mismatches=%zu state errors=%zu (host bytes)\n", pf_touched.size(), checked, mismatch, state);
        pf_touched.clear();
    }

    // upload the experts of layer l to their slots, consecutive experts going to consecutive slots are uploaded together
    // returns the bytes uploaded; with flush = false the reads through the direct I/O reader stay queued in uploads, see flush_uploads
    size_t upload_fills(ggml_backend_t backend, const group & g, const layer & l, const std::vector<moe_cache_lru::fill> & fl, bool flush = true) {
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            for (size_t i = 0; i < fl.size();) {
                size_t n = 1;
                while (i + n < fl.size() && fl[i + n].expert == fl[i].expert + (int32_t) n && fl[i + n].slot == fl[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src = (const uint8_t *) w->data + fl[i].expert*expert_size;
                if (use_reader && host_tier && reader->ok && tier_ok.count(w) > 0) {
                    // the experts that the tier holds are uploaded from it, the runs between them are read
                    size_t miss_k = 0;
                    size_t miss_n = 0;
                    auto flush_miss = [&]() {
                        if (miss_n > 0) {
                            uploads.push_back({ bank, (fl[i].slot + miss_k)*expert_size, src + miss_k*expert_size, miss_n*expert_size });
                            miss_n = 0;
                        }
                    };
                    for (size_t k = 0; k < n; ++k) {
                        const uint32_t h = tier_take(w, fl[i].expert + (int64_t) k, true, false);
                        if (h != llama_moe_host_tier::none) {
                            pin_guard pin{ host_tier.get(), h }; // the miss run before it is queued first, which can throw
                            flush_miss();
                            queue_hit({ bank, (fl[i].slot + k)*expert_size, src + k*expert_size, expert_size, h });
                            pin.give();
                        } else {
                            if (miss_n == 0) {
                                miss_k = k;
                            }
                            miss_n++;
                        }
                    }
                    flush_miss();
                } else if (use_reader) {
                    uploads.push_back({ bank, fl[i].slot*expert_size, src, n*expert_size });
                } else {
                    ggml_backend_tensor_set_async(backend, bank, src, fl[i].slot*expert_size, n*expert_size);
                    if (fill_prof != nullptr) {
                        fill_prof->bytes_mmap += n*expert_size;
                        fill_prof->n_mmap++;
                    }
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fl[i].expert*rows, fl[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (flush && !uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }
        return bytes;
    }

    static uint64_t hash_bytes(const uint8_t * p, size_t n, uint64_t h = 14695981039346656037ull) {
        for (size_t i = 0; i < n; ++i) {
            h = (h ^ p[i])*1099511628211ull;
        }
        return h;
    }

    // what a seed file must have been made for: the model's layers and the shape of the experts of the layers that are cached, whatever the size of the cache
    std::vector<uint64_t> identity() const {
        std::vector<uint64_t> res = { (uint64_t) layers.size(), (uint64_t) n_expert_used };
        std::vector<std::pair<int32_t, const group *>> cached;
        for (const group & g : groups) {
            for (int32_t il : g.layers) {
                cached.emplace_back(il, &g);
            }
        }
        std::sort(cached.begin(), cached.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        for (const auto & [il, g] : cached) {
            res.push_back((uint64_t) il);
            res.push_back((uint64_t) g->ref.size());
            for (const ggml_tensor * t : g->ref) {
                res.push_back((uint64_t) t->type);
                res.push_back((uint64_t) t->ne[0]);
                res.push_back((uint64_t) t->ne[1]);
                res.push_back((uint64_t) t->ne[2]);
                res.push_back((uint64_t) t->nb[2]);
            }
        }
        return res;
    }

    // the resident experts of each cached layer, best first, as a seed file: no statistics are kept, a loader makes new ones from the rank
    std::vector<uint8_t> save_seed() {
        const llama_moe_cache_snapshot snap = snapshot(false);
        if (snap.layers.empty()) {
            return {};
        }
        llama_moe_seed_file f;
        f.identity = identity();
        for (const auto & sl : snap.layers) {
            llama_moe_seed_layer l;
            l.il      = sl.il;
            l.experts = llama_moe_seed_rank(sl.crf, sl.last_use, sl.clock, sl.resident, moe_cache_lru::crf_half_life);
            f.layers.push_back(std::move(l));
        }
        return llama_moe_seed_encode(f);
    }

    // everything in the file is checked before the cache is touched: the format, the identity, that each layer is a cached layer of this model and each expert
    // exists in it; the statistics are made here from the rank (see llama_moe_seed_synthesize), none are read
    bool load_seed(const uint8_t * data, size_t size, bool check, std::string & error, llama_moe_cache_seed_result * result) {
        seed_scope seed_prof_scope(*this);
        std::vector<uint32_t> n_expert_of(layers.size(), 0); // 0 = the layer is not a cached layer
        uint32_t max_expert = 0;
        for (const group & g : groups) {
            const uint32_t ne = (uint32_t) g.ref[0]->ne[2];
            max_expert = std::max(max_expert, ne);
            for (int32_t il : g.layers) {
                n_expert_of[il] = ne;
            }
        }
        llama_moe_seed_file f;
        if (!llama_moe_seed_decode(data, size, identity(), max_expert, f, error)) {
            return false;
        }
        size_t longest = 0;
        for (const auto & l : f.layers) {
            if (l.il < 0 || (size_t) l.il >= layers.size() || n_expert_of[l.il] == 0) {
                error = "seed file: a layer that this cache does not cache";
                return false;
            }
            for (uint32_t e : l.experts) {
                if (e >= n_expert_of[l.il]) {
                    error = "seed file: an expert that the model does not have";
                    return false;
                }
            }
            longest = std::max(longest, l.experts.size());
        }
        llama_moe_cache_snapshot snap;
        for (const auto & l : f.layers) {
            auto st = llama_moe_seed_synthesize(l.experts, n_expert_of[l.il], (int64_t) longest);
            llama_moe_cache_snapshot::layer sl;
            sl.il       = l.il;
            sl.clock    = (int64_t) longest;
            sl.crf      = std::move(st.crf);
            sl.last_use = std::move(st.last_use);
            sl.resident = std::move(st.resident);
            snap.layers.push_back(std::move(sl));
        }
        // LLAMA_MOE_CACHE_PREFILL_FILL=2: the experts of a layer last used before this clock came from the seed file and were never used since
        // the bookkeeping is allocated only for FILL=2, and BEFORE the seed is applied: if the allocation fails the seed is not applied (nothing is half done);
        // only stores of values that already exist follow the seed
        // nothing of it is constructed without FILL=2 (an empty unique_ptr allocates nothing, also with checked iterators)
        struct seed_book {
            std::vector<int64_t>              clock;
            std::vector<std::vector<uint8_t>> hit;
        };
        std::unique_ptr<seed_book> book;
        if (prefill_replace) {
            book = std::make_unique<seed_book>();
            book->clock.assign(layers.size(), -1);
            book->hit.resize(layers.size());
            for (const auto & sl : snap.layers) {
                if (sl.il >= 0 && (size_t) sl.il < layers.size() && layers[sl.il].ig >= 0) {
                    book->hit[sl.il].assign((size_t) groups[layers[sl.il].ig].lru.n_expert, 0);
                }
            }
        }
        const auto r = seed(snap, check);
        if (result != nullptr) {
            *result = r;
        }
        if (book) {
            for (const auto & sl : snap.layers) {
                if (sl.il >= 0 && (size_t) sl.il < layers.size() && layers[sl.il].ig >= 0) {
                    book->clock[sl.il] = groups[layers[sl.il].ig].lru.clock[sl.il];
                }
            }
            seed_clock = std::move(book->clock);
            seed_hit   = std::move(book->hit);
        }
        return true;
    }

    // resize: what the cache holds, for seed() of the cache that replaces it
    // the host has the state of the cache after download(), the bytes of the experts are not read unless they are hashed for the check
    llama_moe_cache_snapshot snapshot(bool hash_experts) {
        llama_moe_cache_snapshot res;
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue; // not cached, and its LRU was never initialized
            }
            download(g);
            ggml_backend_synchronize(devices[g.id].backend);
            const moe_cache_lru & lru = g.lru;
            const size_t n_ip = g.ref.size();
            for (int32_t il : g.layers) {
                const int32_t * slots = lru.slot_map[il];
                if (slots == nullptr) {
                    continue;
                }
                llama_moe_cache_snapshot::layer sl;
                sl.il    = il;
                sl.clock = lru.clock[il];
                sl.crf.assign(lru.crf.begin() + (size_t) il*lru.n_expert, lru.crf.begin() + (size_t) (il + 1)*lru.n_expert);
                sl.last_use.assign(lru.last_use.begin() + (size_t) il*lru.n_expert, lru.last_use.begin() + (size_t) (il + 1)*lru.n_expert);
                sl.resident.assign(lru.n_expert, 0);
                if (hash_experts) {
                    sl.hash.assign((size_t) lru.n_expert*n_ip, 0);
                }
                std::vector<uint8_t> buf;
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = slots[e];
                    if (s < 0 || s >= g.n_slots) {
                        continue;
                    }
                    sl.resident[e] = 1;
                    if (hash_experts) {
                        for (size_t ip = 0; ip < n_ip; ++ip) {
                            const size_t size = g.ref[ip]->nb[2];
                            buf.resize(size);
                            ggml_backend_tensor_get(g.banks[ip], buf.data(), (size_t) s*size, size);
                            sl.hash[(size_t) e*n_ip + ip] = hash_bytes(buf.data(), size);
                        }
                    }
                }
                res.layers.push_back(std::move(sl));
            }
        }
        return res;
    }

    // resize: fill the new, empty cache with the most valuable experts of the old one, see llama_moe_cache::seed
    // the experts are copied from the host, exactly as a miss would be, then the lookup state is set to what the cache would have if it had held them
    // the order is: prepare everything that allocates, upload, wait for the devices, commit the lookup state (no allocation); a failure after the
    // prepare waits for the devices and empties ALL groups, so the cache is either fully seeded or empty, and the caller can free it
    llama_moe_cache_seed_result seed(const llama_moe_cache_snapshot & snap, bool check) {
        seed_scope seed_prof_scope(*this);
        llama_moe_cache_seed_result res;
        const int64_t t0 = ggml_time_us();

        std::vector<int32_t> capacity(groups.size(), 0);
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (groups[ig].n_slots > 0 && groups[ig].lru.n_filled == 0) {
                capacity[ig] = groups[ig].n_slots;
            }
        }
        std::vector<int32_t> snap_of(layers.size(), -1); // layer -> index in snap.layers
        std::vector<llama_moe_keep_candidate> cands;
        for (size_t is = 0; is < snap.layers.size(); ++is) {
            const auto & sl = snap.layers[is];
            for (uint8_t r : sl.resident) {
                res.resident += r != 0;
            }
            if (sl.il < 0 || sl.il >= (int32_t) layers.size() || layers[sl.il].ig < 0 || capacity[layers[sl.il].ig] == 0) {
                continue;
            }
            const int32_t ig = layers[sl.il].ig;
            const size_t  ne = groups[ig].lru.n_expert;
            if (sl.crf.size() != ne || sl.last_use.size() != ne || sl.resident.size() != ne) {
                continue;
            }
            snap_of[sl.il] = (int32_t) is;
            for (int32_t e = 0; e < (int32_t) ne; ++e) {
                // a resident expert has a finite count and a last use that is not in the future; anything else is not trusted (the cache never makes it, a snapshot of it is always valid)
                if (sl.resident[e] && std::isfinite(sl.crf[e]) && sl.crf[e] >= 0.0f && sl.last_use[e] >= 0 && sl.last_use[e] <= sl.clock) {
                    cands.push_back({ ig, sl.il, e, llama_moe_resize_score(sl.crf[e], sl.clock - sl.last_use[e], moe_cache_lru::crf_half_life), sl.last_use[e] });
                }
            }
        }
        // 1. prepare: everything that allocates, before a byte is uploaded or any state changes (a throw here leaves the cache as it was)
        const llama_moe_keep_plan plan = llama_moe_resize_plan(cands, capacity);
        const std::vector<llama_moe_keep_slot> & kept = plan.kept;
        std::vector<std::vector<moe_cache_lru::fill>> run_fills(plan.runs.size());
        for (size_t ir = 0; ir < plan.runs.size(); ++ir) {
            const auto & r = plan.runs[ir];
            run_fills[ir].reserve(r.count);
            for (size_t i = r.first; i < r.first + r.count; ++i) {
                run_fills[ir].push_back({ kept[i].expert, kept[i].slot });
            }
        }
        uploads.reserve(plan.runs.size()*8);

        // 2. upload (one group at a time, one layer at a time), wait for the devices, 3. commit the lookup state; any failure resets ALL groups
        llama_moe_seed_ops ops;
        ops.upload = [&]() {
            for (size_t ir = 0; ir < plan.runs.size(); ++ir) {
                const auto & r = plan.runs[ir];
                const group & g = groups[r.group];
                res.bytes += upload_fills(devices[g.id].backend, g, layers[r.layer], run_fills[ir], false);
                if (ir + 1 == plan.runs.size() || plan.runs[ir + 1].group != r.group) {
                    if (!uploads.empty()) {
                        reader->upload(devices[g.id].backend, uploads);
                        uploads.clear();
                    }
                }
            }
        };
        ops.sync = [&]() {
            // every device that has a run, whether or not its uploads were issued: an upload may be in flight
            for (const auto & r : plan.runs) {
                ggml_backend_synchronize(devices[groups[r.group].id].backend);
            }
        };
        ops.commit = [&]() {
            // the statistics of every expert of the cached layers, then the kept experts: no allocation
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                if (capacity[ig] == 0) {
                    continue;
                }
                moe_cache_lru & lru = g.lru;
                for (int32_t il : g.layers) {
                    if (snap_of[il] < 0) {
                        continue;
                    }
                    const auto & sl = snap.layers[snap_of[il]];
                    std::copy(sl.crf.begin(),      sl.crf.end(),      lru.crf.begin()      + (size_t) il*lru.n_expert);
                    std::copy(sl.last_use.begin(), sl.last_use.end(), lru.last_use.begin() + (size_t) il*lru.n_expert);
                    lru.clock[il] = sl.clock;
                }
                for (size_t idx : plan.order[ig]) {
                    const auto & k = kept[idx];
                    const int32_t key = lru.make_key(k.layer, k.expert);
                    lru.key_of[k.slot]              = key;
                    lru.slot_map[k.layer][k.expert] = k.slot;
                    lru.n_filled++;
                    // the class of the CRF as of its last use, which is its CRF now
                    lru.move(k.slot, moe_cache_lru::class_of_crf(std::max(lru.crf[key], 1.0f)));
                }
                g.dev.host_newer = true;
            }
        };
        ops.reset = [&]() {
            drop_uploads(); // the queued reads must not go to a later miss (the devices were synchronized before)
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (capacity[ig] > 0) {
                    groups[ig].lru.clear();
                    groups[ig].dev.host_newer = true;
                }
            }
        };
        std::string error;
        if (!llama_moe_seed_run(ops, error)) {
            throw std::runtime_error(error.empty() ? "the uploads failed" : error);
        }
        res.kept = kept.size();

        if (check) try {
            res.verified = true;
            std::vector<uint8_t> buf;
            for (const auto & k : kept) {
                const group & g = groups[k.group];
                const layer & l = layers[k.layer];
                const auto * sl = snap_of[k.layer] >= 0 ? &snap.layers[snap_of[k.layer]] : nullptr;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t size = l.experts[ip]->nb[2];
                    buf.resize(size);
                    ggml_backend_tensor_get(g.banks[ip], buf.data(), (size_t) k.slot*size, size);
                    bool same = memcmp(buf.data(), (const uint8_t *) l.experts[ip]->data + (size_t) k.expert*size, size) == 0;
                    if (sl != nullptr && !sl->hash.empty()) {
                        same = same && sl->hash[(size_t) k.expert*l.experts.size() + ip] == hash_bytes(buf.data(), size);
                    }
                    for (int c = 0; c < LLAMA_MOE_CACHE_SCALE_COUNT; ++c) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][c]) {
                            const int64_t rows = g.scale_rows[ip][c];
                            std::vector<float> sc(rows);
                            ggml_backend_tensor_get(scale_bank, sc.data(), (size_t) k.slot*rows*sizeof(float), rows*sizeof(float));
                            same = same && memcmp(sc.data(), l.scales[ip][c].data() + (size_t) k.expert*rows, rows*sizeof(float)) == 0;
                        }
                    }
                    res.checked++;
                    res.mismatch += !same;
                }
            }
        } catch (const std::exception & e) {
            // the cache is seeded and consistent, only the check could not finish
            res.verified = false;
            LLAMA_LOG_WARN("llama_moe_cache: seed check failed: %s\n", e.what());
        }
        res.us = ggml_time_us() - t0;
        LLAMA_LOG_INFO("llama_moe_cache: seed: kept %zu of %zu resident experts, %.2f MiB uploaded, %.1f ms\n", res.kept, res.resident, res.bytes/1024.0/1024.0, res.us/1000.0);
        if (check && res.verified) {
            LLAMA_LOG_INFO("llama_moe_cache: seed check: kept=%zu tensors checked=%zu mismatches=%zu (host bytes%s)\n", res.kept, res.checked, res.mismatch,
                std::any_of(snap.layers.begin(), snap.layers.end(), [](const auto & sl) { return !sl.hash.empty(); }) ? " and the old device bytes" : "");
        }
        return res;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        const uint64_t ev0 = g.lru.n_evict;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts: the transfers of the slot path count into decode_prof
        size_t bytes = 0;
        {
            struct decode_scope {
                impl & c;
                explicit decode_scope(impl & c) : c(c) {
                    if (c.reader) {
                        c.reader->prof = &c.decode_prof;
                    }
                    c.fill_prof = &c.decode_prof;
                }
                ~decode_scope() {
                    if (c.reader) {
                        c.reader->prof = &c.prof;
                    }
                    c.fill_prof = nullptr;
                }
            } scope(*this);
            try {
                bytes = upload_fills(backend, g, l, fills);
            } catch (...) {
                // the plan has recorded the incoming experts in the slots, and their bytes did not (all) get there: a retry must not find a slot that holds another
                // expert's bytes. The cache of the group is emptied (its experts are read again), and what was queued is dropped
                drop_uploads();
                g.lru.clear();
                g.dev.host_newer = true;
                throw;
            }
        }
        tele.decode.add_layer(il, n_hit, fills.size() + cpu.size());
        tele.decode.cpu_misses += cpu.size();
        tele.decode.evictions  += g.lru.n_evict - ev0;

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    // the experts that the tensor w needs and that were not copied from the cache since the previous call
    void stats_prompt_tensor(const ggml_tensor * w, const std::vector<bool> & used) {
        const uint64_t hits = tele_cb_hits;
        tele_cb_hits = 0;
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        const uint64_t n_used = (uint64_t) std::count(used.begin(), used.end(), true);
        tele.prompt.add_layer(it->second.il, 0, n_used > hits ? n_used - hits : 0);
    }

    void stats_end_graph() {
        tele.prompt.add_profile(prof);
        prof.reset();
        tele_cb_hits = 0;
    }

    llama_moe_stats get_stats() const {
        llama_moe_stats s = tele;
        s.decode.add_profile(decode_prof);
        s.seed.add_profile(seed_prof);
        if (host_tier) {
            s.host_tier = host_tier->stats();
        }
        s.prompt.fill_slots = pf_total.experts + pf_graph.experts - std::min(pf_total.experts + pf_graph.experts, tele_fill_experts);
        s.prompt.fill_bytes = pf_total.bytes   + pf_graph.bytes   - std::min(pf_total.bytes   + pf_graph.bytes,   tele_fill_bytes);
        s.has_cache = true;
        return s;
    }

    void stats_reset() {
        tele = llama_moe_stats();
        decode_prof.reset();
        seed_prof.reset();
        if (host_tier) {
            host_tier->mark_reset();
        }
        prof.reset();
        tele_cb_hits = 0;
        tele_fill_experts = pf_total.experts + pf_graph.experts;
        tele_fill_bytes   = pf_total.bytes   + pf_graph.bytes;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (pf_total.experts > 0 || pf_graph.experts > 0 || pf_total.unpublished + pf_graph.unpublished > 0) {
            const size_t unpublished = pf_total.unpublished + pf_graph.unpublished;
            const char * verdict = "";
            char buf[200];
            if (prefill_verify) {
                if (pf_mismatch > 0) {
                    verdict = ", CHECK FAILED";
                } else if (pf_checked != pf_written) {
                    snprintf(buf, sizeof(buf), ", CHECK INCOMPLETE: %zu published slots, %zu checked, %zu unchecked", pf_written, pf_checked, pf_written - std::min(pf_written, pf_checked));
                    verdict = buf;
                } else {
                    // the slots that a given up plan wrote are never published and not checked: say so, never "all written slots"
                    snprintf(buf, sizeof(buf), ", %zu published slots checked, no mismatch%s", pf_written, unpublished > 0 ? " (the slots written but unpublished are not checked)" : "");
                    verdict = buf;
                }
            }
            LLAMA_LOG_INFO("llama_moe_cache: prefill fill: %zu experts in %zu layer fills (%zu plans dropped, %zu slots written but unpublished), %.2f MiB copied on the device%s\n",
                pf_total.experts + pf_graph.experts, pf_total.layers + pf_graph.layers, pf_total.dropped + pf_graph.dropped, unpublished,
                (pf_total.bytes + pf_graph.bytes)/1024.0/1024.0, verdict);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        g.res->add_input(std::make_unique<impl::input>(pimpl.get(), ig, in_graph));
    }

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], il, ids);
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return {};
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

void llama_moe_cache::prefill_fill(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, const int32_t * ids, int64_t n_used, int64_t n_tokens, size_t stride_used, size_t stride_token) {
    pimpl->prefill_fill(backend, w, dst, ids, n_used, n_tokens, stride_used, stride_token);
}

void llama_moe_cache::begin_graph() {
    pimpl->begin_graph();
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    // this flush owns its ranges: whatever happens in upload, none is left for a later flush
    std::vector<moe_cache_reader::range> pending;
    pending.swap(pimpl->uploads);
    // the storage goes back to the queue when the flush ends, whichever way, so that the next tensor does not allocate it again
    struct give_back {
        std::vector<moe_cache_reader::range> & pending;
        std::vector<moe_cache_reader::range> & uploads;
        ~give_back() {
            pending.clear();
            if (uploads.empty() && uploads.capacity() < pending.capacity()) {
                uploads.swap(pending);
            }
        }
    } back{ pending, pimpl->uploads };
    if (!pending.empty()) {
        pimpl->reader->upload(backend, pending);
    }
}

void llama_moe_cache::abort_copy(ggml_backend_t backend) {
    pimpl->abort_copy(backend);
}

void llama_moe_cache::set_ubatch_tokens(int64_t n_tokens) noexcept {
    pimpl->set_tier_tokens(n_tokens);
}

void llama_moe_cache::readahead_cancel() noexcept {
    try {
        pimpl->ra_cancel();
    } catch (...) {
    }
}

llama_moe_prefill_profile * llama_moe_cache::prefill_profile() {
    return &pimpl->prof;
}

bool llama_moe_cache::prefill_profile_log() const {
    return pimpl->prof_on;
}

void llama_moe_cache::stats_prompt_tensor(const ggml_tensor * w, const std::vector<bool> & used) {
    pimpl->stats_prompt_tensor(w, used);
}

void llama_moe_cache::stats_end_graph() {
    pimpl->stats_end_graph();
}

void llama_moe_cache::stats_retire() {
    pimpl->ra_finish();
    pimpl->stats_end_graph();
}

llama_moe_stats llama_moe_cache::stats() const {
    return pimpl->get_stats();
}

void llama_moe_cache::stats_reset() {
    pimpl->stats_reset();
}

void llama_moe_cache::stats_refresh_device() {
    pimpl->stats_refresh_device();
}

void llama_moe_cache::readahead_begin(const ggml_tensor * w, const std::vector<bool> & used, int64_t n_tokens, ggml_backend_t backend) {
    try {
        pimpl->ra_begin(w, used, n_tokens);
    } catch (...) {
        pimpl->ra_fail(backend);
    }
}

void llama_moe_cache::readahead_end(ggml_backend_t backend) {
    try {
        pimpl->ra_end(backend);
    } catch (...) {
        pimpl->ra_fail(backend);
    }
}

void llama_moe_cache::readahead_finish() {
    pimpl->ra_finish();
}

llama_moe_cache_snapshot llama_moe_cache::snapshot(bool hash_experts) {
    return pimpl->snapshot(hash_experts);
}

llama_moe_cache_seed_result llama_moe_cache::seed(const llama_moe_cache_snapshot & snap, bool check) {
    return pimpl->seed(snap, check);
}

std::vector<uint64_t> llama_moe_cache::identity() const {
    return pimpl->identity();
}

std::vector<uint8_t> llama_moe_cache::save_seed() {
    return pimpl->save_seed();
}

bool llama_moe_cache::load_seed(const uint8_t * data, size_t size, bool check, std::string & error, llama_moe_cache_seed_result * result) {
    return pimpl->load_seed(data, size, check, error, result);
}

size_t llama_moe_cache::transit_bytes() const {
    return pimpl->ra ? pimpl->ra->tr_bytes() : 0;
}

size_t llama_moe_cache::host_tier_bytes() const {
    return pimpl->host_tier ? pimpl->host_tier->capacity() : 0;
}

size_t llama_moe_cache::transit_expected() const {
    return pimpl->tr_expected;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    if (pimpl->ra && pimpl->ra->buf) {
        res[ggml_backend_buffer_get_type(pimpl->ra->buf.get())] += ggml_backend_buffer_get_size(pimpl->ra->buf.get());
    }
    if (pimpl->ra && pimpl->ra->tr_buf) {
        res[ggml_backend_buffer_get_type(pimpl->ra->tr_buf.get())] += ggml_backend_buffer_get_size(pimpl->ra->tr_buf.get());
    }
    return res;
}
