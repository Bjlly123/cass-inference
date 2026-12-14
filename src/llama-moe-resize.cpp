#include "llama-moe-resize.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <set>
#include <chrono>
#include <random>
#include <atomic>
#include <cstdio>
#include <tuple>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#endif

llama_moe_resize_verdict llama_moe_resize_check(bool capable, size_t current, size_t requested, bool trace_active, bool optimizer_active) {
    if (!capable) {
        return LLAMA_MOE_RESIZE_NOT_CAPABLE;
    }
    if (optimizer_active) {
        return LLAMA_MOE_RESIZE_OPTIMIZER;
    }
    if (requested == current) {
        return LLAMA_MOE_RESIZE_SAME;
    }
    if (trace_active) {
        return LLAMA_MOE_RESIZE_TRACE;
    }
    return LLAMA_MOE_RESIZE_GO;
}

const char * llama_moe_resize_verdict_text(llama_moe_resize_verdict v) {
    switch (v) {
        case LLAMA_MOE_RESIZE_GO:          return "go";
        case LLAMA_MOE_RESIZE_SAME:        return "the cache already has this size";
        case LLAMA_MOE_RESIZE_NOT_CAPABLE: return "the context was created without a MoE cache (start with --moe-cache-mib N)";
        case LLAMA_MOE_RESIZE_TRACE:       return "LLAMA_MOE_CACHE_TRACE is set: a rebuild would truncate the trace file";
        case LLAMA_MOE_RESIZE_OPTIMIZER:   return "an optimizer is initialized on the context: it uses the scheduler that a resize releases";
    }
    return "?";
}

// an allocation failure while storing an error text must not escape: the caller may be the main loop of a server
static void llama_moe_resize_set_error(std::string & dst, const char * what, bool append) {
    try {
        if (append) {
            dst += "; without a cache: ";
            dst += what;
        } else {
            dst = what;
        }
    } catch (...) {
    }
}

llama_moe_resize_result llama_moe_resize_run(const llama_moe_resize_ops & ops, size_t old_size, size_t requested) {
    llama_moe_resize_result res;

    auto attempt = [&](size_t size) {
        ops.release();
        ops.build(size);
        res.installed = size;
    };

    try {
        attempt(requested);
        return res;
    } catch (const std::exception & e) {
        res.status = -1;
        llama_moe_resize_set_error(res.error, e.what(), false);
    } catch (...) {
        res.status = -1;
    }

    if (old_size > 0 && old_size != requested) {
        try {
            attempt(old_size);
            res.restored = true;
            return res;
        } catch (...) {
        }
    }

    res.installed = 0;
    try {
        attempt(0);
    } catch (const std::exception & e) {
        res.unusable = true;
        llama_moe_resize_set_error(res.error, e.what(), true);
    } catch (...) {
        res.unusable = true;
    }
    return res;
}

bool llama_moe_resize_keep_enabled(const char * env) {
    return env != nullptr && *env != '\0' && std::atoi(env) != 0;
}

float llama_moe_resize_score(float crf, int64_t age, float half_life) {
    if (!(crf > 0.0f)) {
        return 0.0f; // also NaN
    }
    if (age <= 0 || !(half_life > 0.0f)) {
        return crf;
    }
    return crf*std::exp2(-(float) age/half_life);
}

std::vector<llama_moe_keep_slot> llama_moe_resize_select(const std::vector<llama_moe_keep_candidate> & candidates, const std::vector<int32_t> & capacity) {
    std::vector<llama_moe_keep_candidate> sorted;
    sorted.reserve(candidates.size());
    for (const auto & c : candidates) {
        if (c.group >= 0 && (size_t) c.group < capacity.size() && capacity[c.group] > 0) {
            sorted.push_back(c);
            if (!(sorted.back().score > 0.0f)) {
                sorted.back().score = 0.0f; // NaN and negative
            }
        }
    }
    // the best first
    std::sort(sorted.begin(), sorted.end(), [](const llama_moe_keep_candidate & a, const llama_moe_keep_candidate & b) {
        if (a.group != b.group)       return a.group < b.group;
        if (a.score != b.score)       return a.score > b.score;
        if (a.last_use != b.last_use) return a.last_use > b.last_use;
        if (a.layer != b.layer)       return a.layer < b.layer;
        return a.expert < b.expert;
    });

    std::vector<llama_moe_keep_slot> res;
    std::set<std::tuple<int32_t, int32_t, int32_t>> seen;
    std::vector<int32_t> n_kept(capacity.size(), 0);
    for (const auto & c : sorted) {
        if (n_kept[c.group] >= capacity[c.group] || !seen.insert({ c.group, c.layer, c.expert }).second) {
            continue;
        }
        n_kept[c.group]++;
        res.push_back({ c.group, c.layer, c.expert, 0, c.last_use });
    }
    // slot order
    std::sort(res.begin(), res.end(), [](const llama_moe_keep_slot & a, const llama_moe_keep_slot & b) {
        return std::tie(a.group, a.layer, a.expert) < std::tie(b.group, b.layer, b.expert);
    });
    std::vector<int32_t> next(capacity.size(), 0);
    for (auto & k : res) {
        k.slot = next[k.group]++;
    }
    return res;
}

std::vector<size_t> llama_moe_resize_recency_order(const std::vector<llama_moe_keep_slot> & kept, int32_t group) {
    std::vector<size_t> res;
    for (size_t i = 0; i < kept.size(); ++i) {
        if (kept[i].group == group) {
            res.push_back(i);
        }
    }
    std::sort(res.begin(), res.end(), [&](size_t a, size_t b) {
        return kept[a].last_use != kept[b].last_use ? kept[a].last_use < kept[b].last_use : kept[a].slot < kept[b].slot;
    });
    return res;
}

llama_moe_keep_plan llama_moe_resize_plan(const std::vector<llama_moe_keep_candidate> & candidates, const std::vector<int32_t> & capacity) {
    llama_moe_keep_plan plan;
    plan.kept = llama_moe_resize_select(candidates, capacity);
    for (size_t i = 0; i < plan.kept.size();) {
        size_t j = i;
        while (j < plan.kept.size() && plan.kept[j].group == plan.kept[i].group && plan.kept[j].layer == plan.kept[i].layer) {
            j++;
        }
        plan.runs.push_back({ plan.kept[i].group, plan.kept[i].layer, i, j - i });
        i = j;
    }
    plan.order.resize(capacity.size());
    for (size_t g = 0; g < capacity.size(); ++g) {
        plan.order[g] = llama_moe_resize_recency_order(plan.kept, (int32_t) g);
    }
    return plan;
}

bool llama_moe_seed_run(const llama_moe_seed_ops & ops, std::string & error) {
    bool failed = false;
    auto step = [&](const std::function<void()> & f) {
        try {
            f();
        } catch (const std::exception & e) {
            if (!failed) {
                llama_moe_resize_set_error(error, e.what(), false);
            }
            failed = true;
        } catch (...) {
            failed = true;
        }
    };
    step(ops.upload);
    step(ops.sync); // also after a failed upload: transfers may be in flight
    if (!failed) {
        step(ops.commit);
    }
    if (failed) {
        try {
            ops.reset();
        } catch (...) {
        }
    }
    return !failed;
}

void llama_moe_wait_done(std::mutex & mutex, std::condition_variable & cv, const std::vector<uint8_t> & state, const size_t & ready) {
    try {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] {
            const size_t n = std::min(ready, state.size());
            for (size_t i = 0; i < n; ++i) {
                if (state[i] == 0) {
                    return false;
                }
            }
            return true;
        });
    } catch (...) {
        // fail closed: the callers are on a path that is already leaving, they cannot report this, and going on while a worker may still read into
        // memory that is about to be reused or freed is undefined behaviour; stopping is not
        GGML_ABORT("the MoE cache reader could not wait for its reads to finish (the mutex or the wait failed)");
    }
}

uint64_t llama_moe_seed_hash(const uint8_t * data, size_t size, uint64_t h) {
    for (size_t i = 0; i < size; ++i) {
        h = (h ^ data[i])*1099511628211ull;
    }
    return h;
}

namespace {

struct seed_writer {
    std::vector<uint8_t> out;
    template <typename T> void put(T v) {
        uint8_t b[sizeof(T)];
        memcpy(b, &v, sizeof(T)); // little endian hosts only: on a big endian host the version/hash checks refuse the file
        out.insert(out.end(), b, b + sizeof(T));
    }
    void raw(const void * p, size_t n) {
        const uint8_t * b = (const uint8_t *) p;
        out.insert(out.end(), b, b + n);
    }
};

struct seed_reader {
    const uint8_t * p;
    size_t n;
    size_t pos = 0;
    bool ok = true;
    size_t left() const { return n - pos; }
    template <typename T> T get() {
        T v{};
        if (!ok || left() < sizeof(T)) {
            ok = false;
            return v;
        }
        memcpy(&v, p + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    bool raw(void * dst, size_t bytes) {
        if (!ok || left() < bytes) {
            ok = false;
            return false;
        }
        memcpy(dst, p + pos, bytes);
        pos += bytes;
        return true;
    }
};

constexpr uint32_t seed_version  = 2;
constexpr uint32_t seed_max_layers = 4096;
constexpr uint32_t seed_max_identity = 1u << 20;

} // namespace

std::vector<uint8_t> llama_moe_seed_encode(const llama_moe_seed_file & f) {
    seed_writer w;
    w.raw("CIES", 4);
    w.put<uint32_t>(seed_version);
    w.put<uint32_t>((uint32_t) f.identity.size());
    for (uint64_t v : f.identity) {
        w.put<uint64_t>(v);
    }
    w.put<uint32_t>((uint32_t) f.layers.size());
    for (const auto & l : f.layers) {
        w.put<int32_t>(l.il);
        w.put<uint32_t>((uint32_t) l.experts.size());
        for (uint32_t e : l.experts) {
            w.put<uint32_t>(e);
        }
    }
    w.put<uint64_t>(llama_moe_seed_hash(w.out.data(), w.out.size()));
    return w.out;
}

bool llama_moe_seed_decode(const uint8_t * data, size_t size, const std::vector<uint64_t> & identity, uint32_t max_expert, llama_moe_seed_file & out, std::string & error) {
    auto fail = [&](const char * what) {
        llama_moe_resize_set_error(error, what, false);
        out = {};
        return false;
    };
    try {
        out = {};
        if (max_expert == 0 || max_expert > (1u << 16)) {
            return fail("seed file: bad expert count of the model");
        }
        if (data == nullptr || size < 4 + 4 + 4 + 4 + 8) {
            return fail("seed file: too short");
        }
        // the hash first: a truncated or corrupt file is refused before anything in it is trusted
        uint64_t want;
        memcpy(&want, data + size - 8, 8);
        if (llama_moe_seed_hash(data, size - 8) != want) {
            return fail("seed file: checksum mismatch (truncated or corrupt)");
        }
        seed_reader r{ data, size - 8 };
        char magic[4] = {};
        r.raw(magic, 4);
        if (memcmp(magic, "CIES", 4) != 0) {
            return fail("seed file: not a seed file");
        }
        if (r.get<uint32_t>() != seed_version) {
            return fail("seed file: unknown version");
        }
        const uint32_t n_id = r.get<uint32_t>();
        if (!r.ok || n_id > seed_max_identity || (size_t) n_id*8 > r.left()) {
            return fail("seed file: bad identity length");
        }
        std::vector<uint64_t> id(n_id);
        for (uint32_t i = 0; i < n_id; ++i) {
            id[i] = r.get<uint64_t>();
        }
        if (id != identity) {
            return fail("seed file: made for a different model or cache layout");
        }
        const uint32_t n_layers = r.get<uint32_t>();
        if (!r.ok || n_layers > seed_max_layers) {
            return fail("seed file: bad layer count");
        }
        llama_moe_seed_file res;
        res.identity = std::move(id);
        std::set<int32_t> seen_layers;
        std::vector<uint8_t> seen; // per expert, for the layer being read
        for (uint32_t i = 0; i < n_layers; ++i) {
            llama_moe_seed_layer l;
            l.il = r.get<int32_t>();
            const uint32_t count = r.get<uint32_t>();
            if (!r.ok || l.il < 0 || count > max_expert || (size_t) count*4 > r.left()) {
                return fail("seed file: bad layer record");
            }
            if (!seen_layers.insert(l.il).second) {
                return fail("seed file: a layer is listed twice");
            }
            seen.assign(max_expert, 0);
            l.experts.resize(count);
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t e = r.get<uint32_t>();
                if (!r.ok || e >= max_expert) {
                    return fail("seed file: bad expert id");
                }
                if (seen[e]) {
                    return fail("seed file: an expert is listed twice in a layer");
                }
                seen[e] = 1;
                l.experts[k] = e;
            }
            res.layers.push_back(std::move(l));
        }
        if (r.left() != 0) {
            return fail("seed file: trailing bytes");
        }
        out = std::move(res);
        return true;
    } catch (...) {
        out = {};
        llama_moe_resize_set_error(error, "seed file: out of memory", false);
        return false;
    }
}

std::vector<uint32_t> llama_moe_seed_rank(const std::vector<float> & crf, const std::vector<int64_t> & last_use, int64_t clock, const std::vector<uint8_t> & resident, float half_life) {
    struct item { uint32_t e; float score; int64_t last_use; };
    std::vector<item> v;
    const size_t n = std::min(resident.size(), std::min(crf.size(), last_use.size()));
    for (size_t e = 0; e < n; ++e) {
        if (!resident[e]) {
            continue;
        }
        float c = crf[e];
        if (!std::isfinite(c) || c < 0.0f) {
            c = 0.0f;
        }
        // an age is never negative or overflowing: a time in the future counts as just used
        const int64_t lu  = last_use[e];
        const int64_t age = lu >= clock || clock < 0 || lu < 0 ? 0 : clock - lu;
        v.push_back({ (uint32_t) e, llama_moe_resize_score(c, age, half_life), lu });
    }
    std::sort(v.begin(), v.end(), [](const item & a, const item & b) {
        if (a.score != b.score)       return a.score > b.score;
        if (a.last_use != b.last_use) return a.last_use > b.last_use;
        return a.e < b.e;
    });
    std::vector<uint32_t> res;
    res.reserve(v.size());
    for (const auto & it : v) {
        res.push_back(it.e);
    }
    return res;
}

llama_moe_seed_stats llama_moe_seed_synthesize(const std::vector<uint32_t> & experts, uint32_t n_expert, int64_t clock) {
    llama_moe_seed_stats s;
    s.crf.assign(n_expert, 0.0f);
    s.last_use.assign(n_expert, -1);
    s.resident.assign(n_expert, 0);
    for (size_t r = 0; r < experts.size(); ++r) {
        const uint32_t e = experts[r];
        if (e >= n_expert) {
            continue;
        }
        const int64_t t = clock - 1 - (int64_t) r;
        if (t < 0) {
            continue; // the caller gave a clock below the length of the list: the expert is left out rather than given an invalid time
        }
        s.crf[e]      = 1.0f;
        s.last_use[e] = t;
        s.resident[e] = 1;
    }
    return s;
}

// ---- writing a seed file

namespace {

std::string seed_unique_suffix() {
    static std::atomic<uint64_t> counter{0};
    std::random_device rd;
    const uint64_t t = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    uint64_t x = ((uint64_t) rd() << 32) ^ rd() ^ t ^ (counter++ * 0x9e3779b97f4a7c15ull);
#if defined(_WIN32)
    const unsigned long pid = (unsigned long) GetCurrentProcessId();
#else
    const unsigned long pid = (unsigned long) getpid();
#endif
    char buf[64];
    snprintf(buf, sizeof(buf), "%lu-%016llx", pid, (unsigned long long) x);
    return buf;
}

// in the same directory as the destination (a rename across volumes is a copy), with a short name of its own: the name of the destination can be as long as the
// system allows and a prefix and suffix would make the temporary one too long
std::string seed_temp_name(const std::string & path) {
    const size_t slash = path.find_last_of("/\\");
    const std::string dir = slash == std::string::npos ? "" : path.substr(0, slash + 1);
    return dir + ".moe-seed-" + seed_unique_suffix() + ".tmp";
}

#if defined(_WIN32)
std::wstring seed_widen(const std::string & s) {
    if (s.empty()) {
        return std::wstring();
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), nullptr, 0);
    if (n <= 0) {
        return std::wstring();
    }
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), &w[0], n);
    return w;
}
#endif

} // namespace

std::string llama_moe_seed_temp_name(const std::string & path) {
    return seed_temp_name(path);
}

bool llama_moe_seed_path_ok(const std::string & path) {
    if (path.empty()) {
        return false;
    }
    for (unsigned char c : path) {
        if (c == 0 || c >= 0x80) {
            return false;
        }
    }
    return true;
}

bool llama_moe_seed_write_file(const std::string & path, const std::vector<uint8_t> & bytes, std::string & error) {
    try {
        if (!llama_moe_seed_path_ok(path)) {
            llama_moe_resize_set_error(error, "seed file: the path must be plain ASCII and not empty", false);
            return false;
        }
#if defined(_WIN32)
        const std::wstring wpath = seed_widen(path);
        if (wpath.empty()) {
            llama_moe_resize_set_error(error, "seed file: the path is not valid UTF-8", false);
            return false;
        }
        HANDLE h = INVALID_HANDLE_VALUE;
        std::string tmp;
        std::wstring wtmp;
        for (int attempt = 0; attempt < 8 && h == INVALID_HANDLE_VALUE; ++attempt) {
            tmp  = seed_temp_name(path);
            wtmp = seed_widen(tmp);
            // CREATE_NEW: fails if anything (a file, a link) is there already
            h = CreateFileW(wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE && GetLastError() != ERROR_FILE_EXISTS && GetLastError() != ERROR_ALREADY_EXISTS) {
                break;
            }
        }
        if (h == INVALID_HANDLE_VALUE) {
            llama_moe_resize_set_error(error, "seed file: cannot create a temporary file next to the destination", false);
            return false;
        }
        bool ok = true;
        size_t done = 0;
        while (ok && done < bytes.size()) {
            DWORD w = 0;
            const DWORD chunk = (DWORD) std::min<size_t>(bytes.size() - done, 1u << 20);
            ok = WriteFile(h, bytes.data() + done, chunk, &w, nullptr) && w == chunk;
            done += w;
        }
        ok = ok && FlushFileBuffers(h);
        const bool closed = CloseHandle(h) != 0; // checked on its own: the handle is gone either way
        ok = ok && closed;
        ok = ok && MoveFileExW(wtmp.c_str(), wpath.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
        if (!ok) {
            DeleteFileW(wtmp.c_str());
            llama_moe_resize_set_error(error, "seed file: could not write or replace the file", false);
            return false;
        }
        return true;
#else
        int fd = -1;
        std::string tmp;
        for (int attempt = 0; attempt < 8 && fd < 0; ++attempt) {
            tmp = seed_temp_name(path);
#if defined(O_CLOEXEC)
            // not inherited by a process that the server starts while the file is open (a child would keep the descriptor, and the space of an unlinked file)
            fd  = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666); // the umask applies, as for fopen
#else
            fd  = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
            if (fd >= 0) {
                fcntl(fd, F_SETFD, FD_CLOEXEC);
            }
#endif
            if (fd < 0 && errno != EEXIST) {
                break;
            }
        }
        if (fd < 0) {
            llama_moe_resize_set_error(error, "seed file: cannot create a temporary file next to the destination", false);
            return false;
        }
        bool ok = true;
        size_t done = 0;
        while (ok && done < bytes.size()) {
            const ssize_t w = write(fd, bytes.data() + done, bytes.size() - done);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) {
                    continue;
                }
                ok = false;
            } else {
                done += (size_t) w;
            }
        }
        ok = ok && fsync(fd) == 0;
        const bool closed = close(fd) == 0;
        ok = ok && closed;
        ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) {
            unlink(tmp.c_str());
            llama_moe_resize_set_error(error, "seed file: could not write or replace the file", false);
            return false;
        }
        return true;
#endif
    } catch (...) {
        llama_moe_resize_set_error(error, "seed file: out of memory", false);
        return false;
    }
}
