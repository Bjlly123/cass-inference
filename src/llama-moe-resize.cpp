#include "llama-moe-resize.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <set>
#include <tuple>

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
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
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
        memcpy(b, &v, sizeof(T)); // little endian hosts only: the file is not portable to a big endian machine and the check of the magic/version/hash refuses it there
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

constexpr uint32_t seed_version  = 1;
constexpr uint32_t seed_max_layers = 4096;
constexpr uint32_t seed_max_expert = 1u << 16;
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
        const uint32_t ne = (uint32_t) l.resident.size();
        w.put<int32_t>(l.il);
        w.put<int64_t>(l.clock);
        w.put<uint32_t>(ne);
        // the three arrays have n_expert entries each, whatever the caller gave
        for (uint32_t e = 0; e < ne; ++e) w.put<float>(e < l.crf.size() ? l.crf[e] : 0.0f);
        for (uint32_t e = 0; e < ne; ++e) w.put<int64_t>(e < l.last_use.size() ? l.last_use[e] : -1);
        for (uint32_t e = 0; e < ne; ++e) w.put<uint8_t>(l.resident[e] ? 1 : 0);
    }
    w.put<uint64_t>(llama_moe_seed_hash(w.out.data(), w.out.size()));
    return w.out;
}

bool llama_moe_seed_decode(const uint8_t * data, size_t size, const std::vector<uint64_t> & identity, llama_moe_seed_file & out, std::string & error) {
    auto fail = [&](const char * what) {
        llama_moe_resize_set_error(error, what, false);
        out = {};
        return false;
    };
    try {
        out = {};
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
        for (uint32_t i = 0; i < n_layers; ++i) {
            llama_moe_seed_layer l;
            l.il    = r.get<int32_t>();
            l.clock = r.get<int64_t>();
            const uint32_t ne = r.get<uint32_t>();
            if (!r.ok || ne > seed_max_expert || (size_t) ne*(4 + 8 + 1) > r.left()) {
                return fail("seed file: bad layer record");
            }
            l.crf.resize(ne);
            l.last_use.resize(ne);
            l.resident.resize(ne);
            r.raw(l.crf.data(), (size_t) ne*4);
            r.raw(l.last_use.data(), (size_t) ne*8);
            r.raw(l.resident.data(), ne);
            if (!r.ok || l.il < 0) {
                return fail("seed file: bad layer record");
            }
            for (uint32_t e = 0; e < ne; ++e) {
                if (l.resident[e] > 1 || !(l.crf[e] >= 0.0f)) { // also NaN
                    return fail("seed file: bad value");
                }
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
