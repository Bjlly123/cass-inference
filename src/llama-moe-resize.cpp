#include "llama-moe-resize.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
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
