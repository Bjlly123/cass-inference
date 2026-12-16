#pragma once

// one memory plan for the device memory of a running context: the expert cache and the context capacity (KV cache) draw on the same budget,
// so a decision about one of them has to be made with the other in view (see docs/cie/unified-memory.md)
//
// this is a PLANNING MODEL, not an enforcement: the operating system and the driver allocate; the plan only refuses or reshapes requests that its numbers say would not fit
// the numbers are of four kinds, and the state keeps them apart:
//   requested: what the operator or a caller asked for (budget, a cache size, a capacity)
//   observed:  what the library reports now (buffer sizes of the model, the compute buffers, the cache and the memory module; the free memory of the device if known)
//   estimated: what the plan computes from those (the size of a KV cache at another capacity, the peak while a resize runs)
//   reserved:  the margin that is kept free below the budget, and the transient bytes of a transaction that is being planned
// the sizes and the decisions are kept free of any model and device so that they can be tested without one (tests/test-mem-plan.cpp)
//
// the transients follow what the library does:
//   context resize (llama_context_resize_ctx): the new memory module is built while the old one exists, the old compute buffers are released before the new ones are reserved,
//     so the peak is the old module + the new module + the larger of the old and the new compute buffers, with the cache untouched
//   cache resize (llama_moe_cache_resize): the old cache is released before the new one is built, they never exist together: the peak is the larger of the two caches
// the planner assumes that the caller runs a transaction to completion between two decodes (the server task loop does), and re-reads the observed numbers after each step

#include "llama-ctx-resize.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>

static constexpr uint64_t LLAMA_MEM_PLAN_MIB = 1024ull*1024ull;

enum llama_mem_plan_verdict {
    LLAMA_MEM_PLAN_GO,                      // it fits as it is
    LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK,   // it fits when the expert cache is first set to cache_pre
    LLAMA_MEM_PLAN_SAME,                    // nothing to do
    LLAMA_MEM_PLAN_HOLD,                    // not now: the conditions of the idle path (dwell, occupancy, a step of at least half) are not met
    LLAMA_MEM_PLAN_REFUSE_NO_MEMORY,        // it does not fit even with an empty cache
    LLAMA_MEM_PLAN_REFUSE_FLOOR,            // it would fit only with a cache below its floor
    LLAMA_MEM_PLAN_REFUSE_SIZE,             // the size is not allowed: above the ceiling, zero, or below the cells in use
};

inline const char * llama_mem_plan_verdict_text(llama_mem_plan_verdict v) {
    switch (v) {
        case LLAMA_MEM_PLAN_GO:                    return "go";
        case LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK: return "go after the expert cache is shrunk";
        case LLAMA_MEM_PLAN_SAME:                  return "nothing to change";
        case LLAMA_MEM_PLAN_HOLD:                  return "not now";
        case LLAMA_MEM_PLAN_REFUSE_NO_MEMORY:      return "does not fit in the memory budget even with no expert cache";
        case LLAMA_MEM_PLAN_REFUSE_FLOOR:          return "fits only with an expert cache below its floor";
        case LLAMA_MEM_PLAN_REFUSE_SIZE:           return "the size is not allowed";
    }
    return "?";
}

// configurations the plan does not support: a positive LLAMA_MEM_BUDGET_MIB together with one of them is refused at start (the server does not start),
// so that a requested budget is never given up silently; nullptr when the configuration is supported
//   upload_stream: LLAMA_MOE_UPLOAD_STREAM is on; idle_sleep: --sleep-idle-seconds is set (>= 0);
//   n_gpu_devices: the distinct non-CPU devices of the target and the draft model; split_device: one of them is a tensor-split (META) device
inline const char * llama_mem_plan_unsupported(bool upload_stream, bool idle_sleep, size_t n_gpu_devices, bool split_device) {
    if (upload_stream) {
        return "LLAMA_MEM_BUDGET_MIB and LLAMA_MOE_UPLOAD_STREAM cannot be combined: the memory plan does not support the upload stream; "
               "unset LLAMA_MOE_UPLOAD_STREAM to keep the budget, or unset LLAMA_MEM_BUDGET_MIB to use the stream without a plan";
    }
    if (idle_sleep) {
        return "LLAMA_MEM_BUDGET_MIB and --sleep-idle-seconds cannot be combined: the memory plan does not support idle sleep; "
               "remove --sleep-idle-seconds to keep the budget, or unset LLAMA_MEM_BUDGET_MIB to use idle sleep without a plan";
    }
    if (split_device) {
        return "LLAMA_MEM_BUDGET_MIB cannot be combined with a tensor split (--split-mode tensor): the memory plan supports one GPU without a tensor split; "
               "use --split-mode layer or none with one GPU (--split-mode tensor makes a tensor-split device even with one --device), or unset LLAMA_MEM_BUDGET_MIB";
    }
    if (n_gpu_devices > 1) {
        return "LLAMA_MEM_BUDGET_MIB cannot be used with more than one GPU (the target and the draft model use several devices): the memory plan supports one GPU only; "
               "put the model and the draft on the same single GPU (--device, and --device-draft for a draft model), or unset LLAMA_MEM_BUDGET_MIB";
    }
    return nullptr;
}

struct llama_mem_plan_cfg {
    uint32_t grow_factor_pct     = 200;     // a grow goes to at least this percentage of the capacity (200 = twice), or to what is needed if that is more
    uint32_t grow_step_tokens    = 0;       // a grow is also at least this many tokens more than the capacity (0 = no minimum)
    uint32_t shrink_below_pct    = 25;      // the idle path shrinks only when the cells used (peak over the dwell) are below this percentage of the capacity
    uint32_t shrink_headroom_pct = 200;     // and then to this percentage of the cells used, never below the size at launch; so a +1 token growth does not bring the grow back at once
    uint64_t shrink_dwell_ms     = 60000;   // the occupancy must have been low, and the server idle, for this long
    uint64_t cooldown_ms         = 30000;   // minimum time since the last committed transaction before the idle path acts
    bool     ctx_shrink          = true;    // the idle path may shrink the capacity (the server turns it off when the capacity cannot grow back by itself)
    bool     cache_regrow        = true;    // a shrink (and the idle path) gives the freed bytes back to the cache, up to its preferred size
    uint64_t cache_regrow_min    = 256ull * LLAMA_MEM_PLAN_MIB; // the idle path regrows the cache only for at least this many bytes
    uint64_t cache_shrink_extra  = 64ull * LLAMA_MEM_PLAN_MIB;  // a cache that is shrunk for a capacity change goes this much below what the numbers allow, so that a few MiB of drift in what is observed afterwards do not fail the check
    uint64_t cache_min_step      = 64ull * LLAMA_MEM_PLAN_MIB;  // a request that would grow the cache by less than this is not carried out (the same request twice does not rebuild the cache)
};

// the consumers that keep host memory for the plan: the host tier of the expert cache, the host-resident part of the KV cache, and the pinned staging of the transfers
enum llama_mem_host_consumer {
    LLAMA_MEM_HOST_EXPERT_TIER = 0,
    LLAMA_MEM_HOST_KV          = 1,
    LLAMA_MEM_HOST_STAGING     = 2,
    LLAMA_MEM_HOST_N           = 3,
};

inline const char * llama_mem_host_consumer_text(int c) {
    switch (c) {
        case LLAMA_MEM_HOST_EXPERT_TIER: return "expert host tier";
        case LLAMA_MEM_HOST_KV:          return "host-resident KV";
        case LLAMA_MEM_HOST_STAGING:     return "pinned staging";
    }
    return "?";
}

struct llama_mem_plan_state {
    // requested
    uint64_t budget      = 0;   // the ceiling for the memory of the devices of this process, bytes
    uint64_t margin      = 0;   // kept free below the budget
    uint64_t cache_min   = 0;   // the floor of the expert cache: the plan never shrinks it below this
    uint64_t cache_ceiling = 0; // the largest cache that a request may be granted (--moe-cache-max-mib), 0: none
    uint64_t cache_pref  = 0;   // the size the operator wants (the launch size, or the last one requested); the plan gives the cache back up to this
    uint32_t ctx_launch  = 0;   // the capacity at launch: the idle path never shrinks below it
    uint32_t ctx_ceiling = 0;   // the largest capacity (LLAMA_CTX_RESIZE_MAX or the launch one)
    uint32_t n_seq_max   = 1;
    bool     unified     = true;
    uint32_t n_batch     = 0;   // the smallest capacity of a causal context

    // observed (device memory, summed over the devices of the context; host buffers are not in the budget)
    uint64_t fixed       = 0;   // model tensors on the device, the draft model, and anything else that no resize changes
    uint64_t compute     = 0;   // the compute buffers of the scheduler(s) now
    uint64_t unaccounted = 0;   // device memory that the devices report in use beyond the buffers that the library tracks (runtime, driver, pools); the devices report it for the whole device, so it can include other processes (the conservative reading)
    uint64_t transit_obs = 0;   // the device bytes of the transit buffer that the cache has now, as the library reports them (0: no upload stream, or it failed); they are in the device bytes of the cache
    uint64_t transit_exp = 0;   // the device bytes that the library gives the transit buffer of a cache that is built (the same formula as the allocation); 0 if the stream is off or never was set up
    uint64_t transit_min = 0;   // LLAMA_MEM_TRANSIT_MIB: the least that the plan reserves for it, it can only raise the reserve
    uint64_t cache_cur   = 0;   // the expert cache on the devices
    uint64_t kv_tgt_cur  = 0;   // the memory module of the target context, on the devices
    uint64_t kv_dft_cur  = 0;   // the memory module of the draft (multi-token prediction) context, 0 if none
    uint32_t ctx_cur     = 0;   // capacity now
    uint64_t cells_in_use = 0;  // cells in use now: the sum over the sequences
    uint64_t cells_max_seq = 0; // the most cells of one sequence (the bound of a context with a private pool per sequence)
    uint32_t ctx_dft_cur = 0;   // capacity of the draft context now (0: the draft has none, or the same as the target)
    uint32_t dft_n_seq_max = 0; // the draft context's own pool layout (0: as the target): its capacity is padded on its own
    bool     dft_unified = true;
    bool     free_known  = false;
    uint64_t dev_free    = 0;   // free memory reported by the devices now (a second limit besides the budget: other processes use the devices too)

    // memory domains and phase reuse (all zero / false by default: the arithmetic is then exactly that of v0.4)
    //   uma:           the device and the host memory are one physical pool (an integrated GPU): the host reservations below count against `budget` together with the device bytes, once
    //                  (a discrete GPU has two pools: the host reservations count against host_budget and never against the device budget)
    //   host_budget:   the ceiling for the host reservations of the consumers, bytes, 0: none (the ceiling of a discrete GPU's host pool, and a second ceiling with a unified pool)
    //   host_res:      requested by the consumers and reported through llama_mem_plan_host_set: the expert host tier, the host-resident KV, the pinned staging
    //   reclaimable:   device bytes in use now (they are in the numbers above) that their owner can give back on request; reported, never counted as free
    //   graph_est:     requested: the device memory that the backend is expected to keep for captured graphs after the first long prompt (the plan cannot see it before)
    //   graph_reserve: reserved: the part of that estimate which the limit holds while the graphs are on (0 when the graphs are off, or when nothing was estimated)
    //   graph_seen:    observed: how much the untracked device memory has grown since the plan started (the graphs and the pool are in it once they exist); it releases the reserve
    //   graph_credit:  the bytes that turning the graphs off added to the preferred size of the expert cache (cache_pref)
    bool     uma           = false;
    uint64_t host_budget   = 0;
    uint64_t host_res[LLAMA_MEM_HOST_N] = { 0, 0, 0 };
    uint64_t reclaimable   = 0;
    uint64_t graph_est     = 0;
    uint64_t graph_reserve = 0;
    uint64_t graph_seen    = 0;
    uint64_t graph_captured = 0; // the part of graph_seen that the backend reports as allocated for captured graphs: only that releases the reserve (0: nothing is reported, the reserve is kept; another process that takes device memory is in graph_seen too)
    uint64_t host_seen[LLAMA_MEM_HOST_N] = { 0, 0, 0 };   // the part of host_res that the device memory reading already shows (touched pages): only that is taken out of the reading; an untouched part of a reservation is in no reading yet
    uint64_t graph_credit  = 0;
    // KV tiers (stream C): part of the KV cache can be on the host (llama_kv_relocate); the plan's kv_*_cur are the device bytes
    //   kv_tgt_host / kv_dft_host: the KV bytes of the target / draft context on the host tier (they are in host_res[LLAMA_MEM_HOST_KV] too)
    //   kv_restore:                the device bytes that a restore of them needs: held by the limit while the KV is on the host, so that no cache growth, idle regrow or capacity growth takes them
    uint64_t kv_tgt_host   = 0;
    uint64_t kv_dft_host   = 0;
    uint64_t kv_restore    = 0;

    // estimated (the slope of a memory module with the capacity, the growth of the compute buffers, a reserve for the compute buffers that are reserved again)
    uint64_t kv_tgt_per_token = 0;
    uint64_t kv_dft_per_token = 0;
    uint64_t compute_per_token = 0;
    uint64_t compute_slack   = 0;
    bool     reserve_pending = false;   // the compute buffers were released by a KV relocation and no reservation has succeeded since (also with the KV back on the device): the scratch stays held until one does
    uint64_t compute_ref     = 0;   // the compute buffers when a scheduler was last seen (a context whose scheduler is gone reports 0; a cache rebuild reserves them again)

    uint64_t generation  = 0;   // counts the committed transactions
    llama_mem_plan_cfg cfg;
};

//
// the sizes
//

inline uint64_t llama_mem_plan_sat_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

inline uint64_t llama_mem_plan_down_mib(uint64_t x) { return x / LLAMA_MEM_PLAN_MIB * LLAMA_MEM_PLAN_MIB; }

// the memory module of one context at a capacity of n tokens, anchored at the observed size at the current capacity
inline uint64_t llama_mem_plan_kv_at(uint64_t cur_bytes, uint64_t per_token, uint32_t ctx_cur, uint64_t n) {
    if (n >= ctx_cur) {
        return cur_bytes + per_token * (n - ctx_cur);
    }
    return llama_mem_plan_sat_sub(cur_bytes, per_token * (ctx_cur - n));
}

// the capacity that the draft context builds for a request of n tokens (padded on its own pool layout), n if it has none of its own
inline uint64_t llama_mem_plan_dft_capacity(const llama_mem_plan_state & s, uint64_t n) {
    if (s.dft_n_seq_max == 0 || n > UINT32_MAX) {
        return n;
    }
    llama_ctx_sizes z;
    return llama_ctx_resize_sizes((uint32_t) n, s.dft_n_seq_max, s.dft_unified, z) ? z.n_ctx : n;
}

// the memory module at a capacity of n tokens: at another capacity it is anchored at the whole KV of each context (the layers on the host tier included), because a capacity change restores
// them first and builds the new module on the device; at the capacity it has now it is what is on the device (the restore reserve in the limit pays for the rest)
inline uint64_t llama_mem_plan_kv(const llama_mem_plan_state & s, uint64_t n) {
    const uint32_t dft_cur = s.ctx_dft_cur != 0 ? s.ctx_dft_cur : s.ctx_cur;
    const uint64_t n_dft   = llama_mem_plan_dft_capacity(s, n);
    const uint64_t tgt_cur = n == s.ctx_cur ? s.kv_tgt_cur : s.kv_tgt_cur + s.kv_tgt_host;
    const uint64_t dft_now = n_dft == dft_cur ? s.kv_dft_cur : s.kv_dft_cur + s.kv_dft_host;
    return llama_mem_plan_kv_at(tgt_cur, s.kv_tgt_per_token, s.ctx_cur, n) + llama_mem_plan_kv_at(dft_now, s.kv_dft_per_token, dft_cur, n_dft);
}

// the cells that a smaller capacity must hold: the sum over the sequences when the pool is shared (unified), the largest sequence with a pool per sequence (as llama-ctx-resize.h)
inline uint64_t llama_mem_plan_cells_bound(const llama_mem_plan_state & s) {
    return s.unified ? s.cells_in_use : s.cells_max_seq;
}

// the capacity of one pool at a total capacity n: n when the pool is shared, n / n_seq_max with a pool per sequence
inline uint64_t llama_mem_plan_pool_cap(const llama_mem_plan_state & s, uint64_t n) {
    return s.unified || s.n_seq_max <= 1 ? n : n / s.n_seq_max;
}

// a compute-buffer growth estimate for a capacity that has not been resized yet: a share of the observed compute buffers grows with the capacity (pct of proportional growth)
inline uint64_t llama_mem_plan_compute_seed(uint64_t compute, uint32_t ctx, uint32_t pct) {
    return ctx > 0 ? compute / ctx * pct / 100 : 0;
}

// the slope of a memory module: bytes per token cell, from two observations (the part that does not depend on the capacity, such as a recurrent state, is then left out)
// with one observation (n2 == 0 or equal) the module is taken as linear, which over-estimates a grow
inline uint64_t llama_mem_plan_kv_slope(uint64_t bytes1, uint32_t n1, uint64_t bytes2, uint32_t n2) {
    if (n2 == 0 || n1 == n2 || bytes1 == bytes2) {
        return n1 > 0 ? bytes1 / n1 : 0;
    }
    const uint64_t db = bytes1 > bytes2 ? bytes1 - bytes2 : bytes2 - bytes1;
    const uint64_t dn = n1 > n2 ? n1 - n2 : n2 - n1;
    return (db + dn - 1) / dn; // rounded up: an estimate that errs on the side of more memory
}

// the transit buffer of the cache that is installed: what the library reports it has, and not less than the operator's lower bound
inline uint64_t llama_mem_plan_transit_now(const llama_mem_plan_state & s) {
    return std::max(s.transit_obs, s.transit_min);
}

// the transit buffer of a cache that is built: what the library gives it (the same formula as its allocation), never less than what the cache has now, and not less than the operator's lower bound
inline uint64_t llama_mem_plan_transit_build(const llama_mem_plan_state & s) {
    return std::max(std::max(s.transit_obs, s.transit_exp), s.transit_min);
}

// the transit buffer that goes with a cache of this size: none with no cache (a resize to 0 destroys the cache and its buffers), what the cache has now if it stays, what a rebuild gives otherwise
inline uint64_t llama_mem_plan_transit(const llama_mem_plan_state & s, uint64_t cache) {
    return cache == 0 ? 0 : (cache == s.cache_cur ? llama_mem_plan_transit_now(s) : llama_mem_plan_transit_build(s));
}

// the slots of the cache: the device bytes that the cache reports less the transit buffer that the library reports (a request of a cache size does not include it, the library adds it again to every request)
inline uint64_t llama_mem_plan_cache_slots(const llama_mem_plan_state & s, uint64_t cache_device_bytes) {
    return llama_mem_plan_sat_sub(cache_device_bytes, s.transit_obs);
}

// the largest cache (slots) for a room of this many bytes when the cache is built: the slots and the transit buffer must both fit, 0 if the room is not larger than the transit buffer
inline uint64_t llama_mem_plan_cache_in_room(const llama_mem_plan_state & s, uint64_t room) {
    return llama_mem_plan_sat_sub(room, llama_mem_plan_transit_build(s));
}

// the largest cache (slots) that a rebuild of a cache of this size can have in the free memory of the device: what the old cache and its transit buffer give back plus what is free, less the new transit buffer
inline uint64_t llama_mem_plan_free_room(const llama_mem_plan_state & s, uint64_t cache) {
    return llama_mem_plan_sat_sub(cache + llama_mem_plan_transit(s, cache) + s.dev_free, llama_mem_plan_transit_build(s));
}

// the device bytes of the process now, as the plan sees them
inline uint64_t llama_mem_plan_steady(const llama_mem_plan_state & s) {
    return s.fixed + s.unaccounted + llama_mem_plan_transit(s, s.cache_cur) + s.compute + s.cache_cur + s.kv_tgt_cur + s.kv_dft_cur;
}

// the device memory that the library does not track: what the devices report in use (total - free) less the tracked buffers (0 if the devices report less than that)
inline uint64_t llama_mem_plan_unaccounted(uint64_t dev_used, uint64_t tracked) {
    return dev_used > tracked ? dev_used - tracked : 0;
}

//
// memory domains: the host reservations of the consumers, and the unified pool
//

// all the host reservations reported by the consumers
inline uint64_t llama_mem_plan_host_total(const llama_mem_plan_state & s) {
    uint64_t t = 0;
    for (int i = 0; i < LLAMA_MEM_HOST_N; i++) {
        t += s.host_res[i];
    }
    return t;
}

// the host bytes that count against the device budget: all of them when the memory is one physical pool, none when the device has a pool of its own
inline uint64_t llama_mem_plan_host_in_device_budget(const llama_mem_plan_state & s) {
    return s.uma ? llama_mem_plan_host_total(s) : 0;
}

// a unified device whose backend does not say that its reading includes host allocations: nothing of the host reservations is taken out of the reading (they are charged in full, once, to the budget)
inline void llama_mem_plan_host_reading_known(llama_mem_plan_state & s, bool known) {
    if (!known) {
        for (int i = 0; i < LLAMA_MEM_HOST_N; i++) {
            s.host_seen[i] = 0;
        }
    }
}

// a consumer reports what it keeps in host memory now (the observed size, not a request)
// seen: the part of it that the devices already report in use on a unified pool (pages that were touched); by default all of it
inline void llama_mem_plan_host_set(llama_mem_plan_state & s, int consumer, uint64_t bytes, uint64_t seen = UINT64_MAX) {
    if (consumer >= 0 && consumer < LLAMA_MEM_HOST_N) {
        s.host_res[consumer]  = bytes;
        s.host_seen[consumer] = std::min(bytes, seen);
    }
}

// the host bytes that a reading of the unified pool shows: the reservations count in full against the budget (llama_mem_plan_host_in_device_budget), but only what was touched is in the reading
inline uint64_t llama_mem_plan_host_in_reading(const llama_mem_plan_state & s) {
    uint64_t t = 0;
    if (s.uma) {
        for (int i = 0; i < LLAMA_MEM_HOST_N; i++) {
            t += std::min(s.host_seen[i], s.host_res[i]);
        }
    }
    return t;
}

// the buffers that the library tracks, as the devices see them: with one physical pool the host reservations are part of what the devices report in use, so they are tracked too
// (otherwise they would be in `unaccounted` and counted a second time through the host reservations)
inline uint64_t llama_mem_plan_tracked(const llama_mem_plan_state & s) {
    return s.fixed + llama_mem_plan_transit(s, s.cache_cur) + s.compute + s.cache_cur + s.kv_tgt_cur + s.kv_dft_cur + llama_mem_plan_host_in_reading(s);
}

// the highest device memory while the capacity changes from ctx_cur to n with the cache at the given size (the cache is set before: a cache resize runs first)
inline uint64_t llama_mem_plan_ctx_peak(const llama_mem_plan_state & s, uint64_t n, uint64_t cache) {
    if (n == s.ctx_cur) {
        return s.fixed + s.unaccounted + llama_mem_plan_transit(s, cache) + s.compute + cache + s.kv_tgt_cur + s.kv_dft_cur;
    }
    const uint64_t compute_new = s.compute + (n > s.ctx_cur ? s.compute_per_token * (n - s.ctx_cur) : 0) + s.compute_slack;
    return s.fixed + s.unaccounted + llama_mem_plan_transit(s, cache) + std::max(s.compute, compute_new) + cache + (s.kv_tgt_cur + s.kv_dft_cur) + llama_mem_plan_kv(s, n);
}

// the memory that stays when the capacity is n (the old module is freed) with the cache at the given size
inline uint64_t llama_mem_plan_ctx_steady(const llama_mem_plan_state & s, uint64_t n, uint64_t cache) {
    const uint64_t compute_new = n > s.ctx_cur ? s.compute + s.compute_per_token * (n - s.ctx_cur) : s.compute;
    return s.fixed + s.unaccounted + llama_mem_plan_transit(s, cache) + compute_new + cache + llama_mem_plan_kv(s, n);
}

// the highest device memory of a cache resize at capacity n (the old cache goes before the new one is built; the compute buffers are reserved again after)
inline uint64_t llama_mem_plan_cache_peak(const llama_mem_plan_state & s, uint64_t n, uint64_t cache_from, uint64_t cache_to) {
    return std::max(llama_mem_plan_ctx_steady(s, n, cache_from), llama_mem_plan_ctx_steady(s, n, cache_to)) + s.compute_slack;   // the old cache goes before the new one is built, each with its own transit buffer
}

// the graph reserve that is still held: the estimate of the memory that the backend keeps for captured graphs, less what has appeared in the untracked memory since (it is counted there from then on)
inline uint64_t llama_mem_plan_graph_held(const llama_mem_plan_state & s) {
    return llama_mem_plan_sat_sub(s.graph_reserve, std::min(s.graph_seen, s.graph_captured));
}

// the compute buffers that the next decode needs while the KV cache is on the host tier, and after a restore until the reservation of the scheduler has succeeded: a relocation drops the scheduler (the compute buffers read 0), the restore reserves them again,
// so the limit holds them (the restore reserve holds the KV bytes, this holds the scratch) until the KV cache is back on the device
// the compute buffers that were last seen: a reading of the buffers now, while any KV is on the host, does not lower it (a relocation of the target alone leaves the draft's scheduler,
// whose smaller figure would otherwise become the reference and release the reserve of the target's scratch)
inline void llama_mem_plan_compute_seen(llama_mem_plan_state & s, uint64_t compute) {
    if (compute > 0 && ((s.kv_tgt_host + s.kv_dft_host == 0 && !s.reserve_pending) || compute > s.compute_ref)) {
        s.compute_ref = compute;
    }
}

inline uint64_t llama_mem_plan_resume_reserve(const llama_mem_plan_state & s) {
    return s.kv_tgt_host + s.kv_dft_host > 0 || s.reserve_pending ? llama_mem_plan_sat_sub(s.compute_ref, s.compute) : 0;
}

// the consumers report what they keep on the host: the expert host tier (stream A, llama_moe_cache::host_tier_bytes), and the KV on the host tier with the device bytes that its restore needs (stream C)
inline void llama_mem_plan_host_tier_set(llama_mem_plan_state & s, uint64_t tier_bytes) {
    llama_mem_plan_host_set(s, LLAMA_MEM_HOST_EXPERT_TIER, tier_bytes);
}

inline void llama_mem_plan_kv_tiers_set(llama_mem_plan_state & s, uint64_t host_tgt, uint64_t host_dft, uint64_t restore_bytes) {
    s.kv_tgt_host = host_tgt;
    s.kv_dft_host = host_dft;
    s.kv_restore  = restore_bytes;
    llama_mem_plan_host_set(s, LLAMA_MEM_HOST_KV, host_tgt + host_dft);
}

// the highest peak that the plan allows: the budget less the margin, and when the free memory of the device is known, what is in use now plus what is free less the margin
// with one physical pool the host reservations come off the budget (the free memory of the devices already shows the host memory that is allocated); the graph reserve comes off both,
// and so do the restore reserve of the KV that is on the host and the compute buffers that the next decode reserves again
inline uint64_t llama_mem_plan_limit(const llama_mem_plan_state & s) {
    uint64_t limit = llama_mem_plan_sat_sub(llama_mem_plan_sat_sub(s.budget, s.margin), llama_mem_plan_host_in_device_budget(s));
    if (s.free_known) {
        limit = std::min(limit, llama_mem_plan_sat_sub(llama_mem_plan_steady(s) + s.dev_free, s.margin));
    }
    // one after the other: a restore size that the KV cache could not say (UINT64_MAX) leaves nothing, it does not wrap
    return llama_mem_plan_sat_sub(llama_mem_plan_sat_sub(llama_mem_plan_sat_sub(limit, llama_mem_plan_graph_held(s)), s.kv_restore), llama_mem_plan_resume_reserve(s));
}

// the largest cache for which a capacity change to n is within the limit, false if even an empty cache does not fit
inline bool llama_mem_plan_max_cache_for_ctx(const llama_mem_plan_state & s, uint64_t n, uint64_t & cache_max) {
    const uint64_t base  = llama_mem_plan_ctx_peak(s, n, 0);
    const uint64_t limit = llama_mem_plan_limit(s);
    if (base > limit) {
        return false;
    }
    cache_max = llama_mem_plan_cache_in_room(s, limit - base);   // bytes, exact: whether the cache now fits is decided on bytes, not on whole MiB; its transit buffer is on top
    return true;
}

// the largest cache that fits at capacity n once the capacity is settled (no transient of a context resize)
inline uint64_t llama_mem_plan_max_cache_steady(const llama_mem_plan_state & s, uint64_t n) {
    const uint64_t base  = llama_mem_plan_cache_peak(s, n, 0, 0);
    const uint64_t limit = llama_mem_plan_limit(s);
    return base > limit ? 0 : llama_mem_plan_down_mib(llama_mem_plan_cache_in_room(s, limit - base));
}

//
// the results
//

struct llama_mem_plan_result {
    llama_mem_plan_verdict verdict = LLAMA_MEM_PLAN_SAME;
    uint32_t new_ctx       = 0;  // the capacity to build (0 = unchanged)
    uint64_t cache_pre     = 0;  // the cache size to set before the capacity changes (equal to the current one: no step)
    uint64_t cache_post    = 0;  // the cache size to set after (equal to cache_pre: no step)
    uint64_t peak_estimate = 0;  // the highest device bytes of the whole transaction, estimated
    uint64_t steady_estimate = 0; // the device bytes at its end, estimated
    std::string reason;
    bool ctx_step(const llama_mem_plan_state & s) const { return new_ctx != 0 && new_ctx != s.ctx_cur; }
    bool pre_step(const llama_mem_plan_state & s) const { return cache_pre != s.cache_cur; }
    bool post_step() const { return cache_post != cache_pre; }
};

inline bool llama_mem_plan_ok(llama_mem_plan_verdict v) {
    return v == LLAMA_MEM_PLAN_GO || v == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK;
}

inline std::string llama_mem_plan_mib_text(uint64_t bytes) {
    return std::to_string(bytes / LLAMA_MEM_PLAN_MIB) + " MiB";
}

// grow the capacity to hold at least n_needed tokens (total), preferably n_wanted (0: the grow factor and step of the configuration)
// the largest size in [n_needed, n_wanted] for which the cache can stay at or above its floor is chosen; the cache is shrunk only as far as that size needs
//   GO                      the size fits with the cache as it is
//   GO_AFTER_CACHE_SHRINK   it fits when the cache is first set to cache_pre (>= floor)
//   REFUSE_FLOOR            it would fit only with the cache below its floor
//   REFUSE_NO_MEMORY        it does not fit even with no cache
//   REFUSE_SIZE             above the ceiling, or not representable
inline llama_mem_plan_result llama_mem_plan_ctx_grow(const llama_mem_plan_state & s, uint64_t n_needed, uint64_t n_wanted = 0) {
    llama_mem_plan_result r;
    r.cache_pre = r.cache_post = s.cache_cur;
    r.steady_estimate = llama_mem_plan_steady(s);
    r.peak_estimate   = r.steady_estimate;

    if (n_needed <= s.ctx_cur) {
        r.verdict = LLAMA_MEM_PLAN_SAME;
        r.reason = "the capacity already holds it";
        return r;
    }
    if (n_needed > UINT32_MAX) {
        r.verdict = LLAMA_MEM_PLAN_REFUSE_SIZE;
        r.reason = "the capacity is not representable";
        return r;
    }
    llama_ctx_sizes need;
    if (!llama_ctx_resize_sizes((uint32_t) n_needed, s.n_seq_max, s.unified, need) || need.n_ctx > s.ctx_ceiling) {
        r.verdict = LLAMA_MEM_PLAN_REFUSE_SIZE;
        r.reason = "the capacity needed is above the ceiling";
        return r;
    }
    uint64_t want = n_wanted;
    if (want == 0) {
        want = std::max<uint64_t>((uint64_t) s.ctx_cur * s.cfg.grow_factor_pct / 100, (uint64_t) s.ctx_cur + s.cfg.grow_step_tokens);
    }
    want = std::max<uint64_t>(want, n_needed);
    llama_ctx_sizes wsz;
    if (!llama_ctx_resize_sizes((uint32_t) std::min<uint64_t>(want, s.ctx_ceiling), s.n_seq_max, s.unified, wsz) || wsz.n_ctx > s.ctx_ceiling) {
        wsz = need; // the preferred size cannot be built within the ceiling: the one that is needed
    }
    if (wsz.n_ctx < need.n_ctx) {
        wsz = need;
    }

    // the cache that each size allows, largest size first; the peak grows with the size, so the allowed cache falls with it
    // search the largest size in [need, wsz] whose allowed cache is at least the floor
    auto allowed = [&](uint64_t n, uint64_t & c) { return llama_mem_plan_max_cache_for_ctx(s, n, c); };
    uint64_t c = 0;
    uint32_t pick = 0;
    uint64_t pick_cache = 0;
    if (allowed(wsz.n_ctx, c) && c >= s.cache_min) {
        pick = wsz.n_ctx;
        pick_cache = c;
    } else if (allowed(need.n_ctx, c) && c >= s.cache_min) {
        // binary search on the 256-token steps between the two sizes
        uint32_t lo = need.n_ctx;   // fits
        uint32_t hi = wsz.n_ctx;    // does not fit
        uint64_t lo_cache = c;
        while (hi - lo > 256) {
            uint32_t mid = lo + (hi - lo) / 2 / 256 * 256;
            if (mid <= lo) {
                break;
            }
            llama_ctx_sizes ms;
            if (!llama_ctx_resize_sizes(mid, s.n_seq_max, s.unified, ms) || ms.n_ctx <= lo || ms.n_ctx >= hi) {
                break;
            }
            uint64_t mc = 0;
            if (allowed(ms.n_ctx, mc) && mc >= s.cache_min) {
                lo = ms.n_ctx;
                lo_cache = mc;
            } else {
                hi = ms.n_ctx;
            }
        }
        pick = lo;
        pick_cache = lo_cache;
    } else {
        // nothing in the range fits with the floor
        uint64_t c0 = 0;
        if (allowed(need.n_ctx, c0)) {
            r.verdict = LLAMA_MEM_PLAN_REFUSE_FLOOR;
            r.reason = "growing to " + std::to_string(need.n_ctx) + " tokens needs the expert cache at " + llama_mem_plan_mib_text(c0) +
                       " or less, below its floor of " + llama_mem_plan_mib_text(s.cache_min);
        } else {
            r.verdict = LLAMA_MEM_PLAN_REFUSE_NO_MEMORY;
            r.reason = "growing to " + std::to_string(need.n_ctx) + " tokens does not fit in the memory budget (" + llama_mem_plan_mib_text(s.budget) +
                       ") even with no expert cache";
        }
        return r;
    }

    r.new_ctx = pick;
    if (pick_cache >= s.cache_cur) {   // exactly: the peak with the cache as it is is within the limit
        r.verdict = LLAMA_MEM_PLAN_GO;
        r.cache_pre = s.cache_cur;
    } else {
        r.verdict = LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK;
        // a little below what the numbers allow (never below the floor)
        r.cache_pre = std::max(llama_mem_plan_sat_sub(llama_mem_plan_down_mib(pick_cache), s.cfg.cache_shrink_extra), std::min(pick_cache, s.cache_min));
        r.reason = "the expert cache goes from " + llama_mem_plan_mib_text(s.cache_cur) + " to " + llama_mem_plan_mib_text(r.cache_pre);
    }
    r.cache_post = r.cache_pre;
    r.peak_estimate   = std::max(llama_mem_plan_ctx_peak(s, pick, r.cache_pre), llama_mem_plan_steady(s));
    r.steady_estimate = llama_mem_plan_ctx_steady(s, pick, r.cache_pre);
    return r;
}

// what the idle path (explicit == false) or an explicit request (explicit, n_target > 0) may do with a context that is not generating
struct llama_mem_plan_idle {
    uint64_t used_peak       = 0;  // the most cells in use over the observation window (the window is kept by the caller)
    uint64_t idle_ms         = 0;  // how long no slot has been processing
    uint64_t low_ms          = 0;  // how long the occupancy has been below the threshold
    uint64_t since_change_ms = 0;  // time since the last committed transaction
};

// shrink the capacity (when the occupancy has been low for the dwell; or to n_target, explicit) and give the memory back to the cache
//   the idle path is governed by the hysteresis of the configuration:
//     - the server has been idle, and the occupancy below shrink_below_pct of the capacity, for shrink_dwell_ms, and the last transaction is older than cooldown_ms
//     - the new size is shrink_headroom_pct of the cells used (at least the size at launch) and at most half of the capacity: a shrink is a step of at least 2x, as a grow is
//     - never below the cells in use
//   a shrink builds the smaller module while the larger exists, so it needs room too: when it does not fit the cache is shrunk first (cache_pre), within its floor
//   then, if the configuration allows it, the cache is given back (cache_post) up to cache_pref; the idle path does so only for cache_regrow_min bytes or more
inline llama_mem_plan_result llama_mem_plan_ctx_shrink_and_cache_regrow(const llama_mem_plan_state & s, const llama_mem_plan_idle & idle, bool explicit_req = false, uint64_t n_target = 0) {
    llama_mem_plan_result r;
    r.cache_pre = r.cache_post = s.cache_cur;
    r.steady_estimate = llama_mem_plan_steady(s);
    r.peak_estimate   = r.steady_estimate;
    auto hold = [&r](const std::string & why) {
        r.verdict = LLAMA_MEM_PLAN_HOLD;
        r.reason = why;
        return r;
    };

    // what the smaller capacity must hold: per pool, as the library decides (the sum when the pool is shared, the largest sequence with a pool per sequence)
    const uint64_t used = std::max(idle.used_peak, llama_mem_plan_cells_bound(s));
    uint32_t target = s.ctx_cur;

    if (explicit_req) {
        llama_ctx_sizes z;
        if (n_target == 0 || n_target > UINT32_MAX || !llama_ctx_resize_sizes((uint32_t) n_target, s.n_seq_max, s.unified, z)) {
            r.verdict = LLAMA_MEM_PLAN_REFUSE_SIZE;
            r.reason = "the capacity is not representable";
            return r;
        }
        if (z.n_ctx < s.n_batch || z.n_ctx_seq < used) {
            r.verdict = LLAMA_MEM_PLAN_REFUSE_SIZE;
            r.reason = "the cells in use or in the largest saved prompt (" + std::to_string(used) + ") or the batch size do not fit in " + std::to_string(z.n_ctx_seq) + " tokens per pool";
            return r;
        }
        target = z.n_ctx;
    } else {
        if (idle.idle_ms < s.cfg.shrink_dwell_ms || idle.since_change_ms < s.cfg.cooldown_ms) {
            return hold("dwell or cool-down not over");
        }
        if (s.cfg.ctx_shrink && used * 100 < llama_mem_plan_pool_cap(s, s.ctx_cur) * s.cfg.shrink_below_pct && idle.low_ms >= s.cfg.shrink_dwell_ms) {
            uint64_t want = used * s.cfg.shrink_headroom_pct / 100;
            if (!s.unified && s.n_seq_max > 1) {
                want *= s.n_seq_max;   // per pool: the total that gives each pool this size
            }
            want = std::max<uint64_t>(want, s.ctx_launch);
            want = std::max<uint64_t>(want, std::max<uint32_t>(s.n_batch, 256));
            llama_ctx_sizes z;
            if (want <= UINT32_MAX && llama_ctx_resize_sizes((uint32_t) want, s.n_seq_max, s.unified, z) &&
                    (uint64_t) z.n_ctx * 2 <= s.ctx_cur && z.n_ctx_seq >= used) {
                target = z.n_ctx;
            }
        }
    }

    if (target == s.ctx_cur && explicit_req) {
        r.verdict = LLAMA_MEM_PLAN_SAME;
        r.reason = "the capacity is already this size";
        return r;
    }

    uint64_t cache_pre = s.cache_cur;
    if (target != s.ctx_cur) {
        // the transient of the shrink: both modules exist
        uint64_t c = 0;
        const bool fits = llama_mem_plan_max_cache_for_ctx(s, target, c);
        if (!fits || c < s.cache_cur) {
            if (!fits) {
                r.verdict = LLAMA_MEM_PLAN_REFUSE_NO_MEMORY;
                r.reason = "the shrink to " + std::to_string(target) + " tokens needs both modules at once and does not fit even with no expert cache";
                return r;
            }
            if (c < s.cache_min) {
                r.verdict = LLAMA_MEM_PLAN_REFUSE_FLOOR;
                r.reason = "the shrink to " + std::to_string(target) + " tokens needs the expert cache at " + llama_mem_plan_mib_text(c) +
                           " or less, below its floor of " + llama_mem_plan_mib_text(s.cache_min);
                return r;
            }
            cache_pre = std::max(llama_mem_plan_sat_sub(llama_mem_plan_down_mib(c), s.cfg.cache_shrink_extra), std::min(c, s.cache_min));
        }
        r.new_ctx = target;
    }
    r.cache_pre = cache_pre;

    // give the memory back to the cache
    uint64_t cache_post = cache_pre;
    if (s.cfg.cache_regrow && s.cache_pref > cache_pre) {
        const uint64_t fit = llama_mem_plan_max_cache_steady(s, target);
        // a cache resize releases the old cache first: the free-memory limit of a growth is the growth itself
        uint64_t grow = std::min(s.cache_pref, fit);
        if (s.cache_ceiling > 0) {
            grow = std::min(grow, s.cache_ceiling);
        }
        if (s.free_known) {
            grow = std::min(grow, llama_mem_plan_free_room(s, cache_pre) + (target < s.ctx_cur ? llama_mem_plan_sat_sub(llama_mem_plan_kv(s, s.ctx_cur), llama_mem_plan_kv(s, target)) : 0));
        }
        grow = llama_mem_plan_down_mib(grow);
        const uint64_t step = grow > cache_pre ? grow - cache_pre : 0;
        if (step > 0 && (explicit_req || r.new_ctx != 0 || step >= s.cfg.cache_regrow_min)) {
            cache_post = grow;
        }
    }
    r.cache_post = cache_post;

    if (r.new_ctx == 0 && cache_post == s.cache_cur) {
        return hold("nothing to shrink and no room to give back to the cache");
    }
    r.verdict = cache_pre != s.cache_cur ? LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK : LLAMA_MEM_PLAN_GO;
    if (r.new_ctx == 0 && cache_pre == s.cache_cur) {
        r.verdict = LLAMA_MEM_PLAN_GO; // a cache regrow alone
    }
    const uint64_t n_after = r.new_ctx != 0 ? r.new_ctx : s.ctx_cur;
    r.peak_estimate = std::max(llama_mem_plan_steady(s), r.new_ctx != 0 ? llama_mem_plan_ctx_peak(s, n_after, cache_pre) : 0);
    r.peak_estimate = std::max(r.peak_estimate, llama_mem_plan_cache_peak(s, n_after, cache_pre, cache_post));
    r.steady_estimate = llama_mem_plan_ctx_steady(s, n_after, cache_post);
    r.reason = std::string(r.new_ctx != 0 ? "capacity " + std::to_string(s.ctx_cur) + " -> " + std::to_string(r.new_ctx) + " tokens" : "capacity unchanged") +
               ", expert cache " + llama_mem_plan_mib_text(s.cache_cur) + " -> " + llama_mem_plan_mib_text(cache_post);
    return r;
}

// at start: the memory in use is above the limit (a cache that was launched larger than the budget allows): shrink the cache to what fits, never grow it
//   SAME                    within the limit already
//   GO / GO_AFTER_CACHE_SHRINK  the cache goes to cache_pre (below what it is now, a little below what the numbers allow)
//   REFUSE_FLOOR            it would fit only with a cache below its floor: nothing is changed
//   REFUSE_NO_MEMORY        it does not fit even with no cache: nothing is changed (the plan then refuses everything that grows: ctx_grow and cache_request find no room)
// req_now is the size that the cache was requested at: the new size is never above it (nor above what the cache holds)
// a cache of 0 would fit when the room is not larger than the transit buffer, but removing the cache at start is not done: it is refused, with the reason
inline llama_mem_plan_result llama_mem_plan_init_fit(const llama_mem_plan_state & s, uint64_t req_now = UINT64_MAX) {
    llama_mem_plan_result r;
    r.cache_pre = r.cache_post = s.cache_cur;
    r.steady_estimate = llama_mem_plan_steady(s);
    r.peak_estimate   = r.steady_estimate;
    const uint64_t limit = llama_mem_plan_limit(s);
    if (r.steady_estimate <= limit) {
        r.verdict = LLAMA_MEM_PLAN_SAME;
        r.reason = "the memory in use is within the limit";
        return r;
    }
    const uint64_t bound   = std::min(s.cache_cur, req_now);                           // never above what was requested, nor what the cache holds
    const uint64_t without = r.steady_estimate - s.cache_cur - llama_mem_plan_transit(s, s.cache_cur);   // everything but the cache and its transit buffer
    if (without > limit) {
        r.verdict = LLAMA_MEM_PLAN_REFUSE_NO_MEMORY;
        r.reason = "the memory in use (" + llama_mem_plan_mib_text(r.steady_estimate) + ") is above the limit (" + llama_mem_plan_mib_text(limit) + ") even with no expert cache";
        return r;
    }
    const uint64_t room = limit - without;
    const uint64_t c = llama_mem_plan_cache_in_room(s, room);                          // the largest cache (slots) that fits next to its transit buffer
    if (llama_mem_plan_down_mib(c) == 0) {
        r.verdict = LLAMA_MEM_PLAN_REFUSE_NO_MEMORY;
        r.reason = "the memory in use is above the limit and fits only with the expert cache removed (a cache needs its transit buffer of " + llama_mem_plan_mib_text(llama_mem_plan_transit_build(s)) +
                   " on top; room " + llama_mem_plan_mib_text(room) + "): the cache is left as it is, and nothing is grown";
        return r;
    }
    if (c < s.cache_min) {
        r.verdict = LLAMA_MEM_PLAN_REFUSE_FLOOR;
        r.reason = "the memory in use is above the limit and fits only with the expert cache at " + llama_mem_plan_mib_text(c) + ", below its floor of " + llama_mem_plan_mib_text(s.cache_min);
        return r;
    }
    uint64_t target = std::min(bound, std::max(llama_mem_plan_sat_sub(llama_mem_plan_down_mib(c), s.cfg.cache_shrink_extra), std::min(c, s.cache_min)));
    if (target == 0) {
        target = std::min(bound, llama_mem_plan_down_mib(c));                            // the extra shrink never takes the cache to 0
    }
    if (target >= bound) {
        r.verdict = LLAMA_MEM_PLAN_SAME;
        // nothing can be shrunk: the cache that fits would not be smaller than the size it was requested at (or the room is within a MiB), so the overrun is what the other memory and the cache's own overhead take
        r.reason = "the memory in use (" + llama_mem_plan_mib_text(r.steady_estimate) + ") is above the limit (" + llama_mem_plan_mib_text(limit) + ") by " + llama_mem_plan_mib_text(r.steady_estimate - limit) +
                   ", and the expert cache is not shrunk: it is at the size it was requested at (" + llama_mem_plan_mib_text(bound) + ") or fits within it";
        return r;
    }
    r.verdict = LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK;
    r.cache_pre = r.cache_post = target;
    r.steady_estimate = without + target + llama_mem_plan_transit(s, target);
    r.reason = "the memory in use (" + llama_mem_plan_mib_text(llama_mem_plan_steady(s)) + ") is above the limit (" + llama_mem_plan_mib_text(limit) + "): the expert cache goes from " +
               llama_mem_plan_mib_text(s.cache_cur) + " to " + llama_mem_plan_mib_text(target);
    return r;
}

// a request to set the expert cache (POST {"mib": N}): the size that is granted
struct llama_mem_plan_cache_grant {
    uint64_t granted   = 0;
    bool     clamped   = false;
    std::string reason;
};

// a request to shrink is granted down to the floor; a request to grow is granted up to what fits in the budget at the current capacity (never less than the cache now:
// a request to grow does not shrink the cache), in whole MiB
// req_now is the size installed now as it was requested of the library (it can be above what the cache holds): a request that is clamped to less than req_now + cache_min_step
// is not carried out (granted = req_now), so that the same over-budget request repeated by a controller does not rebuild, and empty, the cache for a few MiB
inline llama_mem_plan_cache_grant llama_mem_plan_cache_request(const llama_mem_plan_state & s, uint64_t requested, uint64_t req_now = UINT64_MAX) {
    if (req_now == UINT64_MAX) {
        req_now = s.cache_cur;
    }
    llama_mem_plan_cache_grant g;
    g.granted = requested;
    // the floor: a request below it is raised, but never above what is installed (a floor does not grow the cache)
    const uint64_t floor_bytes = std::min(s.cache_min, req_now);
    if (requested < floor_bytes) {
        g.granted = floor_bytes;
        g.clamped = true;
        g.reason = "raised to the floor of the expert cache (" + llama_mem_plan_mib_text(floor_bytes) + ")";
    }
    // a size above what is installed is a growth: it must fit next to the capacity (and in what the devices have free)
    if (g.granted > req_now) {
        uint64_t cap = llama_mem_plan_max_cache_steady(s, s.ctx_cur);
        if (s.free_known) {
            cap = std::min(cap, llama_mem_plan_down_mib(llama_mem_plan_free_room(s, s.cache_cur)));   // a cache that is built brings its transit buffer
        }
        if (g.granted > cap) {
            // a growth of a useful size is granted as far as it fits; otherwise the installed size stays, as it was requested, so that the library answers "same size"
            g.granted = cap > req_now && cap >= req_now + s.cfg.cache_min_step ? cap : req_now;
            g.clamped = true;
            g.reason = "limited to " + llama_mem_plan_mib_text(g.granted) + " by the memory plan (budget " + llama_mem_plan_mib_text(s.budget) +
                       ", the context takes " + llama_mem_plan_mib_text(s.kv_tgt_cur + s.kv_dft_cur) + ")";
        }
    }
    // never above the ceiling of the cache (--moe-cache-max-mib), whatever raised the size
    if (s.cache_ceiling > 0 && g.granted > s.cache_ceiling) {
        g.granted = std::min(g.granted, s.cache_ceiling);
        g.clamped = true;
        g.reason = "limited to the ceiling of the expert cache (" + llama_mem_plan_mib_text(s.cache_ceiling) + ")";
    }
    return g;
}

// a request of a consumer for host memory: the bytes that it may hold in total (its own reservation included), and the reason if that is less than it asked for
// a discrete GPU has a host pool of its own: host_budget is the ceiling (0: none)
// one physical pool (uma): the host bytes share the device budget, so what is left to share is the headroom of the device plan (limit - steady), plus what the consumer holds already
struct llama_mem_plan_host_grant {
    uint64_t granted = 0;
    bool     clamped = false;
    std::string reason;
};

inline uint64_t llama_mem_plan_host_room(const llama_mem_plan_state & s, int consumer) {
    const uint64_t own    = consumer >= 0 && consumer < LLAMA_MEM_HOST_N ? s.host_res[consumer] : 0;
    const uint64_t others = llama_mem_plan_host_total(s) - own;
    uint64_t room = UINT64_MAX;
    if (s.host_budget > 0) {
        room = llama_mem_plan_sat_sub(s.host_budget, others);
    }
    if (s.uma) {
        room = std::min(room, own + llama_mem_plan_sat_sub(llama_mem_plan_limit(s), llama_mem_plan_steady(s)));
    }
    return room;
}

inline llama_mem_plan_host_grant llama_mem_plan_host_request(const llama_mem_plan_state & s, int consumer, uint64_t requested) {
    llama_mem_plan_host_grant g;
    g.granted = requested;
    const uint64_t room = llama_mem_plan_host_room(s, consumer);
    if (requested > room) {
        g.granted = room;
        g.clamped = true;
        g.reason = std::string(llama_mem_host_consumer_text(consumer)) + " limited to " + llama_mem_plan_mib_text(room) +
                   (s.uma ? " by the memory budget that the device and the host share" : " by the host budget (" + llama_mem_plan_mib_text(s.host_budget) + ")");
    }
    return g;
}

//
// phase reuse: the memory that the backend keeps for captured graphs
//
// HIP graph capture keeps about 1.9 GiB of device memory after a 7000-token prompt with multi-token prediction on an RX 6800 XT (docs/cie/performance-configuration.md);
// with the graphs off the same kernels run, the memory is not taken, and the plan can give it to the expert cache. The decision has to be made before the first graph is computed
// (the switch of the backend is read once), so it is a pure function of what is known at load; the plan then holds the reserve while the graphs are on, or credits the cache when they are off

enum llama_mem_graph_mode {
    LLAMA_MEM_GRAPHS_AUTO = 0,   // the plan decides: off where the saving was measured (a discrete AMD GPU with HIP), as they are elsewhere
    LLAMA_MEM_GRAPHS_ON   = 1,   // the operator wants them: the plan reserves memory for them
    LLAMA_MEM_GRAPHS_OFF  = 2,   // the operator wants them off: the plan counts the memory as free
};

inline llama_mem_graph_mode llama_mem_graph_mode_parse(const char * v) {
    if (v == nullptr || *v == '\0' || std::string(v) == "auto") {
        return LLAMA_MEM_GRAPHS_AUTO;
    }
    const std::string t = v;
    if (t == "on" || t == "1" || t == "true") {
        return LLAMA_MEM_GRAPHS_ON;
    }
    if (t == "off" || t == "0" || t == "false") {
        return LLAMA_MEM_GRAPHS_OFF;
    }
    return LLAMA_MEM_GRAPHS_AUTO;
}

static constexpr uint64_t LLAMA_MEM_GRAPH_EST_MEASURED = 1900ull * LLAMA_MEM_PLAN_MIB;   // RX 6800 XT, HIP 6.4, 7k prompt, MTP depth 1, -ub 2048: 14167 against 12276 MiB at the same cache

struct llama_mem_phase_in {
    bool     enabled          = false;   // LLAMA_MEM_PHASE_REUSE
    uint64_t budget           = 0;       // LLAMA_MEM_BUDGET_MIB, bytes
    bool     cache_on         = false;   // an expert cache exists (it is what the memory is given to)
    llama_mem_graph_mode mode = LLAMA_MEM_GRAPHS_AUTO;
    bool     graph_backend    = false;   // the devices run a backend that captures graphs (CUDA, HIP)
    bool     measured_backend = false;   // the saving was measured on this kind of device (a discrete GPU with HIP)
    bool     user_graphs_off  = false;   // the operator has set GGML_CUDA_DISABLE_GRAPHS already: it is respected, and the plan does not choose for them
    uint64_t graph_est_cfg    = 0;       // LLAMA_MEM_GRAPH_MIB, bytes, 0: not set
};

struct llama_mem_phase_decision {
    bool     disable_graphs = false;     // the caller sets GGML_CUDA_DISABLE_GRAPHS before the first graph is computed
    bool     graphs_off     = false;     // the graphs are off, by the plan or by the operator
    uint64_t graph_est      = 0;         // requested: the estimate that the plan works with
    uint64_t reserve        = 0;         // reserved: held by the limit while the graphs are on
    uint64_t credit         = 0;         // given to the preferred size of the expert cache (the graphs are off, and the budget was not already sized for that)
    std::string reason;
};

inline llama_mem_phase_decision llama_mem_phase_decide(const llama_mem_phase_in & in) {
    llama_mem_phase_decision d;
    if (!in.enabled || in.budget == 0) {
        d.reason = "phase reuse is off";
        return d;
    }
    if (!in.graph_backend) {
        d.reason = "the devices do not capture graphs: nothing to recover";
        return d;
    }
    const bool est_set = in.graph_est_cfg > 0;
    d.graph_est = est_set ? in.graph_est_cfg : (in.measured_backend ? LLAMA_MEM_GRAPH_EST_MEASURED : 0);
    const bool off_by_plan = in.mode == LLAMA_MEM_GRAPHS_OFF || (in.mode == LLAMA_MEM_GRAPHS_AUTO && in.measured_backend);
    d.graphs_off     = in.user_graphs_off || off_by_plan;
    d.disable_graphs = off_by_plan && !in.user_graphs_off;
    if (d.graphs_off) {
        // an operator who turned the graphs off has sized the budget with that in view: the plan credits the cache only for an estimate that was given explicitly
        if (in.cache_on && d.graph_est > 0 && (!in.user_graphs_off || est_set)) {
            d.credit = d.graph_est;
        }
        d.reason = std::string(in.user_graphs_off ? "graphs are off (GGML_CUDA_DISABLE_GRAPHS is set)" : "the plan turns the graphs off") +
                   (d.credit > 0 ? ", " + llama_mem_plan_mib_text(d.credit) + " go to the expert cache" : ", nothing is credited to the cache");
    } else {
        if (in.mode == LLAMA_MEM_GRAPHS_ON || est_set) {
            d.reserve = d.graph_est;
        }
        d.reason = "graphs stay on" + (d.reserve > 0 ? ", " + llama_mem_plan_mib_text(d.reserve) + " are held for them" : std::string(", no memory is held for them"));
    }
    return d;
}

// the decision becomes part of the state: the reserve, and the credit that raises the size the cache is given back up to; the ceiling follows it only when it is the implicit one (the size at launch):
// an operator's --moe-cache-max-mib is never exceeded
inline void llama_mem_plan_phase_apply(llama_mem_plan_state & s, const llama_mem_phase_decision & d, bool ceiling_explicit = false) {
    s.graph_est     = d.graph_est;
    s.graph_reserve = d.reserve;
    s.graph_credit  = d.credit;
    if (d.credit > 0) {
        s.cache_pref += d.credit;
        if (s.cache_ceiling > 0 && !ceiling_explicit) {
            s.cache_ceiling = std::max(s.cache_ceiling, s.cache_pref);
        }
    }
}

// grow the cache to the size that the credit allows, as far as the plan says it fits now (the cache is built empty at start, so nothing warm is lost); nothing to do without a credit
inline llama_mem_plan_result llama_mem_plan_cache_credit_grow(const llama_mem_plan_state & s) {
    llama_mem_plan_result r;
    r.cache_pre = r.cache_post = s.cache_cur;
    r.steady_estimate = llama_mem_plan_steady(s);
    r.peak_estimate   = r.steady_estimate;
    if (s.graph_credit == 0 || s.cache_pref <= s.cache_cur) {
        r.verdict = LLAMA_MEM_PLAN_SAME;
        r.reason = "no credit to give to the expert cache";
        return r;
    }
    uint64_t grow = std::min(s.cache_pref, llama_mem_plan_max_cache_steady(s, s.ctx_cur));
    if (s.cache_ceiling > 0) {
        grow = std::min(grow, s.cache_ceiling);
    }
    if (s.free_known) {
        grow = std::min(grow, llama_mem_plan_free_room(s, s.cache_cur));
    }
    grow = llama_mem_plan_down_mib(grow);
    if (grow < s.cache_cur + std::max<uint64_t>(s.cfg.cache_min_step, LLAMA_MEM_PLAN_MIB)) {
        r.verdict = LLAMA_MEM_PLAN_HOLD;
        r.reason = "the credit of " + llama_mem_plan_mib_text(s.graph_credit) + " does not fit next to the memory in use";
        return r;
    }
    r.verdict = LLAMA_MEM_PLAN_GO;
    r.cache_post = grow;
    r.peak_estimate   = llama_mem_plan_cache_peak(s, s.ctx_cur, s.cache_cur, grow);
    r.steady_estimate = llama_mem_plan_ctx_steady(s, s.ctx_cur, grow);
    r.reason = "expert cache " + llama_mem_plan_mib_text(s.cache_cur) + " -> " + llama_mem_plan_mib_text(grow) + " with the memory of the graphs that are off";
    return r;
}

// the cache size to restore after a capacity change failed, with the state as observed after the failure (cache_cur is what is set now)
// known bias, on the safe side: if the failed resize left the scheduler absent and the backend still holds its released memory in a pool, those bytes are in `unaccounted` and the scheduler is
// counted again through compute_ref: the restored cache can be smaller than it could be (never larger)
// the previous size is restored only when the plan says that it fits with the memory module that is there; never more than that, so that a rollback cannot exceed the budget
// if it does not fit the cache stays as it is (the smaller, safe state) and the caller reports it
inline uint64_t llama_mem_plan_rollback_cache(const llama_mem_plan_state & now_in, uint64_t cache_prev) {
    // the cache rebuild reserves the compute buffers again: a context whose scheduler is gone (a failed resize) reports none, they are counted at their last size
    llama_mem_plan_state now = now_in;
    now.compute = std::max(now.compute, now.compute_ref);
    const uint64_t fit = llama_mem_plan_max_cache_steady(now, now.ctx_cur);
    uint64_t target = std::min(cache_prev, fit);
    if (now.free_known) {
        target = std::min(target, llama_mem_plan_down_mib(now.cache_cur + now.dev_free));
    }
    return target > now.cache_cur ? target : now.cache_cur;
}

// a growth that the plan refused, or that was planned and then failed when it ran, is not planned again for every decode step that asks for it
// it is skipped while the state has not changed (same generation), the size asked for is not smaller than the one that failed, and the hold time has not passed
// (a refusal is held for a few seconds, a failure of the library for longer: an allocation that failed once is likely to fail again, and each try would shrink the cache and rebuild it)
struct llama_mem_plan_hold {
    uint64_t gen     = UINT64_MAX;
    uint64_t total   = 0;
    int64_t  at_ms   = 0;
    int64_t  hold_ms = 0;
    void note(uint64_t generation, uint64_t n_total, int64_t now_ms, int64_t hold) {
        gen = generation;
        total = n_total;
        at_ms = now_ms;
        hold_ms = hold;
    }
    bool skip(uint64_t generation, uint64_t n_total, int64_t now_ms) const {
        return generation == gen && n_total >= total && now_ms - at_ms < hold_ms;
    }
};

// a committed transaction: the generation counts them
inline void llama_mem_plan_commit(llama_mem_plan_state & s) {
    s.generation++;
}

//
// running a plan
//

// what the driver needs from the library; the server supplies the real calls, the tests supply a mock
struct llama_mem_plan_ops {
    std::function<int32_t(uint64_t bytes)>                         cache_resize;    // llama_moe_cache_resize: 1 resized, 0 same size, -1 refused or failed
    std::function<int32_t(uint32_t n_ctx, std::string & why)>      ctx_check;       // < 0: a resize to n_ctx would be refused (why says why), nothing is touched
    std::function<int32_t(uint32_t n_ctx, std::string & why)>      ctx_resize;      // the status of a context resize: 1 resized, 0 same size, -1 refused or nothing changed, -2 the previous size is back, <= -3 the state is lost
    std::function<void(llama_mem_plan_state &)>                    observe;         // reads the numbers of the libraries again into the state
    std::function<uint64_t()>                                      cache_requested; // the cache size that is installed now, as requested of the library
};

struct llama_mem_plan_run {
    int      status       = 0;     // the capacity step as ctx_resize reports it; without one: 1 a cache step worked, 0 nothing to do, -1 a step failed
    bool     changed      = false; // something was resized: the transaction is committed (generation + 1)
    bool     pre_run      = false;
    int32_t  pre_status   = 0;
    uint64_t released     = 0;     // cache bytes that the pre step released, as observed
    bool     ctx_run      = false;
    int32_t  ctx_status   = 0;
    bool     rollback_run = false;
    bool     rolled_back  = false; // the previous cache size is back
    int32_t  rollback_status = 0;
    uint64_t rollback_target = 0;
    bool     post_run     = false;
    int32_t  post_status  = 0;
    bool     refused_by_plan = false; // the plan refused before the library was asked to resize the capacity (the observed numbers do not leave room)
    bool     saturated    = false; // the cache did not take what it was given: the preferred size was lowered to what it holds
    std::string reason;
};

// the transaction: (1) check that the capacity step would not be refused, so that a refusal changes nothing; (2) shrink the cache (cache_pre) and read the numbers again: if the observed numbers
// do not leave room for the capacity step, stop here; (3) the capacity step; (4) if it failed after the cache was shrunk, restore the cache as far as llama_mem_plan_rollback_cache says it fits,
// unless the context is lost (status <= -3); (5) give the cache back (cache_post) as far as the numbers read again allow. generation + 1 when something changed
inline llama_mem_plan_run llama_mem_plan_run_plan(llama_mem_plan_state & s, const llama_mem_plan_result & r, const llama_mem_plan_ops & ops) {
    llama_mem_plan_run o;
    const bool     is_ctx       = r.ctx_step(s);
    const uint64_t cache_before = s.cache_cur;
    const uint64_t req_before   = ops.cache_requested ? ops.cache_requested() : cache_before;
    bool go = true;
    auto add_reason = [&o](const std::string & why) {
        if (!why.empty()) {
            o.reason += (o.reason.empty() ? "" : "; ") + why;
        }
    };

    if (is_ctx && ops.ctx_check) {
        std::string why;
        if (ops.ctx_check(r.new_ctx, why) < 0) {
            add_reason(why.empty() ? "refused" : why);
            o.status = -1;
            go = false;
        }
    }

    if (go && r.pre_step(s)) {
        o.pre_run = true;
        o.pre_status = ops.cache_resize(r.cache_pre);
        ops.observe(s);
        if (o.pre_status < 0) {
            add_reason("the expert cache could not be shrunk first (status " + std::to_string(o.pre_status) + "), the capacity was not changed");
            o.status = -1;
            go = false;
        } else {
            o.changed = o.changed || o.pre_status > 0;
            o.released = cache_before > s.cache_cur ? cache_before - s.cache_cur : 0;
        }
    }

    // the numbers as they are now (after the cache step, if there was one), not the plan, must leave room for the capacity step
    if (go && is_ctx && llama_mem_plan_ctx_peak(s, r.new_ctx, s.cache_cur) > llama_mem_plan_limit(s)) {
        add_reason(std::string(o.pre_run ? "after the expert cache was shrunk the" : "the") + " observed memory does not leave room for the new capacity (estimated peak " +
                   llama_mem_plan_mib_text(llama_mem_plan_ctx_peak(s, r.new_ctx, s.cache_cur)) + ", limit " + llama_mem_plan_mib_text(llama_mem_plan_limit(s)) + ")");
        o.status = -1;
        o.refused_by_plan = true;
        go = false;
    }

    if (go && is_ctx) {
        o.ctx_run = true;
        std::string why;
        o.ctx_status = ops.ctx_resize(r.new_ctx, why);
        o.status = o.ctx_status;
        add_reason(why);
        ops.observe(s);
        if (o.ctx_status < 0 || (o.ctx_status == 0 && o.pre_run)) {
            // failed, or nothing to do after the cache was shrunk for it: the cache goes back
            go = false;
        } else {
            o.changed = o.changed || o.ctx_status > 0;
        }
    }

    // the cache was shrunk for a capacity that did not come
    if (!go && o.pre_run && o.pre_status >= 0 && cache_before > s.cache_cur && o.status > -3) {
        o.rollback_run = true;
        // the size that was requested of the cache before, not what it reported (that can hold more than a request gives): restoring asks for exactly that size, as far as it fits
        o.rollback_target = llama_mem_plan_rollback_cache(s, req_before > 0 ? req_before : cache_before);
        if (o.rollback_target > s.cache_cur) {
            o.rollback_status = ops.cache_resize(o.rollback_target);
            ops.observe(s);
            o.rolled_back = o.rollback_status >= 0 && s.cache_cur + LLAMA_MEM_PLAN_MIB > std::min(o.rollback_target, cache_before);
            o.changed = o.changed || o.rollback_status > 0;
        }
        if (o.rollback_status < 0) {
            o.refused_by_plan = false; // the library failed while the plan was being undone: a failure of the library (500), not a refusal of the plan
        }
        add_reason(std::string("expert cache ") + (o.rolled_back ? "restored to " : "left at ") + llama_mem_plan_mib_text(s.cache_cur) +
                   (o.rolled_back ? "" : " (the plan says the previous size does not fit, or the restore failed)"));
    }

    if (go && r.post_step()) {
        // the numbers were read again: the cache goes back up as far as they allow
        const uint64_t post = std::min<uint64_t>(r.cache_post, llama_mem_plan_max_cache_steady(s, s.ctx_cur));
        if (post > s.cache_cur) {
            o.post_run = true;
            o.post_status = ops.cache_resize(post);
            ops.observe(s);
            o.changed = o.changed || o.post_status > 0;
            if (o.post_status >= 0 && s.cache_cur + s.cache_cur / 8 < post) {
                // the cache cannot use what was asked for (all its experts are in): do not ask again
                s.cache_pref = s.cache_cur;
                o.saturated = true;
            }
            if (o.post_status < 0) {
                add_reason("the expert cache could not be grown again (status " + std::to_string(o.post_status) + ")");
                s.cache_pref = s.cache_cur; // not asked again until the operator asks for a size
                o.saturated = true;
            }
        }
    }

    if (!is_ctx && o.status == 0) {
        o.status = go ? (o.changed ? 1 : 0) : -1;
    }
    if (o.changed) {
        llama_mem_plan_commit(s);
    }
    return o;
}
