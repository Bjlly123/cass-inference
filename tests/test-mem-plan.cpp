// the unified memory plan (the expert cache and the context capacity under one budget), without a model or a device
// the numbers are those of a made-up device: 16 GiB budget, a model of 8000 MiB, a memory module of 256 KiB per token

#include "llama-mem-plan.h"
#include "llama-mem-caps.h"
#include "llama-mem-host.h"
#include "llama-moe-host-tier.h"

#ifdef _WIN32
#include <stdlib.h>
#endif
#include <cstdlib>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static int n_failed = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
        n_failed++; \
    } \
} while (0)

static constexpr uint64_t MIB = LLAMA_MEM_PLAN_MIB;

static llama_mem_plan_state base() {
    llama_mem_plan_state s;
    s.budget      = 16384 * MIB;
    s.margin      = 256 * MIB;
    s.cache_min   = 512 * MIB;
    s.cache_pref  = 6000 * MIB;
    s.ctx_launch  = 4096;
    s.ctx_ceiling = 65536;
    s.n_seq_max   = 1;
    s.unified     = true;
    s.n_batch     = 2048;
    s.fixed       = 8000 * MIB;
    s.compute     = 800 * MIB;
    s.cache_cur   = 6000 * MIB;
    s.ctx_cur     = 4096;
    s.kv_tgt_per_token = 256 * 1024;
    s.kv_tgt_cur  = s.kv_tgt_per_token * s.ctx_cur; // 1024 MiB
    s.cells_in_use = 3000;
    s.cfg.cache_shrink_extra = 0;   // the exact numbers of the examples below; the default margin is tested on its own
    s.cfg.cache_min_step     = 0;
    return s;
}

// a made-up device behind the driver: the libraries are mocked, the numbers they report are the truth
struct mock_dev {
    llama_mem_plan_state truth;                 // what the libraries would report (fixed, compute, cache observed, kv, ctx)
    uint64_t cache_req = 0;                     // the size installed, as requested
    uint64_t cache_cap = UINT64_MAX;            // the cache cannot hold more than this (all its experts are in)
    uint64_t cache_transit = 0;                 // a buffer that the cache holds beyond the size it is requested at (the transit buffer of an upload stream): in the device bytes of the cache, added again to every request
    uint64_t cache_drift = 0;                   // the observed cache is this much above what was requested (rounding of slots)
    uint64_t compute_drift_after_cache = 0;     // the compute buffers are this much larger after a cache resize (the scheduler is reserved again)
    int      fail_cache_call = -1;              // the nth call of cache_resize fails (0-based)
    int      ctx_status = 1;                    // what ctx_resize returns; a negative one changes nothing
    int      ctx_check_status = 0;
    uint64_t ctx_fail_takes_fixed = 0;          // when ctx_resize fails, another process has taken this much memory meanwhile
    int      n_cache_calls = 0;
    int      n_ctx_calls = 0;
    int      n_ctx_checks = 0;
    std::vector<std::string> log;               // the calls in order, "cache:<MiB>" and "ctx:<tokens>"

    llama_mem_plan_ops ops() {
        llama_mem_plan_ops o;
        o.cache_resize = [this](uint64_t bytes) -> int32_t {
            const int call = n_cache_calls++;
            log.push_back("cache:" + std::to_string(bytes / MIB));
            if (call == fail_cache_call) {
                return -1;
            }
            const int32_t st = bytes == cache_req ? 0 : 1;
            cache_req = bytes;
            truth.cache_cur = bytes > 0 ? std::min(bytes + cache_drift, cache_cap) + cache_transit : 0;   // a cache of 0 has no transit buffer
            truth.compute += compute_drift_after_cache;   // the first resize only: the later ones reserve the same size again
            compute_drift_after_cache = 0;
            return st;
        };
        o.ctx_check = [this](uint32_t, std::string & why) -> int32_t {
            n_ctx_checks++;
            if (ctx_check_status < 0) {
                why = "refused: the cells in use do not fit";
            }
            return ctx_check_status;
        };
        o.ctx_resize = [this](uint32_t n, std::string & why) -> int32_t {
            n_ctx_calls++;
            log.push_back("ctx:" + std::to_string(n));
            if (ctx_status < 0) {
                why = "failed";
                truth.fixed += ctx_fail_takes_fixed;
                return ctx_status;
            }
            if (ctx_status == 0) {
                return 0;                                                    // nothing to do
            }
            truth.kv_tgt_cur = llama_mem_plan_kv_at(truth.kv_tgt_cur, truth.kv_tgt_per_token, truth.ctx_cur, n);
            const uint32_t dft_cur = truth.ctx_dft_cur != 0 ? truth.ctx_dft_cur : truth.ctx_cur;
            const uint64_t dft_n = llama_mem_plan_dft_capacity(truth, n);
            truth.kv_dft_cur = llama_mem_plan_kv_at(truth.kv_dft_cur, truth.kv_dft_per_token, dft_cur, dft_n);
            if (truth.ctx_dft_cur != 0) {
                truth.ctx_dft_cur = (uint32_t) dft_n;
            }
            truth.ctx_cur = n;
            return 1;
        };
        o.observe = [this](llama_mem_plan_state & s) {
            s.fixed = truth.fixed;
            s.compute = truth.compute;
            s.transit_obs = truth.cache_cur > 0 ? cache_transit : 0;       // what the library reports it has: read, never inferred from the cache bytes
            s.cache_cur = llama_mem_plan_cache_slots(s, truth.cache_cur);
            s.kv_tgt_cur = truth.kv_tgt_cur;
            s.kv_dft_cur = truth.kv_dft_cur;
            s.ctx_cur = truth.ctx_cur;
            s.ctx_dft_cur = truth.ctx_dft_cur;
        };
        o.cache_requested = [this]() { return cache_req; };
        return o;
    }
};

static mock_dev make_mock(const llama_mem_plan_state & s) {
    mock_dev m;
    m.truth = s;
    m.cache_req = s.cache_cur;
    return m;
}

// what the server does after a successful transaction: the numbers are observed again
static void apply(llama_mem_plan_state & s, const llama_mem_plan_result & r) {
    if (r.new_ctx != 0) {
        const uint64_t kv_t = llama_mem_plan_kv_at(s.kv_tgt_cur, s.kv_tgt_per_token, s.ctx_cur, r.new_ctx);
        const uint64_t kv_d = llama_mem_plan_kv_at(s.kv_dft_cur, s.kv_dft_per_token, s.ctx_cur, r.new_ctx);
        s.compute += r.new_ctx > s.ctx_cur ? s.compute_per_token * (r.new_ctx - s.ctx_cur) : 0;
        s.kv_tgt_cur = kv_t;
        s.kv_dft_cur = kv_d;
        s.ctx_cur    = r.new_ctx;
    }
    s.cache_cur = r.cache_post;
    llama_mem_plan_commit(s);
}

int main() {
    // the sizes
    {
        auto s = base();
        CHECK(llama_mem_plan_steady(s) == (8000 + 800 + 6000 + 1024) * MIB);
        CHECK(llama_mem_plan_kv(s, 8192) == 2048 * MIB);
        CHECK(llama_mem_plan_kv(s, 2048) == 512 * MIB);
        CHECK(llama_mem_plan_kv(s, 0) == 0);
        // the limit is the budget less the margin
        CHECK(llama_mem_plan_limit(s) == (16384 - 256) * MIB);
        s.free_known = true;
        s.dev_free = 100 * MIB;
        CHECK(llama_mem_plan_limit(s) == llama_mem_plan_steady(s) + 100 * MIB - 256 * MIB || llama_mem_plan_limit(s) == llama_mem_plan_sat_sub(llama_mem_plan_steady(s) + 100 * MIB, 256 * MIB));
        CHECK(llama_mem_plan_limit(s) < (16384 - 256) * MIB);
        // the slope from two observations leaves out what does not depend on the capacity
        CHECK(llama_mem_plan_kv_slope(1000 * MIB + 66 * MIB, 4096, 4000 * MIB + 66 * MIB, 16384) > 0);
        CHECK(llama_mem_plan_kv_slope(4096 * 1000, 4096, 0, 0) == 1000);
        CHECK(llama_mem_plan_kv_slope(100, 10, 300, 20) == 20);
        CHECK(llama_mem_plan_down_mib(5 * MIB + 7) == 5 * MIB);
    }

    // the transient of a context resize: the old and the new module together, and the larger compute buffers
    {
        auto s = base();
        const uint64_t peak   = llama_mem_plan_ctx_peak(s, 8192, s.cache_cur);
        const uint64_t steady = llama_mem_plan_ctx_steady(s, 8192, s.cache_cur);
        CHECK(peak - steady == 1024 * MIB);                    // the old module of 1024 MiB is the overlap
        CHECK(peak == (8000 + 800 + 6000 + 1024 + 2048) * MIB);
        // the compute buffers grow with the capacity and take a reserve
        s.compute_per_token = 1024;     // 4096 more tokens: 4 MiB
        s.compute_slack     = 50 * MIB;
        CHECK(llama_mem_plan_ctx_peak(s, 8192, s.cache_cur) == peak + 54 * MIB);
        // a shrink has no larger compute buffers but the slack is kept
        CHECK(llama_mem_plan_ctx_peak(s, 2048, s.cache_cur) == (8000 + 850 + 6000 + 1024 + 512) * MIB);
        // the cache releases before it builds: the peak is the larger of the two
        CHECK(llama_mem_plan_cache_peak(s, 4096, 6000 * MIB, 3000 * MIB) == llama_mem_plan_cache_peak(s, 4096, 3000 * MIB, 6000 * MIB));
        CHECK(llama_mem_plan_cache_peak(s, 4096, 6000 * MIB, 3000 * MIB) == (8000 + 800 + 6000 + 1024) * MIB + 50 * MIB);
    }

    // a grow that fits as it is
    {
        auto s = base();
        s.cache_cur = 2000 * MIB;
        s.cache_pref = 2000 * MIB;
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO && r.new_ctx == 8192 && r.cache_pre == s.cache_cur && !r.pre_step(s) && !r.post_step());
        CHECK(r.peak_estimate <= llama_mem_plan_limit(s));
        CHECK(r.steady_estimate == (8000 + 800 + 2000 + 2048) * MIB);
    }

    // a grow that needs the cache to shrink: the cache goes to exactly what the budget allows
    {
        auto s = base();
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        // limit 16128, without cache the peak is 8000 + 800 + 1024 + 2048 = 11872: the cache can be 4256 MiB
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK);
        CHECK(r.new_ctx == 8192);
        CHECK(r.cache_pre == 4256 * MIB && r.pre_step(s) && !r.post_step() && r.cache_post == r.cache_pre);
        CHECK(r.peak_estimate == llama_mem_plan_limit(s));   // exactly at the limit
        CHECK(r.steady_estimate == (8000 + 800 + 4256 + 2048) * MIB);
        CHECK(!r.reason.empty());
    }

    // the edges of the budget, to the MiB
    {
        auto s = base();
        s.cache_cur = 4256 * MIB;
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO && r.new_ctx == 8192);          // the cache is already at the most that the grow allows
        s.cache_cur = 4257 * MIB;
        r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK && r.cache_pre == 4256 * MIB);
        s.cache_cur = 4256 * MIB;
        s.budget -= MIB;                                                    // one MiB less budget
        r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK && r.cache_pre == 4255 * MIB);
        // the floor at exactly what is allowed
        s = base();
        s.cache_min = 4256 * MIB;
        r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK && r.new_ctx == 8192 && r.cache_pre == 4256 * MIB);
    }

    // below the floor: a smaller size that keeps the floor, or a refusal
    {
        auto s = base();
        s.cache_min = 4257 * MIB;                                          // one MiB above what 8192 allows
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx > 4096 && r.new_ctx < 8192 && r.cache_pre >= s.cache_min);
        CHECK(r.peak_estimate <= llama_mem_plan_limit(s));
        CHECK(r.new_ctx % 256 == 0);
        // it is the largest size that keeps the floor: one step more does not
        llama_mem_plan_state s2 = s;
        uint64_t c = 0;
        CHECK(llama_mem_plan_max_cache_for_ctx(s2, r.new_ctx, c) && c >= s.cache_min);
        CHECK(!llama_mem_plan_max_cache_for_ctx(s2, r.new_ctx + 256, c) || c < s.cache_min);

        s = base();
        s.cache_min = 5500 * MIB;
        r = llama_mem_plan_ctx_grow(s, 8192);                              // the size that is needed needs the cache at 4256 MiB or less
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_FLOOR && r.new_ctx == 0 && r.cache_pre == s.cache_cur);
        CHECK(llama_mem_plan_ctx_grow(s, 4097).verdict == LLAMA_MEM_PLAN_REFUSE_FLOOR);   // even the smallest step (4352) needs 5216 MiB or less
        s.cache_min = 5000 * MIB;
        CHECK(llama_mem_plan_ctx_grow(s, 4097).new_ctx == 5120);           // the largest size that keeps 5000 MiB: 1304 MiB of module

        s = base();
        s.fixed = 15500 * MIB;                                             // nothing fits next to a bigger module even with no cache
        s.cache_cur = 0;
        s.cache_pref = 0;
        s.cache_min = 0;
        s.compute = 100 * MIB;
        r = llama_mem_plan_ctx_grow(s, 16384);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_NO_MEMORY && r.new_ctx == 0);
    }

    // sizes that are not allowed
    {
        auto s = base();
        s.ctx_ceiling = 8192;
        CHECK(llama_mem_plan_ctx_grow(s, 8193).verdict == LLAMA_MEM_PLAN_REFUSE_SIZE);
        auto r = llama_mem_plan_ctx_grow(s, 8000);
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx == 8192);          // the wanted size is cut to the ceiling
        CHECK(llama_mem_plan_ctx_grow(s, 4096).verdict == LLAMA_MEM_PLAN_SAME);
        CHECK(llama_mem_plan_ctx_grow(s, (uint64_t) UINT32_MAX + 1).verdict == LLAMA_MEM_PLAN_REFUSE_SIZE);
        s.ctx_ceiling = 65536;
        // a pool per sequence: the sizes follow the context constructor
        s.n_seq_max = 4;
        s.unified   = false;
        r = llama_mem_plan_ctx_grow(s, 5000);
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx % (4 * 256) == 0 && r.new_ctx >= 5000);
        // a grow factor and a step
        s = base();
        s.cache_cur = 1000 * MIB;
        s.cfg.grow_factor_pct = 150;
        r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.new_ctx == 6144);
        s.cfg.grow_step_tokens = 8192;
        r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.new_ctx == 12288);
        r = llama_mem_plan_ctx_grow(s, 4097, 5000);                        // a wanted size from the caller wins over the factor
        CHECK(r.new_ctx == 5120);
    }

    // the memory module of a draft context (multi-token prediction) counts
    {
        auto s = base();
        auto s_dft = base();
        s_dft.fixed -= 160 * MIB;                                          // the same total in use
        s_dft.kv_dft_per_token = 40 * 1024;
        s_dft.kv_dft_cur       = s_dft.kv_dft_per_token * s_dft.ctx_cur;  // 160 MiB
        CHECK(llama_mem_plan_steady(s) == llama_mem_plan_steady(s_dft));
        CHECK(llama_mem_plan_kv(s_dft, 8192) == (2048 + 320) * MIB);
        auto r  = llama_mem_plan_ctx_grow(s, 4097);
        auto rd = llama_mem_plan_ctx_grow(s_dft, 4097);
        CHECK(rd.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK);
        // the cache has to give the new draft module as well (the old one was in the fixed part of the other state): 320 MiB
        CHECK(rd.cache_pre + 320 * MIB == r.cache_pre);
        CHECK(rd.peak_estimate <= llama_mem_plan_limit(s_dft));
    }

    // the free memory of the device is a second limit
    {
        auto s = base();
        s.cache_cur = 2000 * MIB;
        s.free_known = true;
        s.dev_free = 4000 * MIB;                                           // the grow of 1024 MiB fits in what is free
        CHECK(llama_mem_plan_ctx_grow(s, 4097).verdict == LLAMA_MEM_PLAN_GO);
        s.dev_free = 1000 * MIB;                                           // 1024 MiB more do not
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK && r.cache_pre < s.cache_cur);
        // the peak is within what is in use now plus what is free, less the margin
        CHECK(r.peak_estimate <= llama_mem_plan_steady(s) + s.dev_free - s.margin);
    }

    // requests for a cache size
    {
        auto s = base();
        auto g = llama_mem_plan_cache_request(s, 6000 * MIB);              // the same
        CHECK(g.granted == 6000 * MIB && !g.clamped);
        g = llama_mem_plan_cache_request(s, 3000 * MIB);                   // a shrink is granted
        CHECK(g.granted == 3000 * MIB && !g.clamped);
        g = llama_mem_plan_cache_request(s, 100 * MIB);                    // below the floor: raised to it
        CHECK(g.granted == 512 * MIB && g.clamped && !g.reason.empty());
        g = llama_mem_plan_cache_request(s, 0);
        CHECK(g.granted == 512 * MIB && g.clamped);
        // at 6000 MiB the budget has 16128 - (8000 + 800 + 1024) = 6304 for the cache
        g = llama_mem_plan_cache_request(s, 6304 * MIB);
        CHECK(g.granted == 6304 * MIB && !g.clamped);
        g = llama_mem_plan_cache_request(s, 6305 * MIB);
        CHECK(g.granted == 6304 * MIB && g.clamped);
        g = llama_mem_plan_cache_request(s, 9000 * MIB);
        CHECK(g.granted == 6304 * MIB && g.clamped);
        // with a larger context the same request is cut more
        s.ctx_cur = 8192;
        s.kv_tgt_cur = 2048 * MIB;
        s.cache_cur = 4256 * MIB;
        g = llama_mem_plan_cache_request(s, 9000 * MIB);                  // 16128 - 8000 - 800 - 2048
        CHECK(g.granted == 5280 * MIB && g.clamped);
        // a state that is already above the limit: a growth request never shrinks the cache, it is not granted
        s.cache_cur = 5400 * MIB;
        g = llama_mem_plan_cache_request(s, 5500 * MIB);
        CHECK(g.granted == 5400 * MIB && g.clamped);
        // the floor never raises a cache that is below it already
        s = base();
        s.cache_cur = 100 * MIB;
        s.cache_min = 512 * MIB;
        g = llama_mem_plan_cache_request(s, 50 * MIB);
        CHECK(g.granted == 100 * MIB && g.clamped);
    }

    // the rollback: the previous cache is restored only when it fits
    {
        auto s = base();
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK);
        // the cache shrank, the grow failed (the old module is back): the state is the old capacity with the smaller cache
        auto now = s;
        now.cache_cur = r.cache_pre;
        const uint64_t back = llama_mem_plan_rollback_cache(now, s.cache_cur);
        CHECK(back == s.cache_cur);                                        // it fitted before: it fits again
        CHECK(llama_mem_plan_ctx_steady(now, now.ctx_cur, back) <= llama_mem_plan_limit(now));
        // something else took memory in the meantime: only what fits is restored, never more than the budget
        now.fixed += 1000 * MIB;
        const uint64_t part = llama_mem_plan_rollback_cache(now, s.cache_cur);
        CHECK(part >= now.cache_cur && part < s.cache_cur);
        CHECK(llama_mem_plan_ctx_steady(now, now.ctx_cur, part) <= llama_mem_plan_limit(now));
        // no room at all: the cache stays as it is
        now.fixed += 8000 * MIB;
        CHECK(llama_mem_plan_rollback_cache(now, s.cache_cur) == now.cache_cur);
        // the free memory of the device limits it too
        now = s;
        now.cache_cur = 1000 * MIB;
        now.free_known = true;
        now.dev_free = 500 * MIB;
        CHECK(llama_mem_plan_rollback_cache(now, 6000 * MIB) <= 1500 * MIB);
        CHECK(llama_mem_plan_rollback_cache(now, 800 * MIB) == 1000 * MIB);  // never less than what is set
    }

    // the idle path: hysteresis
    {
        auto s = base();
        s.ctx_cur = 16384;
        s.kv_tgt_cur = 4096 * MIB;
        s.cache_cur = 1500 * MIB;
        s.cells_in_use = 600;
        llama_mem_plan_idle idle;
        idle.used_peak = 600;
        idle.idle_ms = 120000;
        idle.low_ms = 120000;
        idle.since_change_ms = 120000;

        // dwell not over
        auto i2 = idle;
        i2.low_ms = 1000;
        CHECK(llama_mem_plan_ctx_shrink_and_cache_regrow(s, i2).new_ctx == 0);     // no shrink (the cache may be given back)
        i2 = idle;
        i2.idle_ms = 1000;
        CHECK(llama_mem_plan_ctx_shrink_and_cache_regrow(s, i2).verdict == LLAMA_MEM_PLAN_HOLD);
        // cool-down not over
        i2 = idle;
        i2.since_change_ms = 1000;
        CHECK(llama_mem_plan_ctx_shrink_and_cache_regrow(s, i2).verdict == LLAMA_MEM_PLAN_HOLD);

        // the dwell is over: the capacity goes to the launch size (600 * 2 is below it), and the cache gets the memory back up to its preferred size
        auto r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, idle);
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx == 4096);
        CHECK(r.cache_post == 6000 * MIB);                                  // up to cache_pref
        CHECK(r.steady_estimate == (8000 + 800 + 6000 + 1024) * MIB);
        CHECK(r.peak_estimate <= llama_mem_plan_limit(s));

        // an occupancy above the threshold: nothing
        i2 = idle;
        i2.used_peak = 4200;                                                // 25.6 % of 16384
        CHECK(llama_mem_plan_ctx_shrink_and_cache_regrow(s, i2).new_ctx == 0);
        // a +1 token growth does not bring a shrink: after the grow the occupancy is half
        {
            auto t = base();
            t.cache_cur = 1000 * MIB;
            t.cells_in_use = 4096;
            auto g = llama_mem_plan_ctx_grow(t, 4097);
            CHECK(g.new_ctx == 8192);
            apply(t, g);
            t.cells_in_use = 4097;
            llama_mem_plan_idle id2;
            id2.used_peak = 4097;
            id2.idle_ms = id2.low_ms = id2.since_change_ms = 1000000;
            CHECK(llama_mem_plan_ctx_shrink_and_cache_regrow(t, id2).new_ctx == 0);
        }
        // the size is at least the launch size, a step of at least half, and never below the cells in use
        {
            auto t = base();
            t.ctx_cur = 6144;
            t.kv_tgt_cur = 1536 * MIB;
            t.cells_in_use = 100;
            llama_mem_plan_idle id3 = idle;
            id3.used_peak = 100;
            r = llama_mem_plan_ctx_shrink_and_cache_regrow(t, id3);
            CHECK(r.new_ctx == 0);                                          // the launch size 4096 is not a step of 2x from 6144
            t.ctx_cur = 8192;
            t.kv_tgt_cur = 2048 * MIB;
            r = llama_mem_plan_ctx_shrink_and_cache_regrow(t, id3);
            CHECK(r.new_ctx == 4096);
            t.ctx_launch = 512;
            t.budget = 40000 * MIB;
            t.ctx_cur = 65536;
            t.kv_tgt_cur = 16384 * MIB;
            t.cache_cur = 0;
            t.cache_pref = 0;
            t.fixed = 100 * MIB;
            t.compute = 100 * MIB;
            id3.used_peak = 3000;
            t.cells_in_use = 3000;
            r = llama_mem_plan_ctx_shrink_and_cache_regrow(t, id3);
            CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx == 6144 && r.new_ctx >= 3000);   // 2 x 3000 padded to 256
        }
        // a slow growth in a loop: the number of transactions stays small (no oscillation)
        {
            auto t = base();
            t.cache_cur = 1000 * MIB;
            t.cache_pref = 1000 * MIB;
            int n_ctx_steps = 0;
            for (uint64_t used = 4000; used < 20000; used += 1) {
                t.cells_in_use = used;
                auto g = llama_mem_plan_ctx_grow(t, used + 1);
                if (llama_mem_plan_ok(g.verdict) && g.new_ctx != 0) {
                    apply(t, g);
                    n_ctx_steps++;
                }
                llama_mem_plan_idle idl;
                idl.used_peak = used;
                idl.idle_ms = idl.low_ms = idl.since_change_ms = 10000000;
                auto sh = llama_mem_plan_ctx_shrink_and_cache_regrow(t, idl);
                if (llama_mem_plan_ok(sh.verdict) && sh.new_ctx != 0) {
                    apply(t, sh);
                    n_ctx_steps++;
                }
            }
            CHECK(n_ctx_steps <= 3);                                       // 4096 -> 8192 -> 16384 -> 32768
            CHECK(t.generation == (uint64_t) n_ctx_steps);
        }

        // the cache regrow alone: room appeared, the idle path gives at least cache_regrow_min
        {
            auto t = base();
            t.cache_cur = 5000 * MIB;
            llama_mem_plan_idle id4;
            id4.idle_ms = id4.low_ms = id4.since_change_ms = 1000000;
            id4.used_peak = 3000;
            r = llama_mem_plan_ctx_shrink_and_cache_regrow(t, id4);
            CHECK(r.verdict == LLAMA_MEM_PLAN_GO && r.new_ctx == 0 && r.cache_post == 6000 * MIB && r.post_step());
            t.cache_cur = 5900 * MIB;                                       // 100 MiB: less than the minimum step of the idle path
            r = llama_mem_plan_ctx_shrink_and_cache_regrow(t, id4);
            CHECK(r.verdict == LLAMA_MEM_PLAN_HOLD);
            t.cfg.cache_regrow = false;
            t.cache_cur = 1000 * MIB;
            CHECK(llama_mem_plan_ctx_shrink_and_cache_regrow(t, id4).verdict == LLAMA_MEM_PLAN_HOLD);
        }
    }

    // an explicit shrink: the cells in use and the batch size are respected, the cache comes back
    {
        auto s = base();
        s.ctx_cur = 16384;
        s.kv_tgt_cur = 4096 * MIB;
        s.cache_cur = 1500 * MIB;
        s.cells_in_use = 3000;
        llama_mem_plan_idle none;
        auto r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 2048);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_SIZE);                     // 3000 cells do not fit
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 1024);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_SIZE);                     // below n_batch
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 16384);
        CHECK(r.verdict == LLAMA_MEM_PLAN_SAME);
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 0);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_SIZE);
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx == 4096 && r.cache_post == 6000 * MIB);
        // no dwell for an explicit request
        CHECK(r.pre_step(s) == false);
        // the explicit shrink below the launch size is allowed
        s.cells_in_use = 100;
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 2048);
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx == 2048);
    }

    // a shrink at the edge of the budget needs room for both modules: the cache goes first, then it comes back
    {
        auto s = base();
        s.ctx_cur = 8192;
        s.kv_tgt_cur = 2048 * MIB;
        s.cache_cur = 4256 * MIB;                                           // the state after the grow of the example above: at the limit
        s.cells_in_use = 3000;
        // the peak of the shrink back (both modules) is exactly the limit: the grow that made this state had the same peak
        CHECK(llama_mem_plan_ctx_peak(s, 4096, s.cache_cur) == llama_mem_plan_limit(s));
        llama_mem_plan_idle none;
        auto r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
        // both modules: 8000 + 800 + 2048 + 1024 = 11872, the cache can be 4256 MiB: it fits as it is
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx == 4096);
        CHECK(r.cache_pre == s.cache_cur && r.cache_post == 6000 * MIB);
        CHECK(r.peak_estimate <= llama_mem_plan_limit(s));
        // with less room (500 MiB more of fixed memory) the cache goes first
        s.fixed += 500 * MIB;
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK && r.new_ctx == 4096 && r.cache_pre == 3756 * MIB);
        CHECK(r.cache_post == 5804 * MIB);                                  // 16128 - 8500 - 800 - 1024: the cache comes back as far as the budget allows
        CHECK(r.peak_estimate <= llama_mem_plan_limit(s));
        // the floor stops it
        s.cache_min = 3757 * MIB;
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_FLOOR && r.new_ctx == 0);
        s.fixed += 20000 * MIB;
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_NO_MEMORY);
    }

    // the driver: the order of the steps, the rollback, the failures (mocked libraries)
    {
        // a grow that needs the cache shrunk: cache first, then the capacity
        auto s = base();
        auto m = make_mock(s);
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        auto o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == 1 && o.changed && o.pre_run && o.ctx_run && !o.rollback_run);
        CHECK((m.log == std::vector<std::string>{ "cache:4256", "ctx:8192" }));
        CHECK(s.generation == 1 && s.ctx_cur == 8192 && s.cache_cur == 4256 * MIB);
        CHECK(o.released == 1744 * MIB);
        CHECK(llama_mem_plan_steady(s) <= llama_mem_plan_limit(s));

        // the capacity step fails (-1, nothing changed) after the cache was shrunk: the cache comes back, it fits
        for (int st : { -1, -2 }) {
            s = base();
            m = make_mock(s);
            m.ctx_status = st;
            r = llama_mem_plan_ctx_grow(s, 4097);
            o = llama_mem_plan_run_plan(s, r, m.ops());
            CHECK(o.status == st && o.rollback_run && o.rolled_back);
            CHECK((m.log == std::vector<std::string>{ "cache:4256", "ctx:8192", "cache:6000" }));
            CHECK(s.cache_cur == 6000 * MIB && s.ctx_cur == 4096);
            CHECK(llama_mem_plan_steady(s) <= llama_mem_plan_limit(s));
        }

        // the capacity step fails and memory was taken meanwhile: the cache is restored only as far as it fits, never above the budget
        s = base();
        m = make_mock(s);
        m.ctx_status = -1;
        m.ctx_fail_takes_fixed = 1000 * MIB;
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && o.rollback_run && o.rolled_back);
        CHECK(s.cache_cur > 4256 * MIB && s.cache_cur < 6000 * MIB);
        CHECK(llama_mem_plan_steady(s) <= llama_mem_plan_limit(s));
        // nothing fits: the cache stays at the smaller size, and it is said
        s = base();
        m = make_mock(s);
        m.ctx_status = -1;
        m.ctx_fail_takes_fixed = 9000 * MIB;
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && o.rollback_run && !o.rolled_back && s.cache_cur == 4256 * MIB);
        CHECK(o.reason.find("left at") != std::string::npos);
        CHECK((m.log == std::vector<std::string>{ "cache:4256", "ctx:8192" }));

        // a lost context (<= -3): the cache is not touched again
        s = base();
        m = make_mock(s);
        m.ctx_status = -3;
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -3 && !o.rollback_run && m.n_cache_calls == 1);

        // the pre step fails: the capacity is not touched, nothing is committed
        s = base();
        m = make_mock(s);
        m.fail_cache_call = 0;
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && !o.changed && !o.ctx_run && !o.rollback_run && m.n_ctx_calls == 0 && s.generation == 0 && s.cache_cur == 6000 * MIB);

        // the capacity step would be refused: no cache step is wasted
        s = base();
        m = make_mock(s);
        m.ctx_check_status = -1;
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && m.n_cache_calls == 0 && m.n_ctx_calls == 0 && s.generation == 0 && !o.changed);

        // after the shrink the observed numbers do not leave room (the scheduler took more than planned): stop before the capacity step, and give the cache back as far as it fits
        s = base();
        m = make_mock(s);
        m.compute_drift_after_cache = 500 * MIB;
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && o.pre_run && !o.ctx_run && m.n_ctx_calls == 0);
        CHECK(o.reason.find("does not leave room") != std::string::npos);
        CHECK(llama_mem_plan_steady(s) <= llama_mem_plan_limit(s));

        // the default margin below the allowed cache absorbs a few MiB of drift; without it the same drift fails the check
        s = base();
        s.cfg = llama_mem_plan_cfg();
        m = make_mock(s);
        m.cache_drift = 20 * MIB;                                          // the observed cache is 20 MiB above what was requested
        r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.cache_pre == (4256 - 64) * MIB);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == 1 && o.ctx_run && s.ctx_cur == 8192);
        s = base();
        m = make_mock(s);
        m.cache_drift = 20 * MIB;
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && !o.ctx_run);                                // exact fit, 20 MiB of drift: the estimate is over the limit

        // a plan with nothing to do commits nothing
        s = base();
        m = make_mock(s);
        r = llama_mem_plan_ctx_grow(s, 100);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == 0 && !o.changed && s.generation == 0 && m.log.empty());

        // a grow that fits as it is: one step, no cache call
        s = base();
        s.cache_cur = 2000 * MIB;
        m = make_mock(s);
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == 1 && !o.pre_run && !o.post_run && m.n_cache_calls == 0 && s.generation == 1);

        // the way back: shrink the capacity, then give the cache back (as far as the numbers allow)
        s = base();
        s.ctx_cur = 8192;
        s.kv_tgt_cur = 2048 * MIB;
        s.cache_cur = 4256 * MIB;
        s.cells_in_use = 1000;
        m = make_mock(s);
        llama_mem_plan_idle none;
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == 1 && o.post_run && (m.log == std::vector<std::string>{ "ctx:4096", "cache:6000" }));
        CHECK(s.ctx_cur == 4096 && s.cache_cur == 6000 * MIB && s.generation == 1);
        CHECK(llama_mem_plan_steady(s) <= llama_mem_plan_limit(s));

        // the cache cannot use what it is given (all its experts are in): the preferred size comes down to what it holds, and it is not asked again
        s = base();
        s.ctx_cur = 8192;
        s.kv_tgt_cur = 2048 * MIB;
        s.cache_cur = 2000 * MIB;
        s.cache_pref = 6000 * MIB;
        s.cells_in_use = 1000;
        m = make_mock(s);
        m.cache_cap = 3000 * MIB;
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.saturated && s.cache_pref == 3000 * MIB);
        llama_mem_plan_idle idle;
        idle.idle_ms = idle.low_ms = idle.since_change_ms = 10000000;
        idle.used_peak = 100;
        CHECK(llama_mem_plan_ctx_shrink_and_cache_regrow(s, idle).verdict == LLAMA_MEM_PLAN_HOLD);

        // a draft context is part of the numbers the driver reads again
        s = base();
        s.kv_dft_per_token = 40 * 1024;
        s.kv_dft_cur = s.kv_dft_per_token * s.ctx_cur;
        s.fixed -= 160 * MIB;
        m = make_mock(s);
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == 1 && s.kv_dft_cur == 320 * MIB && s.kv_tgt_cur == 2048 * MIB);
        CHECK(llama_mem_plan_steady(s) <= llama_mem_plan_limit(s));
    }

    // the driver: a failed cache step after the capacity step, a capacity step that did nothing after the cache was shrunk
    {
        auto s = base();
        auto m = make_mock(s);
        s.ctx_cur = 8192;
        s.kv_tgt_cur = 2048 * MIB;
        s.cache_cur = 2000 * MIB;
        s.cache_pref = 6000 * MIB;
        s.cells_in_use = 1000;
        m = make_mock(s);
        m.fail_cache_call = 0;                                              // the cache cannot be grown again after the shrink of the capacity
        llama_mem_plan_idle none;
        auto r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
        auto o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.ctx_run && o.post_run && o.post_status < 0 && s.ctx_cur == 4096);
        CHECK(s.cache_pref == s.cache_cur);                                 // the idle path does not try again
        llama_mem_plan_idle idle;
        idle.idle_ms = idle.low_ms = idle.since_change_ms = 10000000;
        idle.used_peak = 100;
        CHECK(llama_mem_plan_ctx_shrink_and_cache_regrow(s, idle).verdict == LLAMA_MEM_PLAN_HOLD);

        // the capacity step answers 0 (nothing to do) after the cache was shrunk for it: the cache goes back
        s = base();
        m = make_mock(s);
        m.ctx_status = 0;
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == 0 && o.rollback_run && s.cache_cur == 6000 * MIB);
    }

    // a cache request that is clamped: the installed size is kept as it was requested, even when the cache holds more than that
    {
        auto s = base();
        s.cfg.cache_min_step = 64 * MIB;
        s.cache_cur = 6310 * MIB;                                           // 6 MiB above the largest size that fits (6304)
        auto g = llama_mem_plan_cache_request(s, 9000 * MIB, 6304 * MIB);
        CHECK(g.clamped && g.granted == 6304 * MIB);
        s.cache_cur = 6300 * MIB;
        g = llama_mem_plan_cache_request(s, 9000 * MIB, 6300 * MIB);
        CHECK(g.clamped && g.granted == 6300 * MIB);
        // a sub-MiB shortfall of the cache does not rebuild it for a grow
        s = base();
        s.cache_cur = 4256 * MIB + 1000;
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        // no waiver of a shortfall of bytes: the cache is 1000 bytes above what the peak allows, the peak with it would be above the limit
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK && r.new_ctx == 8192 && r.cache_pre == 4256 * MIB);
        CHECK(r.peak_estimate <= llama_mem_plan_limit(s));
        CHECK(llama_mem_plan_ctx_peak(s, 8192, s.cache_cur) > llama_mem_plan_limit(s));
    }

    // review round: a GO never plans a peak above the limit, to the byte
    {
        for (uint64_t extra : std::initializer_list<uint64_t>{ 0, 1, 1000, MIB - 1, MIB, MIB + 1 }) {
            auto s = base();
            s.cache_cur = 4256 * MIB + extra;
            auto r = llama_mem_plan_ctx_grow(s, 4097);
            CHECK(llama_mem_plan_ok(r.verdict));
            CHECK(r.peak_estimate <= llama_mem_plan_limit(s));
            CHECK((r.verdict == LLAMA_MEM_PLAN_GO) == (extra == 0));
            CHECK(llama_mem_plan_ctx_peak(s, r.new_ctx, r.cache_pre) <= llama_mem_plan_limit(s));
        }
        // the driver checks the numbers it has, also when there is no cache step: a GO whose state moved is not run
        auto s = base();
        s.cache_cur = 2000 * MIB;
        auto m = make_mock(s);
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO);
        s.fixed += 20000 * MIB;
        auto o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && !o.ctx_run && m.n_ctx_calls == 0 && !o.changed);
        CHECK(o.reason.find("does not leave room") != std::string::npos);
    }

    // review round: pools. a context with a private pool per sequence holds the largest sequence per pool, not the sum
    {
        auto s = base();
        s.n_seq_max = 2;
        s.unified = false;
        s.ctx_cur = 8192;                                                   // two pools of 4096
        s.kv_tgt_cur = 2048 * MIB;
        s.cache_cur = 1000 * MIB;
        s.cells_in_use = 3200;                                              // 1600 + 1600
        s.cells_max_seq = 1600;
        llama_mem_plan_idle none;
        auto r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);   // two pools of 2048
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx == 4096);
        s.cells_max_seq = 2100;                                             // one sequence does not fit in 2048
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_SIZE && r.new_ctx == 0);
        // a shared pool holds the sum
        s = base();
        s.ctx_cur = 8192;
        s.kv_tgt_cur = 2048 * MIB;
        s.cells_in_use = 3200;
        s.cells_max_seq = 1600;
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 2048);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_SIZE);
        // the idle path sizes per pool
        s = base();
        s.n_seq_max = 2;
        s.unified = false;
        s.ctx_cur = 16384;                                                  // two pools of 8192
        s.kv_tgt_cur = 4096 * MIB;
        s.cache_cur = 1000 * MIB;
        s.ctx_launch = 512;
        s.cells_in_use = 1200;
        s.cells_max_seq = 600;
        llama_mem_plan_idle idle;
        idle.idle_ms = idle.low_ms = idle.since_change_ms = 10000000;
        idle.used_peak = 600;
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, idle);
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx != 0 && r.new_ctx / 2 >= 1200 && r.new_ctx * 2 <= 16384);   // each pool holds 2 x 600, rounded
        // the same cells as the sum of a shared pool of 8192 are 14 % of it, but 600 of one pool of 2048 would be 29 %: no shrink
        s.ctx_cur = 4096;
        s.kv_tgt_cur = 1024 * MIB;
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, idle);
        CHECK(r.new_ctx == 0);
    }

    // review round: an explicit shrink also holds the largest saved prompt
    {
        auto s = base();
        s.ctx_cur = 8192;
        s.kv_tgt_cur = 2048 * MIB;
        s.cells_in_use = 100;
        llama_mem_plan_idle saved;
        saved.used_peak = 3000;
        auto r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, saved, true, 2048);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_SIZE && r.reason.find("saved prompt") != std::string::npos);
        r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, saved, true, 4096);
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx == 4096);
    }

    // review round: the draft context pads its capacity on its own
    {
        auto s = base();
        s.kv_dft_per_token = 40 * 1024;
        s.dft_n_seq_max = 3;
        s.dft_unified = false;
        s.ctx_dft_cur = 4608;                                               // 4096 / 3 -> 1536 per pool, x 3
        s.kv_dft_cur = s.kv_dft_per_token * s.ctx_dft_cur;
        CHECK(llama_mem_plan_dft_capacity(s, 5120) == 5376);                // 5120 / 3 -> 1792 per pool, x 3
        CHECK(llama_mem_plan_kv(s, 5120) == llama_mem_plan_kv_at(s.kv_tgt_cur, s.kv_tgt_per_token, 4096, 5120) + s.kv_dft_per_token * 5376);
        CHECK(llama_mem_plan_dft_capacity(base(), 5120) == 5120);           // no pool layout of its own: the same capacity
        // the mock device resizes the draft to its own capacity
        auto m = make_mock(s);
        auto r = llama_mem_plan_ctx_grow(s, 4097, 5120);
        CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx == 5120);
        auto o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == 1 && s.ctx_dft_cur == 5376 && s.kv_dft_cur == s.kv_dft_per_token * 5376);
    }

    // review round: the compute buffers are not assumed to stay the same size
    {
        auto s = base();
        s.compute_per_token = llama_mem_plan_compute_seed(s.compute, s.ctx_cur, 25);
        CHECK(s.compute_per_token == 800 * MIB / 4096 * 25 / 100);
        const uint64_t with_seed = llama_mem_plan_ctx_peak(s, 8192, s.cache_cur);
        s.compute_per_token = 0;
        const uint64_t without = llama_mem_plan_ctx_peak(s, 8192, s.cache_cur);
        CHECK(with_seed > without + 190 * MIB && with_seed <= without + 200 * MIB);   // a quarter of the proportional growth: 200 MiB
        CHECK(llama_mem_plan_compute_seed(800 * MIB, 0, 25) == 0);
        // the cache rebuild reserves the compute buffers again: a rollback after a lost scheduler counts them at their last size
        s = base();
        s.cache_cur = 1000 * MIB;
        s.compute = 0;
        s.compute_ref = 0;
        const uint64_t blind = llama_mem_plan_rollback_cache(s, 9000 * MIB);
        s.compute_ref = 800 * MIB;
        const uint64_t aware = llama_mem_plan_rollback_cache(s, 9000 * MIB);
        CHECK(blind >= aware + 790 * MIB && blind <= aware + 810 * MIB);
        CHECK(llama_mem_plan_ctx_steady(s, s.ctx_cur, aware) + s.compute_ref <= llama_mem_plan_limit(s));
    }

    // review round: a refused or failed growth is held off, a failure longer than a refusal
    {
        llama_mem_plan_hold h;
        CHECK(!h.skip(0, 5000, 1000));                                      // nothing noted
        h.note(3, 5000, 1000, 60000);                                       // a failure of the library
        CHECK(h.skip(3, 5000, 2000));                                       // the same request again
        CHECK(h.skip(3, 9000, 2000));                                       // a larger one
        CHECK(!h.skip(3, 4000, 2000));                                      // a smaller one is planned
        CHECK(!h.skip(4, 5000, 2000));                                      // the state changed
        CHECK(h.skip(3, 5000, 60999));
        CHECK(!h.skip(3, 5000, 61000));                                     // the hold is over
        h.note(3, 5000, 1000, 5000);                                        // a refusal
        CHECK(!h.skip(3, 5000, 6000));
    }

    // review round: the grant is never above the ceiling of the cache, and a floor does not grow the cache
    {
        auto s = base();
        s.cache_ceiling = 6304 * MIB;
        s.cache_cur = 6310 * MIB;                                           // the cache holds 6 MiB more than it was asked for
        s.cache_min = 6310 * MIB;                                           // a floor above the ceiling
        auto g = llama_mem_plan_cache_request(s, 6200 * MIB, 6304 * MIB);
        CHECK(g.granted <= s.cache_ceiling && g.granted == 6304 * MIB);
        // a floor above what is installed does not grow the cache
        s = base();
        s.cache_cur = 3000 * MIB;
        s.cache_min = 7000 * MIB;
        g = llama_mem_plan_cache_request(s, 100 * MIB, 3000 * MIB);
        CHECK(g.granted == 3000 * MIB);
        // a growth is never above the ceiling
        s = base();
        s.cache_ceiling = 6100 * MIB;
        g = llama_mem_plan_cache_request(s, 6300 * MIB, 6000 * MIB);
        CHECK(g.granted == 6100 * MIB && g.clamped);
        // the regrow of the idle path is bounded by it too
        s = base();
        s.ctx_cur = 8192;
        s.kv_tgt_cur = 2048 * MIB;
        s.cache_cur = 1000 * MIB;
        s.cache_pref = 6000 * MIB;
        s.cache_ceiling = 3000 * MIB;
        s.cells_in_use = 100;
        llama_mem_plan_idle none;
        auto r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
        CHECK(llama_mem_plan_ok(r.verdict) && r.cache_post == 3000 * MIB);
    }

    // review round 2: the device memory that the library does not track is part of the plan
    {
        CHECK(llama_mem_plan_unaccounted(12632 * MIB, 12390 * MIB) == 242 * MIB);
        CHECK(llama_mem_plan_unaccounted(100 * MIB, 200 * MIB) == 0);        // the devices report less than is tracked: nothing
        // the numbers of a measured run: 13312 MiB budget, 256 MiB margin, a model with 2373 MiB fixed, 1054 MiB compute, a cache of 8797 MiB, a module of 166 MiB at 4096 tokens
        llama_mem_plan_state s;
        s.budget = 13312 * MIB;
        s.margin = 256 * MIB;
        s.ctx_launch = 4096;
        s.ctx_ceiling = 16384;
        s.n_batch = 2048;
        s.fixed = 2373 * MIB;
        s.compute = 1054 * MIB;
        s.cache_cur = 8797 * MIB;
        s.cache_pref = 8797 * MIB;
        s.ctx_cur = 4096;
        s.kv_tgt_per_token = 166 * MIB / 4096;
        s.kv_tgt_cur = s.kv_tgt_per_token * 4096;
        s.cfg.cache_shrink_extra = 0;
        CHECK(llama_mem_plan_steady(s) / MIB == 12390);
        // the tracked memory alone: the growth to 16384 tokens peaks at 13043 MiB, below the limit of 13056 MiB: GO
        auto r = llama_mem_plan_ctx_grow(s, 16384);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO && r.new_ctx == 16384);
        CHECK(r.peak_estimate <= llama_mem_plan_limit(s));
        // the devices report 242 MiB more in use than is tracked: the same growth would peak at 13285 MiB on the device, above the limit: the cache goes first
        s.unaccounted = 242 * MIB;
        CHECK(llama_mem_plan_steady(s) / MIB == 12632);
        r = llama_mem_plan_ctx_grow(s, 16384);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK && r.new_ctx == 16384);
        CHECK(r.cache_pre == (8797 - 240) * MIB);                              // 13296 - 13056 MiB over the limit
        CHECK(r.peak_estimate <= llama_mem_plan_limit(s));
        CHECK(llama_mem_plan_ctx_peak(s, 16384, 8797 * MIB) / MIB >= 13284);   // what the device would have shown
        // the transient of the growth and the steady state after it both carry it
        CHECK(llama_mem_plan_ctx_peak(s, 8192, s.cache_cur) - llama_mem_plan_ctx_steady(s, 8192, s.cache_cur) == s.kv_tgt_cur);
        CHECK(llama_mem_plan_ctx_steady(s, 8192, s.cache_cur) / MIB >= 12632 + 160);
        // a cache request is clamped with it
        auto g = llama_mem_plan_cache_request(s, 9500 * MIB, 8797 * MIB);
        CHECK(g.clamped && g.granted == 13056 * MIB - (2373 + 242 + 1054) * MIB - 166 * MIB);
        // a rollback restores only what fits with it
        auto now = s;
        now.cache_cur = 8000 * MIB;
        CHECK(llama_mem_plan_rollback_cache(now, 8797 * MIB) <= 13056 * MIB - (2373 + 242 + 1054) * MIB - 166 * MIB);
    }

    // review round 3: a refusal of the plan before the library is called is flagged (the server answers 409), also the one after the cache was shrunk
    {
        auto s = base();
        s.cfg = llama_mem_plan_cfg();
        auto m = make_mock(s);
        m.compute_drift_after_cache = 500 * MIB;                            // memory is taken after the cache shrink: the second check refuses
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        auto o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && o.pre_run && !o.ctx_run && o.refused_by_plan);
        // the check without a cache step
        s = base();
        s.cache_cur = 2000 * MIB;
        m = make_mock(s);
        r = llama_mem_plan_ctx_grow(s, 4097);
        s.fixed += 20000 * MIB;
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && o.refused_by_plan);
        // a refusal by the library (the check of the capacity step) or a failed cache step is not one of the plan
        s = base();
        m = make_mock(s);
        m.ctx_check_status = -1;
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && !o.refused_by_plan);
        s = base();
        m = make_mock(s);
        m.fail_cache_call = 0;
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && !o.refused_by_plan);
        // a success is not one
        s = base();
        m = make_mock(s);
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == 1 && !o.refused_by_plan);
    }

    // review round 3: the memory that the library does not track cannot ratchet the cache down: with it at a steady value, every grow and every idle shrink plans the same sizes
    {
        auto s = base();
        s.unaccounted = 500 * MIB;
        s.cells_in_use = 100;
        s.ctx_launch = 4096;
        s.cfg.shrink_dwell_ms = 0;
        s.cfg.cooldown_ms = 0;
        s.cache_pref = 6000 * MIB;
        s.cache_cur = 5000 * MIB;
        auto m = make_mock(s);
        m.truth.unaccounted = s.unaccounted;
        uint64_t first_pre = 0, first_post = 0;
        for (int cycle = 0; cycle < 6; cycle++) {
            auto r = llama_mem_plan_ctx_grow(s, 4097);
            CHECK(llama_mem_plan_ok(r.verdict) && r.new_ctx == 8192);
            if (cycle == 0) {
                first_pre = r.cache_pre;
            }
            CHECK(r.cache_pre == first_pre);
            auto o = llama_mem_plan_run_plan(s, r, m.ops());
            CHECK(o.status == 1 && s.ctx_cur == 8192);
            s.cells_in_use = 100;
            llama_mem_plan_idle none;
            auto sh = llama_mem_plan_ctx_shrink_and_cache_regrow(s, none, true, 4096);
            CHECK(llama_mem_plan_ok(sh.verdict) && sh.new_ctx == 4096);
            if (cycle == 0) {
                first_post = sh.cache_post;
            }
            CHECK(sh.cache_post == first_post);
            o = llama_mem_plan_run_plan(s, sh, m.ops());
            CHECK(o.status == 1 && s.ctx_cur == 4096 && s.cache_cur == first_post);
        }
        CHECK(first_pre < 5000 * MIB && first_post > first_pre);
    }

    // the transit buffer is read from the library (what the cache has, what a cache that is built has), kept apart from the expert cache, priced whenever the cache is or will be non-zero
    {
        auto t = base();
        const uint64_t cur = t.cache_cur;
        CHECK(llama_mem_plan_transit(t, 0) == 0 && llama_mem_plan_transit(t, cur) == 0 && llama_mem_plan_transit(t, cur + MIB) == 0);   // no stream: none, nothing inferred
        t.transit_exp = 416 * MIB;                                                           // a stream that is on but is not up now (it failed): the cache has none, a cache that is built could
        CHECK(llama_mem_plan_transit(t, cur) == 0 && llama_mem_plan_transit(t, cur + MIB) == 416 * MIB && llama_mem_plan_transit(t, 0) == 0);
        t.transit_obs = 300 * MIB;
        CHECK(llama_mem_plan_transit(t, cur) == 300 * MIB && llama_mem_plan_transit(t, cur + MIB) == 416 * MIB);
        t.transit_obs = 500 * MIB;                                                           // never less than what the cache has
        CHECK(llama_mem_plan_transit(t, cur) == 500 * MIB && llama_mem_plan_transit(t, cur + MIB) == 500 * MIB);
        t.transit_min = 600 * MIB;                                                           // the operator's bound only raises
        CHECK(llama_mem_plan_transit(t, cur) == 600 * MIB && llama_mem_plan_transit(t, cur + MIB) == 600 * MIB);
        t.transit_min = 100 * MIB;
        CHECK(llama_mem_plan_transit(t, cur) == 500 * MIB && llama_mem_plan_transit(t, cur + MIB) == 500 * MIB);
        t.transit_obs = 416 * MIB;
        t.transit_min = 0;
        CHECK(llama_mem_plan_cache_slots(t, 8794 * MIB) == 8378 * MIB);
        CHECK(llama_mem_plan_cache_slots(t, 100 * MIB) == 0 && llama_mem_plan_cache_slots(base(), 8794 * MIB) == 8794 * MIB);   // never inferred: with none reported, all of it is slots
        // a peak of a cache resize counts each cache with its own transit buffer
        auto q = base();
        q.transit_obs = 400 * MIB;
        q.transit_exp = 500 * MIB;
        CHECK(llama_mem_plan_cache_peak(q, q.ctx_cur, q.cache_cur, q.cache_cur + 100 * MIB) - q.compute_slack ==
              llama_mem_plan_ctx_steady(q, q.ctx_cur, q.cache_cur + 100 * MIB));
        CHECK(llama_mem_plan_ctx_steady(q, q.ctx_cur, q.cache_cur + 100 * MIB) - llama_mem_plan_ctx_steady(q, q.ctx_cur, q.cache_cur) == 200 * MIB);   // 100 more slots and 100 more transit
        // a growth of the cache from 0: the transit buffer comes with it and is in the room that is left
        auto z = base();
        z.cache_cur = 0;
        z.transit_exp = 416 * MIB;
        // 16128 - (8000 + 800 + 1024) = 6304 of room, 416 of it for the transit buffer
        auto g = llama_mem_plan_cache_request(z, 9000 * MIB, 0);
        CHECK(g.clamped && g.granted == 5888 * MIB);
        z.fixed += 5500 * MIB;                                                             // a room of 804 MiB: 388 for the cache
        g = llama_mem_plan_cache_request(z, 9000 * MIB, 0);
        CHECK(g.granted == 388 * MIB);
        z.fixed += 700 * MIB;                                                              // a room of 104 MiB: not larger than the transit buffer, no cache fits
        g = llama_mem_plan_cache_request(z, 9000 * MIB, 0);
        CHECK(g.granted == 0);
        // the same with the cache at 0 and a grow of the capacity: nothing is needed from the cache
        z = base();
        z.cache_cur = 0;
        z.transit_exp = 416 * MIB;
        z.cache_pref = 0;
        CHECK(llama_mem_plan_ctx_grow(z, 4097).verdict == LLAMA_MEM_PLAN_GO);
        // the idle path regrows from 0 only to what fits with the transit buffer
        z = base();
        z.ctx_cur = 8192;
        z.kv_tgt_cur = 2048 * MIB;
        z.cache_cur = 0;
        z.transit_exp = 416 * MIB;
        z.cache_pref = 9000 * MIB;
        z.cells_in_use = 100;
        llama_mem_plan_idle none;
        auto rr = llama_mem_plan_ctx_shrink_and_cache_regrow(z, none, true, 4096);
        CHECK(llama_mem_plan_ok(rr.verdict) && rr.cache_post == 5888 * MIB);
        CHECK(llama_mem_plan_ctx_steady(z, 4096, rr.cache_post) <= llama_mem_plan_limit(z));

        // a failing capacity step, three times: the cache goes back to the size that was requested, not to the device bytes of it
        auto s = base();
        s.fixed = 7600 * MIB;
        s.transit_obs = s.transit_exp = 400 * MIB;
        auto m = make_mock(s);
        m.cache_transit = 400 * MIB;
        m.truth.cache_cur = 6000 * MIB + 400 * MIB;
        m.ctx_status = -1;
        CHECK(llama_mem_plan_steady(s) <= llama_mem_plan_limit(s));
        for (int cycle = 0; cycle < 3; cycle++) {
            auto r = llama_mem_plan_ctx_grow(s, 4097);
            CHECK(r.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK);
            // 16128 - (7600 + 400 transit + 800 + 1024 + 2048) = 4256: the size that a request of the cache is given, the transit is on top
            CHECK(r.cache_pre == 4256 * MIB);
            auto o = llama_mem_plan_run_plan(s, r, m.ops());
            CHECK(o.status == -1 && o.rollback_run && o.rolled_back && !o.refused_by_plan);
            CHECK(m.cache_req == 6000 * MIB);                                              // exactly what was installed before
            CHECK(s.cache_cur == 6000 * MIB);
            CHECK(llama_mem_plan_steady(s) <= llama_mem_plan_limit(s));
        }
        for (const auto & e : m.log) {
            CHECK(e == "ctx:8192" || e == "cache:4256" || e == "cache:6000");               // never a size that includes the transit buffer
        }
        // the grow itself: the cache shrinks to what the numbers give, the transit stays, the second check passes
        s = base();
        s.fixed = 7600 * MIB;
        s.transit_obs = s.transit_exp = 400 * MIB;
        m = make_mock(s);
        m.cache_transit = 400 * MIB;
        m.truth.cache_cur = 6400 * MIB;
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        auto o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == 1 && !o.refused_by_plan && s.ctx_cur == 8192 && s.cache_cur == 4256 * MIB);
        CHECK(llama_mem_plan_steady(s) <= llama_mem_plan_limit(s));
        CHECK(m.cache_req == 4256 * MIB);
    }

    // review round 6, 2: the fit at start is bounded by the size that was requested, and a fit that needs the cache removed is refused with the reason
    {
        auto s = base();
        s.fixed = 5500 * MIB;
        s.compute = 0;
        s.kv_tgt_cur = 0;
        s.kv_tgt_per_token = 0;
        s.budget = 9800 * MIB + s.margin;                                                   // a limit of 9800 MiB
        s.cache_cur = 4410 * MIB;                                                           // the cache reports 410 MiB more than it was asked for (4000 MiB)
        CHECK(llama_mem_plan_steady(s) > llama_mem_plan_limit(s));
        s.cfg.cache_shrink_extra = 64 * MIB;
        auto r = llama_mem_plan_init_fit(s, 4000 * MIB);
        // 9800 - 5500 = 4300 would be the target (4236 with the margin): above the request of 4000 MiB, which is what bounds it: nothing to do
        CHECK(r.verdict == LLAMA_MEM_PLAN_SAME);                                            // no request at all
        CHECK(r.reason.find("by 110 MiB") != std::string::npos && r.reason.find("less than a MiB") == std::string::npos);   // the real overrun is reported (a request of 4236 MiB would be a growth)
        s.fixed = 6000 * MIB;                                                                // now the cache has to go below what it was asked for
        r = llama_mem_plan_init_fit(s, 4000 * MIB);
        CHECK(llama_mem_plan_ok(r.verdict) && r.cache_pre <= 4000 * MIB && r.cache_pre == (3800 - 64) * MIB);
        for (uint64_t req : { 1000ull * MIB, 3000ull * MIB, 4000ull * MIB, 4410ull * MIB, 9000ull * MIB }) {
            auto q = llama_mem_plan_init_fit(s, req);
            CHECK(q.verdict == LLAMA_MEM_PLAN_SAME || (q.cache_pre <= req && q.cache_pre <= s.cache_cur));   // never a request above the one that was made
        }
        // with a transit buffer: a room that is not larger than it fits only without the cache: refused, with the reason
        auto t = base();
        t.transit_obs = t.transit_exp = 416 * MIB;
        t.fixed = 9000 * MIB;
        t.compute = 0;
        t.kv_tgt_cur = 0;
        t.kv_tgt_per_token = 0;
        t.budget = 9300 * MIB + t.margin;
        t.cache_cur = 1000 * MIB;
        r = llama_mem_plan_init_fit(t, 1000 * MIB);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_NO_MEMORY && r.cache_pre == t.cache_cur && r.reason.find("removed") != std::string::npos);
        // the start never takes the cache to 0 (not even by the extra shrink) nor below its floor: it is left as it is and nothing is grown
        t.cache_min = 0;
        t.cfg.cache_shrink_extra = 64 * MIB;                                                // the extra shrink would take 30 MiB to 0
        t.fixed = 8854 * MIB;                                                               // a room of 446 MiB: 30 MiB of slots next to the transit buffer
        r = llama_mem_plan_init_fit(t, 1000 * MIB);
        CHECK(llama_mem_plan_ok(r.verdict) && r.cache_pre == 30 * MIB);
        t.fixed = 8884 * MIB;                                                               // a room of 416 MiB: no slots
        r = llama_mem_plan_init_fit(t, 1000 * MIB);
        CHECK(!llama_mem_plan_ok(r.verdict) && r.cache_pre == t.cache_cur);
        t.fixed = 8854 * MIB;
        t.cache_min = 100 * MIB;
        r = llama_mem_plan_init_fit(t, 1000 * MIB);
        CHECK(r.verdict == LLAMA_MEM_PLAN_REFUSE_FLOOR && r.cache_pre == t.cache_cur);
        t.cache_min = 0;
        t.cfg.cache_shrink_extra = 0;
        // a room that holds the transit buffer and some slots: the cache goes to what fits on top of it
        t.fixed = 8000 * MIB;
        r = llama_mem_plan_init_fit(t, 1500 * MIB);
        CHECK(llama_mem_plan_ok(r.verdict) && r.cache_pre <= 884 * MIB && r.steady_estimate <= llama_mem_plan_limit(t));
    }

    // review round 6, 3: a library failure while the plan is undone is not a refusal of the plan
    {
        auto s = base();
        auto m = make_mock(s);
        m.compute_drift_after_cache = 500 * MIB;                                            // the check after the cache shrink refuses
        auto r = llama_mem_plan_ctx_grow(s, 4097);
        auto o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && o.refused_by_plan && o.rollback_run);                       // the rollback worked: a refusal of the plan (409)
        s = base();
        m = make_mock(s);
        m.compute_drift_after_cache = 500 * MIB;
        m.fail_cache_call = 1;                                                              // the restore of the cache fails
        r = llama_mem_plan_ctx_grow(s, 4097);
        o = llama_mem_plan_run_plan(s, r, m.ops());
        CHECK(o.status == -1 && o.rollback_run && o.rollback_status < 0 && !o.refused_by_plan);
    }

    // the same over-budget cache request twice does not rebuild the cache
    {
        auto s = base();
        s.cfg.cache_min_step = 64 * MIB;
        auto g = llama_mem_plan_cache_request(s, 9000 * MIB, 6000 * MIB);
        CHECK(g.clamped && g.granted == 6304 * MIB);                       // the first request is granted as far as it fits
        s.cache_cur = 6304 * MIB;                                          // installed
        g = llama_mem_plan_cache_request(s, 9000 * MIB, 6304 * MIB);
        CHECK(g.clamped && g.granted == 6304 * MIB);                       // the same request: the same size, the library answers "same"
        s.compute -= 3 * MIB;                                              // the numbers moved by a few MiB: 3 MiB more would fit
        g = llama_mem_plan_cache_request(s, 9000 * MIB, 6304 * MIB);
        CHECK(g.clamped && g.granted == 6304 * MIB);                       // below the step: not carried out
        s.compute -= 100 * MIB;                                            // a real change: carried out
        g = llama_mem_plan_cache_request(s, 9000 * MIB, 6304 * MIB);
        CHECK(g.clamped && g.granted == 6407 * MIB);
        // a request that fits is not subject to the step
        g = llama_mem_plan_cache_request(s, 6310 * MIB, 6304 * MIB);
        CHECK(!g.clamped && g.granted == 6310 * MIB);
    }

    // the idle path does not shrink the capacity when it cannot grow back by itself
    {
        auto s = base();
        s.ctx_cur = 16384;
        s.kv_tgt_cur = 4096 * MIB;
        s.cache_cur = 6000 * MIB;
        s.cfg.ctx_shrink = false;
        llama_mem_plan_idle idle;
        idle.idle_ms = idle.low_ms = idle.since_change_ms = 10000000;
        idle.used_peak = 100;
        auto r = llama_mem_plan_ctx_shrink_and_cache_regrow(s, idle);
        CHECK(r.new_ctx == 0);
        s.cfg.ctx_shrink = true;
        CHECK(llama_mem_plan_ctx_shrink_and_cache_regrow(s, idle).new_ctx == 6144);   // twice the 3000 cells in use, padded
    }

    // configurations the plan does not support are refused at start (a positive budget is never turned off silently); the server checks the upload stream and idle sleep
    // before loading and the devices after loading. No hardware here: the device arrangements are given as counts, as the server reads them from the loaded models
    {
        CHECK(llama_mem_plan_unsupported(false, false, 0, false) == nullptr);   // CPU only
        CHECK(llama_mem_plan_unsupported(false, false, 1, false) == nullptr);   // one GPU: supported
        const char * up = llama_mem_plan_unsupported(true, false, 1, false);
        CHECK(up != nullptr && strstr(up, "LLAMA_MOE_UPLOAD_STREAM") != nullptr);
        const char * sl = llama_mem_plan_unsupported(false, true, 1, false);
        CHECK(sl != nullptr && strstr(sl, "--sleep-idle-seconds") != nullptr);
        const char * mg = llama_mem_plan_unsupported(false, false, 2, false);
        CHECK(mg != nullptr && strstr(mg, "more than one GPU") != nullptr && strstr(mg, "--device-draft") != nullptr);
        CHECK(llama_mem_plan_unsupported(false, false, 3, false) == mg);
        const char * ts = llama_mem_plan_unsupported(false, false, 1, true);
        CHECK(ts != nullptr && strstr(ts, "tensor split") != nullptr && strstr(ts, "--split-mode layer or none") != nullptr);
        CHECK(llama_mem_plan_unsupported(false, false, 2, true) == ts);       // a split over two GPUs names the split
        CHECK(llama_mem_plan_unsupported(true, true, 2, true) == up);          // the first reason is reported
        CHECK(llama_mem_plan_unsupported(false, true, 2, false) == sl);
        for (const char * why : { up, sl, mg, ts }) {
            CHECK(strstr(why, "unset LLAMA_MEM_BUDGET_MIB") != nullptr);      // every refusal names the way out
        }
    }

    // the new fields at their defaults change nothing: the same numbers as without them (everything off = v0.4)
    {
        auto s = base();
        CHECK(!s.uma && s.host_budget == 0 && llama_mem_plan_host_total(s) == 0 && s.reclaimable == 0);
        CHECK(s.graph_est == 0 && s.graph_reserve == 0 && s.graph_seen == 0 && s.graph_credit == 0);
        CHECK(llama_mem_plan_graph_held(s) == 0 && llama_mem_plan_host_in_device_budget(s) == 0);
        CHECK(llama_mem_plan_limit(s) == (16384 - 256) * MIB);
        s.free_known = true;
        s.dev_free = 400 * MIB;
        CHECK(llama_mem_plan_limit(s) == llama_mem_plan_sat_sub(llama_mem_plan_steady(s) + 400 * MIB, 256 * MIB));
        CHECK(llama_mem_plan_tracked(s) == llama_mem_plan_steady(s));   // unaccounted is 0 here
        // the phase decision with the switch off decides nothing, and applying it changes nothing
        llama_mem_phase_in off;
        off.budget = 16384 * MIB; off.cache_on = true; off.graph_backend = true; off.measured_backend = true;
        const auto d = llama_mem_phase_decide(off);
        CHECK(!d.disable_graphs && !d.graphs_off && d.graph_est == 0 && d.reserve == 0 && d.credit == 0);
        auto s2 = base();
        llama_mem_plan_phase_apply(s2, d);
        CHECK(s2.cache_pref == base().cache_pref && s2.cache_ceiling == base().cache_ceiling && s2.graph_credit == 0);
        CHECK(llama_mem_plan_cache_credit_grow(s2).verdict == LLAMA_MEM_PLAN_SAME);
        // no budget: nothing either
        llama_mem_phase_in nb = off;
        nb.enabled = true; nb.budget = 0;
        CHECK(!llama_mem_phase_decide(nb).disable_graphs);
    }

    // the capability descriptor from fake devices: the type decides discrete or unified, never a name
    {
        ggml_backend_dev_caps c = {};
        c.host_buffer = true; c.async = true; c.events = true;
        const llama_mem_caps gpu = llama_mem_caps_make(GGML_BACKEND_DEVICE_TYPE_GPU, 16368 * MIB, 15000 * MIB, c, "ROCm");
        CHECK(gpu.kind == LLAMA_MEM_KIND_DISCRETE && !gpu.unified() && gpu.planned() && gpu.mem_known);
        CHECK(gpu.total == 16368 * MIB && gpu.free == 15000 * MIB && gpu.host_buffer && gpu.async && gpu.events && !gpu.buffer_from_host_ptr);
        CHECK(gpu.graph_backend() && gpu.measured_graph_backend());
        ggml_backend_dev_caps c2 = {};
        c2.buffer_from_host_ptr = true;
        const llama_mem_caps igpu = llama_mem_caps_make(GGML_BACKEND_DEVICE_TYPE_IGPU, 14000 * MIB, 9000 * MIB, c2, "Vulkan");
        CHECK(igpu.kind == LLAMA_MEM_KIND_UNIFIED && igpu.unified() && igpu.planned() && !igpu.host_buffer && igpu.buffer_from_host_ptr);
        CHECK(!igpu.graph_backend() && !igpu.measured_graph_backend());
        // an integrated AMD GPU with HIP captures graphs but the saving was not measured on it
        const llama_mem_caps apu = llama_mem_caps_make(GGML_BACKEND_DEVICE_TYPE_IGPU, 14000 * MIB, 9000 * MIB, c2, "ROCm");
        CHECK(apu.graph_backend() && !apu.measured_graph_backend());
        const llama_mem_caps nv = llama_mem_caps_make(GGML_BACKEND_DEVICE_TYPE_GPU, 24000 * MIB, 20000 * MIB, c, "CUDA");
        CHECK(nv.graph_backend() && !nv.measured_graph_backend());
        const llama_mem_caps cpu = llama_mem_caps_make(GGML_BACKEND_DEVICE_TYPE_CPU, 0, 0, c2, "CPU");
        CHECK(cpu.kind == LLAMA_MEM_KIND_NONE && !cpu.planned() && !cpu.mem_known);
        CHECK(llama_mem_caps_make(GGML_BACKEND_DEVICE_TYPE_META, 1, 1, c2, "META").kind == LLAMA_MEM_KIND_NONE);
        // a free figure above the total (a driver that rounds) is cut at the total; a null backend name is an empty one
        const llama_mem_caps odd = llama_mem_caps_make(GGML_BACKEND_DEVICE_TYPE_GPU, 1000 * MIB, 1100 * MIB, c2, nullptr);
        CHECK(odd.free == 1000 * MIB && odd.backend.empty());
        CHECK(llama_mem_caps_query(nullptr).kind == LLAMA_MEM_KIND_NONE);
    }

    // the host domain of a discrete GPU: a budget of its own, the device plan is not touched
    {
        auto s = base();
        s.host_budget = 10000 * MIB;
        llama_mem_plan_host_set(s, LLAMA_MEM_HOST_EXPERT_TIER, 6000 * MIB);
        llama_mem_plan_host_set(s, LLAMA_MEM_HOST_KV, 2000 * MIB);
        llama_mem_plan_host_set(s, 99, 1);   // not a consumer: ignored
        CHECK(llama_mem_plan_host_total(s) == 8000 * MIB);
        CHECK(llama_mem_plan_limit(s) == (16384 - 256) * MIB && llama_mem_plan_steady(s) == base().cache_cur + (8000 + 800 + 1024) * MIB);
        CHECK(llama_mem_plan_host_in_device_budget(s) == 0);
        const auto g = llama_mem_plan_host_request(s, LLAMA_MEM_HOST_STAGING, 4000 * MIB);
        CHECK(g.clamped && g.granted == 2000 * MIB && g.reason.find("host budget") != std::string::npos);
        CHECK(!llama_mem_plan_host_request(s, LLAMA_MEM_HOST_STAGING, 2000 * MIB).clamped);
        // a consumer that grows counts what it has already as its own: the tier may go from 6000 to 8000 but not to 9000
        CHECK(llama_mem_plan_host_request(s, LLAMA_MEM_HOST_EXPERT_TIER, 8000 * MIB).granted == 8000 * MIB);
        CHECK(llama_mem_plan_host_request(s, LLAMA_MEM_HOST_EXPERT_TIER, 9000 * MIB).granted == 8000 * MIB);
        // without a host budget there is no limit on a discrete GPU
        s.host_budget = 0;
        CHECK(llama_mem_plan_host_request(s, LLAMA_MEM_HOST_STAGING, 500000 * MIB).granted == 500000 * MIB);
        // the cache grants are those of the device alone, whatever the host holds
        auto s0 = base();
        CHECK(llama_mem_plan_cache_request(s, 7000 * MIB, s.cache_cur).granted == llama_mem_plan_cache_request(s0, 7000 * MIB, s0.cache_cur).granted);
    }

    // one physical pool: the device and the host reservations are counted against one budget, once
    {
        auto s = base();
        s.uma = true;
        llama_mem_plan_host_set(s, LLAMA_MEM_HOST_EXPERT_TIER, 100 * MIB);
        llama_mem_plan_host_set(s, LLAMA_MEM_HOST_KV, 50 * MIB);
        CHECK(llama_mem_plan_host_in_device_budget(s) == 150 * MIB);
        CHECK(llama_mem_plan_limit(s) == (16384 - 256 - 150) * MIB);
        // steady is the device part: 8000 + 800 + 6000 + 1024 = 15824; the headroom is 15978 - 15824 = 154 MiB, the host consumers share it
        CHECK(llama_mem_plan_steady(s) == 15824 * MIB);
        CHECK(llama_mem_plan_host_room(s, LLAMA_MEM_HOST_STAGING) == 154 * MIB);
        CHECK(llama_mem_plan_host_room(s, LLAMA_MEM_HOST_KV) == 50 * MIB + 154 * MIB);   // its own bytes first
        const auto g = llama_mem_plan_host_request(s, LLAMA_MEM_HOST_STAGING, 1000 * MIB);
        CHECK(g.clamped && g.granted == 154 * MIB && g.reason.find("share") != std::string::npos);
        // a host budget is a second ceiling on top
        s.host_budget = 200 * MIB;
        CHECK(llama_mem_plan_host_room(s, LLAMA_MEM_HOST_STAGING) == 50 * MIB);
        s.host_budget = 0;
        // what the host holds takes room from the cache: the same request is granted less than on a discrete GPU
        auto d = base();
        llama_mem_plan_host_set(d, LLAMA_MEM_HOST_EXPERT_TIER, 100 * MIB);
        d.cache_cur = 1000 * MIB; s.cache_cur = 1000 * MIB;
        const uint64_t grant_d = llama_mem_plan_cache_request(d, 12000 * MIB, 1000 * MIB).granted;
        llama_mem_plan_state u = d;
        u.uma = true;
        const uint64_t grant_u = llama_mem_plan_cache_request(u, 12000 * MIB, 1000 * MIB).granted;
        CHECK(grant_u + 100 * MIB == grant_d || grant_u + 101 * MIB == grant_d || grant_u + 100 * MIB == grant_d + 1 * MIB);   // whole MiB: the host's 100 MiB come off
        CHECK(grant_u < grant_d);
        // no double count: what the devices report in use is device buffers + host buffers + the rest, and the plan adds up to exactly that
        auto m = base();
        m.uma = true;
        llama_mem_plan_host_set(m, LLAMA_MEM_HOST_EXPERT_TIER, 700 * MIB);
        const uint64_t dev_used = 17000 * MIB;   // total - free as the device reports it
        m.unaccounted = llama_mem_plan_unaccounted(dev_used, llama_mem_plan_tracked(m));
        CHECK(m.unaccounted == dev_used - (15824 + 700) * MIB);
        CHECK(llama_mem_plan_steady(m) + llama_mem_plan_host_total(m) == dev_used);
        auto disc = m;
        disc.uma = false;
        disc.unaccounted = llama_mem_plan_unaccounted(dev_used, llama_mem_plan_tracked(disc));
        CHECK(llama_mem_plan_steady(disc) == dev_used);                                  // the host buffers are not in what the device reports
        // refusal paths are those of v0.4: the same verdicts with the new fields set
        auto e = base();
        auto r0 = llama_mem_plan_ctx_grow(e, 4097);
        e.uma = true; e.host_budget = 1 * MIB; e.graph_est = 1900 * MIB;   // fields that do not change the numbers while nothing is reserved
        auto r1 = llama_mem_plan_ctx_grow(e, 4097);
        CHECK(r0.verdict == r1.verdict && r0.new_ctx == r1.new_ctx && r0.cache_pre == r1.cache_pre);
        auto fl = base();
        fl.cache_min = 6000 * MIB;
        CHECK(llama_mem_plan_ctx_grow(fl, 4097).verdict == LLAMA_MEM_PLAN_REFUSE_FLOOR);
        fl.fixed = 20000 * MIB;
        CHECK(llama_mem_plan_ctx_grow(fl, 4097).verdict == LLAMA_MEM_PLAN_REFUSE_NO_MEMORY);
    }

    // the reserve for captured graphs: held while they are on, released as they show up in the untracked memory
    {
        auto s = base();
        const uint64_t room0 = llama_mem_plan_max_cache_steady(s, s.ctx_cur);
        s.graph_reserve = 1900 * MIB;
        CHECK(llama_mem_plan_graph_held(s) == 1900 * MIB);
        CHECK(llama_mem_plan_limit(s) == (16384 - 256 - 1900) * MIB);
        CHECK(llama_mem_plan_max_cache_steady(s, s.ctx_cur) + 1900 * MIB == room0 || llama_mem_plan_max_cache_steady(s, s.ctx_cur) + 1900 * MIB == room0 - 0);
        // the growth of the untracked memory is not proof of captured graphs (another process on the device is in it): without a report of the backend nothing is released
        s.graph_seen = 1000 * MIB;
        CHECK(llama_mem_plan_graph_held(s) == 1900 * MIB && llama_mem_plan_limit(s) == (16384 - 256 - 1900) * MIB);
        s.graph_captured = 5000 * MIB;   // reported by the backend (or declared by the operator): the growth is theirs
        s.graph_seen = 700 * MIB;
        CHECK(llama_mem_plan_graph_held(s) == 1200 * MIB);
        s.graph_captured = 300 * MIB;    // only 300 MiB of the 700 are captured graphs
        CHECK(llama_mem_plan_graph_held(s) == 1600 * MIB);
        s.graph_captured = 5000 * MIB;
        s.graph_seen = 5000 * MIB;
        CHECK(llama_mem_plan_graph_held(s) == 0 && llama_mem_plan_limit(s) == (16384 - 256) * MIB);
        // the reserve also lowers the limit that comes from the free memory of the devices
        auto f = base();
        f.free_known = true; f.dev_free = 3000 * MIB;
        const uint64_t lim0 = llama_mem_plan_limit(f);
        f.graph_reserve = 1000 * MIB;
        CHECK(llama_mem_plan_limit(f) + 1000 * MIB == lim0);
        // a growth of the context that fits without the reserve is held back with it: the cache goes down by the same amount
        auto g = base();
        const auto a = llama_mem_plan_ctx_grow(g, 4097);
        g.graph_reserve = 1900 * MIB;
        const auto b = llama_mem_plan_ctx_grow(g, 4097);
        CHECK(a.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK && b.verdict == LLAMA_MEM_PLAN_GO_AFTER_CACHE_SHRINK && b.cache_pre + 1900 * MIB == a.cache_pre);
    }

    // the decision of the plan: when the graphs go off, what is credited to the cache, who is respected
    {
        llama_mem_phase_in in;
        in.enabled = true; in.budget = 14336 * MIB; in.cache_on = true; in.graph_backend = true; in.measured_backend = true;
        // a discrete AMD GPU with HIP, nothing set: the plan turns them off and credits the measured estimate
        auto d = llama_mem_phase_decide(in);
        CHECK(d.disable_graphs && d.graphs_off && d.graph_est == 1900 * MIB && d.credit == 1900 * MIB && d.reserve == 0);
        // an operator that already set GGML_CUDA_DISABLE_GRAPHS: respected (nothing is set again), and no credit: the budget was sized with that in view
        in.user_graphs_off = true;
        d = llama_mem_phase_decide(in);
        CHECK(!d.disable_graphs && d.graphs_off && d.credit == 0 && d.reserve == 0);
        // unless the operator gives the estimate
        in.graph_est_cfg = 1000 * MIB;
        d = llama_mem_phase_decide(in);
        CHECK(!d.disable_graphs && d.graphs_off && d.credit == 1000 * MIB && d.graph_est == 1000 * MIB);
        in.user_graphs_off = false;
        // the estimate set by the operator replaces the measured one
        d = llama_mem_phase_decide(in);
        CHECK(d.disable_graphs && d.credit == 1000 * MIB);
        in.graph_est_cfg = 0;
        // graphs wanted on: kept, and the memory is held for them (the measured estimate, on the device it was measured on)
        in.mode = LLAMA_MEM_GRAPHS_ON;
        d = llama_mem_phase_decide(in);
        CHECK(!d.disable_graphs && !d.graphs_off && d.credit == 0 && d.reserve == 1900 * MIB);
        // forced off
        in.mode = LLAMA_MEM_GRAPHS_OFF;
        d = llama_mem_phase_decide(in);
        CHECK(d.disable_graphs && d.credit == 1900 * MIB);
        // no expert cache: the graphs go off but there is nothing to credit
        in.mode = LLAMA_MEM_GRAPHS_AUTO; in.cache_on = false;
        d = llama_mem_phase_decide(in);
        CHECK(d.disable_graphs && d.credit == 0);
        in.cache_on = true;
        // CUDA (not measured): the graphs stay, no estimate, nothing held, nothing credited: v0.4
        in.measured_backend = false;
        d = llama_mem_phase_decide(in);
        CHECK(!d.disable_graphs && !d.graphs_off && d.graph_est == 0 && d.reserve == 0 && d.credit == 0);
        // CUDA with an estimate from the operator: held; forced off there needs an estimate to credit anything
        in.graph_est_cfg = 800 * MIB;
        d = llama_mem_phase_decide(in);
        CHECK(!d.disable_graphs && d.reserve == 800 * MIB);
        in.mode = LLAMA_MEM_GRAPHS_OFF;
        d = llama_mem_phase_decide(in);
        CHECK(d.disable_graphs && d.credit == 800 * MIB);
        in.graph_est_cfg = 0;
        d = llama_mem_phase_decide(in);
        CHECK(d.disable_graphs && d.credit == 0);
        // devices without graphs (Vulkan, CPU): nothing to recover
        in.mode = LLAMA_MEM_GRAPHS_AUTO; in.graph_backend = false;
        d = llama_mem_phase_decide(in);
        CHECK(!d.disable_graphs && !d.graphs_off && d.credit == 0 && d.reserve == 0);
        CHECK(llama_mem_graph_mode_parse(nullptr) == LLAMA_MEM_GRAPHS_AUTO && llama_mem_graph_mode_parse("") == LLAMA_MEM_GRAPHS_AUTO && llama_mem_graph_mode_parse("auto") == LLAMA_MEM_GRAPHS_AUTO);
        CHECK(llama_mem_graph_mode_parse("on") == LLAMA_MEM_GRAPHS_ON && llama_mem_graph_mode_parse("1") == LLAMA_MEM_GRAPHS_ON);
        CHECK(llama_mem_graph_mode_parse("off") == LLAMA_MEM_GRAPHS_OFF && llama_mem_graph_mode_parse("0") == LLAMA_MEM_GRAPHS_OFF);
        CHECK(llama_mem_graph_mode_parse("junk") == LLAMA_MEM_GRAPHS_AUTO);
    }

    // the credit becomes capacity: the cache really grows, through the same transaction as every other step, and the plan's numbers (requested, reserved, observed) stay apart
    {
        auto s = base();
        s.cache_cur = 2000 * MIB; s.cache_pref = 2000 * MIB; s.cache_ceiling = 2000 * MIB;
        llama_mem_phase_in in;
        in.enabled = true; in.budget = s.budget; in.cache_on = true; in.graph_backend = true; in.measured_backend = true;
        const auto d = llama_mem_phase_decide(in);
        llama_mem_plan_phase_apply(s, d);
        CHECK(s.graph_est == 1900 * MIB && s.graph_reserve == 0 && s.graph_credit == 1900 * MIB);   // requested, reserved (none: the graphs are off), credited
        CHECK(s.cache_pref == 3900 * MIB && s.cache_ceiling == 3900 * MIB);
        const auto r = llama_mem_plan_cache_credit_grow(s);
        CHECK(r.verdict == LLAMA_MEM_PLAN_GO && r.cache_pre == 2000 * MIB && r.cache_post == 3900 * MIB && r.post_step() && !r.pre_step(s) && !r.ctx_step(s));
        CHECK(r.peak_estimate <= llama_mem_plan_limit(s));
        auto m = make_mock(s);
        auto ops = m.ops();
        auto st = s;
        const auto run = llama_mem_plan_run_plan(st, r, ops);
        CHECK(run.changed && run.post_run && run.post_status == 1 && st.cache_cur == 3900 * MIB && st.generation == s.generation + 1);
        CHECK(m.log.size() == 1 && m.log[0] == "cache:3900");
        CHECK(llama_mem_plan_steady(st) <= llama_mem_plan_limit(st));
        // a credit that does not fit next to what is in use is held, not granted
        auto t = s;
        t.fixed = 13000 * MIB;
        const auto rt = llama_mem_plan_cache_credit_grow(t);
        CHECK(rt.verdict == LLAMA_MEM_PLAN_HOLD && rt.cache_post == t.cache_cur);
        // an explicit ceiling (--moe-cache-max-mib) is never raised by the credit: the cache is given what fits below it
        auto ex = base();
        ex.cache_cur = 2000 * MIB; ex.cache_pref = 2000 * MIB; ex.cache_ceiling = 2600 * MIB;
        llama_mem_plan_phase_apply(ex, d, true);
        CHECK(ex.cache_pref == 3900 * MIB && ex.cache_ceiling == 2600 * MIB && llama_mem_plan_cache_credit_grow(ex).cache_post == 2600 * MIB);
        // a ceiling below the preference caps it
        auto c = s;
        c.cache_ceiling = 3000 * MIB;
        CHECK(llama_mem_plan_cache_credit_grow(c).cache_post == 3000 * MIB);
        // the free memory of the device caps it too
        auto fr = s;
        fr.free_known = true; fr.dev_free = 500 * MIB;
        const auto rf = llama_mem_plan_cache_credit_grow(fr);
        CHECK(rf.verdict == LLAMA_MEM_PLAN_GO && rf.cache_post <= 2500 * MIB);
        // once the cache holds the credit there is nothing more to do
        CHECK(llama_mem_plan_cache_credit_grow(st).verdict == LLAMA_MEM_PLAN_SAME);
        // the cache that does not take what it is given lowers the preference to what it holds (the existing rule): nothing is asked again
        auto cap = make_mock(s);
        cap.cache_cap = 2300 * MIB;
        auto st2 = s;
        const auto run2 = llama_mem_plan_run_plan(st2, r, cap.ops());
        CHECK(run2.saturated && st2.cache_pref == st2.cache_cur);
    }

    // the consumers: the host expert tier (stream A) and the KV on the host tier (stream C), with fake byte counts
    {
        // the host tier is a host reservation; a discrete GPU's device plan does not change, one physical pool pays for it
        auto d = base();
        llama_mem_plan_host_tier_set(d, 3000 * MIB);
        CHECK(d.host_res[LLAMA_MEM_HOST_EXPERT_TIER] == 3000 * MIB && llama_mem_plan_host_total(d) == 3000 * MIB);
        CHECK(llama_mem_plan_limit(d) == llama_mem_plan_limit(base()));
        auto u = d;
        u.uma = true;
        CHECK(llama_mem_plan_limit(u) + 3000 * MIB == llama_mem_plan_limit(base()));
        llama_mem_plan_host_tier_set(d, 0);
        CHECK(llama_mem_plan_host_total(d) == 0);

        // the KV of 1024 MiB on the device, and the same KV after all its layers went to the host tier: the device bytes it had are free, but a restore needs them again
        auto dev = base();
        dev.cache_cur = 2000 * MIB; dev.cache_pref = 2000 * MIB; dev.cache_ceiling = 9000 * MIB;
        auto host = dev;
        host.kv_tgt_cur = 0;
        llama_mem_plan_kv_tiers_set(host, 1024 * MIB, 0, 1024 * MIB);
        CHECK(host.kv_tgt_host == 1024 * MIB && host.kv_restore == 1024 * MIB && host.host_res[LLAMA_MEM_HOST_KV] == 1024 * MIB);
        CHECK(llama_mem_plan_steady(host) + 1024 * MIB == llama_mem_plan_steady(dev));      // the device really has them free
        CHECK(llama_mem_plan_limit(host) + 1024 * MIB == llama_mem_plan_limit(dev));        // and the plan keeps them reserved
        // so nothing can take them: the same headroom, the same grants
        CHECK(llama_mem_plan_limit(host) - llama_mem_plan_steady(host) == llama_mem_plan_limit(dev) - llama_mem_plan_steady(dev));
        CHECK(llama_mem_plan_cache_request(host, 9000 * MIB, host.cache_cur).granted == llama_mem_plan_cache_request(dev, 9000 * MIB, dev.cache_cur).granted);
        CHECK(llama_mem_plan_max_cache_steady(host, host.ctx_cur) == llama_mem_plan_max_cache_steady(dev, dev.ctx_cur));
        // without the reserve the freed bytes would be granted to the cache (what the reserve prevents)
        auto bad = host;
        bad.kv_restore = 0;
        CHECK(llama_mem_plan_cache_request(bad, 9000 * MIB, bad.cache_cur).granted >= llama_mem_plan_cache_request(dev, 9000 * MIB, dev.cache_cur).granted + 1000 * MIB);
        // the cache that the idle path gives back, and the cache that a capacity growth leaves, are the same as with the KV on the device
        llama_mem_plan_idle idle;
        idle.idle_ms = 120000; idle.low_ms = 120000; idle.since_change_ms = 120000; idle.used_peak = 100;
        auto sh = dev; sh.cache_pref = 8000 * MIB; sh.cfg.shrink_dwell_ms = 1000;
        auto sh2 = host; sh2.cache_pref = 8000 * MIB; sh2.cfg.shrink_dwell_ms = 1000;
        const auto ra = llama_mem_plan_ctx_shrink_and_cache_regrow(sh, idle);
        const auto rb = llama_mem_plan_ctx_shrink_and_cache_regrow(sh2, idle);
        CHECK(ra.verdict == rb.verdict && ra.new_ctx == rb.new_ctx && ra.cache_post == rb.cache_post);
        // a capacity growth restores the layers first and builds the new module next to them: the module is anchored at the whole KV
        CHECK(llama_mem_plan_kv(host, 8192) == llama_mem_plan_kv(dev, 8192));
        CHECK(llama_mem_plan_kv(host, host.ctx_cur) + 1024 * MIB == llama_mem_plan_kv(dev, dev.ctx_cur));   // at the capacity it has, only what is on the device
        const auto ga = llama_mem_plan_ctx_grow(dev, 4097);
        const auto gb = llama_mem_plan_ctx_grow(host, 4097);
        CHECK(ga.verdict == gb.verdict && ga.new_ctx == gb.new_ctx && ga.cache_pre == gb.cache_pre);
        // a draft context's KV on the host is counted too
        auto both = host;
        llama_mem_plan_kv_tiers_set(both, 1024 * MIB, 64 * MIB, 1088 * MIB);
        CHECK(both.host_res[LLAMA_MEM_HOST_KV] == 1088 * MIB && both.kv_dft_host == 64 * MIB);
        // back on the device: the reserve is gone and the numbers are those of before
        auto back = dev;
        llama_mem_plan_kv_tiers_set(back, 0, 0, 0);
        CHECK(llama_mem_plan_limit(back) == llama_mem_plan_limit(dev) && llama_mem_plan_host_total(back) == 0);
        // one physical pool: the host copy pays too, and the restore reserve is on top (a restore holds the host copy and the new device buffers together)
        auto uh = host;
        uh.uma = true;
        CHECK(llama_mem_plan_limit(uh) + 2048 * MIB == llama_mem_plan_limit(dev));
        // the host room that is left for another consumer on a unified pool is the same device headroom, less what the host KV already holds
        CHECK(llama_mem_plan_host_room(uh, LLAMA_MEM_HOST_STAGING) == llama_mem_plan_sat_sub(llama_mem_plan_limit(uh), llama_mem_plan_steady(uh)));
    }

    // review findings (stream B fix round)
    {
        // a relocated KV cache drops the scheduler: the compute buffers read 0, and the growth of the cache must not spend the scratch that the restore reserves again
        auto dev = base();
        dev.cache_cur = 2000 * MIB; dev.cache_pref = 2000 * MIB; dev.cache_ceiling = 9000 * MIB;
        dev.compute_ref = dev.compute;
        auto host = dev;
        host.kv_tgt_cur = 0;
        host.compute = 0;   // the scheduler is gone
        llama_mem_plan_kv_tiers_set(host, 1024 * MIB, 0, 1024 * MIB);
        CHECK(llama_mem_plan_resume_reserve(host) == 800 * MIB && llama_mem_plan_resume_reserve(dev) == 0);
        CHECK(llama_mem_plan_limit(host) + 1024 * MIB + 800 * MIB == llama_mem_plan_limit(dev));   // the freed KV and the freed scratch are both held
        // so the headroom is what it is with everything on the device
        CHECK(llama_mem_plan_limit(host) - llama_mem_plan_steady(host) == llama_mem_plan_limit(dev) - llama_mem_plan_steady(dev));
        CHECK(llama_mem_plan_cache_request(host, 9000 * MIB, host.cache_cur).granted == llama_mem_plan_cache_request(dev, 9000 * MIB, dev.cache_cur).granted);
        CHECK(llama_mem_plan_max_cache_steady(host, host.ctx_cur) == llama_mem_plan_max_cache_steady(dev, dev.ctx_cur));
        // only the target is relocated and the draft keeps its scheduler (sharing off): the next reading is the draft's figure, the reference is not lowered by it
        {
            auto p = host;
            llama_mem_plan_compute_seen(p, 200 * MIB);
            CHECK(p.compute_ref == 800 * MIB);
            p.compute = 200 * MIB;
            CHECK(llama_mem_plan_resume_reserve(p) == 600 * MIB);
            llama_mem_plan_compute_seen(p, 1000 * MIB);    // it can grow while the KV is on the host
            CHECK(p.compute_ref == 1000 * MIB);
            // with the KV on the device the reading is the reference, as before
            auto q = dev;
            llama_mem_plan_compute_seen(q, 300 * MIB);
            CHECK(q.compute_ref == 300 * MIB);
            llama_mem_plan_compute_seen(q, 0);
            CHECK(q.compute_ref == 300 * MIB);
        }
        // a restore size that the KV cache could not say (SIZE_MAX) leaves nothing: it does not wrap around into a small reserve
        {
            auto w = host;
            llama_mem_plan_kv_tiers_set(w, 1024 * MIB, 64 * MIB, UINT64_MAX);
            CHECK(llama_mem_plan_limit(w) == 0);
        }
        // the KV is back on the device but the reservation of the scheduler failed (reserve_pending, nothing on the host): the scratch stays held until one succeeds
        {
            auto r = host;
            llama_mem_plan_kv_tiers_set(r, 0, 0, 0);
            r.kv_tgt_cur = 1024 * MIB;
            CHECK(llama_mem_plan_resume_reserve(r) == 0);
            r.reserve_pending = true;
            CHECK(llama_mem_plan_resume_reserve(r) == 800 * MIB);
            CHECK(llama_mem_plan_limit(r) + 800 * MIB == llama_mem_plan_limit(dev));
            llama_mem_plan_compute_seen(r, 200 * MIB);      // a smaller reading does not become the reference
            CHECK(r.compute_ref == 800 * MIB);
            r.reserve_pending = false;                      // the reservation succeeded
            r.compute = 800 * MIB;
            CHECK(llama_mem_plan_resume_reserve(r) == 0);
        }
        // the KV is back on the device and the scheduler with it: nothing is reserved
        auto back = host;
        llama_mem_plan_kv_tiers_set(back, 0, 0, 0);
        CHECK(llama_mem_plan_resume_reserve(back) == 0);
    }
    {
        // one physical pool: an expert tier of 2000 MiB that was hardly written is in the budget in full, and only its written pages are in what the device reports in use
        auto u = base();
        u.uma = true;
        llama_mem_plan_host_set(u, LLAMA_MEM_HOST_EXPERT_TIER, 2000 * MIB, 100 * MIB);
        CHECK(llama_mem_plan_host_total(u) == 2000 * MIB && llama_mem_plan_host_in_device_budget(u) == 2000 * MIB);
        CHECK(llama_mem_plan_host_in_reading(u) == 100 * MIB);
        CHECK(llama_mem_plan_limit(u) + 2000 * MIB == llama_mem_plan_limit(base()));
        // 1000 MiB of the device memory is not tracked by the library (another process): the reading shows it next to the 100 written MiB of the tier
        const uint64_t tracked_no_host = llama_mem_plan_tracked(base());
        const uint64_t dev_used = tracked_no_host + 100 * MIB + 1000 * MIB;
        CHECK(llama_mem_plan_unaccounted(dev_used, llama_mem_plan_tracked(u)) == 1000 * MIB);   // taking the whole tier out of the reading would hide 1900 MiB of it
        // a backend that does not say that its reading includes host allocations (no backend does yet): nothing is taken out of the reading, the tier is charged in full to the budget
        {
            auto k = u;
            llama_mem_plan_host_reading_known(k, false);
            CHECK(llama_mem_plan_host_in_reading(k) == 0 && llama_mem_plan_tracked(k) == tracked_no_host);
            CHECK(llama_mem_plan_limit(k) + 2000 * MIB == llama_mem_plan_limit(base()));
            CHECK(llama_mem_plan_unaccounted(dev_used, llama_mem_plan_tracked(k)) == 1100 * MIB);   // the written pages stay in the untracked memory: counted twice at worst, never hidden
            llama_mem_plan_host_reading_known(k, true);
            CHECK(llama_mem_plan_host_in_reading(k) == 0);   // it does not bring back what was dropped: the caller reports again
        }
        // a consumer that does not say what is written is taken as written in full (the KV copy on the host is)
        llama_mem_plan_host_set(u, LLAMA_MEM_HOST_KV, 500 * MIB);
        CHECK(llama_mem_plan_host_in_reading(u) == 600 * MIB);
        // a discrete GPU reads none of it
        auto d = u;
        d.uma = false;
        CHECK(llama_mem_plan_host_in_reading(d) == 0 && llama_mem_plan_tracked(d) == tracked_no_host);
    }
    {
        // the host ceiling is enforced where the host memory is allocated: the ledger of the consumers
#ifdef _WIN32
        _putenv_s("LLAMA_MEM_HOST_BUDGET_MIB", "512");
#else
        setenv("LLAMA_MEM_HOST_BUDGET_MIB", "512", 1);
#endif
        CHECK(llama_mem_host::budget_bytes() == 512 * MIB);
        int a = 0, b = 0;
        CHECK(llama_mem_host::room_for(&a) == 512 * MIB);
        llama_mem_host::set(&a, LLAMA_MEM_HOST_OWNER_EXPERT_TIER, 300 * MIB);
        CHECK(llama_mem_host::room_for(&b) == 212 * MIB);       // the KV cache sees what the tier holds
        CHECK(llama_mem_host::room_for(&a) == 512 * MIB);       // the tier does not count itself
        llama_mem_host::set(&b, LLAMA_MEM_HOST_OWNER_KV, 200 * MIB);
        CHECK(llama_mem_host::room_for(&a) == 312 * MIB && llama_mem_host::room_for(nullptr) == 12 * MIB);
        // a 1 GiB tier asked for under a 512 MiB budget is granted what the budget leaves (the tier allocates that, not 1 GiB), and the grant is in the ledger at once
        int c = 0, d = 0;
        CHECK(llama_mem_host::reserve_upto(&c, LLAMA_MEM_HOST_OWNER_EXPERT_TIER, 1024 * MIB) == 12 * MIB);
        CHECK(!llama_mem_host::try_reserve(&d, LLAMA_MEM_HOST_OWNER_KV, 1 * MIB) && llama_mem_host::total_except(&d) == 512 * MIB);   // nothing left: refused, nothing changed
        CHECK(llama_mem_host::try_reserve(&b, LLAMA_MEM_HOST_OWNER_KV, 200 * MIB));   // its own entry is replaced, not added
        llama_mem_host::set(&c, LLAMA_MEM_HOST_OWNER_EXPERT_TIER, 0);
        llama_mem_host::set(&b, LLAMA_MEM_HOST_OWNER_KV, 0);
        llama_mem_host::set(&a, LLAMA_MEM_HOST_OWNER_EXPERT_TIER, 0);
        CHECK(llama_mem_host::reserve_upto(&c, LLAMA_MEM_HOST_OWNER_EXPERT_TIER, 1024 * MIB) == 512 * MIB);
        llama_mem_host::set(&c, LLAMA_MEM_HOST_OWNER_EXPERT_TIER, 0);
        // two owners that each want 384 MiB of 512 at the same time: exactly one gets it (the check and the entry are one step)
        for (int it = 0; it < 300; it++) {
            std::atomic<bool> go(false);
            std::atomic<int> won(0);
            int x = 0, y = 0;
            std::thread tx([&]() { while (!go.load()) {} if (llama_mem_host::try_reserve(&x, LLAMA_MEM_HOST_OWNER_KV, 384 * MIB)) { won++; } });
            std::thread ty([&]() { while (!go.load()) {} if (llama_mem_host::try_reserve(&y, LLAMA_MEM_HOST_OWNER_KV, 384 * MIB)) { won++; } });
            go.store(true);
            tx.join();
            ty.join();
            CHECK(won.load() == 1 && llama_mem_host::total_except(nullptr) == 384 * MIB);
            llama_mem_host::set(&x, LLAMA_MEM_HOST_OWNER_KV, 0);
            llama_mem_host::set(&y, LLAMA_MEM_HOST_OWNER_KV, 0);
        }
        CHECK(llama_mem_host::total_except(nullptr) == 0);
        // the tier registers what it allocates and gives it back when it is freed
        {
            llama_moe_host_tier t(1024 * 1024);
            CHECK(t.ok() && llama_mem_host::total_except(nullptr) == t.capacity());
            CHECK(llama_mem_host::room_for(nullptr) == 512 * MIB - t.capacity());
        }
        CHECK(llama_mem_host::total_except(nullptr) == 0);
        // the charge of an owner is given back after the memory it counts is freed: the member that holds the charge is declared first, so it is destroyed last
        {
            struct probe { bool * held_at_free; ~probe() { *held_at_free = llama_mem_host::total_kind(LLAMA_MEM_HOST_OWNER_KV) > 0; } };
            struct holder {
                llama_mem_host::charge c;
                probe p;
                explicit holder(bool * f) : c(this), p{ f } {}
            };
            bool held_at_free = false;
            {
                holder hd(&held_at_free);
                llama_mem_host::set(&hd, LLAMA_MEM_HOST_OWNER_KV, 64 * MIB);
                CHECK(llama_mem_host::total_kind(LLAMA_MEM_HOST_OWNER_KV) == 64 * MIB && llama_mem_host::total_kind(LLAMA_MEM_HOST_OWNER_EXPERT_TIER) == 0);
            }
            CHECK(held_at_free && llama_mem_host::total_kind(LLAMA_MEM_HOST_OWNER_KV) == 0);
        }
        // no budget: no ceiling
#ifdef _WIN32
        _putenv_s("LLAMA_MEM_HOST_BUDGET_MIB", "");
#else
        unsetenv("LLAMA_MEM_HOST_BUDGET_MIB");
#endif
        CHECK(llama_mem_host::budget_bytes() == 0 && llama_mem_host::room_for(&a) == UINT64_MAX);
    }

    // texts
    for (int v = 0; v <= (int) LLAMA_MEM_PLAN_REFUSE_SIZE; v++) {
        CHECK(llama_mem_plan_verdict_text((llama_mem_plan_verdict) v)[0] != '?');
    }

    if (n_failed != 0) {
        fprintf(stderr, "%d checks failed\n", n_failed);
        return 1;
    }
    printf("test-mem-plan: all checks passed\n");
    return 0;
}
