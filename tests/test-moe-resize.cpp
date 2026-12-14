// the decision and the release-then-build driver of llama_moe_cache_resize, without a device
// (the allocation itself is exercised by loading a model with --moe-cache-mib and resizing it, see llama_context::moe_cache_resize)

#include "llama-moe-resize.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

static int n_failed = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
        n_failed++; \
    } \
} while (0)

// the sizes of the fixtures are multiples of 64 KiB, so that the largest one (9216 units, 576 MiB) is representable in a 32-bit size_t
static const size_t UNIT = 64*1024;

// a model of the device: the invariant of the release-then-build order is that the old and the new cache never exist at the same time
struct fake_device {
    size_t live          = 0; // bytes of the installed cache
    size_t peak_live     = 0;
    int    installed     = 0; // caches alive now
    int    max_installed = 0;
    bool   sched_alive   = true;
    size_t fail_above    = SIZE_MAX; // a build above this size throws (device full)
    size_t fail_at       = SIZE_MAX; // a build at exactly this size throws
    bool   fail_zero     = false;    // a build without a cache throws

    std::vector<std::string> events; // "release" and "build N" in order, N being the size in UNIT
    std::vector<size_t>      history; // sizes that were built successfully

    llama_moe_resize_ops ops() {
        llama_moe_resize_ops o;
        o.release = [this]() {
            events.push_back("release");
            sched_alive = false;
            live        = 0;
            installed   = 0;
        };
        o.build = [this](size_t sz) {
            events.push_back("build " + std::to_string(sz/UNIT));
            if (sz > fail_above || sz == fail_at || (sz == 0 && fail_zero)) {
                throw std::runtime_error("out of device memory");
            }
            if (sz > 0) {
                live = sz;
                installed++;
                max_installed = std::max(max_installed, installed);
                peak_live     = std::max(peak_live, live);
            }
            sched_alive = true;
            history.push_back(sz);
        };
        return o;
    }
};

static void test_check() {
    CHECK(llama_moe_resize_check(true,  4096*UNIT, 2048*UNIT, false, false) == LLAMA_MOE_RESIZE_GO);
    CHECK(llama_moe_resize_check(true,  4096*UNIT, 4096*UNIT, false, false) == LLAMA_MOE_RESIZE_SAME);
    CHECK(llama_moe_resize_check(true,  0,        2048*UNIT, false, false) == LLAMA_MOE_RESIZE_GO);   // grow from no cache
    CHECK(llama_moe_resize_check(true,  4096*UNIT, 0,        false, false) == LLAMA_MOE_RESIZE_GO);   // remove the cache
    CHECK(llama_moe_resize_check(true,  0,        0,        false, false) == LLAMA_MOE_RESIZE_SAME);
    CHECK(llama_moe_resize_check(false, 4096*UNIT, 2048*UNIT, false, false) == LLAMA_MOE_RESIZE_NOT_CAPABLE);
    CHECK(llama_moe_resize_check(false, 0,        0,        false, false) == LLAMA_MOE_RESIZE_NOT_CAPABLE); // not capable wins over same
    CHECK(llama_moe_resize_check(true,  4096*UNIT, 2048*UNIT, true, false)  == LLAMA_MOE_RESIZE_TRACE);
    CHECK(llama_moe_resize_check(true,  4096*UNIT, 4096*UNIT, true, false)  == LLAMA_MOE_RESIZE_SAME);  // same wins over trace
    CHECK(llama_moe_resize_check(false, 4096*UNIT, 2048*UNIT, true, false)  == LLAMA_MOE_RESIZE_NOT_CAPABLE);

    // an initialized optimizer holds the scheduler that a resize releases
    CHECK(llama_moe_resize_check(true,  4096*UNIT, 2048*UNIT, false, true)  == LLAMA_MOE_RESIZE_OPTIMIZER);
    CHECK(llama_moe_resize_check(true,  0,        0,        false, true)  == LLAMA_MOE_RESIZE_OPTIMIZER); // refused even for the same size
    CHECK(llama_moe_resize_check(false, 4096*UNIT, 2048*UNIT, false, true)  == LLAMA_MOE_RESIZE_NOT_CAPABLE);
    CHECK(llama_moe_resize_check(true,  4096*UNIT, 2048*UNIT, true,  true)  == LLAMA_MOE_RESIZE_OPTIMIZER);

    for (auto v : { LLAMA_MOE_RESIZE_GO, LLAMA_MOE_RESIZE_SAME, LLAMA_MOE_RESIZE_NOT_CAPABLE, LLAMA_MOE_RESIZE_TRACE, LLAMA_MOE_RESIZE_OPTIMIZER }) {
        CHECK(std::string(llama_moe_resize_verdict_text(v)) != "?");
        CHECK(*llama_moe_resize_verdict_text(v) != '\0');
    }
}

static void test_shrink_grow() {
    fake_device d;
    size_t cur = 7168*UNIT;
    d.live = cur; d.installed = 1; d.peak_live = cur; d.max_installed = 1;

    // shrink, grow back, remove, grow again
    for (size_t want : { 3072*UNIT, 7168*UNIT, (size_t) 0, 5120*UNIT, 2560*UNIT }) {
        const auto r = llama_moe_resize_run(d.ops(), cur, want);
        CHECK(r.status == 1);
        CHECK(r.installed == want);
        CHECK(!r.restored && r.error.empty());
        CHECK(d.live == want);
        CHECK(d.installed == (want > 0 ? 1 : 0));
        CHECK(d.sched_alive);
        cur = want;
    }
    CHECK(d.max_installed == 1);        // never two caches at once
    CHECK(d.peak_live == 7168*UNIT);     // the peak is the larger of the two sizes, not the sum
    CHECK(d.history.size() == 5);
}

static void test_release_precedes_build() {
    {
        fake_device d;
        const auto r = llama_moe_resize_run(d.ops(), 1024*UNIT, 2048*UNIT);
        CHECK(r.status == 1);
        CHECK((d.events == std::vector<std::string>{ "release", "build 2048" }));
    }
    {
        // removing the cache is a release followed by a build of size 0 (the graphs are reserved again without a cache)
        fake_device d;
        const auto r = llama_moe_resize_run(d.ops(), 1024*UNIT, 0);
        CHECK(r.status == 1 && r.installed == 0 && !r.restored);
        CHECK((d.events == std::vector<std::string>{ "release", "build 0" }));
        CHECK(d.installed == 0 && d.sched_alive);
    }
    {
        // every build, including the retries, is preceded by a release
        fake_device d;
        d.fail_above = 1024*UNIT;
        const auto r = llama_moe_resize_run(d.ops(), 1024*UNIT, 4096*UNIT);
        CHECK(r.status == -1 && r.restored);
        CHECK((d.events == std::vector<std::string>{ "release", "build 4096", "release", "build 1024" }));
        CHECK(d.max_installed == 1);
    }
}

static void test_failures() {
    {
        // a grow that does not fit: the previous size comes back
        fake_device d;
        d.live = 3072*UNIT; d.installed = 1;
        d.fail_above = 5120*UNIT;
        const auto r = llama_moe_resize_run(d.ops(), 3072*UNIT, 9216*UNIT);
        CHECK(r.status == -1 && r.restored && r.installed == 3072*UNIT);
        CHECK(d.live == 3072*UNIT && d.installed == 1 && d.sched_alive);
        CHECK(r.error == "out of device memory");
    }
    {
        // the previous size does not come back either: no cache, the graphs are reserved without it
        fake_device d;
        d.live = 3072*UNIT; d.installed = 1;
        d.fail_above = 1024*UNIT;
        const auto r = llama_moe_resize_run(d.ops(), 3072*UNIT, 9216*UNIT);
        CHECK(r.status == -1 && !r.restored && r.installed == 0);
        CHECK(d.live == 0 && d.installed == 0 && d.sched_alive);
        CHECK(!r.unusable); // the build without a cache worked
        CHECK((d.events == std::vector<std::string>{ "release", "build 9216", "release", "build 3072", "release", "build 0" }));
    }
    {
        // a failed removal restores the previous cache
        fake_device d;
        d.live = 3072*UNIT; d.installed = 1;
        d.fail_zero = true;
        const auto r = llama_moe_resize_run(d.ops(), 3072*UNIT, 0);
        CHECK(r.status == -1 && r.restored && r.installed == 3072*UNIT);
        CHECK(d.installed == 1 && d.live == 3072*UNIT && d.sched_alive);
    }
    {
        // a failed removal and a failed restore: reported, nothing is installed
        fake_device d;
        d.live = 3072*UNIT; d.installed = 1;
        d.fail_zero = true; d.fail_at = 3072*UNIT;
        const auto r = llama_moe_resize_run(d.ops(), 3072*UNIT, 0);
        CHECK(r.status == -1 && r.installed == 0 && !r.restored);
        CHECK(d.installed == 0);
        CHECK(r.error.find("out of device memory") != std::string::npos);
        CHECK(r.error.find("without a cache") != std::string::npos);
    }
    {
        // from no cache to a cache that fails: stays without a cache, no restore of a size 0
        fake_device d;
        d.fail_above = 1024*UNIT;
        const auto r = llama_moe_resize_run(d.ops(), 0, 4096*UNIT);
        CHECK(r.status == -1 && !r.restored && r.installed == 0 && d.installed == 0 && d.sched_alive);
        CHECK((d.events == std::vector<std::string>{ "release", "build 4096", "release", "build 0" }));
    }
    {
        // the requested size is the previous size (a caller that skipped the check): no second attempt at the same size
        fake_device d;
        d.fail_at = 2048*UNIT;
        const auto r = llama_moe_resize_run(d.ops(), 2048*UNIT, 2048*UNIT);
        CHECK(r.status == -1 && !r.restored && r.installed == 0);
        CHECK((d.events == std::vector<std::string>{ "release", "build 2048", "release", "build 0" }));
    }
}

static void test_unusable_and_exceptions() {
    {
        // the requested size, the restore and the build without a cache all fail: the context is reported unusable
        fake_device d;
        d.live = 3072*UNIT; d.installed = 1;
        d.fail_above = 0; // every build above 0 fails
        d.fail_zero  = true;
        const auto r = llama_moe_resize_run(d.ops(), 3072*UNIT, 9216*UNIT);
        CHECK(r.status == -1 && !r.restored && r.installed == 0 && r.unusable);
        CHECK(r.error.find("without a cache") != std::string::npos);
        CHECK(d.installed == 0);
    }
    {
        // a success is not unusable, a failure that falls back to no cache is not either
        fake_device d;
        CHECK(!llama_moe_resize_run(d.ops(), 0, 1024*UNIT).unusable);
        fake_device e;
        e.fail_above = 0;
        const auto r = llama_moe_resize_run(e.ops(), 0, 1024*UNIT);
        CHECK(r.status == -1 && !r.unusable && e.sched_alive);
    }
    {
        // exceptions that are not std::exception do not escape either
        llama_moe_resize_ops o;
        int releases = 0;
        o.release = [&]() { releases++; };
        o.build   = [&](size_t sz) { if (sz != 0) { throw 42; } };
        const auto r = llama_moe_resize_run(o, 1024*UNIT, 2048*UNIT);
        CHECK(r.status == -1 && !r.restored && !r.unusable && r.installed == 0);
        CHECK(releases == 3); // requested, restore, none
        llama_moe_resize_ops o2;
        o2.release = []() {};
        o2.build   = [](size_t) { throw 42; };
        const auto r2 = llama_moe_resize_run(o2, 0, 2048*UNIT);
        CHECK(r2.status == -1 && r2.unusable);
    }
    {
        // a throwing release is a failure of the attempt, not an escape
        llama_moe_resize_ops o;
        o.release = []() { throw std::runtime_error("release failed"); };
        o.build   = [](size_t) {};
        const auto r = llama_moe_resize_run(o, 1024*UNIT, 2048*UNIT);
        CHECK(r.status == -1 && r.unusable && r.error.find("release failed") != std::string::npos);
    }
}

// ---- which experts a resize keeps, and where they go

static llama_moe_keep_candidate cand(int32_t group, int32_t layer, int32_t expert, float score, int64_t last_use = 0) {
    return { group, layer, expert, score, last_use };
}

static void test_keep_switch_and_score() {
    // off unless asked for
    CHECK(!llama_moe_resize_keep_enabled(nullptr));
    CHECK(!llama_moe_resize_keep_enabled(""));
    CHECK(!llama_moe_resize_keep_enabled("0"));
    CHECK(!llama_moe_resize_keep_enabled("no"));
    CHECK(llama_moe_resize_keep_enabled("1"));
    CHECK(llama_moe_resize_keep_enabled("2"));

    CHECK(llama_moe_resize_score(4.0f, 0, 128.0f) == 4.0f);
    CHECK(llama_moe_resize_score(4.0f, -5, 128.0f) == 4.0f);              // a clock that went back does not boost
    CHECK(std::fabs(llama_moe_resize_score(4.0f, 128, 128.0f) - 2.0f) < 1e-6f); // one half-life
    CHECK(std::fabs(llama_moe_resize_score(4.0f, 256, 128.0f) - 1.0f) < 1e-6f);
    CHECK(llama_moe_resize_score(0.0f, 10, 128.0f) == 0.0f);
    CHECK(llama_moe_resize_score(-1.0f, 10, 128.0f) == 0.0f);
    CHECK(llama_moe_resize_score(std::nanf(""), 10, 128.0f) == 0.0f);
    CHECK(llama_moe_resize_score(3.0f, 1000000000, 128.0f) == 0.0f);      // fully decayed
    // an expert used more recently with fewer uses can beat an old heavy one
    CHECK(llama_moe_resize_score(2.0f, 0, 128.0f) > llama_moe_resize_score(8.0f, 512, 128.0f));
}

static void test_keep_shrink() {
    std::vector<llama_moe_keep_candidate> c = {
        cand(0, 0, 5, 1.0f), cand(0, 0, 6, 9.0f), cand(0, 1, 2, 5.0f), cand(0, 1, 3, 7.0f), cand(0, 2, 0, 0.5f), cand(0, 2, 9, 3.0f),
    };
    const auto k = llama_moe_resize_select(c, { 3 });
    CHECK(k.size() == 3);
    // the three best: (0,6) 9, (1,3) 7, (1,2) 5, in slot order = layer then expert
    CHECK(k.size() == 3 && k[0].layer == 0 && k[0].expert == 6 && k[0].slot == 0);
    CHECK(k.size() == 3 && k[1].layer == 1 && k[1].expert == 2 && k[1].slot == 1);
    CHECK(k.size() == 3 && k[2].layer == 1 && k[2].expert == 3 && k[2].slot == 2);
    // consecutive experts of a layer have consecutive slots (the upload of a miss coalesces them)
    CHECK(k.size() == 3 && k[2].expert == k[1].expert + 1 && k[2].slot == k[1].slot + 1);
}

static void test_keep_grow_and_zero() {
    std::vector<llama_moe_keep_candidate> c = { cand(0, 3, 7, 2.0f), cand(0, 3, 1, 4.0f), cand(0, 0, 0, 1.0f) };
    // grow: everything resident survives, the extra capacity stays empty
    auto k = llama_moe_resize_select(c, { 100 });
    CHECK(k.size() == 3);
    CHECK(k.size() == 3 && k[0].layer == 0 && k[0].slot == 0 && k[1].layer == 3 && k[1].expert == 1 && k[1].slot == 1 && k[2].expert == 7 && k[2].slot == 2);
    // the same capacity as residents
    CHECK(llama_moe_resize_select(c, { 3 }).size() == 3);
    // shrink to zero, or a group that does not exist any more
    CHECK(llama_moe_resize_select(c, { 0 }).empty());
    CHECK(llama_moe_resize_select(c, { -4 }).empty());
    CHECK(llama_moe_resize_select(c, {}).empty());
    CHECK(llama_moe_resize_select({}, { 10 }).empty());
    // grow after a zero: no candidates, nothing kept
    CHECK(llama_moe_resize_select({}, { 10, 10 }).empty());
    // a negative or unknown group (a layer the new cache does not cache) is dropped
    std::vector<llama_moe_keep_candidate> d = { cand(-1, 0, 0, 9.0f), cand(5, 0, 1, 9.0f), cand(0, 0, 2, 1.0f) };
    k = llama_moe_resize_select(d, { 8 });
    CHECK(k.size() == 1 && k[0].expert == 2);
}

static void test_keep_ties_and_garbage() {
    // equal scores: the later last use, then the lower layer, then the lower expert
    std::vector<llama_moe_keep_candidate> c = {
        cand(0, 0, 1, 2.0f, 10), cand(0, 0, 2, 2.0f, 30), cand(0, 1, 0, 2.0f, 30), cand(0, 0, 3, 2.0f, 30),
    };
    auto k = llama_moe_resize_select(c, { 2 });
    CHECK(k.size() == 2 && k[0].layer == 0 && k[0].expert == 2 && k[1].layer == 0 && k[1].expert == 3 && k[1].last_use == 30);
    k = llama_moe_resize_select(c, { 3 });
    CHECK(k.size() == 3 && k[2].layer == 1 && k[2].expert == 0); // the last-use-10 expert is the one left out
    // the result does not depend on the order of the input
    std::vector<llama_moe_keep_candidate> r(c.rbegin(), c.rend());
    const auto k2 = llama_moe_resize_select(r, { 3 });
    CHECK(k2.size() == k.size());
    for (size_t i = 0; i < k.size() && i < k2.size(); ++i) {
        CHECK(k[i].layer == k2[i].layer && k[i].expert == k2[i].expert && k[i].slot == k2[i].slot);
    }
    // NaN and negative scores rank last but a free slot still takes them
    std::vector<llama_moe_keep_candidate> g = { cand(0, 0, 0, std::nanf("")), cand(0, 0, 1, -3.0f), cand(0, 0, 2, 0.25f) };
    k = llama_moe_resize_select(g, { 1 });
    CHECK(k.size() == 1 && k[0].expert == 2);
    CHECK(llama_moe_resize_select(g, { 3 }).size() == 3);
    // a duplicate of an expert is kept once
    std::vector<llama_moe_keep_candidate> dup = { cand(0, 2, 2, 5.0f), cand(0, 2, 2, 5.0f), cand(0, 2, 3, 1.0f) };
    k = llama_moe_resize_select(dup, { 3 });
    CHECK(k.size() == 2 && k[0].slot == 0 && k[1].slot == 1);
}

static void test_keep_groups_and_order() {
    // two devices: each group has its own capacity and its own slots from 0
    std::vector<llama_moe_keep_candidate> c = {
        cand(1, 20, 3, 8.0f, 5), cand(0, 1, 1, 4.0f, 7), cand(1, 20, 4, 6.0f, 9), cand(0, 1, 2, 5.0f, 3), cand(1, 21, 0, 1.0f, 1), cand(0, 2, 0, 9.0f, 2),
    };
    const auto k = llama_moe_resize_select(c, { 2, 1 });
    CHECK(k.size() == 3);
    CHECK(k.size() == 3 && k[0].group == 0 && k[0].layer == 1 && k[0].expert == 2 && k[0].slot == 0);
    CHECK(k.size() == 3 && k[1].group == 0 && k[1].layer == 2 && k[1].expert == 0 && k[1].slot == 1);
    CHECK(k.size() == 3 && k[2].group == 1 && k[2].layer == 20 && k[2].expert == 3 && k[2].slot == 0);
    // a group that lost its capacity (it is not cached any more) keeps nothing while the other keeps its experts
    const auto k0 = llama_moe_resize_select(c, { 0, 5 });
    CHECK(k0.size() == 3);
    for (const auto & e : k0) {
        CHECK(e.group == 1);
    }

    // the order to put them in the recency lists: least recently used first, ties by slot, one group
    const auto order0 = llama_moe_resize_recency_order(k, 0);
    CHECK(order0.size() == 2 && order0[0] == 1 && order0[1] == 0); // last use 2 before 3
    const auto order1 = llama_moe_resize_recency_order(k, 1);
    CHECK(order1.size() == 1 && order1[0] == 2);
    CHECK(llama_moe_resize_recency_order(k, 2).empty());
    std::vector<llama_moe_keep_slot> tie = { { 0, 0, 0, 0, 5 }, { 0, 0, 1, 1, 5 }, { 0, 0, 2, 2, 4 } };
    const auto ot = llama_moe_resize_recency_order(tie, 0);
    CHECK(ot.size() == 3 && ot[0] == 2 && ot[1] == 0 && ot[2] == 1);
}

static void test_keep_scale() {
    // a model-sized selection: 40 layers x 256 experts of which 3000 are resident, shrunk to 1000 slots
    std::vector<llama_moe_keep_candidate> c;
    uint32_t x = 12345;
    for (int32_t l = 0; l < 40; ++l) {
        for (int32_t e = 0; e < 256 && (int) c.size() < 3000; e += 3) {
            x = x*1664525u + 1013904223u;
            c.push_back(cand(0, l, e, (float) (x >> 8) / 1000.0f, (int64_t) (x & 1023)));
        }
    }
    const auto k = llama_moe_resize_select(c, { 1000 });
    CHECK(k.size() == 1000);
    float worst_kept = 1e30f;
    for (const auto & e : k) {
        for (const auto & s : c) {
            if (s.layer == e.layer && s.expert == e.expert) {
                worst_kept = std::min(worst_kept, s.score);
            }
        }
    }
    size_t better_left_out = 0;
    for (const auto & s : c) {
        bool in = false;
        for (const auto & e : k) {
            in = in || (s.layer == e.layer && s.expert == e.expert);
        }
        better_left_out += !in && s.score > worst_kept;
    }
    CHECK(better_left_out == 0); // nothing left out beats something kept
    for (size_t i = 0; i < k.size(); ++i) {
        CHECK(k[i].slot == (int32_t) i);
    }
}

// ---- the plan of a seed and the order of its steps

static void test_plan() {
    std::vector<llama_moe_keep_candidate> c = {
        cand(1, 20, 3, 8.0f, 5), cand(0, 1, 1, 4.0f, 7), cand(1, 20, 4, 6.0f, 9), cand(0, 1, 2, 5.0f, 3), cand(1, 21, 0, 1.0f, 1), cand(0, 2, 0, 9.0f, 2),
    };
    const auto p = llama_moe_resize_plan(c, { 8, 8 });
    CHECK(p.kept.size() == 6);
    // runs: one per (group, layer), they partition kept in order
    CHECK(p.runs.size() == 4); // (0,1) (0,2) (1,20) (1,21)
    size_t next = 0;
    for (const auto & r : p.runs) {
        CHECK(r.first == next && r.count > 0);
        for (size_t i = r.first; i < r.first + r.count && i < p.kept.size(); ++i) {
            CHECK(p.kept[i].group == r.group && p.kept[i].layer == r.layer);
        }
        next = r.first + r.count;
    }
    CHECK(next == p.kept.size());
    CHECK(p.runs.size() == 4 && p.runs[0].count == 2 && p.runs[2].count == 2 && p.runs[3].count == 1);
    // one recency order per group, the same as the direct call
    CHECK(p.order.size() == 2);
    CHECK(p.order.size() == 2 && p.order[0] == llama_moe_resize_recency_order(p.kept, 0) && p.order[1] == llama_moe_resize_recency_order(p.kept, 1));
    // nothing resident, or no capacity: an empty plan with an order per group
    const auto e = llama_moe_resize_plan({}, { 4, 4, 4 });
    CHECK(e.kept.empty() && e.runs.empty() && e.order.size() == 3);
    const auto z = llama_moe_resize_plan(c, { 0, 0 });
    CHECK(z.kept.empty() && z.runs.empty());
}

struct seed_log {
    std::vector<std::string> ev;
    llama_moe_seed_ops ops(bool up_throws, bool sync_throws, bool commit_throws, bool reset_throws) {
        llama_moe_seed_ops o;
        o.upload = [this, up_throws]() { ev.push_back("upload"); if (up_throws) throw std::runtime_error("no memory in group 2"); };
        o.sync   = [this, sync_throws]() { ev.push_back("sync"); if (sync_throws) throw std::runtime_error("device lost"); };
        o.commit = [this, commit_throws]() { ev.push_back("commit"); if (commit_throws) throw std::runtime_error("commit failed"); };
        o.reset  = [this, reset_throws]() { ev.push_back("reset"); if (reset_throws) throw std::runtime_error("reset failed"); };
        return o;
    }
};

static void test_seed_run() {
    std::string err;
    {
        seed_log l;
        CHECK(llama_moe_seed_run(l.ops(false, false, false, false), err));
        CHECK((l.ev == std::vector<std::string>{ "upload", "sync", "commit" })); // the state is committed only after the devices are done
    }
    {
        // an upload that fails part way: the devices are still waited for (transfers may be in flight), nothing is committed, everything is reset
        seed_log l;
        err.clear();
        CHECK(!llama_moe_seed_run(l.ops(true, false, false, false), err));
        CHECK((l.ev == std::vector<std::string>{ "upload", "sync", "reset" }));
        CHECK(err.find("no memory in group 2") != std::string::npos);
    }
    {
        seed_log l;
        err.clear();
        CHECK(!llama_moe_seed_run(l.ops(false, true, false, false), err));
        CHECK((l.ev == std::vector<std::string>{ "upload", "sync", "reset" })); // no commit after a failed wait
    }
    {
        // a commit that fails resets what it may have set
        seed_log l;
        err.clear();
        CHECK(!llama_moe_seed_run(l.ops(false, false, true, false), err));
        CHECK((l.ev == std::vector<std::string>{ "upload", "sync", "commit", "reset" }));
    }
    {
        // both fail: the first error is the one reported, and a reset that throws does not escape
        seed_log l;
        err.clear();
        CHECK(!llama_moe_seed_run(l.ops(true, true, false, true), err));
        CHECK((l.ev == std::vector<std::string>{ "upload", "sync", "reset" }));
        CHECK(err.find("no memory") != std::string::npos);
    }
}

// ---- the seed file

static const uint32_t SEED_NE = 16; // experts per layer of the fixture

static llama_moe_seed_file make_seed_file() {
    llama_moe_seed_file f;
    f.identity = { 40, 8, 2, 4, 1, 3, 2048, 512, 1024, 262144 };
    f.layers = { { 0, { 3, 9, 0, 12 } }, { 1, { 5 } }, { 5, {} }, { 7, { 15, 14, 13, 12, 11, 10 } } };
    return f;
}

static std::vector<uint8_t> with_hash(std::vector<uint8_t> b) {
    const uint64_t h = llama_moe_seed_hash(b.data(), b.size());
    for (int i = 0; i < 8; ++i) {
        b.push_back((uint8_t) (h >> (8*i)));
    }
    return b;
}

static void test_seed_file_roundtrip() {
    const auto f = make_seed_file();
    const auto bytes = llama_moe_seed_encode(f);
    llama_moe_seed_file g;
    std::string err;
    CHECK(llama_moe_seed_decode(bytes.data(), bytes.size(), f.identity, SEED_NE, g, err));
    CHECK(g.identity == f.identity && g.layers.size() == f.layers.size());
    for (size_t i = 0; i < g.layers.size() && i < f.layers.size(); ++i) {
        CHECK(g.layers[i].il == f.layers[i].il && g.layers[i].experts == f.layers[i].experts);
    }
    // the file has no statistics at all: its size is the ids and the headers
    CHECK(bytes.size() == 4 + 4 + 4 + 8*f.identity.size() + 4 + 4*(4 + 4) + 4*(4 + 1 + 0 + 6) + 8);
    // an empty cache (no layers) is a valid file
    llama_moe_seed_file e;
    e.identity = f.identity;
    const auto eb = llama_moe_seed_encode(e);
    CHECK(llama_moe_seed_decode(eb.data(), eb.size(), f.identity, SEED_NE, g, err) && g.layers.empty());
}

static void test_seed_file_wrong_model() {
    const auto f = make_seed_file();
    const auto bytes = llama_moe_seed_encode(f);
    llama_moe_seed_file g;
    std::string err;
    auto other = f.identity;
    other[3] += 1; // a different shape
    CHECK(!llama_moe_seed_decode(bytes.data(), bytes.size(), other, SEED_NE, g, err) && g.layers.empty() && err.find("different model") != std::string::npos);
    other = f.identity;
    other.push_back(1); // a different number of layers
    CHECK(!llama_moe_seed_decode(bytes.data(), bytes.size(), other, SEED_NE, g, err));
    other = f.identity;
    other.pop_back();
    CHECK(!llama_moe_seed_decode(bytes.data(), bytes.size(), other, SEED_NE, g, err));
    CHECK(!llama_moe_seed_decode(bytes.data(), bytes.size(), {}, SEED_NE, g, err));
    // a model with fewer experts than the file names
    CHECK(!llama_moe_seed_decode(bytes.data(), bytes.size(), f.identity, 15, g, err) && err.find("expert") != std::string::npos);
    CHECK(!llama_moe_seed_decode(bytes.data(), bytes.size(), f.identity, 0, g, err));
    CHECK(!llama_moe_seed_decode(bytes.data(), bytes.size(), f.identity, 0xffffffffu, g, err));
}

static void test_seed_file_damaged() {
    const auto f = make_seed_file();
    const auto bytes = llama_moe_seed_encode(f);
    llama_moe_seed_file g;
    std::string err;
    auto dec = [&](const std::vector<uint8_t> & b, uint32_t ne = SEED_NE) { return llama_moe_seed_decode(b.data(), b.size(), f.identity, ne, g, err); };
    // every truncation is refused (including the empty one and a null pointer)
    for (size_t n = 0; n < bytes.size(); ++n) {
        CHECK(!llama_moe_seed_decode(bytes.data(), n, f.identity, SEED_NE, g, err) && g.layers.empty());
    }
    CHECK(!llama_moe_seed_decode(nullptr, 100, f.identity, SEED_NE, g, err));
    // every single changed byte is refused
    for (size_t i = 0; i < bytes.size(); ++i) {
        auto b = bytes;
        b[i] ^= 0x5a;
        CHECK(!dec(b));
    }
    auto longer = bytes;
    longer.push_back(0);
    CHECK(!dec(longer));

    // files with a VALID hash but bad content
    auto body = bytes;
    body.resize(body.size() - 8);
    auto put32 = [](std::vector<uint8_t> & b, size_t at, uint32_t v) { for (int i = 0; i < 4; ++i) b[at + i] = (uint8_t) (v >> (8*i)); };
    const size_t at_layers = 4 + 4 + 4 + 8*f.identity.size(); // n_layers
    const size_t at_l0     = at_layers + 4;                   // first layer record: il, count, ids
    {
        auto b = body; b[0] = 'X';
        CHECK(!dec(with_hash(b)) && err.find("not a seed file") != std::string::npos);
    }
    for (uint32_t v : { 1u, 3u, 0u, 0xffffffffu }) {
        auto b = body; put32(b, 4, v);
        CHECK(!dec(with_hash(b)) && err.find("version") != std::string::npos);
    }
    { auto b = body; put32(b, 8, 0xffffffffu); CHECK(!dec(with_hash(b))); }           // identity length
    { auto b = body; put32(b, at_layers, 0xffffffffu); CHECK(!dec(with_hash(b))); }   // layer count
    { auto b = body; put32(b, at_layers, 5); CHECK(!dec(with_hash(b))); }             // one layer more than the bytes hold
    { auto b = body; put32(b, at_layers, 3); CHECK(!dec(with_hash(b))); }             // one fewer: trailing bytes
    { auto b = body; put32(b, at_l0, 0xffffffffu); CHECK(!dec(with_hash(b))); }       // negative layer
    { auto b = body; put32(b, at_l0 + 4, 0xffffffffu); CHECK(!dec(with_hash(b))); }   // count
    { auto b = body; put32(b, at_l0 + 4, 17); CHECK(!dec(with_hash(b))); }            // more ids than the model has experts
    { auto b = body; put32(b, at_l0 + 8, 16); CHECK(!dec(with_hash(b)) && err.find("expert id") != std::string::npos); } // expert id >= n_expert
    { auto b = body; put32(b, at_l0 + 8, 0xffffffffu); CHECK(!dec(with_hash(b))); }
    { auto b = body; put32(b, at_l0 + 12, 3); CHECK(!dec(with_hash(b)) && err.find("twice") != std::string::npos); }  // duplicate expert in a layer
    {
        // the second layer record repeats the first layer
        auto b = body; put32(b, at_l0 + 8 + 4*4, 0);  // il of the second record (after il, count and 4 ids of the first)
        CHECK(!dec(with_hash(b)) && err.find("twice") != std::string::npos);
    }
    // the intact file with a valid hash still loads (the harness itself is right)
    CHECK(dec(with_hash(body)));
}

static void test_seed_rank_and_synthesize() {
    const float hl = 128.0f;
    // best first: the highest decayed count, then the later last use, then the lower id; non-resident experts are not listed
    {
        std::vector<float>   crf      = { 4.0f, 8.0f, 2.0f, 2.0f, 9.0f, 1.0f };
        std::vector<int64_t> last_use = { 100,  100,  100,  90,   100,  100  };
        std::vector<uint8_t> res      = { 1,    1,    1,    1,    0,    1    };
        const auto r = llama_moe_seed_rank(crf, last_use, 100, res, hl);
        CHECK((r == std::vector<uint32_t>{ 1, 0, 2, 3, 5 }));
    }
    // hostile numbers (a damaged cache state can never make them, but the ranking must not depend on that): no UB, no overflow, they rank last
    {
        const float inf = INFINITY, nan = std::nanf("");
        std::vector<float>   crf      = { inf, nan, -3.0f, 5.0f, 5.0f };
        std::vector<int64_t> last_use = { 10, 10, 10, INT64_MIN, INT64_MAX };
        std::vector<uint8_t> res      = { 1, 1, 1, 1, 1 };
        const auto r = llama_moe_seed_rank(crf, last_use, INT64_MAX, res, hl);
        CHECK(r.size() == 5);
        CHECK(r.size() == 5 && (r[0] == 3 || r[0] == 4) && (r[1] == 3 || r[1] == 4));
        const auto r2 = llama_moe_seed_rank(crf, last_use, INT64_MIN, res, hl);
        CHECK(r2.size() == 5);
        // vectors of different lengths: only what all three have
        CHECK(llama_moe_seed_rank({ 1.0f }, { 1, 2, 3 }, 5, { 1, 1 }, hl).size() == 1);
        CHECK(llama_moe_seed_rank({}, {}, 5, {}, hl).empty());
    }
    // synthesized statistics are always valid: finite count >= 1 for a listed expert, 0 <= last use < clock, the best last used most recently
    {
        const auto st = llama_moe_seed_synthesize({ 7, 2, 11 }, 16, 5);
        CHECK(st.crf.size() == 16 && st.last_use.size() == 16 && st.resident.size() == 16);
        CHECK(st.resident[7] && st.resident[2] && st.resident[11] && !st.resident[0]);
        CHECK(st.crf[7] == 1.0f && st.crf[0] == 0.0f && st.last_use[0] == -1);
        CHECK(st.last_use[7] == 4 && st.last_use[2] == 3 && st.last_use[11] == 2);
        for (size_t e = 0; e < 16; ++e) {
            CHECK(st.last_use[e] < 5 && (st.resident[e] ? st.last_use[e] >= 0 && st.crf[e] >= 1.0f : st.crf[e] == 0.0f));
        }
        // an id outside the model, or a clock below the length of the list: left out, never an invalid time
        const auto bad = llama_moe_seed_synthesize({ 3, 99, 4 }, 16, 2);
        CHECK(bad.resident[3] && !bad.resident[4] && bad.last_use[3] == 1);
    }
    // what a loader does with a capacity below the file: the ranks decide, best first, whatever the order of the layers
    {
        std::vector<llama_moe_keep_candidate> c;
        const std::vector<std::vector<uint32_t>> layers = { { 4, 5, 6, 7 }, { 8, 9 } };
        const int64_t clock = 4;
        for (size_t il = 0; il < layers.size(); ++il) {
            const auto st = llama_moe_seed_synthesize(layers[il], 16, clock);
            for (uint32_t e = 0; e < 16; ++e) {
                if (st.resident[e]) {
                    c.push_back({ 0, (int32_t) il, (int32_t) e, llama_moe_resize_score(st.crf[e], clock - st.last_use[e], hl), st.last_use[e] });
                }
            }
        }
        const auto k = llama_moe_resize_select(c, { 3 });
        // the two best of each layer by rank are kept before the third: ranks 0 of both layers and rank 1 of one
        CHECK(k.size() == 3);
        bool has4 = false, has8 = false;
        for (const auto & e : k) {
            has4 = has4 || (e.layer == 0 && e.expert == 4);
            has8 = has8 || (e.layer == 1 && e.expert == 8);
            CHECK(!(e.layer == 0 && e.expert >= 6)); // rank 2 and 3 of layer 0 are out
        }
        CHECK(has4 && has8);
        CHECK(llama_moe_resize_select(c, { 100 }).size() == 6);
    }
}

static void test_seed_write_file() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("cie-seed-test-" + std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(dir, ec);
    CHECK(fs::is_directory(dir));
    auto list = [&]() { std::vector<std::string> v; for (const auto & e : fs::directory_iterator(dir)) v.push_back(e.path().filename().string()); return v; };
    auto read = [&](const fs::path & p) { std::ifstream f(p, std::ios::binary); return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); };
    const std::string dest = (dir / "seed.bin").string();
    std::string err;

    const std::vector<uint8_t> a = { 1, 2, 3, 4, 5 };
    CHECK(llama_moe_seed_write_file(dest, a, err));
    CHECK(read(dest) == a);
    CHECK(list().size() == 1); // no temporary file is left
    // replaces an existing file, also with different content and size
    const std::vector<uint8_t> b(300000, 0xab);
    CHECK(llama_moe_seed_write_file(dest, b, err) && read(dest) == b && list().size() == 1);
    CHECK(llama_moe_seed_write_file(dest, {}, err) && read(dest).empty() && list().size() == 1);
    // a directory that does not exist: refused, nothing created
    CHECK(!llama_moe_seed_write_file((dir / "nope" / "seed.bin").string(), a, err) && !err.empty() && list().size() == 1);
    CHECK(!llama_moe_seed_write_file("", a, err));
    // only plain ASCII paths: a name with other bytes (UTF-8 or a code page) is refused, and nothing is created
    CHECK(llama_moe_seed_path_ok("seed.bin") && llama_moe_seed_path_ok("C:/dir with space/seed-1.bin"));
    CHECK(!llama_moe_seed_path_ok("") && !llama_moe_seed_path_ok("caf\xc3\xa9.bin") && !llama_moe_seed_path_ok("seed\xe9.bin") && !llama_moe_seed_path_ok(std::string("a\0b", 3)));
    CHECK(!llama_moe_seed_write_file((dir / "caf\xc3\xa9.bin").string(), a, err) && err.find("ASCII") != std::string::npos && list().size() == 1);
    // the temporary name: in the directory of the destination, short, fixed pattern, not derived from the destination's name, different every time
    {
        const std::string base = std::string(200, 'y') + ".bin";
        const std::string t1 = llama_moe_seed_temp_name("some/dir/" + base);
        const std::string t2 = llama_moe_seed_temp_name("some/dir/" + base);
        CHECK(t1.rfind("some/dir/.moe-seed-", 0) == 0 && t1.size() <= std::string("some/dir/").size() + 64);
        CHECK(t1.find(base) == std::string::npos && t1.size() > 4 && t1.compare(t1.size() - 4, 4, ".tmp") == 0);
        CHECK(t1 != t2);
        CHECK(llama_moe_seed_temp_name("seed.bin").rfind(".moe-seed-", 0) == 0);
        CHECK(llama_moe_seed_temp_name("C:\\dir\\seed.bin").rfind("C:\\dir\\.moe-seed-", 0) == 0);
    }
    // a destination with a very long name (the temporary name does not derive from it)
    {
        const std::string longname = std::string(150, 'x') + ".bin";
        CHECK(llama_moe_seed_write_file((dir / longname).string(), a, err) && read(dir / longname) == a);
        for (const auto & n : list()) {
            CHECK(n.size() <= 154 && n.find(".tmp") == std::string::npos); // no temporary file is left
        }
        fs::remove(dir / longname, ec);
    }
    // a destination that cannot be replaced (a directory): refused, the temporary file is removed, the destination is untouched
    fs::create_directories(dir / "adir", ec);
    CHECK(!llama_moe_seed_write_file((dir / "adir").string(), a, err) && fs::is_directory(dir / "adir"));
    CHECK(list().size() == 2); // seed.bin and adir
    fs::remove_all(dir, ec);
}

// ---- the workers of a batch are done before the batch is left

static void test_wait_done() {
    std::mutex mutex;
    std::condition_variable cv;
    // nothing handed out, or nothing to wait for: returns at once
    {
        std::vector<uint8_t> state(4, 0);
        size_t ready = 0;
        llama_moe_wait_done(mutex, cv, state, ready);
        llama_moe_wait_done(mutex, cv, std::vector<uint8_t>{}, ready);
        size_t beyond = 10; // more handed out than there is state: clamped, no read outside
        std::vector<uint8_t> done(3, 1);
        llama_moe_wait_done(mutex, cv, done, beyond);
    }
    // a failure with reads in flight: the thread plays the workers (three pieces handed out, one pending piece that was not), the scope that throws must
    // not be left before all three are done
    {
        std::vector<uint8_t> state(4, 0);
        size_t ready = 3;
        std::atomic<int> finished{0};
        std::thread workers([&] {
            for (size_t i = 0; i < 3; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                {
                    // counted before the state is published, under the same lock: whoever sees the state sees the count
                    std::lock_guard<std::mutex> lock(mutex);
                    finished++;
                    state[i] = 1;
                }
                cv.notify_all();
            }
        });
        bool caught = false;
        int finished_at_catch = -1;
        try {
            struct guard {
                std::mutex & m; std::condition_variable & c; const std::vector<uint8_t> & s; const size_t & r;
                ~guard() { llama_moe_wait_done(m, c, s, r); }
            } g{ mutex, cv, state, ready };
            throw std::runtime_error("a log callback threw while three reads were in flight");
        } catch (const std::runtime_error &) {
            caught = true;
            finished_at_catch = finished.load(); // read when the scope has been left, before the join: a drain that returned early sees fewer than 3
        }
        CHECK(caught);
        workers.join(); // asserted after the join: nothing is read while a worker is still running
        CHECK(finished_at_catch == 3); // all three reads had completed before the catch ran (the scope left only when all states were set)
        CHECK(finished.load() == 3);
        CHECK(state[3] == 0);
    }
    // a read that failed (state 2) counts as done
    {
        std::vector<uint8_t> state = { 1, 2, 1 };
        size_t ready = 3;
        llama_moe_wait_done(mutex, cv, state, ready);
    }
}

int main() {
    test_check();
    test_shrink_grow();
    test_release_precedes_build();
    test_failures();
    test_unusable_and_exceptions();
    test_keep_switch_and_score();
    test_keep_shrink();
    test_keep_grow_and_zero();
    test_keep_ties_and_garbage();
    test_keep_groups_and_order();
    test_keep_scale();
    test_plan();
    test_seed_run();
    test_seed_file_roundtrip();
    test_seed_file_wrong_model();
    test_seed_file_damaged();
    test_seed_rank_and_synthesize();
    test_seed_write_file();
    test_wait_done();

    if (n_failed > 0) {
        fprintf(stderr, "test-moe-resize: %d check(s) failed\n", n_failed);
        return EXIT_FAILURE;
    }
    printf("test-moe-resize: all checks passed\n");
    return EXIT_SUCCESS;
}
