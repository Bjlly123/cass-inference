// the decision and the release-then-build driver of llama_moe_cache_resize, without a device
// (the allocation itself is exercised by loading a model with --moe-cache-mib and resizing it, see llama_context::moe_cache_resize)

#include "llama-moe-resize.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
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

int main() {
    test_check();
    test_shrink_grow();
    test_release_precedes_build();
    test_failures();
    test_unusable_and_exceptions();

    if (n_failed > 0) {
        fprintf(stderr, "test-moe-resize: %d check(s) failed\n", n_failed);
        return EXIT_FAILURE;
    }
    printf("test-moe-resize: all checks passed\n");
    return EXIT_SUCCESS;
}
