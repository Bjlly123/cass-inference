#pragma once

#include <cstddef>
#include <functional>
#include <string>

// resizing the MoE expert cache of a live context, see llama_moe_cache_resize
// the decision and the release-then-build sequence are kept free of any device so that they can be tested without one

enum llama_moe_resize_verdict {
    LLAMA_MOE_RESIZE_GO,           // rebuild at the requested size
    LLAMA_MOE_RESIZE_SAME,         // nothing to do
    LLAMA_MOE_RESIZE_NOT_CAPABLE,  // the context was created without a MoE cache (the graph settings were decided for none)
    LLAMA_MOE_RESIZE_TRACE,        // LLAMA_MOE_CACHE_TRACE is set: a rebuild would truncate the trace file
    LLAMA_MOE_RESIZE_OPTIMIZER,    // an optimizer is initialized: it holds the scheduler that a resize releases
};

// capable is whether the context was created with a MoE cache, current and requested are sizes in bytes
llama_moe_resize_verdict llama_moe_resize_check(bool capable, size_t current, size_t requested, bool trace_active, bool optimizer_active);
const char * llama_moe_resize_verdict_text(llama_moe_resize_verdict v);

struct llama_moe_resize_ops {
    // drop the graph results, the scheduler and the cache: nothing of the old cache stays allocated afterwards
    // (the old and the new cache never exist together)
    std::function<void()> release;
    // install a cache of this many bytes (0 = none) and reserve the graphs again
    // throws std::exception on failure and leaves no cache installed after the next release()
    std::function<void(size_t)> build;
};

struct llama_moe_resize_result {
    int         status    = 1;      // 1 = the requested size is installed, -1 = failed
    size_t      installed = 0;      // bytes requested of the cache that is installed now (0 = none)
    bool        restored  = false;  // failed, and the previous size was installed again
    bool        unusable  = false;  // failed, and not even the build without a cache succeeded: the context cannot run until a later resize succeeds
    std::string error;              // what the failed build said
};

// release, then build the requested size
// if that throws: release, then build the previous size; if that throws too: release, then build no cache
// never throws: the failures are in the result (an allocation failure while composing the error text is swallowed)
llama_moe_resize_result llama_moe_resize_run(const llama_moe_resize_ops & ops, size_t old_size, size_t requested);
