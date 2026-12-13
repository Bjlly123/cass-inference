#include "llama-moe-resize.h"

#include <exception>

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
