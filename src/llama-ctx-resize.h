#pragma once

// resizing the context capacity (the memory module: KV cache, recurrent state, indexer cache) of a live context, see llama_context_resize_ctx
// the sizes and the decision are kept free of any model and device so that they can be tested without one

#include <algorithm>
#include <cstdint>
#include <vector>

enum llama_ctx_resize_verdict {
    LLAMA_CTX_RESIZE_GO,            // rebuild the memory at the requested size
    LLAMA_CTX_RESIZE_SAME,          // nothing to do
    LLAMA_CTX_RESIZE_NO_MEMORY,     // the context has no memory module (an encoder-only model)
    LLAMA_CTX_RESIZE_NO_ALLOC,      // the model was loaded without allocation (memory fitting): nothing to resize
    LLAMA_CTX_RESIZE_OPTIMIZER,     // an optimizer is initialized: it holds the scheduler that a resize releases
    LLAMA_CTX_RESIZE_SHARED,        // the memory is shared with another context: that one would keep a pointer to the memory this resize frees
    LLAMA_CTX_RESIZE_ZERO,          // the requested size is 0
    LLAMA_CTX_RESIZE_BATCH,         // the requested size is below n_batch
    LLAMA_CTX_RESIZE_WOULD_LOSE,    // the cells in use do not fit in the requested size
    LLAMA_CTX_RESIZE_UNUSABLE,      // an earlier resize failed down to a context without memory: not decided here, see llama_context::memory_resize
    LLAMA_CTX_RESIZE_ROPE,          // the new size selects other rope factors than the old one (long/short factors around n_ctx_orig_yarn): the cached keys would not match the later ones
    LLAMA_CTX_RESIZE_SWA,           // a sliding-window cache that is smaller than the context: its size does not follow the capacity, its state does not round-trip through a resize
    LLAMA_CTX_RESIZE_SHARED_CELLS,  // a cell is shared by several sequences: the per-sequence copy would expand it and the copy back may not fit
};

inline const char * llama_ctx_resize_verdict_text(llama_ctx_resize_verdict v) {
    switch (v) {
        case LLAMA_CTX_RESIZE_GO:         return "go";
        case LLAMA_CTX_RESIZE_SAME:       return "the capacity is already this size";
        case LLAMA_CTX_RESIZE_NO_MEMORY:  return "the context has no memory module";
        case LLAMA_CTX_RESIZE_NO_ALLOC:   return "the model is loaded without allocation";
        case LLAMA_CTX_RESIZE_OPTIMIZER:  return "an optimizer is initialized on this context";
        case LLAMA_CTX_RESIZE_SHARED:     return "the memory of this context is shared with another context";
        case LLAMA_CTX_RESIZE_ZERO:       return "the requested size is 0";
        case LLAMA_CTX_RESIZE_BATCH:      return "the requested size is below n_batch";
        case LLAMA_CTX_RESIZE_WOULD_LOSE: return "the cells in use do not fit in the requested size";
        case LLAMA_CTX_RESIZE_UNUSABLE:   return "the context is unusable after a failed resize";
        case LLAMA_CTX_RESIZE_ROPE:       return "the new size would select other rope factors than the cached keys were made with";
        case LLAMA_CTX_RESIZE_SWA:        return "the model has a sliding-window cache smaller than the context";
        case LLAMA_CTX_RESIZE_SHARED_CELLS: return "sequences share cells (a prompt copied to several sequences)";
    }
    return "?";
}

// n_ctx and n_ctx_seq of a context, the same rules as llama_context::llama_context()
//   padded to 256; with one KV pool per sequence (not unified) the size is split among the sequences, each part padded to 256
struct llama_ctx_sizes {
    uint32_t n_ctx     = 0;
    uint32_t n_ctx_seq = 0;
};

inline uint32_t llama_ctx_resize_pad256(uint32_t x) {
    return (uint32_t) (((uint64_t) x + 255) / 256 * 256);
}

// false if the size cannot be represented (n_ctx_seq == 0 or an overflow of 32 bits)
inline bool llama_ctx_resize_sizes(uint32_t n_ctx_req, uint32_t n_seq_max, bool unified, llama_ctx_sizes & out) {
    if (n_ctx_req == 0 || n_seq_max == 0) {
        return false;
    }
    const uint64_t padded = ((uint64_t) n_ctx_req + 255) / 256 * 256;
    if (padded > UINT32_MAX) {
        return false;
    }
    uint32_t n_ctx = (uint32_t) padded;
    uint32_t n_ctx_seq = n_ctx;
    if (!unified) {
        n_ctx_seq = llama_ctx_resize_pad256(n_ctx / n_seq_max);
        if (n_ctx_seq == 0 || (uint64_t) n_ctx_seq * n_seq_max > UINT32_MAX) {
            return false;
        }
        n_ctx = n_ctx_seq * n_seq_max;
    }
    out.n_ctx     = n_ctx;
    out.n_ctx_seq = n_ctx_seq;
    return true;
}

struct llama_ctx_resize_input {
    bool     has_memory     = true;
    bool     no_alloc       = false;
    bool     optimizer      = false;
    bool     shared_memory  = false;
    bool     causal         = true;
    bool     unified        = true;
    bool     unusable       = false; // the context lost its memory in a failed resize: any size is a rebuild
    bool     swa_reduced    = false; // the model has sliding-window layers and the window cache is not full size (swa_full off)
    bool     cells_shared   = false; // more than one sequence holds cells and a cell is visible to several of them
    bool     rope_factors   = false; // a layer picks long or short rope factors by the size of the context (get_rope_factors)
    uint32_t n_ctx_seq_cur  = 0;     // n_ctx_seq now
    uint32_t n_ctx_orig_yarn = 0;    // the size at which long factors take over (long if n_ctx_seq > this)
    uint32_t n_ctx_cur      = 0;
    uint32_t n_seq_max      = 1;
    uint32_t n_batch        = 0;
    uint32_t n_ctx_req      = 0;
    // per sequence id: the highest position in use + 1 (0 if the sequence is empty)
    std::vector<int64_t> used;
};

struct llama_ctx_resize_plan {
    llama_ctx_resize_verdict verdict = LLAMA_CTX_RESIZE_GO;
    llama_ctx_sizes          sizes;       // the sizes to build, set unless the verdict is an early refusal
    uint64_t                 cells_bound = 0; // the cells that must fit: the sum over sequences when the pool is unified, the largest otherwise
};

// the cells in use are bounded by the highest position + 1 of each sequence (a sequence never holds more cells than that)
// with a unified pool the sequences share the cells, so the bound is the sum; with one pool per sequence it is the largest
inline llama_ctx_resize_plan llama_ctx_resize_check(const llama_ctx_resize_input & in) {
    llama_ctx_resize_plan p;
    auto refuse = [&p](llama_ctx_resize_verdict v) { p.verdict = v; return p; };

    if (!in.has_memory) {
        return refuse(LLAMA_CTX_RESIZE_NO_MEMORY);
    }
    if (in.no_alloc) {
        return refuse(LLAMA_CTX_RESIZE_NO_ALLOC);
    }
    if (in.optimizer) {
        return refuse(LLAMA_CTX_RESIZE_OPTIMIZER);
    }
    if (in.shared_memory) {
        return refuse(LLAMA_CTX_RESIZE_SHARED);
    }
    if (!llama_ctx_resize_sizes(in.n_ctx_req, in.n_seq_max, in.unified, p.sizes)) {
        return refuse(LLAMA_CTX_RESIZE_ZERO);
    }
    if (in.causal && p.sizes.n_ctx < in.n_batch) {
        return refuse(LLAMA_CTX_RESIZE_BATCH);
    }
    if (!in.unusable && p.sizes.n_ctx == in.n_ctx_cur) {
        return refuse(LLAMA_CTX_RESIZE_SAME);
    }
    // a context that has no memory has no keys to keep: the rope factors, the window cache and shared cells do not matter then
    if (!in.unusable) {
        // the keys in the cache were made with the factors of the old size, the later ones would use those of the new size
        if (in.rope_factors && (in.n_ctx_seq_cur > in.n_ctx_orig_yarn) != (p.sizes.n_ctx_seq > in.n_ctx_orig_yarn)) {
            return refuse(LLAMA_CTX_RESIZE_ROPE);
        }
        if (in.swa_reduced) {
            return refuse(LLAMA_CTX_RESIZE_SWA);
        }
        if (in.cells_shared) {
            return refuse(LLAMA_CTX_RESIZE_SHARED_CELLS);
        }
    }

    if (in.unified) {
        for (const int64_t u : in.used) {
            p.cells_bound += (uint64_t) std::max<int64_t>(u, 0);
        }
        if (p.cells_bound > p.sizes.n_ctx_seq) {
            return refuse(LLAMA_CTX_RESIZE_WOULD_LOSE);
        }
    } else {
        for (const int64_t u : in.used) {
            p.cells_bound = std::max<uint64_t>(p.cells_bound, (uint64_t) std::max<int64_t>(u, 0));
        }
        if (p.cells_bound > p.sizes.n_ctx_seq) {
            return refuse(LLAMA_CTX_RESIZE_WOULD_LOSE);
        }
    }
    return p;
}
