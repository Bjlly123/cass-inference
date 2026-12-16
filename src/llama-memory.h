#pragma once

#include "llama.h"
#include "llama-graph.h"

#include <map>
#include <memory>
#include <functional>
#include <string>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    const bool no_alloc;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    //
    // capacity change in place (LLAMA_KV_GROW_INPLACE, see docs/cie/context-resize.md)
    //

    // true if resize_inplace() can take the capacity of this memory to kv_size_new cells (a growth of a single-stream cache with a buffer for each layer)
    // if not, why (if given) is set to the reason and the caller uses the rebuild of the whole memory
    virtual bool can_resize_inplace(uint32_t kv_size_new, std::string * why) const {
        GGML_UNUSED(kv_size_new);
        if (why) {
            *why = "this memory type has no in-place capacity change";
        }
        return false;
    }

    // change the capacity to kv_size_new cells, a layer at a time: the new layer is allocated and filled, then the old layer is freed
    // 1: done. 0: nothing changed (it was refused, or a layer failed and the layers swapped before it were put back, err says why).
    // -1: a layer failed and the layers swapped before it could not be put back: the layers have different sizes and the memory must be dropped
    // fail_budget (test hook, may be null): the number of layer allocations that succeed before one fails, counted down across the caches of the memory
    // the caller has released everything that points into the buffers (graphs, scheduler) and has applied the pending updates
    virtual int32_t resize_inplace(uint32_t kv_size_new, int32_t * fail_budget, std::string * err) {
        GGML_UNUSED(kv_size_new);
        GGML_UNUSED(fail_budget);
        if (err) {
            *err = "this memory type has no in-place capacity change";
        }
        return 0;
    }

    // the number of cells of the memory that resize_inplace() changes (0: none)
    virtual uint32_t resize_inplace_size() const {
        return 0;
    }

    // the largest layer of the memory with kv_size_new cells, K and V (an estimate from the tensor sizes)
    // at the peak of a growth the memory has its new size and one layer of the old size is still alive: the peak is the new size plus this for the old size
    virtual size_t resize_inplace_extra(uint32_t kv_size) const {
        GGML_UNUSED(kv_size);
        return 0;
    }

    //
    // KV tiers (LLAMA_KV_HOST_MIB, see docs/cie/kv-tiers.md): the K and V tensors of a layer move between the buffer type the layer was created on and a host buffer
    //

    // the layers of the memory that can change tier, and the bytes of their K and V on each tier (the buffers of the tiers, not the tensor sizes)
    struct kv_tier_stats {
        bool     supported         = false; // the memory has layers that can change tier (the cache has a buffer for each layer, and LLAMA_KV_HOST_MIB is set)
        uint32_t n_layers          = 0;
        uint32_t n_layers_host     = 0;
        size_t   device_bytes      = 0;     // the K and V of the layers that are on their home buffer type
        size_t   host_bytes        = 0;     // the K and V of the layers that are on the host tier
        size_t   restore_bytes     = 0;     // what the layers on the host tier take on their home buffer type (the allocator size there: it can differ from host_bytes), SIZE_MAX if it cannot be said
        size_t   host_max_bytes    = 0;     // the bound of the host tier (LLAMA_KV_HOST_MIB)
    };

    virtual kv_tier_stats get_kv_tier_stats() const {
        return {};
    }

    // true if relocate() can work on this memory; if not, why (if given) says what stands in the way
    virtual bool can_relocate(std::string * why) const {
        if (why) {
            *why = "this memory type has no KV tiers";
        }
        return false;
    }

    // moves the layers of `layers` (model layer ids, empty = all that the memory holds) to the host tier or back to their home buffer type
    // before_first_move (may be empty) runs once, before the first buffer is replaced: the caller releases what points into the buffers (graphs, scheduler) there
    // a layer is replaced by a new one on the other tier (allocated, copied byte for byte, verified when LLAMA_KV_RELOCATE_VERIFY is set), and only then is the old one freed
    // n_hit is the number of requested layers that the memory holds (all of them, with an empty list)
    // moved (may be null) receives the model layer ids that THIS call changed tier and that are on the new tier when it returns: what a caller rolls back, nothing else
    // 1: done. 0: nothing to do (the layers were there, or none is held). -1: refused or failed, the layers are where they were (a move to the host that failed half way is put back).
    // -2: a restore failed after some layers were restored: the rest is on the host tier, with its host copy, and a later call finishes the job
    // never throws
    virtual int32_t relocate(bool to_host, const std::vector<int32_t> & layers, const std::function<void()> & before_first_move, uint32_t * n_hit, std::vector<int32_t> * moved, std::string * err) {
        GGML_UNUSED(to_host);
        GGML_UNUSED(layers);
        GGML_UNUSED(before_first_move);
        if (n_hit) {
            *n_hit = 0;
        }
        if (moved) {
            moved->clear();
        }
        if (err) {
            *err = "this memory type has no KV tiers";
        }
        return -1;
    }

    //
    // state write/read
    //

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;
