#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    bool          biases;            // the gate or up projection of the experts has a bias
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr

    // two passes: slots has -1 for the experts that are copied to the cache within the graph, slots_miss has their slots and -1 for the others
    // the first pass reads the cache while the experts are copied, the second pass follows the copies
    ggml_tensor * slots_miss = nullptr;
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// what a resize keeps of a cache (see llama_moe_cache::snapshot and seed): per cached layer, which experts were resident and the statistics that rank them
// no expert bytes, the host copy of the model has them
struct llama_moe_cache_snapshot {
    struct layer {
        int32_t il    = -1;
        int64_t clock = 0;
        std::vector<float>    crf;      // [n_expert] combined recency and frequency count of every expert, resident or not
        std::vector<int64_t>  last_use; // [n_expert] layer clock at the last use, -1 if not used
        std::vector<uint8_t>  resident; // [n_expert] 1 if the expert was in the cache
        std::vector<uint64_t> hash;     // [n_expert*n_tensors] hash of the bytes of each resident expert on the device (only if requested), for the check after the seed
    };
    std::vector<layer> layers;
};

struct llama_moe_cache_seed_result {
    size_t  resident  = 0; // resident experts of the snapshot
    size_t  kept      = 0; // uploaded to the new cache
    size_t  bytes     = 0; // uploaded
    bool    verified  = false; // the check ran
    size_t  checked   = 0; // expert tensors compared
    size_t  mismatch  = 0; // of which different from the host bytes, or from the hash of the old device bytes
    int64_t us        = 0;
};

// counters of the host-expert copies of one large ubatch, for LLAMA_MOE_PREFILL_PROFILE, see llama_moe_cache::prefill_profile
// times in microseconds, accumulated by the copy callback and the direct I/O reader, bytes are of expert data
struct llama_moe_prefill_profile {
    int64_t n_callbacks = 0;  // expert tensors copied (several per layer)
    int64_t n_layers    = 0;  // layers, counted by a change of the selected experts
    int64_t n_tokens    = 0;  // of the ubatch
    int64_t n_used      = 0;  // experts used, summed over the layers
    int64_t n_total     = 0;  // experts, summed over the layers
    int64_t t_start_us  = 0;  // of the graph compute, set by the caller
    int64_t t_prev_us   = 0;  // end of the previous callback, 0 before the first
    int64_t us_gap      = 0;  // between callbacks: what the GPU computes plus the scheduler waits for it
    int64_t us_ids      = 0;  // reading the selected experts back and waiting for the device
    int64_t us_copy     = 0;  // issuing the copies of the cached experts and queueing the uploads
    int64_t us_flush    = 0;  // flush_uploads: reads, waits and uploads of the direct I/O reader
    int64_t us_read_wait = 0; // of us_flush: waiting for a read of the SSD to finish
    int64_t us_slot_wait = 0; // of us_flush: waiting for an earlier upload from a staging slot to finish
    int64_t us_stage_wait = 0; // of us_flush: waiting for a read-ahead read to finish
    int64_t us_ra_plan  = 0;  // planning and starting the reads of the read-ahead, and releasing its jobs
    size_t  bytes_d2d    = 0; // copied from the cache on the device
    size_t  bytes_direct = 0; // uploaded after a direct I/O read in the foreground
    size_t  bytes_mmap   = 0; // uploaded from the mapping (not read through direct I/O)
    size_t  bytes_staged = 0; // uploaded from the read-ahead staging buffer
    size_t  bytes_ra_planned = 0; // read ahead into the staging buffer and released since the last report
    size_t  bytes_ra_used    = 0; // of which uploaded
    int64_t n_ra_jobs    = 0; // read-ahead jobs released
    int64_t n_ra_late    = 0; // uploads that waited for a read-ahead read

    void reset() { *this = llama_moe_prefill_profile(); }
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
// for small ubatches the device does both within the graph, if it implements the ops and can read the host experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not used for w
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    // LLAMA_MOE_PREFILL_PROFILE=1: the counters of the large ubatch being copied, nullptr if the profile is off (the default)
    // the caller logs and resets them after the graph is issued
    llama_moe_prefill_profile * prefill_profile();

    // LLAMA_MOE_PREFILL_READAHEAD=1 or 2 (default off): for large ubatches, read the experts of the next expert tensors from the model files into
    // pinned staging memory while the device computes the current one, so that their uploads do not wait for the SSD
    // readahead_begin: the copy of the host experts w to dst starts, used = the experts the ubatch selects in this layer; the uploads queued until
    // readahead_end may be served from staging memory
    // readahead_end: after flush_uploads, plans and starts the reads of the next tensors
    // both do nothing if the read-ahead is off or the ubatch is small (fewer than 64 tokens, or fewer than 2 selections per expert; the next layer is read
// before its selection is known only from 256 tokens and 8 selections per expert); an error inside them switches the read-ahead off
    void readahead_begin(const ggml_tensor * w, const std::vector<bool> & used, int64_t n_tokens, ggml_backend_t backend);
    void readahead_end(ggml_backend_t backend);
    // the copy of a tensor is left by an exception: drops its pending uploads and fences the ones already issued from staging memory
    void abort_copy(ggml_backend_t backend);
    // the end of a graph: drops the reads that no thread has started, with or without the profile
    void readahead_cancel() noexcept;
    // after the graph is issued: releases the read-ahead jobs that are left (waits for the uploads from them), for the profile
    void readahead_finish();

    // for large batches, with LLAMA_MOE_CACHE_PREFILL_FILL: after the experts that the batch uses in w are in the copy dst of w and their uploads are issued,
    // copy the most used of them into empty slots of the cache (ids: the selected experts, [n_used, n_tokens] with these strides in elements), so that the next small ubatches hit
    // the cache state changes when all the tensors of the layer of w are done; does nothing if the variable is not set
    void prefill_fill(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, const int32_t * ids, int64_t n_used, int64_t n_tokens, size_t stride_used, size_t stride_token);

    // before each graph is computed: reports (and with LLAMA_MOE_CACHE_PREFILL_FILL_VERIFY checks) the fills of the previous graph
    void begin_graph();

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // resize support: call snapshot() on the old cache between decodes (it brings the state of the device to the host), then seed() the new cache, before its first decode
    // seed() uploads the most valuable resident experts of the snapshot that fit, from the host copy of the model, and gives them the statistics of the snapshot
    // hash_experts: also hash the bytes of the resident experts on the device (slow, for check = true of seed)
    // seed throws on a failure before it changed the lookup state, the cache is then as empty as a new one
    llama_moe_cache_snapshot snapshot(bool hash_experts);
    llama_moe_cache_seed_result seed(const llama_moe_cache_snapshot & snap, bool check);

    // a seed file (see llama_moe_seed_encode): the resident experts of each layer, best first and without statistics, for the next start
    // identity: what a seed file must have been made for (the cached layers and the shapes of their experts, not the size of the cache)
    std::vector<uint64_t> identity() const;
    // brings the state of the devices to the host and encodes it; empty if there is nothing to save
    std::vector<uint8_t> save_seed();
    // seeds the cache from the bytes of a seed file; false and error set (the cache is untouched, cold) if the bytes are not a seed file made for this cache layout
    // throws like seed() if the upload fails (the cache is then empty)
    bool load_seed(const uint8_t * data, size_t size, bool check, std::string & error, llama_moe_cache_seed_result * result);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
