#pragma once

// counters of the expert cache and of the expert transfers of a context, see docs/cie/telemetry.md
// no dependency on the rest of the library: the structs and the report are plain code

#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <string>
#include <vector>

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
    int64_t n_d2d        = 0; // runs of experts copied from the cache on the device
    int64_t n_direct     = 0; // pieces uploaded after a direct I/O read in the foreground
    int64_t n_mmap       = 0; // uploads from the mapping
    int64_t n_staged     = 0; // uploads from the read-ahead staging buffer
    int64_t n_ssd_reads  = 0; // reads of the SSD with direct I/O, in the foreground and by the read-ahead
    size_t  bytes_ssd_read = 0; // bytes of these reads, as aligned for the device
    // LLAMA_MOE_UPLOAD_STREAM, with the read-ahead: the transit buffer on the device
    size_t  bytes_transit   = 0; // copied from the transit buffer on the device instead of uploaded over the bus after the previous tensor was computed
    size_t  bytes_tr_up     = 0; // uploaded to the transit buffer by the upload stream (during the compute of the earlier tensors)
    size_t  bytes_tr_wasted = 0; // of these, never copied out (speculative reads of the next layer that the batch did not select, or a tensor that did not use them)
    int64_t us_tr_wait      = 0; // the copy callback waiting for the uploader to finish issuing a segment
    bool    transit         = false; // the upload stream is on (kept by reset)
    // the host expert tier (LLAMA_MOE_HOST_TIER_MIB): experts that were uploaded from the tier instead of being read from the SSD
    size_t  bytes_tier      = 0; // bytes of those uploads
    int64_t n_tier          = 0; // pieces uploaded from the tier
    // the read dispositions: every byte that the reads returned (bytes_ssd_returned) is exactly one of read_used, read_padding_align, read_unused_readahead or read_retry_discarded
    // (bytes_ssd_read keeps its meaning: the aligned bytes of the pieces that were read, as before)
    size_t  bytes_ssd_returned = 0; // the bytes that the reads of the SSD returned, in all the calls (a read that continues at an aligned offset returns some bytes twice)
    size_t  read_retry_discarded = 0; // returned twice: the part of a retry that overlaps what an earlier call returned
    size_t  read_used       = 0; // read and uploaded to the device (foreground reads, read-ahead extents that were uploaded)
    size_t  read_padding_align = 0; // read to satisfy the alignment of the direct I/O (skew before the first byte, round-up after the last), never uploaded
    size_t  read_unused_readahead = 0; // read ahead (extent bytes) and never uploaded: speculative or a released job, the pad of an extent, a range the callback did not take
    size_t  read_cancelled  = 0; // planned read-ahead bytes that no thread read (the job was released or the graph ended first): NOT in bytes_ssd_read

    void reset() { const bool t = transit; *this = llama_moe_prefill_profile(); transit = t; }
};

// cumulative counters of the expert cache and of the expert transfers, always on, see llama_moe_cache::stats and docs/cie/telemetry.md
// the prompt phase is the large-ubatch copy path (llama_context::sched_copy_experts), the decode phase is the slot-map path of the small ubatches
// the counters are incremented on the thread that decodes, a few additions per copy callback; no logging
struct llama_moe_phase_stats {
    // experts found in the cache and experts that were not (prompt phase: per expert tensor of a layer, 2 or 3 per expert; decode phase: per expert)
    uint64_t hits      = 0;
    uint64_t misses    = 0;
    uint64_t cpu_misses = 0; // of the misses, computed on the CPU and not uploaded (decode phase)
    uint64_t evictions = 0;  // cached experts replaced by a miss
    uint64_t fill_slots = 0; // prompt phase: experts put into empty slots after a prefill batch (LLAMA_MOE_CACHE_PREFILL_FILL)
    uint64_t fill_bytes = 0;

    // uploads to the device by source: runs or pieces, and bytes
    uint64_t n_d2d = 0,    bytes_d2d    = 0; // copied from the cache on the device
    uint64_t n_direct = 0, bytes_direct = 0; // direct I/O read in the foreground, then uploaded
    uint64_t n_mmap = 0,   bytes_mmap   = 0; // from the mapping of the model (or read by the device from host memory)
    uint64_t n_staged = 0, bytes_staged = 0; // from the read-ahead staging buffer

    uint64_t n_ssd_reads = 0, bytes_ssd_read = 0; // reads of the SSD with direct I/O (aligned bytes)
    uint64_t bytes_ra_planned = 0; // read ahead into staging memory
    uint64_t bytes_ra_used    = 0; // of which uploaded: the rest is wasted prefetch
    uint64_t n_ra_jobs = 0, n_ra_late = 0;
    // the upload stream (LLAMA_MOE_UPLOAD_STREAM): bytes copied out of the transit buffer on the device, uploaded to it, and of those never copied out
    uint64_t bytes_transit = 0, bytes_tr_up = 0, bytes_tr_wasted = 0;
    // the dispositions of the bytes read from the SSD, see llama_moe_prefill_profile: bytes_ssd_returned = read_used + read_padding_align + read_unused_readahead + read_retry_discarded
    uint64_t read_used = 0, read_padding_align = 0, read_unused_readahead = 0, read_cancelled = 0;
    uint64_t bytes_ssd_returned = 0, read_retry_discarded = 0;
    uint64_t n_tier = 0, bytes_tier = 0; // uploaded from the host expert tier (read from the host memory of the tier, not from the SSD)

    // microseconds, only what the copy callbacks measure, not the whole time of the phase
    int64_t us_gap = 0;        // between callbacks: what the device computes plus what the scheduler waits for
    int64_t us_read_wait = 0;  // waiting for a read of the SSD
    int64_t us_slot_wait = 0;  // waiting for an earlier upload to free a staging slot
    int64_t us_stage_wait = 0; // waiting for a read-ahead read
    int64_t us_tr_wait = 0;    // waiting for the uploader to issue a segment of the transit buffer

    // per layer of the model, the units of hits and misses; empty until the layer is used
    // the decode phase counts the layers that the host plans (not those that look up the cache within the graph, which only report the totals)
    std::vector<uint64_t> layer_hits;
    std::vector<uint64_t> layer_misses;

    void add_profile(const llama_moe_prefill_profile & p) {
        bytes_d2d += p.bytes_d2d;       n_d2d += p.n_d2d;
        bytes_direct += p.bytes_direct; n_direct += p.n_direct;
        bytes_mmap += p.bytes_mmap;     n_mmap += p.n_mmap;
        bytes_staged += p.bytes_staged; n_staged += p.n_staged;
        n_ssd_reads += p.n_ssd_reads;   bytes_ssd_read += p.bytes_ssd_read;
        bytes_ra_planned += p.bytes_ra_planned;
        bytes_ra_used += p.bytes_ra_used;
        n_ra_jobs += p.n_ra_jobs;
        n_ra_late += p.n_ra_late;
        bytes_transit += p.bytes_transit; bytes_tr_up += p.bytes_tr_up; bytes_tr_wasted += p.bytes_tr_wasted;
        us_tr_wait += p.us_tr_wait;
        read_used += p.read_used; read_padding_align += p.read_padding_align;
        read_unused_readahead += p.read_unused_readahead; read_cancelled += p.read_cancelled;
        bytes_ssd_returned += p.bytes_ssd_returned; read_retry_discarded += p.read_retry_discarded;
        n_tier += p.n_tier; bytes_tier += p.bytes_tier;
        us_gap += p.us_gap;
        us_read_wait += p.us_read_wait;
        us_slot_wait += p.us_slot_wait;
        us_stage_wait += p.us_stage_wait;
    }

    // never throws: if the per-layer vectors cannot grow, the totals are still counted and the layer is not
    // (both vectors always have the same size, see fit_layers)
    void add_layer(int32_t il, uint64_t hit, uint64_t miss) noexcept {
        if (il < 0) {
            return; // not a layer of the model: ignored
        }
        hits   += hit;
        misses += miss;
        if (!fit_layers((size_t) il + 1)) {
            return;
        }
        layer_hits[il]   += hit;
        layer_misses[il] += miss;
    }

    // grows both per-layer vectors to at least n, false (and both unchanged) if that fails
    bool fit_layers(size_t n) noexcept {
        if (layer_hits.size() >= n && layer_misses.size() >= n) {
            return true;
        }
        try {
            std::vector<uint64_t> h = layer_hits;
            std::vector<uint64_t> m = layer_misses;
            h.resize(std::max(n, h.size()), 0);
            m.resize(h.size(), 0);
            layer_hits.swap(h);
            layer_misses.swap(m);
            return true;
        } catch (...) {
            return false;
        }
    }

    // the sum of two records, for the totals of caches that were replaced by a resize
    void add(const llama_moe_phase_stats & o) {
        hits += o.hits; misses += o.misses; cpu_misses += o.cpu_misses; evictions += o.evictions;
        fill_slots += o.fill_slots; fill_bytes += o.fill_bytes;
        n_d2d += o.n_d2d; bytes_d2d += o.bytes_d2d; n_direct += o.n_direct; bytes_direct += o.bytes_direct;
        n_mmap += o.n_mmap; bytes_mmap += o.bytes_mmap; n_staged += o.n_staged; bytes_staged += o.bytes_staged;
        n_ssd_reads += o.n_ssd_reads; bytes_ssd_read += o.bytes_ssd_read;
        bytes_ra_planned += o.bytes_ra_planned; bytes_ra_used += o.bytes_ra_used; n_ra_jobs += o.n_ra_jobs; n_ra_late += o.n_ra_late;
        bytes_transit += o.bytes_transit; bytes_tr_up += o.bytes_tr_up; bytes_tr_wasted += o.bytes_tr_wasted; us_tr_wait += o.us_tr_wait;
        read_used += o.read_used; read_padding_align += o.read_padding_align;
        read_unused_readahead += o.read_unused_readahead; read_cancelled += o.read_cancelled;
        bytes_ssd_returned += o.bytes_ssd_returned; read_retry_discarded += o.read_retry_discarded;
        n_tier += o.n_tier; bytes_tier += o.bytes_tier;
        us_gap += o.us_gap; us_read_wait += o.us_read_wait; us_slot_wait += o.us_slot_wait; us_stage_wait += o.us_stage_wait;
        const size_t n = std::min(o.layer_hits.size(), o.layer_misses.size());
        if (!fit_layers(n)) {
            return; // the totals above are kept, the per-layer counts of o are dropped
        }
        for (size_t i = 0; i < n; ++i) {
            layer_hits[i]   += o.layer_hits[i];
            layer_misses[i] += o.layer_misses[i];
        }
    }
};

// the host expert tier (llama-moe-host-tier.h) as the report shows it; counters are since the tier was created or last reset, capacity and used are the state now
struct llama_moe_host_tier_stats {
    bool     present = false;  // a tier exists
    bool     verify  = false;  // LLAMA_MOE_HOST_TIER_VERIFY
    bool     policy_fill = false; // LLAMA_MOE_HOST_TIER_POLICY=fill: no eviction (default lru)
    uint64_t capacity = 0;     // bytes of host memory, allocated once, never grown
    uint64_t used     = 0;     // bytes of experts held (pages in use are used_pages * page_size)
    uint64_t entries  = 0;     // experts held
    uint64_t hits = 0, misses = 0, hit_bytes = 0;      // experts that a copy took from the tier, experts that it had to read (not in a device cache either), bytes of the hits
    uint64_t fills = 0, fill_bytes = 0;                 // experts admitted after a read from the SSD, and their bytes
    uint64_t evictions = 0, evict_bytes = 0;            // experts replaced to make room
    uint64_t rejected = 0;                              // admissions that found no room (every entry pinned, or larger than the tier)
    uint64_t verify_bad = 0;                            // slots whose bytes differed from the mapping (LLAMA_MOE_HOST_TIER_VERIFY)
};

struct llama_moe_stats {
    llama_moe_phase_stats prompt;
    llama_moe_phase_stats decode;
    llama_moe_phase_stats seed;   // the reads and uploads of seeding a cache (a resize or a seed file): only the transfer counters are used
    uint64_t n_cache_resizes = 0; // expert-cache resizes of the context (llama_moe_cache_resize), set by the context
    uint64_t n_ctx_resizes   = 0; // context-capacity resizes (llama_context_resize_ctx), set by the context
    bool     has_cache = false;   // a cache exists, otherwise the counters are those of the caches that were released
    llama_moe_host_tier_stats host_tier; // the tier belongs to the model, not to a cache: the latest snapshot, not a sum

    void add(const llama_moe_stats & o) {
        if (o.host_tier.present) {
            host_tier = o.host_tier;
        }
        prompt.add(o.prompt);
        decode.add(o.decode);
        seed.add(o.seed);
    }
};

// a fraction in [0, 1] with 4 decimals, written without the C locale (a decimal comma would break the JSON)
inline std::string llama_moe_stats_rate(double r) {
    const long v = (long) (std::min(1.0, std::max(0.0, r))*10000.0 + 0.5);
    std::string d = std::to_string(v % 10000);
    return std::to_string(v / 10000) + "." + std::string(4 - d.size(), '0') + d;
}

// the counters as JSON: integers, and rates as fractions with 4 decimals
// per layer hit rates are summarized (the layers that were used, the lowest, the mean and the highest, the three worst layers)
inline void llama_moe_stats_phase_json(std::string & json, const llama_moe_phase_stats & p, bool with_tier = false) {
    auto u = [&](const char * k, uint64_t v) {
        json += "\"";
        json += k;
        json += "\":" + std::to_string(v) + ",";
    };
    u("hits", p.hits);
    u("misses", p.misses);
    u("cpu_misses", p.cpu_misses);
    u("evictions", p.evictions);
    u("fill_slots", p.fill_slots);
    u("fill_bytes", p.fill_bytes);
    u("uploads_d2d", p.n_d2d);       u("bytes_d2d", p.bytes_d2d);
    u("uploads_direct", p.n_direct); u("bytes_direct", p.bytes_direct);
    u("uploads_mmap", p.n_mmap);     u("bytes_mmap", p.bytes_mmap);
    u("uploads_staged", p.n_staged); u("bytes_staged", p.bytes_staged);
    if (with_tier) {
        u("uploads_tier", p.n_tier); u("bytes_tier", p.bytes_tier); // only with a host tier: without one the keys of the report are those of v0.4 (plus "reads")
    }
    u("ssd_reads", p.n_ssd_reads);   u("ssd_read_bytes", p.bytes_ssd_read);
    u("readahead_planned_bytes", p.bytes_ra_planned);
    u("readahead_used_bytes", p.bytes_ra_used);
    u("readahead_jobs", p.n_ra_jobs);
    u("readahead_late", p.n_ra_late);
    u("transit_bytes", p.bytes_transit);
    u("transit_uploaded_bytes", p.bytes_tr_up);
    u("transit_wasted_bytes", p.bytes_tr_wasted);
    u("us_transit_wait", (uint64_t) p.us_tr_wait);
    u("us_gap", (uint64_t) p.us_gap);
    u("us_ssd_wait", (uint64_t) p.us_read_wait);
    u("us_slot_wait", (uint64_t) p.us_slot_wait);
    u("us_readahead_wait", (uint64_t) p.us_stage_wait);

    struct lr { int il; double rate; };
    std::vector<lr> rates;
    for (size_t il = 0; il < p.layer_hits.size() && il < p.layer_misses.size(); ++il) {
        const uint64_t n = p.layer_hits[il] + p.layer_misses[il];
        if (n > 0) {
            rates.push_back({ (int) il, (double) p.layer_hits[il]/n });
        }
    }
    char buf[160];
    snprintf(buf, sizeof(buf), "\"layers\":%zu", rates.size());
    json += buf;
    if (!rates.empty()) {
        double sum = 0.0;
        for (const lr & r : rates) {
            sum += r.rate;
        }
        std::sort(rates.begin(), rates.end(), [](const lr & a, const lr & b) { return a.rate != b.rate ? a.rate < b.rate : a.il < b.il; });
        json += ",\"layer_hit_rate_min\":" + llama_moe_stats_rate(rates.front().rate) + ",\"layer_hit_rate_mean\":" + llama_moe_stats_rate(sum/rates.size()) +
            ",\"layer_hit_rate_max\":" + llama_moe_stats_rate(rates.back().rate) + ",\"layer_hit_rate_worst\":[";
        for (size_t i = 0; i < rates.size() && i < 3; ++i) {
            json += std::string(i > 0 ? "," : "") + "{\"layer\":" + std::to_string(rates[i].il) + ",\"rate\":" + llama_moe_stats_rate(rates[i].rate) + "}";
        }
        json += "]";
    }
}

// the key "reads": what became of the bytes that were read from the SSD, per phase (the seed is the re-upload of a resized or seeded cache)
// ssd_read_bytes (here: the bytes that the reads returned) = read_used + read_padding_align + read_unused_readahead + read_retry_discarded; read_cancelled is planned and never read, so it is not part of ssd_read_bytes
inline void llama_moe_stats_reads_json(std::string & json, const llama_moe_stats & s) {
    auto phase = [&](const char * name, const llama_moe_phase_stats & p) {
        json += std::string("\"") + name + "\":{";
        json += "\"ssd_read_bytes\":" + std::to_string(p.bytes_ssd_returned); // the bytes that the reads returned (the phase's own ssd_read_bytes is in aligned bytes)
        json += ",\"read_used\":" + std::to_string(p.read_used);
        json += ",\"read_unused_readahead\":" + std::to_string(p.read_unused_readahead);
        json += ",\"read_padding_align\":" + std::to_string(p.read_padding_align);
        json += ",\"read_retry_discarded\":" + std::to_string(p.read_retry_discarded);
        json += ",\"read_cancelled\":" + std::to_string(p.read_cancelled);
        if (s.host_tier.present) {
            json += ",\"host_tier_hit_bytes\":" + std::to_string(p.bytes_tier);
        }
        json += "}";
    };
    json += ",\"reads\":{";
    phase("prompt", s.prompt);
    json += ",";
    phase("decode", s.decode);
    json += ",";
    phase("seed", s.seed);
    if (s.host_tier.present) {
        json += ",\"host_tier_fill_bytes\":" + std::to_string(s.host_tier.fill_bytes);
        json += ",\"host_tier_evict_bytes\":" + std::to_string(s.host_tier.evict_bytes);
    }
    json += "}";
}

// the key "host_tier": absent from the report when there is no tier
inline void llama_moe_stats_host_tier_json(std::string & json, const llama_moe_host_tier_stats & t) {
    if (!t.present) {
        return;
    }
    auto u = [&](const char * k, uint64_t v) {
        json += std::string(",\"") + k + "\":" + std::to_string(v);
    };
    json += std::string(",\"host_tier\":{\"policy\":\"") + (t.policy_fill ? "fill" : "lru") + "\",\"verify\":";
    json += t.verify ? "true" : "false";
    u("capacity_bytes", t.capacity); u("used_bytes", t.used); u("entries", t.entries);
    u("hits", t.hits); u("misses", t.misses); u("hit_bytes", t.hit_bytes);
    u("fills", t.fills); u("fill_bytes", t.fill_bytes);
    u("evictions", t.evictions); u("evict_bytes", t.evict_bytes);
    u("rejected", t.rejected); u("verify_bad", t.verify_bad);
    json += "}";
}

inline std::string llama_moe_stats_json(const llama_moe_stats & s) {
    std::string json = "{\"cache\":";
    json += s.has_cache ? "true" : "false";
    json += ",\"cache_resizes\":" + std::to_string(s.n_cache_resizes);
    json += ",\"context_resizes\":" + std::to_string(s.n_ctx_resizes);
    json += ",\"prompt\":{";
    llama_moe_stats_phase_json(json, s.prompt, s.host_tier.present);
    json += "},\"decode\":{";
    llama_moe_stats_phase_json(json, s.decode, s.host_tier.present);
    json += "}";
    llama_moe_stats_reads_json(json, s);
    llama_moe_stats_host_tier_json(json, s.host_tier);
    json += "}";
    return json;
}
