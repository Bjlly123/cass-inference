// the cumulative counters of the MoE expert cache and of the expert transfers (llama-moe-stats.h): the aggregation of a graph's profile,
// the per layer counts, the totals of caches that a resize released, the JSON report, and the cost of the increments of one copy callback
// (the counters of a real cache are exercised by a run with --moe-cache-mib on a device, see docs/cie/telemetry.md)

#include "llama-moe-stats.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

static int n_failed = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
        n_failed++; \
    } \
} while (0)

static bool has(const std::string & s, const std::string & x) {
    return s.find(x) != std::string::npos;
}

int main() {
    // a graph's profile is added to the phase, and a second graph adds to it
    llama_moe_prefill_profile p;
    p.bytes_d2d = 100;  p.n_d2d = 2;
    p.bytes_direct = 300; p.n_direct = 3; p.n_ssd_reads = 3; p.bytes_ssd_read = 400;
    p.bytes_mmap = 50;  p.n_mmap = 1;
    p.bytes_staged = 70; p.n_staged = 1;
    p.bytes_ra_planned = 1000; p.bytes_ra_used = 600; p.n_ra_jobs = 4; p.n_ra_late = 1;
    p.read_used = 250; p.read_padding_align = 30; p.read_unused_readahead = 120; p.read_cancelled = 9;
    p.read_retry_discarded = 5; p.bytes_ssd_returned = 405; // 250 + 30 + 120 + 5
    p.us_gap = 11; p.us_read_wait = 22; p.us_slot_wait = 33; p.us_stage_wait = 44;
    llama_moe_phase_stats ph;
    ph.add_profile(p);
    ph.add_profile(p);
    CHECK(ph.bytes_d2d == 200 && ph.n_d2d == 4);
    CHECK(ph.bytes_direct == 600 && ph.n_direct == 6 && ph.n_ssd_reads == 6 && ph.bytes_ssd_read == 800);
    CHECK(ph.bytes_mmap == 100 && ph.n_mmap == 2 && ph.bytes_staged == 140 && ph.n_staged == 2);
    CHECK(ph.bytes_ra_planned == 2000 && ph.bytes_ra_used == 1200 && ph.n_ra_jobs == 8 && ph.n_ra_late == 2);
    CHECK(ph.read_retry_discarded == 10 && ph.bytes_ssd_returned == 810);
    CHECK(ph.read_used == 500 && ph.read_padding_align == 60 && ph.read_unused_readahead == 240 && ph.read_cancelled == 18);
    CHECK(ph.us_gap == 22 && ph.us_read_wait == 44 && ph.us_slot_wait == 66 && ph.us_stage_wait == 88);

    // per layer counts also add to the totals; a layer that was not used has no entry that counts
    ph.add_layer(3, 5, 1);
    ph.add_layer(3, 1, 1);
    ph.add_layer(0, 0, 4);
    ph.add_layer(-1, 9, 9); // not a layer of the model: ignored
    CHECK(ph.hits == 6 && ph.misses == 6);
    CHECK(ph.layer_hits.size() == 4 && ph.layer_hits[3] == 6 && ph.layer_misses[3] == 2 && ph.layer_misses[0] == 4 && ph.layer_hits[1] == 0);

    // the totals over two caches (a resize releases one and builds another): vectors of different lengths
    llama_moe_stats a, b;
    a.prompt = ph;
    a.decode.add_layer(1, 10, 0);
    a.decode.evictions = 7;
    b.prompt.add_layer(5, 2, 2);
    b.prompt.fill_slots = 9;
    b.decode.add_layer(1, 3, 3);
    b.decode.evictions = 1;
    llama_moe_stats sum = a;
    sum.add(b);
    CHECK(sum.prompt.hits == 8 && sum.prompt.misses == 8 && sum.prompt.fill_slots == 9);
    CHECK(sum.prompt.layer_hits.size() == 6 && sum.prompt.layer_hits[5] == 2 && sum.prompt.layer_hits[3] == 6);
    CHECK(sum.decode.hits == 13 && sum.decode.misses == 3 && sum.decode.evictions == 8 && sum.decode.layer_hits[1] == 13);
    CHECK(a.prompt.hits == 6); // the operands are unchanged

    // the report
    sum.n_cache_resizes = 2;
    sum.n_ctx_resizes   = 1;
    sum.has_cache = true;
    const std::string json = llama_moe_stats_json(sum);
    CHECK(has(json, "\"cache\":true"));
    CHECK(has(json, "\"cache_resizes\":2") && has(json, "\"context_resizes\":1"));
    CHECK(has(json, "\"prompt\":{\"hits\":8,\"misses\":8,"));
    CHECK(has(json, "\"decode\":{\"hits\":13,\"misses\":3,"));
    CHECK(has(json, "\"readahead_planned_bytes\":2000,\"readahead_used_bytes\":1200"));
    CHECK(has(json, "\"us_ssd_wait\":44") && has(json, "\"us_slot_wait\":66") && has(json, "\"us_readahead_wait\":88"));
    CHECK(has(json, "\"layer_hit_rate_worst\":[{\"layer\":0,\"rate\":0.0000}"));
    CHECK(has(json, "\"layer_hit_rate_max\":0.7500")); // layer 3: 6 hits, 2 misses
    CHECK(has(json, "\"ssd_reads\":6,\"ssd_read_bytes\":800,")); // the phase's own counter keeps its meaning: the aligned bytes
    // the dispositions of the reads: a prompt phase from the profile above, a seed phase that b adds
    CHECK(has(json, "\"reads\":{\"prompt\":{\"ssd_read_bytes\":810,\"read_used\":500,\"read_unused_readahead\":240,\"read_padding_align\":60,\"read_retry_discarded\":10,\"read_cancelled\":18}"));
    CHECK(!has(json, "host_tier") && !has(json, "uploads_tier") && !has(json, "bytes_tier")); // no tier: none of its keys, the pre-existing ones are unchanged
    {
        llama_moe_stats t = sum;
        t.host_tier.present = true; t.host_tier.capacity = 1000; t.host_tier.hits = 3; t.host_tier.fill_bytes = 77; t.host_tier.evict_bytes = 5;
        const std::string tj = llama_moe_stats_json(t);
        CHECK(has(tj, "\"host_tier\":{\"policy\":\"lru\",\"verify\":false,\"capacity_bytes\":1000,\"used_bytes\":0,\"entries\":0,\"hits\":3,"));
        CHECK(has(tj, "\"host_tier_fill_bytes\":77,\"host_tier_evict_bytes\":5}"));
        CHECK(has(tj, "\"uploads_tier\":") && has(tj, "\"bytes_tier\":") && has(tj, "\"host_tier_hit_bytes\":"));
        CHECK(tj.back() == '}');
        llama_moe_stats u;
        u.add(t);
        CHECK(u.host_tier.present && u.host_tier.hits == 3);
    }
    CHECK(has(json, "\"decode\":{\"ssd_read_bytes\":0,") && has(json, "\"seed\":{\"ssd_read_bytes\":0,"));
    CHECK(json.front() == '{' && json.back() == '}');
    int depth = 0;
    for (char c : json) {
        depth += c == '{' || c == '[';
        depth -= c == '}' || c == ']';
        CHECK(depth >= 0);
    }
    CHECK(depth == 0);

    // an empty record reports zeros and no layer summary
    const std::string empty = llama_moe_stats_json(llama_moe_stats());
    CHECK(has(empty, "\"cache\":false") && has(empty, "\"hits\":0") && has(empty, "\"layers\":0}"));
    CHECK(!has(empty, "layer_hit_rate"));

    // the cost of what one copy callback adds (a tensor of a large ubatch: a run of experts copied, a layer count update, the profile bytes)
    {
        llama_moe_stats s;
        llama_moe_prefill_profile q;
        const int n = 20000000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
            q.bytes_d2d += 4096;
            q.n_d2d++;
            s.prompt.add_layer(i & 63, 3, 5);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count()/n;
        printf("increments of one copy callback: %.1f ns\n", ns);
        CHECK(s.prompt.hits == 3ull*n && q.n_d2d == n);
        CHECK(ns < 1000.0); // a copy callback takes hundreds of microseconds
    }

    // what the context does after each decode: copy the totals under a mutex (a 48 layer model, vectors of every phase filled)
    {
        llama_moe_stats s, pub;
        for (int il = 0; il < 48; ++il) {
            s.prompt.add_layer(il, 5, 7);
            s.decode.add_layer(il, 9, 2);
        }
        std::mutex m;
        const int n = 200000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
            llama_moe_stats c = s;
            std::lock_guard<std::mutex> lock(m);
            pub = std::move(c);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count()/n;
        printf("publish of the totals after a decode (48 layers): %.2f us\n", us);
        CHECK(pub.prompt.hits == s.prompt.hits && pub.decode.layer_hits.size() == 48);
        CHECK(us < 100.0); // a decode step takes milliseconds
    }

    // rates are written without the C locale, and unequal per-layer vectors (a merge of a damaged record) never read out of bounds
    {
        CHECK(llama_moe_stats_rate(0.0) == "0.0000" && llama_moe_stats_rate(1.0) == "1.0000" && llama_moe_stats_rate(0.5) == "0.5000");
        CHECK(llama_moe_stats_rate(0.12345) == "0.1235" && llama_moe_stats_rate(0.00004) == "0.0000" && llama_moe_stats_rate(2.0) == "1.0000");
        llama_moe_phase_stats bad;
        bad.layer_hits.assign(5, 1);
        bad.layer_misses.assign(3, 1);
        llama_moe_phase_stats acc;
        acc.add(bad);
        CHECK(acc.layer_hits.size() == acc.layer_misses.size() && acc.layer_hits.size() >= 3);
        acc.add_layer(7, 2, 1);
        CHECK(acc.layer_hits.size() == 8 && acc.layer_misses.size() == 8 && acc.layer_hits[7] == 2 && acc.hits == 2);
        std::string j;
        llama_moe_stats_phase_json(j, bad);
        CHECK(has(j, "\"layers\":3"));
    }

    if (n_failed > 0) {
        fprintf(stderr, "%d checks failed\n", n_failed);
        return 1;
    }
    printf("test-moe-stats: ok\n");
    return 0;
}
