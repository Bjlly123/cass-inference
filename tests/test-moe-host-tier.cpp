// the host expert tier of the MoE cache (src/llama-moe-host-tier.h): bytes in and out, the bound, the LRU order, the pins, the regions, the splitting of a range
// around the experts that the tier holds, and a simulation of the read path (a fake file, reads counted) with the tier on and off
// the reader that uses it needs a device and the model files, it is exercised by a run on a device (see docs/cie/host-tier.md)

#include "llama-moe-host-tier.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <new>
#include <stdexcept>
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

// the byte of position i of the "file": a function of the position, so that any misplaced byte is seen
static uint8_t file_byte(size_t i) {
    uint64_t x = i*0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    return (uint8_t) (x*0xBF58476D1CE4E5B9ull >> 56);
}

static std::vector<uint8_t> make_file(size_t n) {
    std::vector<uint8_t> f(n);
    for (size_t i = 0; i < n; ++i) {
        f[i] = file_byte(i);
    }
    return f;
}

using tier_t = llama_moe_host_tier;

// a model of how the copy callback and the reader treat a byte range of a tensor of experts (the engine does it expert by expert in tier_copy and upload_fills): the parts of it, in order: the experts that the tier holds (one part each, they are not consecutive in the tier) and the bytes
// between them (one part per run, to be read from the SSD); the range [offset, offset + size) is covered exactly once
// only an expert that the range covers entirely can be a hit; the pad that a copy adds after a run of experts is a partial expert and is always a miss
struct llama_moe_tier_part {
    size_t  offset;  // in the tensor
    size_t  size;
    int64_t expert;  // of a hit
    bool    hit;
};

template <class IsHit> // bool(int64_t expert)
void llama_moe_tier_split(size_t offset, size_t size, size_t expert_size, IsHit && is_hit, std::vector<llama_moe_tier_part> & out) {
    const size_t end = offset + size;
    size_t pos = offset;
    while (pos < end) {
        const int64_t e = (int64_t) (pos/expert_size);
        if (pos % expert_size == 0 && pos + expert_size <= end && is_hit(e)) {
            out.push_back({ pos, expert_size, e, true });
            pos += expert_size;
            continue;
        }
        // a miss: up to the end of this expert, joined with the miss before it
        const size_t stop = std::min(end, ((size_t) e + 1)*expert_size);
        if (!out.empty() && !out.back().hit && out.back().offset + out.back().size == pos) {
            out.back().size += stop - pos;
        } else {
            out.push_back({ pos, stop - pos, -1, false });
        }
        pos = stop;
    }
}


static void test_basic() {
    const size_t es = 3*tier_t::page_size + 1234; // not a multiple of a page
    const auto file = make_file(64*es);
    tier_t t(40*tier_t::page_size);
    CHECK(t.ok() && t.capacity() == 40*tier_t::page_size);
    const uint8_t * a = file.data() + 5*es;
    CHECK(t.acquire(a, es) == tier_t::none);
    CHECK(t.admit(a, a, es));
    const uint32_t h = t.acquire(a, es);
    CHECK(h != tier_t::none);
    std::vector<uint8_t> out(es, 0);
    t.read(h, out.data(), 0, es);
    CHECK(memcmp(out.data(), a, es) == 0);
    // a part of it, across page boundaries
    std::vector<uint8_t> part(60000, 0);
    t.read(h, part.data(), 30000, part.size());
    CHECK(memcmp(part.data(), a + 30000, part.size()) == 0);
    t.release(h);
    // another size is another expert: not found, not admitted over it
    CHECK(t.acquire(a, es - 1) == tier_t::none);
    CHECK(t.contains(a, es) && !t.contains(a, es + 1));
    // admitting it again is a no-op that succeeds
    CHECK(t.admit(a, a, es));
    const auto s = t.stats();
    CHECK(s.present && s.entries == 1 && s.fills == 1 && s.fill_bytes == es && s.used == es);
}

static void test_bound_and_lru() {
    const size_t es = 4*tier_t::page_size;       // 4 pages each
    const auto file = make_file(100*es);
    tier_t t(10*es);                              // room for exactly 10 experts
    auto at = [&](int e) { return file.data() + (size_t) e*es; };
    for (int e = 0; e < 10; ++e) {
        CHECK(t.admit(at(e), at(e), es));
    }
    CHECK(t.pages_in_use() == 40 && t.stats().evictions == 0);
    // touch 0..4, so the least recently used are 5..9
    for (int e = 0; e < 5; ++e) {
        const uint32_t h = t.acquire(at(e), es);
        CHECK(h != tier_t::none);
        t.release(h);
    }
    for (int e = 10; e < 15; ++e) {
        CHECK(t.admit(at(e), at(e), es));
    }
    for (int e = 0; e < 5; ++e) {
        CHECK(t.contains(at(e), es));
    }
    for (int e = 5; e < 10; ++e) {
        CHECK(!t.contains(at(e), es)); // evicted, oldest first
    }
    for (int e = 10; e < 15; ++e) {
        CHECK(t.contains(at(e), es));
    }
    const auto s = t.stats();
    CHECK(s.evictions == 5 && s.evict_bytes == 5*es && s.entries == 10 && s.used == 10*es);
    CHECK(t.pages_in_use() == 40 && t.pages_in_use() <= t.capacity()/tier_t::page_size);

    // the survivors still hold their own bytes
    for (int e : { 0, 3, 4, 10, 14 }) {
        const uint32_t h = t.acquire(at(e), es);
        CHECK(h != tier_t::none);
        std::vector<uint8_t> out(es);
        t.read(h, out.data(), 0, es);
        CHECK(memcmp(out.data(), at(e), es) == 0);
        t.release(h);
    }

    // a bigger expert takes the room of several small ones
    const size_t big = 9*tier_t::page_size;
    CHECK(t.admit(file.data() + 50*es, file.data() + 50*es, big));
    CHECK(t.pages_in_use() <= 40);
    const uint32_t h = t.acquire(file.data() + 50*es, big);
    CHECK(h != tier_t::none);
    std::vector<uint8_t> out(big);
    t.read(h, out.data(), 0, big);
    CHECK(memcmp(out.data(), file.data() + 50*es, big) == 0);
    t.release(h);

    // larger than the tier: refused, nothing changes
    const size_t before = t.pages_in_use();
    std::vector<uint8_t> huge(11*es);
    CHECK(!t.admit(huge.data(), huge.data(), huge.size()));
    CHECK(t.pages_in_use() == before && t.stats().rejected >= 1);
}

static void test_pins() {
    const size_t es = 2*tier_t::page_size;
    const auto file = make_file(20*es);
    tier_t t(4*es);
    auto at = [&](int e) { return file.data() + (size_t) e*es; };
    for (int e = 0; e < 4; ++e) {
        CHECK(t.admit(at(e), at(e), es));
    }
    // 0 is the least recently used and pinned: the next one goes
    const uint32_t h0 = t.acquire(at(0), es);
    // acquire moved it to the most recently used end; pin 1 too so that two are pinned and 2, 3 are the victims
    const uint32_t h1 = t.acquire(at(1), es);
    CHECK(h0 != tier_t::none && h1 != tier_t::none);
    CHECK(t.admit(at(4), at(4), es));
    CHECK(t.contains(at(0), es) && t.contains(at(1), es) && !t.contains(at(2), es));
    CHECK(t.admit(at(5), at(5), es));
    CHECK(t.contains(at(0), es) && t.contains(at(1), es) && !t.contains(at(3), es));
    // pin everything: no room, no admission, nothing evicted
    const uint32_t h4 = t.acquire(at(4), es);
    const uint32_t h5 = t.acquire(at(5), es);
    CHECK(!t.admit(at(6), at(6), es));
    CHECK(t.contains(at(0), es) && t.contains(at(4), es) && t.stats().rejected >= 1);
    // a second pin on an entry: it is evictable only after both are released
    t.pin_again(h0);
    t.release(h0);
    t.release(h1); t.release(h4); t.release(h5);
    CHECK(t.admit(at(6), at(6), es));
    CHECK(t.contains(at(0), es)); // still pinned once
    t.release(h0);
    CHECK(t.pages_in_use() <= 8);
}

static void test_regions_and_split() {
    const size_t es = 1000;
    std::vector<uint8_t> tensor(10*es);
    tier_t t(64*tier_t::page_size);
    CHECK(t.add_region(tensor.data(), 10, es));
    CHECK(t.add_region(tensor.data(), 10, es));            // idempotent
    CHECK(!t.add_region(tensor.data() + 5*es, 10, es));    // overlaps
    CHECK(!t.add_region(tensor.data(), 10, es + 1));       // same base, other shape
    tier_t::expert_ref first;
    // whole experts of a range
    CHECK(t.whole_experts(tensor.data(), 3*es, first) == 3 && first.addr == tensor.data() && first.index == 0 && first.size == es);
    CHECK(t.whole_experts(tensor.data() + 1, 3*es, first) == 2 && first.index == 1);          // starts inside expert 0, ends inside 3
    CHECK(t.whole_experts(tensor.data() + 2*es, es + 512, first) == 1 && first.index == 2);   // an expert and a pad
    CHECK(t.whole_experts(tensor.data() + 2*es, 512, first) == 0);                            // only a pad
    CHECK(t.whole_experts(tensor.data() + 8*es, 5*es, first) == 2 && first.index == 8);       // clipped at the end of the tensor
    CHECK(t.whole_experts(tensor.data() + 10*es, es, first) == 0);
    CHECK(t.whole_experts(tensor.data() - 5, 3, first) == 0);

    // a piece of a read ends at the end of an expert: never in the middle of one
    CHECK(t.cut_at_expert(tensor.data(), 2500) == 2000);
    CHECK(t.cut_at_expert(tensor.data() + 300, 2500) == 1700);           // 300 + 1700 = 2000
    CHECK(t.cut_at_expert(tensor.data(), 2000) == 2000);
    CHECK(t.cut_at_expert(tensor.data() + 300, 600) == 600);             // no expert end inside: unchanged
    CHECK(t.cut_at_expert(tensor.data() + 9*es, 5000) == es);            // clipped at the end of the tensor
    CHECK(t.cut_at_expert(tensor.data() + 10*es + 5, 100) == 100);       // not in a region
    // cutting a long range this way, every expert lies in exactly one piece or is cut only by a piece that is too short for it
    {
        size_t done = 0, total = 7*es + 512;
        std::vector<size_t> ends;
        while (done < total) {
            size_t n = std::min(total - done, (size_t) 2300);
            if (n < total - done) {
                n = t.cut_at_expert(tensor.data() + done, n);
            }
            done += n;
            ends.push_back(done);
        }
        CHECK(done == total);
        for (size_t i = 0; i + 1 < ends.size(); ++i) {
            CHECK(ends[i] % es == 0);
        }
    }

    // the split covers the range exactly once, hits only for whole experts, misses merged
    auto hit = [](int64_t e) { return e == 1 || e == 2 || e == 5 || e == 9; };
    std::vector<llama_moe_tier_part> parts;
    llama_moe_tier_split(0, 7*es + 512, es, hit, parts);
    size_t pos = 0;
    int hits = 0;
    for (const auto & p : parts) {
        CHECK(p.offset == pos);
        pos += p.size;
        hits += p.hit;
        CHECK(!p.hit || (p.size == es && p.offset % es == 0 && hit(p.expert)));
    }
    CHECK(pos == 7*es + 512 && hits == 3);
    CHECK(parts.size() == 6); // miss 0 | hit 1 | hit 2 | miss 3-4 | hit 5 | miss 6, 7 and the pad
    // the pad of a range that ends with an expert that the tier holds is a miss of its own
    parts.clear();
    llama_moe_tier_split(8*es, es + 512, es, hit, parts);
    CHECK(parts.size() == 1 && !parts[0].hit && parts[0].size == es + 512); // expert 8 is not held: one miss with its pad
    parts.clear();
    llama_moe_tier_split(9*es, es + 512, es, hit, parts);
    CHECK(parts.size() == 2 && parts[0].hit && parts[0].size == es && !parts[1].hit && parts[1].size == 512);
    // a range that does not start at an expert: no hit before the first boundary
    parts.clear();
    llama_moe_tier_split(es + 10, 3*es, es, hit, parts);
    pos = es + 10;
    for (const auto & p : parts) {
        CHECK(p.offset == pos);
        pos += p.size;
    }
    CHECK(pos == es + 10 + 3*es && !parts[0].hit);
}

// the read path as the reader does it, on a fake file: a request is a set of experts; the bytes of each go to dst, from the tier or from the file; reads are counted
struct fake_path {
    const std::vector<uint8_t> & file;
    tier_t * tier;
    size_t   es;
    size_t   n_expert;
    size_t   bytes_read = 0;
    size_t   n_reads    = 0;

    std::vector<uint8_t> run(const std::vector<int> & used) {
        std::vector<uint8_t> dst(n_expert*es + 512, 0xEE);
        for (size_t i = 0; i < used.size(); ) {
            size_t j = i;
            while (j + 1 < used.size() && used[j + 1] == used[j] + 1) {
                j++;
            }
            // a run of consecutive experts used[i..j], with the pad after it
            const size_t first = (size_t) used[i];
            const size_t offset = first*es;
            const size_t size = (j - i + 1)*es + 512;
            std::vector<llama_moe_tier_part> parts;
            llama_moe_tier_split(offset, size, es, [&](int64_t e) { return tier && tier->contains(file.data() + (size_t) e*es, es); }, parts);
            for (const auto & p : parts) {
                if (p.hit) {
                    const uint32_t h = tier->acquire(file.data() + p.offset, es);
                    if (h != tier_t::none) {
                        tier->read(h, dst.data() + p.offset, 0, es);
                        tier->release(h);
                        continue;
                    }
                }
                // read from the "file"
                memcpy(dst.data() + p.offset, file.data() + p.offset, p.size);
                bytes_read += p.size;
                n_reads++;
                if (tier) {
                    // the reader admits the whole experts that the read holds
                    tier_t::expert_ref f;
                    const size_t n = tier->whole_experts(file.data() + p.offset, p.size, f);
                    for (size_t k = 0; k < n; ++k) {
                        tier->admit(f.addr + k*f.size, file.data() + p.offset + (f.addr - (file.data() + p.offset)) + k*f.size, f.size);
                    }
                }
            }
            i = j + 1;
        }
        return dst;
    }
};

static void test_read_path() {
    const size_t es = 5*tier_t::page_size + 777;
    const size_t n_expert = 64;
    const auto file = make_file(n_expert*es + 4096);
    std::mt19937 rng(7);
    std::vector<std::vector<int>> requests;
    for (int r = 0; r < 12; ++r) {
        std::vector<int> used;
        for (int e = 0; e < (int) n_expert; ++e) {
            if (rng() % 3 != 0) {
                used.push_back(e);
            }
        }
        requests.push_back(used);
    }
    for (size_t cap_experts : { 0, 8, 24, 64, 100 }) {
        tier_t tier(cap_experts*(es/tier_t::page_size + 1)*tier_t::page_size + tier_t::page_size);
        tier_t * tp = cap_experts == 0 ? nullptr : &tier;
        if (tp) {
            CHECK(tier.add_region(file.data(), n_expert, es));
        }
        fake_path off{ file, nullptr, es, n_expert };
        fake_path on{ file, tp, es, n_expert };
        size_t second_off = 0, second_on = 0;
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto & used : requests) {
                const size_t b0 = off.bytes_read, b1 = on.bytes_read;
                const auto a = off.run(used);
                const auto b = on.run(used);
                CHECK(a == b); // byte identical with the tier on and off
                // and equal to the file where the request put bytes
                for (int e : used) {
                    CHECK(memcmp(b.data() + (size_t) e*es, file.data() + (size_t) e*es, es) == 0);
                }
                CHECK(tp == nullptr || tier.pages_in_use() <= tier.capacity()/tier_t::page_size);
                if (pass == 1) {
                    second_off += off.bytes_read - b0;
                    second_on  += on.bytes_read - b1;
                }
            }
        }
        if (tp) {
            const auto s = tier.stats();
            CHECK(s.used <= s.capacity);
            fprintf(stderr, "read path, tier of %zu experts: 2nd pass reads %zu (off %zu), fills %llu, evictions %llu, rejected %llu\n", cap_experts, second_on, second_off,
                (unsigned long long) s.fills, (unsigned long long) s.evictions, (unsigned long long) s.rejected);
            CHECK(second_on <= second_off);
            if (cap_experts >= 64) {
                CHECK(second_on < second_off/4); // everything fits: the second pass reads only the pads of the runs
            }
        }
    }
}

static void test_threads() {
    const size_t es = 2*tier_t::page_size + 100;
    const size_t n_expert = 200;
    const auto file = make_file(n_expert*es);
    tier_t t(40*(es/tier_t::page_size + 1)*tier_t::page_size); // 40 of the 200 fit
    std::atomic<int> bad{0};
    std::vector<std::thread> th;
    for (int k = 0; k < 8; ++k) {
        th.emplace_back([&, k] {
            std::mt19937 rng(100 + k);
            std::vector<uint8_t> out(es);
            for (int i = 0; i < 4000; ++i) {
                const size_t e = rng() % n_expert;
                const uint8_t * a = file.data() + e*es;
                if (rng() % 2) {
                    t.admit(a, a, es);
                } else {
                    const uint32_t h = t.acquire(a, es);
                    if (h != tier_t::none) {
                        t.read(h, out.data(), 0, es);
                        if (memcmp(out.data(), a, es) != 0) {
                            bad++;
                        }
                        t.release(h);
                    }
                }
            }
        });
    }
    for (auto & x : th) {
        x.join();
    }
    CHECK(bad == 0);
    CHECK(t.pages_in_use() <= t.capacity()/tier_t::page_size);
    const auto s = t.stats();
    CHECK(s.used <= s.capacity && s.entries <= 40);
    // what is left holds the right bytes
    size_t n = 0;
    for (size_t e = 0; e < n_expert; ++e) {
        const uint8_t * a = file.data() + e*es;
        const uint32_t h = t.acquire(a, es);
        if (h != tier_t::none) {
            std::vector<uint8_t> out(es);
            t.read(h, out.data(), 0, es);
            CHECK(memcmp(out.data(), a, es) == 0);
            t.release(h);
            n++;
        }
    }
    CHECK(n == s.entries);
}

// the fill policy keeps what it has: a batch that reads more than the tier holds still hits on the part that was kept, where the LRU is emptied by the scan
static void test_fill_policy() {
    const size_t es = 4*tier_t::page_size;
    const auto file = make_file(40*es);
    auto at = [&](int e) { return file.data() + (size_t) e*es; };
    tier_t lru(10*es), fill(10*es, false);
    int hits[2] = { 0, 0 };
    for (int pass = 0; pass < 3; ++pass) {
        for (int e = 0; e < 40; ++e) { // a scan of 40 experts through a tier of 10
            for (tier_t * t : { &lru, &fill }) {
                const uint32_t h = t->acquire(at(e), es);
                if (h != tier_t::none) {
                    hits[t == &fill]++;
                    t->release(h);
                } else {
                    t->admit(at(e), at(e), es);
                }
            }
        }
    }
    CHECK(hits[0] == 0 && lru.stats().evictions > 0); // the LRU is emptied by the scan
    CHECK(hits[1] == 20);                             // 10 experts kept, hit in the 2 passes after the first
    const auto s = fill.stats();
    CHECK(s.evictions == 0 && s.entries == 10 && s.policy_fill && s.rejected > 0);
    for (int e = 0; e < 10; ++e) {
        CHECK(fill.contains(at(e), es));
    }
}

// spans, handles and sizes that are not valid: refused, nothing wraps
static void test_bounds() {
    const size_t es = tier_t::page_size;           // one page: a read at its last byte must not follow the page chain past the end
    const auto file = make_file(8*es);
    tier_t t(4*es);
    CHECK(t.admit(file.data(), file.data(), es));
    const uint32_t h = t.acquire(file.data(), es);
    CHECK(h != tier_t::none);
    uint8_t out[16] = {};
    CHECK(t.read(h, out, es - 1, 1) && out[0] == file[es - 1]);
    CHECK(!t.read(h, out, es - 1, 2));              // two bytes from the last byte
    CHECK(!t.read(h, out, es, 1) && !t.read(h, out, es + 5, 0));
    CHECK(!t.read(h, out, (size_t) -1, 2));         // offset + n would wrap
    CHECK(t.read(h, out, es, 0) );                  // an empty span at the end is fine
    CHECK(!t.read(tier_t::none, out, 0, 1) && !t.read(1000000, out, 0, 1));
    CHECK(!t.read(1, out, 0, 1));                   // not an entry
    t.release(h);
    CHECK(!t.read(h, out, 0, 1));                   // no longer pinned
    t.release(h);                                   // a release without a pin changes nothing
    t.release(tier_t::none);
    // an oversized admission does not wrap the page count
    CHECK(!t.admit(file.data() + es, file.data(), (size_t) -1));
    CHECK(!t.admit(file.data() + es, file.data(), (size_t) -1 - 100));
    CHECK(!t.admit(file.data() + es, file.data(), 5*es));
    CHECK(t.pages_in_use() == 1 && t.stats().entries == 1);
}

// a tier that is disabled (a file was found to differ from its mapping) serves and admits nothing, and drops what it holds as the pins go
static void test_disable() {
    const size_t es = 2*tier_t::page_size;
    const auto file = make_file(10*es);
    tier_t t(6*es);
    for (int e = 0; e < 4; ++e) {
        CHECK(t.admit(file.data() + e*es, file.data() + e*es, es));
    }
    const uint32_t h = t.acquire(file.data(), es);
    CHECK(h != tier_t::none);
    t.disable();
    CHECK(t.is_disabled());
    CHECK(t.stats().entries == 1 && t.pages_in_use() == 2);       // the pinned one stays until released
    CHECK(t.acquire(file.data() + es, es) == tier_t::none && t.acquire(file.data(), es) == tier_t::none);
    CHECK(!t.admit(file.data() + 5*es, file.data() + 5*es, es));
    uint8_t out[8];
    CHECK(t.read(h, out, 0, 8) && memcmp(out, file.data(), 8) == 0); // the copy in progress is still valid
    t.release(h);
    CHECK(t.stats().entries == 0 && t.pages_in_use() == 0);
}

// a disable() while an entry is being filled: the entry is not published into the disabled tier and its pages come back
static void test_disable_while_filling() {
    const size_t es = 2*tier_t::page_size;
    const auto file = make_file(10*es);
    tier_t t(6*es);
    CHECK(t.admit(file.data(), file.data(), es));
    t.test_before_publish = [&] { t.disable(); };
    CHECK(!t.admit(file.data() + es, file.data() + es, es));
    t.test_before_publish = nullptr;
    CHECK(t.stats().entries == 0 && t.pages_in_use() == 0);                       // nothing is held by a disabled tier
    CHECK(t.acquire(file.data() + es, es) == tier_t::none);
}

// an admission that cannot get room (the rest is pinned) evicts nothing
static void test_no_partial_eviction() {
    const size_t es = 2*tier_t::page_size;
    const auto file = make_file(20*es);
    auto at = [&](int e) { return file.data() + (size_t) e*es; };
    tier_t t(4*es);                                 // 4 entries of one size
    for (int e = 0; e < 4; ++e) {
        CHECK(t.admit(at(e), at(e), es));
    }
    const uint32_t h1 = t.acquire(at(1), es);       // three are pinned, entry 0 is the only one that can go
    const uint32_t h2 = t.acquire(at(2), es);
    const uint32_t h3 = t.acquire(at(3), es);
    CHECK(h1 != tier_t::none && h2 != tier_t::none && h3 != tier_t::none);
    CHECK(!t.admit(at(10), at(10), 2*es));          // needs two entries of room: one can be freed, not two
    CHECK(t.contains(at(0), es));                   // so the one that could go was not touched
    CHECK(t.stats().evictions == 0 && t.stats().entries == 4);
    t.release(h1); t.release(h2); t.release(h3);
    CHECK(t.admit(at(10), at(10), 2*es));           // with the pins gone it fits
}

// a context that asks for verification must not use a tier that was built without it
static void test_usable_for() {
    tier_t plain(4*tier_t::page_size), checked(4*tier_t::page_size, true, true);
    CHECK(plain.usable_for(false) && !plain.usable_for(true));
    CHECK(checked.usable_for(false) && checked.usable_for(true));
}

// a hook (or anything between the reservation and the publication) that throws: the reservation is rolled back, the key can be admitted again
static void test_throw_while_filling() {
    const size_t es = 2*tier_t::page_size;
    const auto file = make_file(10*es);
    tier_t t(6*es);
    t.test_before_publish = [] { throw std::runtime_error("injected"); };
    CHECK(!t.admit(file.data(), file.data(), es));
    t.test_before_publish = nullptr;
    CHECK(t.stats().entries == 0 && t.pages_in_use() == 0);
    CHECK(t.admit(file.data(), file.data(), es) && t.contains(file.data(), es));
}

// a failure while the tier is built (an allocation) is not an exception for the caller: the tier is simply not usable
static void test_ctor_failure() {
    tier_t::test_ctor_hook = [] { throw std::bad_alloc(); };
    bool threw = false;
    bool usable = true;
    try {
        tier_t t(8*tier_t::page_size);
        usable = t.ok();
        CHECK(t.capacity() == 0);
        const uint8_t b[16] = {};
        CHECK(!t.admit(b, b, 16) && t.acquire(b, 16) == tier_t::none);
    } catch (...) {
        threw = true;
    }
    tier_t::test_ctor_hook = nullptr;
    CHECK(!threw);
    CHECK(!usable);
    tier_t good(8*tier_t::page_size);
    CHECK(good.ok());
}

// the cap of the tokens of a ubatch that the tier serves: the decision and the parsing of the variable
static void test_max_batch() {
    using T = tier_t;
    CHECK(T::default_max_batch == 1024);
    CHECK(T::serves_batch(1024, 1) && T::serves_batch(1024, 1024) && !T::serves_batch(1024, 1025) && !T::serves_batch(1024, 7000));
    CHECK(T::serves_batch(0, 1) && T::serves_batch(0, 1 << 30)); // 0 = no cap
    CHECK(T::serves_batch(-1, 4096));
    CHECK(T::serves_batch(32, 32) && !T::serves_batch(32, 33));
    bool valid = false;
    CHECK(T::parse_max_batch(nullptr, &valid) == 1024 && valid);
    CHECK(T::parse_max_batch("", &valid) == 1024 && valid);
    CHECK(T::parse_max_batch("0", &valid) == 0 && valid);
    CHECK(T::parse_max_batch("512", &valid) == 512 && valid);
    CHECK(T::parse_max_batch("4096", &valid) == 4096 && valid);
    CHECK(T::parse_max_batch("abc", &valid) == 1024 && !valid);
    CHECK(T::parse_max_batch("-5", &valid) == 1024 && !valid);
    CHECK(T::parse_max_batch("12x", &valid) == 1024 && !valid);
    CHECK(T::parse_max_batch("99999999999999999999999", &valid) == 1024 && !valid);
    CHECK(T::parse_max_batch("512") == 512);
    // the largest value is valid (the overflow check looks at the digit that is added), one more is not
    CHECK(T::parse_max_batch("9223372036854775807", &valid) == INT64_MAX && valid);
    CHECK(T::parse_max_batch("9223372036854775806", &valid) == INT64_MAX - 1 && valid);
    CHECK(T::parse_max_batch("9223372036854775808", &valid) == 1024 && !valid);
    CHECK(T::parse_max_batch("9223372036854775810", &valid) == 1024 && !valid);
    CHECK(T::serves_batch(INT64_MAX, 1025));
}

static void test_off() {
    tier_t t(100); // less than a page: no memory, nothing is admitted or found
    CHECK(!t.ok() && t.capacity() == 0);
    const uint8_t b[16] = {};
    CHECK(!t.admit(b, b, 16));
    CHECK(t.acquire(b, 16) == tier_t::none);
}

int main() {
    test_basic();
    test_bound_and_lru();
    test_pins();
    test_regions_and_split();
    test_read_path();
    test_threads();
    test_fill_policy();
    test_bounds();
    test_disable();
    test_disable_while_filling();
    test_no_partial_eviction();
    test_usable_for();
    test_throw_while_filling();
    test_ctor_failure();
    test_max_batch();
    test_off();
    if (n_failed == 0) {
        printf("test-moe-host-tier: ok\n");
        return 0;
    }
    printf("test-moe-host-tier: %d checks failed\n", n_failed);
    return 1;
}
