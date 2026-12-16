#pragma once

// a bounded host-memory tier of experts between the device expert cache and the direct I/O reader of the MoE cache, see docs/cie/host-tier.md
// no dependency on ggml or on the rest of the library: the storage, the LRU, the pins and the regions are plain code, so that they can be tested alone
//
// - the host memory is allocated once, in pages, and never grows: capacity() is the bound, whatever is admitted
// - an entry is the bytes of one expert (one expert tensor, one expert index), keyed by the address of its first byte in the model mapping, which is unique
//   for the life of the model; entries have the size of their tensor's experts, spread over as many pages as they need
// - a hit is acquired (pinned) before its bytes are copied out and released after: a pinned entry is never evicted, so a copy never reads pages that were reused
// - an admission reserves its pages under the lock, copies the bytes outside of it (the entry is invisible and not evictable until it is complete) and then
//   publishes it at the most recently used end; the victims are the least recently used entries that are not pinned
// - everything here is thread safe: the read threads of the direct I/O reader admit, the thread that decodes acquires and releases

#include "llama-moe-stats.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

class llama_moe_host_tier {
public:
    static constexpr size_t   page_size = 32*1024;
    static constexpr uint32_t none      = UINT32_MAX; // no entry

    // the tier holds at most capacity_bytes rounded down to whole pages; ok() is false if the memory could not be had (nothing is then admitted or found)
    // the policy and the verification are fixed at construction: read by the read threads without a lock
    explicit llama_moe_host_tier(size_t capacity_bytes, bool evict_lru = true, bool verify_bytes = false) : verify(verify_bytes), evicting(evict_lru) {
        n_pages = capacity_bytes/page_size;
        if (n_pages == 0 || n_pages >= (size_t) none) {
            n_pages = 0;
            return;
        }
        mem = (uint8_t *) std::malloc(n_pages*page_size);
        if (mem == nullptr) {
            n_pages = 0;
            return;
        }
        page_next.assign(n_pages, none);
        for (size_t i = 0; i < n_pages; ++i) {
            page_next[i] = i + 1 < n_pages ? (uint32_t) (i + 1) : none; // the free pages are a chain, taken in ascending order
        }
        free_head = 0;
        n_free    = n_pages;
        free_entries.reserve(n_pages); // an eviction never allocates
        entries.reset(new entry[n_pages]); // an entry has at least one page: fixed, so that the lock-free read of a pinned entry never sees a reallocation
    }

    ~llama_moe_host_tier() {
        std::free(mem);
    }

    llama_moe_host_tier(const llama_moe_host_tier &) = delete;
    llama_moe_host_tier & operator=(const llama_moe_host_tier &) = delete;

    bool   ok() const { return mem != nullptr; }
    size_t capacity() const { return n_pages*page_size; }

    // ---- the experts of the model, to find an expert from an address in the mapping ----

    // a tensor of experts in the mapping: [base, base + n_expert*expert_size)
    // idempotent for a base, a region that overlaps another is refused (false)
    bool add_region(const uint8_t * base, size_t n_expert, size_t expert_size) {
        if (base == nullptr || n_expert == 0 || expert_size == 0) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mutex_regions);
        const region r{ base, n_expert, expert_size };
        auto it = std::lower_bound(regions.begin(), regions.end(), r, [](const region & a, const region & b) { return a.base < b.base; });
        if (it != regions.end() && it->base == base) {
            return it->expert_size == expert_size && it->n_expert == n_expert;
        }
        if (it != regions.end() && base + n_expert*expert_size > it->base) {
            return false;
        }
        if (it != regions.begin() && (it - 1)->base + (it - 1)->n_expert*(it - 1)->expert_size > base) {
            return false;
        }
        regions.insert(it, r);
        return true;
    }

    struct expert_ref {
        const uint8_t * addr; // of the first byte of the expert
        size_t          size;
        int64_t         index; // in its tensor
    };

    // the experts that lie entirely in [p, p + n): the first one and how many, 0 if none (the region is not known or p is past it)
    // an expert is whole only if the range covers all of its bytes; the pad that a copy adds after a run of experts is not
    size_t whole_experts(const uint8_t * p, size_t n, expert_ref & first) const {
        std::lock_guard<std::mutex> lock(mutex_regions);
        auto it = std::upper_bound(regions.begin(), regions.end(), p, [](const uint8_t * x, const region & r) { return x < r.base; });
        if (it == regions.begin()) {
            return 0;
        }
        --it;
        const size_t end_r = it->n_expert*it->expert_size;
        const size_t off   = (size_t) (p - it->base);
        if (off >= end_r) {
            return 0;
        }
        const size_t es   = it->expert_size;
        const size_t e0   = (off + es - 1)/es;                  // the first expert that starts in the range
        const size_t e1   = std::min(off + n, end_r)/es;        // one past the last expert that ends in the range
        if (e1 <= e0) {
            return 0;
        }
        first = { it->base + e0*es, es, (int64_t) e0 };
        return e1 - e0;
    }

    // the length of the piece of a read that starts at p and may have up to n bytes, when more bytes follow it: shortened to end at the end of an expert, so that no
    // expert is cut between two pieces (an expert that is in one piece can be admitted when the piece is read); n if p is not in a region or no expert end lies in (p, p + n]
    size_t cut_at_expert(const uint8_t * p, size_t n) const {
        std::lock_guard<std::mutex> lock(mutex_regions);
        auto it = std::upper_bound(regions.begin(), regions.end(), p, [](const uint8_t * x, const region & r) { return x < r.base; });
        if (it == regions.begin()) {
            return n;
        }
        --it;
        const size_t off = (size_t) (p - it->base);
        const size_t end = it->n_expert*it->expert_size;
        if (off >= end) {
            return n;
        }
        const size_t b = std::min(off + n, end)/it->expert_size*it->expert_size; // the last expert end that is not after the piece
        return b > off ? b - off : n;
    }

    static uint64_t key_of(const uint8_t * addr) { return (uint64_t) (uintptr_t) addr; }

    // ---- lookups ----

    // the entry of the expert at addr with these size, pinned and moved to the most recently used end; none if it is not there (or not complete)
    uint32_t acquire(const uint8_t * addr, size_t size) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = map.find(key_of(addr));
        if (disabled || it == map.end() || entries[it->second].state != ready || entries[it->second].size != size) {
            return none;
        }
        entry & e = entries[it->second];
        e.pins++;
        lru_unlink(it->second);
        lru_push_front(it->second);
        return it->second;
    }

    // one more pin on an entry that is pinned
    void pin_again(uint32_t h) {
        std::lock_guard<std::mutex> lock(mutex);
        if (h < n_pages) {
            entries[h].pins++;
        }
    }

    void release(uint32_t h) {
        std::lock_guard<std::mutex> lock(mutex);
        if (h >= n_pages) {
            return;
        }
        entry & e = entries[h];
        if (e.pins > 0) {
            e.pins--;
        }
        if (disabled && e.pins == 0 && e.state == ready) {
            evict(h);
        }
    }

    // no entry is served or admitted any more and what is held is dropped (the pinned entries when their last pin is released): a file of the model was found
    // to differ from its mapping, or an entry from the tier did
    void disable() {
        std::lock_guard<std::mutex> lock(mutex);
        disabled = true;
        for (uint32_t v = lru_tail; v != none; ) {
            const uint32_t prev = entries[v].prev;
            if (entries[v].pins == 0) {
                evict(v);
            }
            v = prev;
        }
    }

    bool is_disabled() const {
        std::lock_guard<std::mutex> lock(mutex);
        return disabled;
    }

    // a peek: no pin, no change of the order
    bool contains(const uint8_t * addr, size_t size) const {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = map.find(key_of(addr));
        return it != map.end() && entries[it->second].state == ready && entries[it->second].size == size;
    }

    // the bytes [offset, offset + n) of a pinned entry; false (nothing is copied) if the handle is not a pinned entry or the span is not inside it
    bool read(uint32_t h, uint8_t * dst, size_t offset, size_t n) const {
        if (h >= n_pages) {
            return false;
        }
        const entry & e = entries[h]; // pinned: its pages and size do not change
        if (e.state != ready || e.pins <= 0 || offset > e.size || n > e.size - offset) {
            return false;
        }
        uint32_t page = e.first_page;
        for (size_t skip = offset/page_size; skip > 0 && page != none; --skip) {
            page = page_next[page];
        }
        size_t in   = offset % page_size;
        size_t done = 0;
        while (done < n) {
            if (page == none) {
                return false;
            }
            const size_t c = std::min(n - done, page_size - in);
            std::memcpy(dst + done, mem + (size_t) page*page_size + in, c);
            done += c;
            in = 0;
            page = page_next[page];
        }
        return true;
    }

    // ---- admissions ----

    // puts the expert at addr with these bytes in the tier, evicting the least recently used entries that are not pinned if there is no room
    // true if it is in the tier afterwards (also if it was already), false if there was no room, the tier is disabled, or an allocation failed (nothing is changed then)
    bool admit(const uint8_t * addr, const uint8_t * src, size_t size) noexcept {
        if (!ok() || size == 0 || size > n_pages*page_size) {
            if (ok() && size != 0) {
                std::lock_guard<std::mutex> lock(mutex);
                c_rejected++;
            }
            return false;
        }
        try {
            return admit_impl(addr, src, size);
        } catch (...) {
            return false;
        }
    }

    // ---- counters ----

    void count_hit(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        c_hits++;
        c_hit_bytes += bytes;
    }

    void count_miss() {
        std::lock_guard<std::mutex> lock(mutex);
        c_misses++;
    }

    void count_verify_bad() {
        std::lock_guard<std::mutex> lock(mutex);
        c_verify_bad++;
    }

    const bool verify;   // compare what is admitted and what is taken with the mapping (tests)
    const bool evicting; // false: the tier only fills (an expert that does not fit is not admitted, nothing is replaced)

    // the report: counters since the tier was created or since mark_reset(), capacity and use as they are now
    llama_moe_host_tier_stats stats() const {
        std::lock_guard<std::mutex> lock(mutex);
        llama_moe_host_tier_stats s;
        s.present   = true;
        s.verify    = verify;
        s.policy_fill = !evicting;
        s.capacity  = n_pages*page_size;
        s.used      = bytes_held;
        s.entries   = n_entries;
        s.hits      = c_hits - base.hits;
        s.misses    = c_misses - base.misses;
        s.hit_bytes = c_hit_bytes - base.hit_bytes;
        s.fills     = c_fills - base.fills;
        s.fill_bytes = c_fill_bytes - base.fill_bytes;
        s.evictions = c_evictions - base.evictions;
        s.evict_bytes = c_evict_bytes - base.evict_bytes;
        s.rejected  = c_rejected - base.rejected;
        s.verify_bad = c_verify_bad - base.verify_bad;
        return s;
    }

    void mark_reset() {
        std::lock_guard<std::mutex> lock(mutex);
        base.hits = c_hits; base.misses = c_misses; base.hit_bytes = c_hit_bytes;
        base.fills = c_fills; base.fill_bytes = c_fill_bytes;
        base.evictions = c_evictions; base.evict_bytes = c_evict_bytes;
        base.rejected = c_rejected; base.verify_bad = c_verify_bad;
    }

    // the pages that are in use, for tests: never more than capacity()/page_size
    size_t pages_in_use() const {
        std::lock_guard<std::mutex> lock(mutex);
        return pages_used;
    }

private:
    enum : uint8_t { unused = 0, filling = 1, ready = 2 };

    struct entry {
        uint64_t key   = 0;
        size_t   size  = 0;
        uint32_t first_page = none; // its pages are a chain through page_next
        size_t   n_pages   = 0;
        uint32_t prev = none;   // towards the most recently used end
        uint32_t next = none;
        int32_t  pins = 0;
        uint8_t  state = unused;
    };

    struct region {
        const uint8_t * base;
        size_t          n_expert;
        size_t          expert_size;
    };

    bool admit_impl(const uint8_t * addr, const uint8_t * src, size_t size) {
        const size_t need = size/page_size + (size % page_size != 0); // no overflow: size <= capacity
        uint32_t idx = none;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (disabled) {
                return false;
            }
            const auto it = map.find(key_of(addr));
            if (it != map.end()) {
                if (entries[it->second].state == ready && entries[it->second].size == size) {
                    lru_unlink(it->second);
                    lru_push_front(it->second);
                    return true;
                }
                return false; // being filled by another thread, or the size changed (not the same expert)
            }
            // the allocation that can fail is done first, before a page is taken or an entry evicted
            map.reserve(map.size() + 1);
            while (n_free < need) {
                if (!evicting) {
                    c_rejected++; // "fill": the tier keeps what it has
                    return false;
                }
                uint32_t v = lru_tail;
                while (v != none && entries[v].pins > 0) {
                    v = entries[v].prev;
                }
                if (v == none) {
                    c_rejected++;
                    return false;
                }
                evict(v);
            }
            idx = take_entry();
            entry & e = entries[idx];
            e.key   = key_of(addr);
            e.size  = size;
            e.state = filling;
            e.pins  = 0;
            // the entry takes the first need pages of the chain of the free pages, and keeps them as a chain of its own
            e.first_page = free_head;
            uint32_t last = free_head;
            for (size_t i = 1; i < need; ++i) {
                last = page_next[last];
            }
            free_head = page_next[last];
            page_next[last] = none;
            n_free   -= need;
            e.n_pages = need;
            try {
                map[e.key] = idx;
            } catch (...) {
                give_pages(e);
                e.state = unused;
                free_entries.push_back(idx); // reserved
                throw;
            }
            pages_used += need;
        }
        // the entry is in the map but not ready: no lookup finds it, no victim search sees it (it is not in the list)
        {
            // the pages of a filling entry are touched by this thread only
            uint32_t page = entries[idx].first_page;
            for (size_t i = 0; i < need; ++i) {
                std::memcpy(mem + (size_t) page*page_size, src + i*page_size, std::min(page_size, size - i*page_size));
                page = page_next[page];
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            entries[idx].state = ready;
            lru_push_front(idx);
            c_fills++;
            c_fill_bytes += size;
            bytes_held += size;
            n_entries++;
        }
        return true;
    }

    // the pages of an entry go back to the head of the chain of the free pages
    void give_pages(entry & e) {
        uint32_t page = e.first_page;
        for (size_t i = 0; i < e.n_pages; ++i) {
            const uint32_t nxt = page_next[page];
            page_next[page] = free_head;
            free_head = page;
            page = nxt;
        }
        n_free += e.n_pages;
        e.n_pages = 0;
    }

    // with the mutex
    void lru_unlink(uint32_t i) {
        entry & e = entries[i];
        if (e.prev != none) { entries[e.prev].next = e.next; } else if (lru_head == i) { lru_head = e.next; }
        if (e.next != none) { entries[e.next].prev = e.prev; } else if (lru_tail == i) { lru_tail = e.prev; }
        e.prev = e.next = none;
    }

    void lru_push_front(uint32_t i) {
        entry & e = entries[i];
        e.prev = none;
        e.next = lru_head;
        if (lru_head != none) { entries[lru_head].prev = i; }
        lru_head = i;
        if (lru_tail == none) { lru_tail = i; }
    }

    void evict(uint32_t v) {
        entry & e = entries[v];
        lru_unlink(v);
        pages_used -= e.n_pages;
        c_evictions++;
        c_evict_bytes += e.size;
        bytes_held -= e.size;
        n_entries--;
        map.erase(e.key);
        e.state = unused;
        give_pages(e);
        free_entries.push_back(v); // reserved
    }

    uint32_t take_entry() {
        if (!free_entries.empty()) {
            const uint32_t i = free_entries.back();
            free_entries.pop_back();
            entries[i] = entry();
            return i;
        }
        return n_entry_slots++; // fewer than n_pages entries are live, each has a page
    }

    uint8_t *             mem = nullptr;
    size_t                n_pages = 0;
    std::vector<uint32_t> page_next;       // of each page: the next page of its entry, or of the free chain
    uint32_t              free_head = none;
    size_t                n_free = 0;

    mutable std::mutex    mutex;
    std::unique_ptr<entry[]> entries;      // n_pages of them
    size_t                n_entry_slots = 0;
    std::vector<uint32_t> free_entries;
    bool                  disabled = false;
    std::unordered_map<uint64_t, uint32_t> map;
    uint32_t              lru_head = none; // most recently used
    uint32_t              lru_tail = none; // least recently used
    size_t                pages_used = 0;
    uint64_t              bytes_held = 0;
    uint64_t              n_entries  = 0;

    uint64_t c_hits = 0, c_misses = 0, c_hit_bytes = 0, c_fills = 0, c_fill_bytes = 0, c_evictions = 0, c_evict_bytes = 0, c_rejected = 0, c_verify_bad = 0;
    llama_moe_host_tier_stats base;

    mutable std::mutex    mutex_regions;
    std::vector<region>   regions;
};
