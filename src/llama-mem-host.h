#pragma once

// the host memory that the consumers of this process keep for the memory plan's host domain (LLAMA_MEM_HOST_BUDGET_MIB, 0 or unset: no ceiling):
// the expert host tier and the KV cache on the host tier. A consumer reports what it holds under its own address (0 removes it) and asks what the others hold before it allocates,
// so that the ceiling is enforced where the allocation is made (at startup and in a relocation), not only where the server plans
// a ledger of the process: nothing here allocates device memory or changes what a consumer does when no ceiling is set

#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>

enum llama_mem_host_owner_kind {
    LLAMA_MEM_HOST_OWNER_EXPERT_TIER = 0,
    LLAMA_MEM_HOST_OWNER_KV          = 1,
};

namespace llama_mem_host {

inline uint64_t budget_bytes() {
    const char * env = std::getenv("LLAMA_MEM_HOST_BUDGET_MIB");
    if (env == nullptr || *env == '\0') {
        return 0;
    }
    const long long mib = std::atoll(env);
    return mib > 0 ? (uint64_t) mib*1024ull*1024ull : 0;
}

struct ledger {
    std::mutex mutex;
    std::map<const void *, std::pair<int, uint64_t>> held;
};

// never destroyed: an owner that lives in a static of the program (a model kept by a library client) is freed after the statics of this translation unit,
// and its destructor writes here
inline ledger & get() {
    static ledger * l = new ledger;
    return *l;
}

// what `owner` holds now (0 removes it)
inline void set(const void * owner, int kind, uint64_t bytes) {
    ledger & l = get();
    std::lock_guard<std::mutex> lock(l.mutex);
    if (bytes == 0) {
        l.held.erase(owner);
    } else {
        l.held[owner] = { kind, bytes };
    }
}

// what the other owners hold
inline uint64_t total_except(const void * owner) {
    ledger & l = get();
    std::lock_guard<std::mutex> lock(l.mutex);
    uint64_t t = 0;
    for (const auto & [o, kb] : l.held) {
        if (o != owner) {
            t += kb.second;
        }
    }
    return t;
}

// what the owners of one kind hold (the expert host tier of every model of the process, whether or not a cache of a context still points to it)
inline uint64_t total_kind(int kind) {
    ledger & l = get();
    std::lock_guard<std::mutex> lock(l.mutex);
    uint64_t t = 0;
    for (const auto & [o, kb] : l.held) {
        if (kb.first == kind) {
            t += kb.second;
        }
    }
    return t;
}

// how much `owner` may hold: the budget less what the others hold; UINT64_MAX without a budget
inline uint64_t room_for(const void * owner) {
    const uint64_t b = budget_bytes();
    if (b == 0) {
        return UINT64_MAX;
    }
    const uint64_t o = total_except(owner);
    return b > o ? b - o : 0;
}

// reserve `bytes` for `owner` if the budget leaves them (the check and the entry are one step under the mutex, so that two owners cannot both pass); false: nothing was changed
inline bool try_reserve(const void * owner, int kind, uint64_t bytes) {
    const uint64_t b = budget_bytes();
    ledger & l = get();
    std::lock_guard<std::mutex> lock(l.mutex);
    if (b > 0) {
        uint64_t o = 0;
        for (const auto & [p, kb] : l.held) {
            if (p != owner) {
                o += kb.second;
            }
        }
        if (o > b || bytes > b - o) {
            return false;
        }
    }
    if (bytes == 0) {
        l.held.erase(owner);
    } else {
        l.held[owner] = { kind, bytes };
    }
    return true;
}

// reserve for `owner` what the budget leaves of a request, in one step (the expert tier is clamped to it before it allocates); returns what was reserved
inline uint64_t reserve_upto(const void * owner, int kind, uint64_t requested) {
    const uint64_t b = budget_bytes();
    ledger & l = get();
    std::lock_guard<std::mutex> lock(l.mutex);
    uint64_t granted = requested;
    if (b > 0) {
        uint64_t o = 0;
        for (const auto & [p, kb] : l.held) {
            if (p != owner) {
                o += kb.second;
            }
        }
        granted = std::min(requested, o < b ? b - o : (uint64_t) 0);
    }
    if (granted == 0) {
        l.held.erase(owner);
    } else {
        l.held[owner] = { kind, granted };
    }
    return granted;
}

// gives the entry of its owner back when it is destroyed. Declared before the members that hold the memory, it is destroyed after them: the charge is released once the buffers are freed
struct charge {
    const void * owner;
    explicit charge(const void * o) : owner(o) {}
    charge(const charge &) = delete;
    charge & operator=(const charge &) = delete;
    ~charge() { set(owner, 0, 0); }
};

} // namespace llama_mem_host
