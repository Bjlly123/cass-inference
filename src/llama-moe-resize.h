#pragma once

#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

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

// keeping the most valuable experts across a resize
// a slot of the cache holds the exact bytes of one expert of one layer, so what survives a resize is the identity of the experts and the statistics that rank them:
// the new cache is filled with them from the host copy of the model before the first decode
// the selection and the slot assignment are free of any device so that they can be tested without one

// LLAMA_MOE_RESIZE_KEEP: off (the cache restarts empty) unless it is set to a nonzero number
bool llama_moe_resize_keep_enabled(const char * env);

// the value of an expert: its combined recency and frequency count (crf) decayed by the tokens since its last use, with the half-life of the cache
// a crf that is not positive (unused, or NaN) scores 0, an age that is not positive does not decay
float llama_moe_resize_score(float crf, int64_t age, float half_life);

// a resident expert of the old cache
struct llama_moe_keep_candidate {
    int32_t group;    // group of the new cache that caches its layer, a negative group is dropped
    int32_t layer;
    int32_t expert;
    float   score;    // see llama_moe_resize_score
    int64_t last_use; // layer clock at its last use
};

// a kept expert and the slot it gets in its group
struct llama_moe_keep_slot {
    int32_t group;
    int32_t layer;
    int32_t expert;
    int32_t slot;
    int64_t last_use;
};

// the experts to keep, at most capacity[group] per group: the highest scores first, ties go to the later last use, then the lower layer, then the lower expert
// a candidate of a group outside capacity (or with capacity <= 0), or a duplicate of an expert already seen, is dropped
// the result is ordered by group, layer, expert, and the slots of a group are 0, 1, 2, ... in that order: consecutive experts of a layer get consecutive slots
std::vector<llama_moe_keep_slot> llama_moe_resize_select(const std::vector<llama_moe_keep_candidate> & candidates, const std::vector<int32_t> & capacity);

// the order in which the kept experts of a group are put in the recency lists: the least recently used first (ties by slot)
// returns indices into kept, of the entries of this group only
std::vector<size_t> llama_moe_resize_recency_order(const std::vector<llama_moe_keep_slot> & kept, int32_t group);

// everything a seed needs that can throw (it allocates), computed before anything is uploaded or changed:
// the kept experts, the uploads as runs of one layer (a run is kept[first, first + count), the experts of a layer in expert order in consecutive slots)
// and, per group, the order in which the kept experts enter the recency lists
struct llama_moe_keep_plan {
    struct run {
        int32_t group;
        int32_t layer;
        size_t  first;
        size_t  count;
    };
    std::vector<llama_moe_keep_slot> kept;
    std::vector<run>                 runs;
    std::vector<std::vector<size_t>> order; // [group] indices into kept, least recently used first
};

llama_moe_keep_plan llama_moe_resize_plan(const std::vector<llama_moe_keep_candidate> & candidates, const std::vector<int32_t> & capacity);

// the steps of a seed, in the only order that keeps the cache consistent:
//   upload: issue the uploads (may throw after some of them were issued)
//   sync:   wait for every device that may have received an upload (must run whether or not upload threw)
//   commit: set the lookup state to describe the uploaded experts (must not throw in practice; an exception is a failure)
//   reset:  set ALL lookup state of ALL groups back to empty (must not throw)
struct llama_moe_seed_ops {
    std::function<void()> upload;
    std::function<void()> sync;
    std::function<void()> commit;
    std::function<void()> reset;
};

// upload, then sync, then commit; on any failure (the sync always runs) reset, so the cache is either fully seeded or fully empty
// returns true if committed; on false, error says why. never throws
bool llama_moe_seed_run(const llama_moe_seed_ops & ops, std::string & error);

// a seed file: which experts were resident in the cache of an earlier run, best first, to warm the next start
// it stores NO statistics (no counts, no times): a loader makes fresh, valid ones from the rank, so nothing in the file can put the cache in an invalid state
// it stores no expert bytes either (the model has them), so a file made for another model of the same shape only seeds the wrong experts
// layout, little endian: "CIES", u32 version (2), u32 n_identity, u64 identity[n_identity], u32 n_layers, then per layer:
//   i32 il, u32 count, u32 expert[count] (best first); at the end u64 FNV-1a hash of all the bytes before it
struct llama_moe_seed_layer {
    int32_t il = -1;
    std::vector<uint32_t> experts; // resident experts, best first, no duplicates
};

struct llama_moe_seed_file {
    std::vector<uint64_t> identity; // what the cache was built for: the layers and the shapes of their experts, see llama_moe_cache::identity
    std::vector<llama_moe_seed_layer> layers;
};

std::vector<uint8_t> llama_moe_seed_encode(const llama_moe_seed_file & f);

// parses and checks bytes, never reads outside them, never allocates more than the bytes can hold
// false and error set (out is empty) if they are not a complete, intact seed file of this version made for exactly this identity,
// or if a layer appears twice, an expert appears twice in a layer, or a layer lists more than max_expert experts or an expert >= max_expert
bool llama_moe_seed_decode(const uint8_t * data, size_t size, const std::vector<uint64_t> & identity, uint32_t max_expert, llama_moe_seed_file & out, std::string & error);

// the experts of a layer in the order of a file: resident ones, the highest decayed use count first (see llama_moe_resize_score), ties by the later last use then the lower id
// crf, last_use and resident have one entry per expert; non-finite or negative counts rank last
std::vector<uint32_t> llama_moe_seed_rank(const std::vector<float> & crf, const std::vector<int64_t> & last_use, int64_t clock, const std::vector<uint8_t> & resident, float half_life);

// the statistics of a layer of a loaded file, made from the rank alone: the expert at rank r was last used r + 1 clocks before `clock` and has the count of an expert
// that was just filled (1.0), the others are unused (0, -1). clock must be >= the longest list of the file, so every time is >= 0
struct llama_moe_seed_stats {
    std::vector<float>   crf;
    std::vector<int64_t> last_use;
    std::vector<uint8_t> resident;
};
llama_moe_seed_stats llama_moe_seed_synthesize(const std::vector<uint32_t> & experts, uint32_t n_expert, int64_t clock);

// a seed file path must be plain ASCII (every byte 1..127): the loader opens the path in the code page of the process and the writer in UTF-8, which are different files for a name with
// other characters on Windows, so such a path is refused for both loading and saving
bool llama_moe_seed_path_ok(const std::string & path);

// the name of the temporary file for a destination: its directory + ".moe-seed-<pid>-<random>.tmp", different at every call
std::string llama_moe_seed_temp_name(const std::string & path);

// writes bytes to path (see llama_moe_seed_path_ok): a new file with a short unique name (.moe-seed-<pid>-<random>.tmp, not derived from the name of the destination) in the same directory is created exclusively (never an existing file or a link), written, flushed and closed with every step checked,
// then moved over path (MoveFileEx with replace on Windows, rename elsewhere); on any failure the new file is removed and error says why
// a reader that opens path during the replace on Windows can find no file and start cold, which is the safe fallback
bool llama_moe_seed_write_file(const std::string & path, const std::vector<uint8_t> & bytes, std::string & error);

// the workers of a pool take pieces [0, ready) of a batch and set state[i] to a nonzero value when piece i is done (under the mutex, then cv.notify_all)
// blocks until every piece that was handed out is done; never throws. A caller that hands out pieces must call this on EVERY way out of the batch, an exception included,
// before it reuses or frees what the pieces refer to
void llama_moe_wait_done(std::mutex & mutex, std::condition_variable & cv, const std::vector<uint8_t> & state, const size_t & ready);

// FNV-1a 64
uint64_t llama_moe_seed_hash(const uint8_t * data, size_t size, uint64_t h = 14695981039346656037ull);
