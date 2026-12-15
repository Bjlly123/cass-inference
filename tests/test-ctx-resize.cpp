// the sizes and the decision of llama_context_resize_ctx, without a model or a device
// (the rebuild of the memory itself is exercised by test-llama-archs --ctx-resize, and by resizing a loaded model through the server)

#include "llama-ctx-resize.h"

#include <cstdint>
#include <cstdio>
#include <vector>

static int n_failed = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
        n_failed++; \
    } \
} while (0)

static llama_ctx_resize_input base() {
    llama_ctx_resize_input in;
    in.n_ctx_cur = 4096;
    in.n_seq_max = 1;
    in.n_batch   = 2048;
    in.n_ctx_req = 16384;
    in.used      = { 3000 };
    return in;
}

int main() {
    // the sizes follow the rules of the context constructor
    {
        llama_ctx_sizes z;
        CHECK(llama_ctx_resize_sizes(16384, 1, true, z) && z.n_ctx == 16384 && z.n_ctx_seq == 16384);
        CHECK(llama_ctx_resize_sizes(1000, 1, true, z) && z.n_ctx == 1024 && z.n_ctx_seq == 1024);       // padded to 256
        CHECK(llama_ctx_resize_sizes(1, 1, true, z) && z.n_ctx == 256);
        CHECK(llama_ctx_resize_sizes(16384, 4, true, z) && z.n_ctx == 16384 && z.n_ctx_seq == 16384);     // one shared pool
        CHECK(llama_ctx_resize_sizes(16384, 4, false, z) && z.n_ctx == 16384 && z.n_ctx_seq == 4096);     // a pool per sequence
        CHECK(llama_ctx_resize_sizes(10000, 4, false, z) && z.n_ctx_seq == 2560 && z.n_ctx == 10240);     // 10240 / 4, padded: rounded the way the constructor does
        CHECK(llama_ctx_resize_sizes(256, 4, false, z) && z.n_ctx_seq == 256 && z.n_ctx == 1024);         // a part is never below 256
        CHECK(!llama_ctx_resize_sizes(0, 1, true, z));
        CHECK(!llama_ctx_resize_sizes(4096, 0, true, z));
        CHECK(!llama_ctx_resize_sizes(UINT32_MAX, 1, true, z));                                           // the padding overflows 32 bits
        CHECK(llama_ctx_resize_pad256(0) == 0 && llama_ctx_resize_pad256(1) == 256 && llama_ctx_resize_pad256(256) == 256 && llama_ctx_resize_pad256(257) == 512);
    }

    // growing, and the same size
    {
        auto p = llama_ctx_resize_check(base());
        CHECK(p.verdict == LLAMA_CTX_RESIZE_GO && p.sizes.n_ctx == 16384 && p.cells_bound == 3000);
        auto in = base();
        in.n_ctx_req = 4096;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_SAME);
        in.n_ctx_req = 4000;                                  // pads to the current size
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_SAME);
        in.unusable = true;                                   // a context that lost its memory rebuilds at any size, also this one
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO);
    }

    // shrinking: refused below the cells in use, allowed when they fit
    {
        auto in = base();
        in.n_ctx_req = 3072;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO);       // 3000 <= 3072
        in.n_ctx_req = 2816;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_WOULD_LOSE);
        in.used = { 2816 };
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO);       // exactly full is allowed
        in.used = { 2817 };
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_WOULD_LOSE);
    }

    // a shared pool counts the sequences together, a pool per sequence counts the largest
    {
        auto in = base();
        in.n_seq_max = 2;
        in.n_ctx_req = 4096;
        in.n_ctx_cur = 8192;
        in.used      = { 3000, 1000 };
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO && llama_ctx_resize_check(in).cells_bound == 4000);
        in.used      = { 3000, 1500 };
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_WOULD_LOSE);
    }
    {
        auto in = base();
        in.n_seq_max = 2;
        in.n_ctx_cur = 8192;
        in.n_ctx_req = 4096;
        in.used      = { 3000, 1100 };
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_WOULD_LOSE);   // shared pool: 4100 cells do not fit in 4096
        in.unified   = false;                                                       // a pool per sequence: n_ctx_seq = 2048, the largest is 3000
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_WOULD_LOSE);
        in.used      = { 2000, 1100 };
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO && llama_ctx_resize_check(in).cells_bound == 2000 && llama_ctx_resize_check(in).sizes.n_ctx_seq == 2048);
    }

    // the refusals that do not depend on the sizes
    {
        auto in = base();
        in.has_memory = false;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_NO_MEMORY);
        in = base(); in.no_alloc = true;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_NO_ALLOC);
        in = base(); in.optimizer = true;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_OPTIMIZER);
        in = base(); in.shared_memory = true;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_SHARED);
        in = base(); in.n_ctx_req = 0;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_ZERO);
        in = base(); in.n_ctx_req = 1024;                   // below n_batch (2048) with causal attention
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_BATCH);
        in.causal = false;                                  // a non-causal context takes its whole input at once: n_batch is not tied to n_ctx
        CHECK(llama_ctx_resize_check(in).verdict != LLAMA_CTX_RESIZE_BATCH);
        // an empty or negative use counts as nothing
        in = base(); in.used = { -1, 0 };
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO && llama_ctx_resize_check(in).cells_bound == 0);
        // every verdict has a text
        for (int v = 0; v <= (int) LLAMA_CTX_RESIZE_SHARED_CELLS; v++) {
            const char * t = llama_ctx_resize_verdict_text((llama_ctx_resize_verdict) v);
            CHECK(t != nullptr && t[0] != '\0' && t[0] != '?');
        }
    }

    // the refusals that keep the cached keys valid and the copy back possible
    {
        // rope factors: a model that picks long or short factors by n_ctx_seq > n_ctx_orig_yarn must not cross it
        auto in = base();
        in.rope_factors = true; in.n_ctx_orig_yarn = 8192; in.n_ctx_seq_cur = 4096;
        in.n_ctx_req = 16384;                                 // 4096 (short) -> 16384 (long)
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_ROPE);
        in.n_ctx_req = 8192;                                  // 8192 is not above the limit: still short
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO);
        in.n_ctx_req = 8448;                                  // 8448 > 8192: long
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_ROPE);
        in.n_ctx_cur = 16384; in.n_ctx_seq_cur = 16384; in.n_ctx_req = 4096; in.used = { 1000 };   // and back
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_ROPE);
        in.n_ctx_req = 12288;                                 // long -> long
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO);
        in = base(); in.rope_factors = true; in.n_ctx_orig_yarn = 8192; in.n_ctx_seq_cur = 4096; in.n_ctx_req = 16384;
        in.unusable = true;                                   // no memory, no keys: nothing to keep consistent
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO);
        in = base(); in.rope_factors = false; in.n_ctx_orig_yarn = 8192; in.n_ctx_seq_cur = 4096;   // a model without factors does not care
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO);
        // the same size is the same size
        in = base(); in.rope_factors = true; in.n_ctx_orig_yarn = 2048; in.n_ctx_seq_cur = 4096; in.n_ctx_req = 4096;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_SAME);

        // a sliding-window cache that is not full size
        in = base(); in.swa_reduced = true;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_SWA);
        in.n_ctx_req = 4096;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_SAME);

        // shared cells, grow or shrink
        in = base(); in.cells_shared = true; in.n_seq_max = 2; in.used = { 3000, 3000 };
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_SHARED_CELLS);
        in.n_ctx_req = 3072;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_SHARED_CELLS);
        in.cells_shared = false;
        in.n_ctx_req = 16384;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_GO);
        // the refusals that do not depend on the model come first
        in = base(); in.optimizer = true; in.swa_reduced = true; in.cells_shared = true;
        CHECK(llama_ctx_resize_check(in).verdict == LLAMA_CTX_RESIZE_OPTIMIZER);
    }

    if (n_failed == 0) {
        printf("test-ctx-resize: all checks passed\n");
        return 0;
    }
    fprintf(stderr, "test-ctx-resize: %d check(s) failed\n", n_failed);
    return 1;
}
