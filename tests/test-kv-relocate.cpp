// KV tiers (LLAMA_KV_HOST_MIB): the K and V of layers move to a bounded host allocation and back, docs/cie/kv-tiers.md
// run on the CPU backend with the generated test models: "device" and "host" are both host memory there, so this proves the bytes and the logic
// (that every byte, cell and position survives, that the next decode is the same as one that never moved, and that a failure leaves the context refused but recoverable)
// it does not prove that device memory is released: that is measured on the device
//
// usage: test-kv-relocate --models <dir with the generated models>   (llama-dense.gguf, qwen35-dense.gguf, qwen4exp-moe.gguf, jamba-dense.gguf, gemma3-dense.gguf are used when present)

#include "llama.h"
#include "llama-cpp.h"
#include "common.h"
#include "../src/llama-ext.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

static int n_failed = 0;
static int n_checks = 0;
static std::string g_where;

#define CHECK(cond) do { \
    n_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s] %s:%d: %s\n", g_where.c_str(), __FILE__, __LINE__, #cond); \
        n_failed++; \
    } \
} while (0)

static void set_env(const char * key, const char * value) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value) {
        setenv(key, value, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static bool g_verbose = false;

static void log_cb(ggml_log_level level, const char * text, void *) {
    // the failures log errors on purpose: shown with -v
    (void) level;
    if (g_verbose) {
        fputs(text, stderr);
    }
}

// the integer of "key": in the JSON of llama_kv_tier_info, -1 if it is not there
static long long jnum(const std::string & j, const char * key) {
    const std::string k = std::string("\"") + key + "\":";
    const size_t p = j.find(k);
    if (p == std::string::npos) {
        return -1;
    }
    return atoll(j.c_str() + p + k.size());
}

static bool jbool(const std::string & j, const char * key) {
    const std::string k = std::string("\"") + key + "\":true";
    return j.find(k) != std::string::npos;
}

struct cfg_t {
    const char *      name;
    const char *      file;
    ggml_type         type_k = GGML_TYPE_F16;
    ggml_type         type_v = GGML_TYPE_F16;
    llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_AUTO;
    bool              multi_layer = false; // the model has at least two layers with a KV cache: the failure steps that need a second layer are asserted
    bool              tiers = true;        // the memory type supports tiers (an iSWA cache does not: the calls are refused)
    bool              indexer = false;     // the memory has an indexer cache next to the attention cache
};

static llama_context_ptr make_ctx(llama_model * model, const cfg_t & cfg, uint32_t n_ctx) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx           = n_ctx;
    p.n_batch         = 64;
    p.n_ubatch        = 32;
    p.n_threads       = 2;
    p.n_threads_batch = 2;
    p.n_seq_max       = 1;
    p.kv_unified      = true;
    p.swa_full        = true;
    p.type_k          = cfg.type_k;
    p.type_v          = cfg.type_v;
    p.flash_attn_type = cfg.fa;
    return llama_context_ptr(llama_init_from_model(model, p));
}

struct step_t {
    std::vector<llama_token> tokens;
    llama_pos pos0;
};

// decodes the step, every token is an output; returns the logits of all outputs, or empty if the decode was refused (status in *ret)
static std::vector<float> decode_step(llama_context * ctx, const step_t & s, int * ret = nullptr) {
    common_batch batch(ctx);
    for (size_t i = 0; i < s.tokens.size(); ++i) {
        batch.add(s.tokens[i], s.pos0 + (llama_pos) i, 0, true);
    }
    const int r = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (ret) {
        *ret = r;
    }
    std::vector<float> out;
    if (r != 0) {
        return out;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (size_t i = 0; i < s.tokens.size(); ++i) {
        const float * l = llama_get_logits_ith(ctx, (int32_t) i);
        out.insert(out.end(), l, l + n_vocab);
    }
    return out;
}

static std::vector<uint8_t> seq_state(llama_context * ctx) {
    const size_t n = llama_state_seq_get_size(ctx, 0);
    std::vector<uint8_t> v(n);
    const size_t w = llama_state_seq_get_data(ctx, v.data(), n, 0);
    v.resize(w);
    return v;
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return !a.empty() && a.size() == b.size() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

static std::string info_of(llama_context * ctx) {
    return llama_kv_tier_info(ctx);
}

static void test_model(const std::string & dir, const cfg_t & cfg) {
    const std::string path = dir + "/" + cfg.file;
    if (!std::filesystem::exists(path)) {
        printf("%-28s SKIP (no %s)\n", cfg.name, cfg.file);
        return;
    }
    g_where = cfg.name;
    const int failed_before = n_failed;
    const int checks_before = n_checks;

    // the tiers are read when the context is created: nothing is set while the reference is made
    set_env("LLAMA_KV_HOST_MIB", nullptr);
    set_env("LLAMA_KV_RELOCATE_VERIFY", nullptr);
    set_env("LLAMA_KV_RELOCATE_POISON", nullptr);
    set_env("LLAMA_KV_RELOCATE_FAIL", nullptr);
    set_env("LLAMA_KV_GROW_INPLACE", nullptr);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mp));
    if (!model) {
        CHECK(false && "model load");
        return;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    // the steps: a prompt in two batches, then single tokens
    std::vector<step_t> steps;
    {
        std::mt19937 rng(1234);
        std::uniform_int_distribution<llama_token> dist(0, n_vocab - 1);
        llama_pos pos = 0;
        for (int n : { 24, 17 }) {
            step_t s; s.pos0 = pos;
            for (int i = 0; i < n; ++i) { s.tokens.push_back(dist(rng)); }
            pos += n;
            steps.push_back(s);
        }
        for (int i = 0; i < 40; ++i) {
            step_t s; s.pos0 = pos++;
            s.tokens.push_back(dist(rng));
            steps.push_back(s);
        }
    }

    // the reference: a context that never moves (and has none of the tier variables)
    llama_context_ptr ref = make_ctx(model.get(), cfg, 512);
    if (!ref || llama_get_memory(ref.get()) == nullptr) {
        printf("%-28s SKIP (context)\n", cfg.name);
        return;
    }
    std::vector<std::vector<float>>   ref_logits;
    std::vector<std::vector<uint8_t>> ref_state; // the state after each step
    for (const auto & s : steps) {
        ref_logits.push_back(decode_step(ref.get(), s));
        ref_state.push_back(seq_state(ref.get()));
        CHECK(!ref_logits.back().empty());
    }
    // without the variable the functions refuse and nothing changes
    {
        llama_context_ptr off = make_ctx(model.get(), cfg, 512);
        CHECK(llama_kv_relocate(off.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == -1);
        CHECK(!jbool(info_of(off.get()), "enabled"));
        CHECK(llama_kv_tier_host_bytes(off.get()) == 0);
        CHECK(same_bits(decode_step(off.get(), steps[0]), ref_logits[0]));
    }

    // the context under test
    set_env("LLAMA_KV_HOST_MIB", "256");
    set_env("LLAMA_KV_RELOCATE_VERIFY", "1");   // every move reads both sides back and compares
    set_env("LLAMA_KV_RELOCATE_POISON", "1");   // the old bytes are overwritten before they are freed: what reads back right came from the copy
    llama_context_ptr t = make_ctx(model.get(), cfg, 512);
    CHECK(t != nullptr);
    if (!t) {
        return;
    }

    if (!cfg.tiers) {
        // a memory type without tiers: refused, the context works as before
        CHECK(!jbool(info_of(t.get()), "enabled"));
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == -1);
        CHECK(same_bits(decode_step(t.get(), steps[0]), ref_logits[0]));
        printf("%-28s OK   refused (no tiers for this memory type), %d checks\n", cfg.name, n_checks - checks_before);
        return;
    }

    CHECK(jbool(info_of(t.get()), "enabled"));
    const long long n_layers = jnum(info_of(t.get()), "layers");
    if (g_verbose) { fprintf(stderr, "[%s] %s\n", cfg.name, info_of(t.get()).c_str()); }
    CHECK(n_layers >= 1);
    CHECK(!cfg.multi_layer || n_layers >= 2);
    const long long dev_bytes_all = jnum(info_of(t.get()), "device_bytes");
    CHECK(dev_bytes_all > 0);
    CHECK(jnum(info_of(t.get()), "host_bytes") == 0);
    CHECK(llama_kv_tier_device_bytes(t.get()) == (size_t) dev_bytes_all);

    size_t s_done = 0; // the steps decoded on t
    const auto run_step = [&](bool check = true) {
        int r = -1;
        const auto lg = decode_step(t.get(), steps[s_done], &r);
        CHECK(r == 0);
        if (check) {
            CHECK(same_bits(lg, ref_logits[s_done]));
            CHECK(seq_state(t.get()) == ref_state[s_done]);
        }
        s_done++;
    };
    const auto state_is_ref = [&]() {
        return seq_state(t.get()) == ref_state[s_done - 1];
    };

    run_step();
    run_step();

    // 1. all layers to the host tier and back
    {
        const std::vector<uint8_t> before = seq_state(t.get());
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
        std::string inf = info_of(t.get());
        CHECK(jbool(inf, "on_host"));
        CHECK(jnum(inf, "layers_host") == n_layers);
        CHECK(jnum(inf, "device_bytes") == 0);
        CHECK(jnum(inf, "host_bytes") == dev_bytes_all);                       // the host holds what the device held
        CHECK(jnum(inf, "restore_bytes") == dev_bytes_all);
        CHECK(llama_kv_tier_host_bytes(t.get()) == (size_t) dev_bytes_all && llama_kv_tier_device_bytes(t.get()) == 0);
        CHECK(seq_state(t.get()) == before);                                    // the cells, the positions and the K and V bytes of the sequence
        CHECK(state_is_ref());
        CHECK(llama_memory_seq_pos_max(llama_get_memory(t.get()), 0) == steps[1].pos0 + (llama_pos) steps[1].tokens.size() - 1);
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 0); // already there
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 1);
        inf = info_of(t.get());
        CHECK(!jbool(inf, "on_host") && jnum(inf, "layers_host") == 0 && jnum(inf, "host_bytes") == 0 && jnum(inf, "device_bytes") == dev_bytes_all);
        CHECK(seq_state(t.get()) == before);
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 0);
    }
    run_step(); // the next decode after a round trip: the same logits as the reference, bit for bit

    // 2. repeated cycles: to the host, then back by the call or by the next decode (demand restore)
    for (int c = 0; c < 10 && s_done < steps.size(); ++c) {
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
        CHECK(state_is_ref());
        if (c % 2 == 0) {
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 1);
        } else {
            const long long d0 = jnum(info_of(t.get()), "demand_restores");
            run_step(); // restores the layers first
            CHECK(jnum(info_of(t.get()), "demand_restores") == d0 + 1);
            CHECK(jnum(info_of(t.get()), "layers_host") == 0);
            continue;
        }
        run_step();
    }
    CHECK(jnum(info_of(t.get()), "to_host") >= 10);

    // 3. one layer
    {
        // a layer that holds KV (the recurrent layers of a hybrid model do not: that is refused)
        int32_t il = -1;
        for (int32_t i = 0; i < llama_model_n_layer(model.get()); ++i) {
            if (llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, &i, 1) == 1) {
                il = i;
                break;
            }
            CHECK(jnum(info_of(t.get()), "layers_host") == 0);
        }
        CHECK(il >= 0);
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, &il, 1) == 1);
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, &il, 1) == 1);
        std::string inf = info_of(t.get());
        CHECK(jnum(inf, "layers_host") >= 1 && jnum(inf, "layers_host") <= n_layers);   // (a hybrid model with an indexer cache has the layer in both caches)
        CHECK(jnum(inf, "device_bytes") + jnum(inf, "host_bytes") == dev_bytes_all);
        CHECK(jnum(inf, "host_bytes") > 0);
        CHECK(state_is_ref());
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, &il, 1) == 0);
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, &il, 1) == 1);
        CHECK(jnum(info_of(t.get()), "layers_host") == 0);
        CHECK(state_is_ref());
        // and a decode restores it on demand
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, &il, 1) == 1);
        run_step();
        CHECK(jnum(info_of(t.get()), "layers_host") == 0);
        // refusals: layers that are not in the model, or hold no KV
        const int32_t bad = -1, far = 100000;
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, &bad, 1) == -1);
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, &far, 1) == -1);
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 3) == -1);
        CHECK(llama_kv_relocate(t.get(), (llama_kv_tier) 7, nullptr, 0) == -1);
        CHECK(jnum(info_of(t.get()), "layers_host") == 0);
        run_step();
    }

    // 4. failures to the host tier: the layers that were moved are put back, nothing changed, the context goes on
    for (const char * hook : { "alloc:0", "alloc:1", "copy:1", "verify:0" }) {
        set_env("LLAMA_KV_RELOCATE_FAIL", hook);
        const int r = llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0);
        set_env("LLAMA_KV_RELOCATE_FAIL", nullptr);
        const std::string inf = info_of(t.get());
        if (strcmp(hook, "alloc:0") == 0 || strcmp(hook, "verify:0") == 0 || cfg.multi_layer) {
            // the layer that fails exists: refused
            CHECK(r == -1);
            CHECK(jnum(inf, "layers_host") == 0 && !jbool(inf, "on_host"));
            CHECK(inf.find("\"last_error\":\"\"") == std::string::npos);
            CHECK(state_is_ref());
        } else {
            CHECK(r == 1 || r == -1);
            if (r == 1) {
                CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 1);
            }
        }
        CHECK(jnum(info_of(t.get()), "layers_host") == 0);
        run_step(); // decodes as if nothing happened
    }

    // 5. failures to restore: the context is refused but recoverable, the host copy is kept, a later restore works
    for (const char * hook : { "alloc:0", "alloc:1", "copy:0", "verify:1" }) {
        CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
        const std::vector<uint8_t> before = seq_state(t.get());
        const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(t.get()), 0);
        const long long failed0 = jnum(info_of(t.get()), "failed");

        set_env("LLAMA_KV_RELOCATE_FAIL", hook);
        const int r = llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0);
        std::string inf = info_of(t.get());
        const long long lh = jnum(inf, "layers_host");
        if (r == -2) {
            CHECK(lh > 0 && lh <= n_layers);
            CHECK(jbool(inf, "on_host"));
            CHECK(jnum(inf, "failed") == failed0 + 1);
            CHECK(inf.find("\"last_error\":\"\"") == std::string::npos);
            // refused: a decode (it tries to restore, and fails the same way) does not run, the cells and positions are untouched
            // (the decode restores what is on the host first; with the hook still set that fails at the same layer, unless fewer layers than the hook index are left)
            const bool must_refuse = strstr(hook, ":0") != nullptr || lh >= 3;
            int dr = 0;
            const auto lg = decode_step(t.get(), steps[s_done], &dr);
            CHECK(!must_refuse || (dr == LLAMA_KV_TIER_REFUSED && lg.empty()));   // the distinct status: nothing was processed, the caller keeps its sequences
            if (!must_refuse && dr == 0) {
                s_done++; // it restored the rest and ran: the step is done, compare it
                CHECK(same_bits(lg, ref_logits[s_done - 1]));
                set_env("LLAMA_KV_RELOCATE_FAIL", nullptr);
                CHECK(jnum(info_of(t.get()), "layers_host") == 0);
                continue;
            }
            CHECK(llama_memory_seq_pos_max(llama_get_memory(t.get()), 0) == pmax);
            CHECK(seq_state(t.get()) == before);       // the layers that are on the device and those on the host hold the same bytes
            CHECK(jnum(info_of(t.get()), "layers_host") > 0);
        } else {
            // the model has no layer that the hook can reach (a cache with one layer and hook index 1): the restore worked
            CHECK(r == 1 && lh == 0 && !cfg.multi_layer);
        }
        // the hook goes away: the next decode restores on demand (or the call does), and goes on with the logits of the reference
        set_env("LLAMA_KV_RELOCATE_FAIL", nullptr);
        if (r == -2 && strcmp(hook, "alloc:0") == 0) {
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 1);
            CHECK(seq_state(t.get()) == before);
            CHECK(jnum(info_of(t.get()), "layers_host") == 0);
        }
        run_step();
        CHECK(jnum(info_of(t.get()), "layers_host") == 0);
        CHECK(seq_state(t.get()) == ref_state[s_done - 1]);
    }

    // 8. the fixes of the review
    {
        // on-device checkpoints are refused while a layer is on the host tier, and a relocation drops them (their chunks were made of tensors that are replaced)
        const llama_state_seq_flags dev = LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
        const size_t ck_size = llama_state_seq_get_size_ext(t.get(), 0, dev);
        std::vector<uint8_t> ck(ck_size ? ck_size : 1);
        const size_t ck_w = llama_state_seq_get_data_ext(t.get(), ck.data(), ck_size, 0, dev);
        if (ck_w > 0) {
            CHECK(llama_state_seq_set_data_ext(t.get(), ck.data(), ck_w, 0, dev) > 0);   // nothing moved: it loads
            CHECK(state_is_ref());
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
            CHECK(llama_state_seq_get_data_ext(t.get(), ck.data(), ck_size, 0, dev) == 0);
            CHECK(llama_state_seq_set_data_ext(t.get(), ck.data(), ck_w, 0, dev) == 0);
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 1);
            CHECK(llama_state_seq_set_data_ext(t.get(), ck.data(), ck_w, 0, dev) == 0);   // dropped by the relocation, not read from freed tensors
            const size_t w2 = llama_state_seq_get_data_ext(t.get(), ck.data(), ck_size, 0, dev);
            CHECK(w2 > 0 && llama_state_seq_set_data_ext(t.get(), ck.data(), w2, 0, dev) > 0);
            CHECK(state_is_ref());
        }

        // a layer that was parked before is not touched by the rollback of a request that fails: only what that call moved goes back
        if (cfg.multi_layer) {
            const int32_t a = 0;
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, &a, 1) == 1);
            const long long parked = jnum(info_of(t.get()), "layers_host");
            set_env("LLAMA_KV_RELOCATE_FAIL", "alloc:0");
            const int r = llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0);
            set_env("LLAMA_KV_RELOCATE_FAIL", nullptr);
            std::string inf = info_of(t.get());
            if (g_verbose) { fprintf(stderr, "r=%d parked=%lld %s\n", r, parked, inf.c_str()); }
            CHECK(r == -1);
            CHECK(jnum(inf, "layers_host") == parked && parked >= 1);
            CHECK(inf.find("\"last_layers\":[]") != std::string::npos);
            CHECK(state_is_ref());
            // a successful call reports the layers that it moved
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
            CHECK(info_of(t.get()).find("\"last_layers\":[]") == std::string::npos);
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 1);
            CHECK(jnum(info_of(t.get()), "layers_host") == 0);
        }

        // the indexer cache fails after the attention cache moved: put back (-1); and when the error handling itself throws, the guard follows the state (-2, the decode restores first)
        if (cfg.indexer) {
            set_env("LLAMA_KV_RELOCATE_FAIL", "alloc:0");
            set_env("LLAMA_KV_RELOCATE_FAIL_ONLY", "indexer");
            const int r1 = llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0);
            if (g_verbose) { fprintf(stderr, "idx r1=%d %s\n", r1, info_of(t.get()).c_str()); }
            CHECK(r1 == -1 && jnum(info_of(t.get()), "layers_host") == 0);
            set_env("LLAMA_KV_RELOCATE_THROW", "1");
            const int r2 = llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0);
            set_env("LLAMA_KV_RELOCATE_THROW", nullptr);
            set_env("LLAMA_KV_RELOCATE_FAIL", nullptr);
            set_env("LLAMA_KV_RELOCATE_FAIL_ONLY", nullptr);
            CHECK(r2 == -2 && jbool(info_of(t.get()), "on_host") && jnum(info_of(t.get()), "layers_host") > 0);
            run_step();   // the decode restores the attention cache first: same logits as the reference
            CHECK(jnum(info_of(t.get()), "layers_host") == 0);
        }

        // the compute buffers cannot be reserved after a demand restore: a distinct, recoverable status, nothing processed, and the next decode reserves again
        {
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
            const long long failed0 = jnum(info_of(t.get()), "failed");
            set_env("LLAMA_KV_RELOCATE_FAIL", "reserve");
            int dr = 0;
            const auto lg = decode_step(t.get(), steps[s_done], &dr);
            set_env("LLAMA_KV_RELOCATE_FAIL", nullptr);
            CHECK(dr == LLAMA_KV_TIER_REFUSED && lg.empty());
            CHECK(jnum(info_of(t.get()), "failed") == failed0 + 1);
            CHECK(seq_state(t.get()) == ref_state[s_done - 1]);
            run_step();
            CHECK(jnum(info_of(t.get()), "layers_host") == 0);
        }
    }

    // 9. the second review (failing first on the code of 7c99f62fe)
    {
        // N1: a move that fails and is rolled back replaced the layer twice: the checkpoint chunks (views of the old tensors) must be dropped,
        // otherwise the next save copies from freed buffers
        const llama_state_seq_flags dev = LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
        const size_t ck_size = llama_state_seq_get_size_ext(t.get(), 0, dev);
        std::vector<uint8_t> ck(ck_size ? ck_size : 1);
        if (llama_state_seq_get_data_ext(t.get(), ck.data(), ck_size, 0, dev) > 0 && cfg.multi_layer) {
            CHECK(jnum(info_of(t.get()), "checkpoints") == 1);
            set_env("LLAMA_KV_RELOCATE_FAIL", "alloc:1");
            const int r = llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0);
            set_env("LLAMA_KV_RELOCATE_FAIL", nullptr);
            CHECK(r == -1 || r == 1);
            CHECK(jnum(info_of(t.get()), "checkpoints") == 0);   // layer 0 was replaced twice: its chunks are dropped although nothing moved
            if (r == 1) {
                CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 1);
            }
            run_step();   // new contents (more cells: the size of the checkpoint header grows)
            ck.resize(std::max<size_t>(1, llama_state_seq_get_size_ext(t.get(), 0, dev)));
            const size_t w = llama_state_seq_get_data_ext(t.get(), ck.data(), ck.size(), 0, dev);
            CHECK(w > 0);
            // the checkpoint taken now, loaded now, leaves the state as it is (a save from stale views would load garbage)
            CHECK(llama_state_seq_set_data_ext(t.get(), ck.data(), w, 0, dev) > 0);
            CHECK(state_is_ref());
        }

        // N2: after the first refusal the layers are on the device and nothing is reserved: every further decode is refused the same way (never an exception, never an incomplete scheduler)
        {
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
            set_env("LLAMA_KV_RELOCATE_FAIL", "reserve");
            for (int k = 0; k < 3; ++k) {
                int dr = 0;
                bool threw = false;
                try {
                    decode_step(t.get(), steps[s_done], &dr);
                } catch (...) {
                    threw = true;
                }
                CHECK(!threw);
                CHECK(dr == LLAMA_KV_TIER_REFUSED);
                CHECK(seq_state(t.get()) == ref_state[s_done - 1]);
            }
            // the layers are on the device, only the reservation is pending (the case of the server pre-check): nothing to move
            CHECK(llama_kv_tier_reserve_pending(t.get()));
            CHECK(jbool(info_of(t.get()), "reserve_pending"));
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == -1);   // the reservation fails again: refused, still pending
            CHECK(llama_kv_tier_reserve_pending(t.get()));
            CHECK(llama_kv_tier_host_bytes(t.get()) == 0);
            set_env("LLAMA_KV_RELOCATE_FAIL", nullptr);
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 0);    // nothing moves, the reservation is done
            CHECK(!llama_kv_tier_reserve_pending(t.get()));
            CHECK(!jbool(info_of(t.get()), "reserve_pending"));
            run_step();   // the pressure is gone: the next decode runs, same logits as the reference
        }

        // llama_graph_reserve builds on the scheduler: with a layer parked (no scheduler) it is a clean failure, with a reservation pending it finishes it first
        {
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
            CHECK(llama_graph_reserve(t.get(), 1, 1, 1) == nullptr);
            CHECK(llama_kv_tier_host_bytes(t.get()) > 0);
            {
                // a refused llama_opt_init leaves no optimizer: the epoch that follows is a logged no-op, not an assertion
                llama_opt_params op = {};
                op.n_ctx_train      = 0;
                op.param_filter     = llama_opt_param_filter_all;
                op.get_opt_pars     = ggml_opt_get_default_optimizer_params;
                op.optimizer_type   = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
                llama_opt_init(t.get(), model.get(), op);
                const uint32_t nc = llama_n_ctx(t.get());
                ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, nc, nc, 1, 1);
                ggml_opt_result_t  rt = ggml_opt_result_init();
                ggml_opt_result_t  re = ggml_opt_result_init();
                llama_opt_epoch(t.get(), ds, rt, re, 1, nullptr, nullptr);
                ggml_opt_result_free(rt);
                ggml_opt_result_free(re);
                ggml_opt_dataset_free(ds);
                CHECK(llama_kv_tier_host_bytes(t.get()) > 0);   // still parked, nothing was touched
            }
            {
                // the string of one context stays valid and unchanged while another context is asked (the target and the draft of the server)
                const char * a = llama_kv_tier_info(t.get());
                const std::string a_copy = a;
                const char * b = llama_kv_tier_info(ref.get());
                CHECK(a != b);
                CHECK(a_copy == a);
                CHECK(jnum(a, "layers_host") > 0 && jnum(b, "layers_host") == 0);
            }
            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 1);
            CHECK(llama_graph_reserve(t.get(), 1, 1, 1) != nullptr);

            CHECK(llama_kv_relocate(t.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
            set_env("LLAMA_KV_RELOCATE_FAIL", "reserve");
            int dr = 0;
            decode_step(t.get(), steps[s_done], &dr);
            CHECK(dr == LLAMA_KV_TIER_REFUSED);
            CHECK(llama_kv_tier_reserve_pending(t.get()));
            CHECK(llama_graph_reserve(t.get(), 1, 1, 1) == nullptr);   // the reservation is still failing: a clean failure
            set_env("LLAMA_KV_RELOCATE_FAIL", nullptr);
            CHECK(llama_graph_reserve(t.get(), 1, 1, 1) != nullptr);   // the pressure is gone: the pending reservation is finished first
            CHECK(!llama_kv_tier_reserve_pending(t.get()));
            run_step();
        }
    }

    // 6. the context resize restores first (the state is copied from the device buffers) and goes on from the same state
    // (a second pair of contexts: the one that moves, and one that does not, resized the same way)
    {
        llama_context_ptr ref_b = make_ctx(model.get(), cfg, 512);
        llama_context_ptr t_b   = make_ctx(model.get(), cfg, 512);
        CHECK(ref_b && t_b);
        if (ref_b && t_b) {
            for (int s = 0; s < 3; ++s) {
                CHECK(same_bits(decode_step(ref_b.get(), steps[s]), decode_step(t_b.get(), steps[s])));
            }
            CHECK(llama_kv_relocate(t_b.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
            const int32_t rr = llama_context_resize_ctx(ref_b.get(), 1024);
            const int32_t rt = llama_context_resize_ctx(t_b.get(), 1024);
            CHECK(rr == rt);
            if (rt >= 0) {
                CHECK(jnum(info_of(t_b.get()), "layers_host") == 0);
                CHECK(llama_n_ctx(t_b.get()) == llama_n_ctx(ref_b.get()));
                CHECK(seq_state(t_b.get()) == seq_state(ref_b.get()));
                CHECK(same_bits(decode_step(ref_b.get(), steps[3]), decode_step(t_b.get(), steps[3])));
            }
        }
    }

    // 7. the bound of the host tier (LLAMA_KV_HOST_MIB is the bound of each cache: tested on the plain caches): a bound below the KV is refused and nothing changes
    if (cfg.multi_layer) {
        set_env("LLAMA_KV_HOST_MIB", "1");
        llama_context_ptr tb;
        for (uint32_t n_ctx : { 1024u, 2048u, 4096u, 8192u, 16384u, 32768u }) {
            tb = make_ctx(model.get(), cfg, n_ctx);
            if (tb && jnum(info_of(tb.get()), "device_bytes") > 1100*1024) {
                break;
            }
        }
        set_env("LLAMA_KV_HOST_MIB", "256");
        if (tb && jnum(info_of(tb.get()), "device_bytes") > 1100*1024) {
            CHECK(jnum(info_of(tb.get()), "host_max_bytes") == 1024*1024);
            step_t s0 = steps[0];
            CHECK(!decode_step(tb.get(), s0).empty());
            const std::vector<uint8_t> before = seq_state(tb.get());
            const int r = llama_kv_relocate(tb.get(), LLAMA_KV_TIER_HOST, nullptr, 0);
            CHECK(r == -1);
            CHECK(jnum(info_of(tb.get()), "layers_host") == 0 && seq_state(tb.get()) == before);
            // a layer that fits goes (when the layers are about the same size)
            const long long per_layer = jnum(info_of(tb.get()), "device_bytes") / std::max<long long>(1, jnum(info_of(tb.get()), "layers"));
            if (cfg.multi_layer && per_layer*6/5 < 1024*1024) {
                const int32_t il1 = 0;
                CHECK(llama_kv_relocate(tb.get(), LLAMA_KV_TIER_HOST, &il1, 1) == 1);
                CHECK(llama_kv_relocate(tb.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 1);
                CHECK(seq_state(tb.get()) == before);
            }
        } else {
            printf("%-28s (note) no context size gave a KV above the bound of 1 MiB: bound not tested\n", cfg.name);
        }
    }

    // 7b. the host memory budget of the process (LLAMA_MEM_HOST_BUDGET_MIB) is enforced where the KV goes to the host: a budget below the KV refuses the relocation and nothing changes
    // (LLAMA_KV_HOST_MIB alone would allow it), and the same relocation succeeds without the budget
    if (cfg.multi_layer) {
        llama_context_ptr tb;
        for (uint32_t n_ctx : { 1024u, 2048u, 4096u, 8192u, 16384u, 32768u }) {
            tb = make_ctx(model.get(), cfg, n_ctx);
            if (tb && jnum(info_of(tb.get()), "device_bytes") > 1100*1024) {
                break;
            }
        }
        if (tb && jnum(info_of(tb.get()), "device_bytes") > 1100*1024) {
            step_t s0 = steps[0];
            CHECK(!decode_step(tb.get(), s0).empty());
            const std::vector<uint8_t> before = seq_state(tb.get());
            set_env("LLAMA_MEM_HOST_BUDGET_MIB", "1");
            const int r = llama_kv_relocate(tb.get(), LLAMA_KV_TIER_HOST, nullptr, 0);
            set_env("LLAMA_MEM_HOST_BUDGET_MIB", nullptr);
            CHECK(r == -1);
            CHECK(jnum(info_of(tb.get()), "layers_host") == 0 && seq_state(tb.get()) == before);
            CHECK(info_of(tb.get()).find("LLAMA_MEM_HOST_BUDGET_MIB") != std::string::npos);   // the refusal says why
            CHECK(llama_kv_relocate(tb.get(), LLAMA_KV_TIER_HOST, nullptr, 0) == 1);
            CHECK(llama_kv_relocate(tb.get(), LLAMA_KV_TIER_DEVICE, nullptr, 0) == 1);
            CHECK(seq_state(tb.get()) == before);
        } else {
            printf("%-28s (note) no context size gave a KV above 1 MiB: the host budget was not tested\n", cfg.name);
        }
    }

    printf("%-28s %s   %d checks%s\n", cfg.name, n_failed == failed_before ? "OK  " : "FAIL", n_checks - checks_before, n_layers >= 1 ? "" : "");
}

int main(int argc, char ** argv) {
    std::string dir;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--models") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "-v") == 0) {
            g_verbose = true;
        }
    }
    if (dir.empty()) {
        fprintf(stderr, "usage: test-kv-relocate --models <dir> [-v]\n");
        return 2;
    }

    llama_log_set(log_cb, nullptr);
    ggml_backend_load_all();

    const cfg_t cfgs[] = {
        { "llama dense (f16, FA auto)", "llama-dense.gguf",  GGML_TYPE_F16,  GGML_TYPE_F16,  LLAMA_FLASH_ATTN_TYPE_AUTO,     true },
        { "llama dense (no FA, V^T)",   "llama-dense.gguf",  GGML_TYPE_F16,  GGML_TYPE_F16,  LLAMA_FLASH_ATTN_TYPE_DISABLED, true },
        { "llama dense (q8_0 KV, FA)",  "llama-dense.gguf",  GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_ENABLED,  true },
        { "llama MoE",                  "llama-moe.gguf",    GGML_TYPE_F16,  GGML_TYPE_F16,  LLAMA_FLASH_ATTN_TYPE_AUTO,     true },
        { "qwen35 dense (hybrid)",      "qwen35-dense.gguf" },
        { "qwen35moe (hybrid)",         "qwen35moe-moe.gguf" },
        { "qwen4exp (hybrid + indexer)","qwen4exp-moe.gguf", GGML_TYPE_F16, GGML_TYPE_F16, LLAMA_FLASH_ATTN_TYPE_AUTO, false, true, true },
        { "jamba (hybrid)",             "jamba-dense.gguf" },
        { "gemma3 (iSWA)",              "gemma3-dense.gguf", GGML_TYPE_F16,  GGML_TYPE_F16,  LLAMA_FLASH_ATTN_TYPE_AUTO,     false, false },
    };
    for (const auto & c : cfgs) {
        test_model(dir, c);
    }

    printf("%d checks, %d failed\n", n_checks, n_failed);
    return n_failed == 0 ? 0 : 1;
}
