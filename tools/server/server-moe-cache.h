#pragma once

// access control and request validation of the run-time MoE expert cache endpoint (GET/POST /moe-cache)
// kept free of the server state so that it can be tested without a model

#include "server-common.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// compares without an early exit on the first mismatch, the length difference is folded in
inline bool server_moe_cache_token_equal(const std::string & want, const std::string & given) {
    size_t diff = want.size() ^ given.size();
    const size_t n = want.size() > given.size() ? want.size() : given.size();
    for (size_t i = 0; i < n; i++) {
        const unsigned char a = i < want.size()  ? (unsigned char) want[i]  : 0;
        const unsigned char b = i < given.size() ? (unsigned char) given[i] : 0;
        diff |= (size_t) (a ^ b);
    }
    return diff == 0;
}

// value of the X-Moe-Cache-Token header (the name is matched without regard to case), empty if absent
inline std::string server_moe_cache_header_token(const std::map<std::string, std::string> & headers) {
    static const char name[] = "x-moe-cache-token";
    for (const auto & [key, value] : headers) {
        if (key.size() != sizeof(name) - 1) {
            continue;
        }
        bool same = true;
        for (size_t i = 0; i < key.size(); i++) {
            char c = key[i];
            if (c >= 'A' && c <= 'Z') {
                c = (char) (c - 'A' + 'a');
            }
            if (c != name[i]) {
                same = false;
                break;
            }
        }
        if (same) {
            return value;
        }
    }
    return "";
}

// MiB to bytes without wrapping around (the size_t of a 32-bit build holds less than 4096 MiB), false if it does not fit
inline bool server_moe_cache_mib_to_bytes(int64_t mib, size_t & bytes) {
    if (mib < 0 || (uint64_t) mib > (uint64_t) (SIZE_MAX / (1024*1024))) {
        return false;
    }
    bytes = (size_t) mib * 1024 * 1024;
    return true;
}

struct server_moe_cache_request {
    bool       ok = false;
    error_type type = ERROR_TYPE_INVALID_REQUEST; // set when !ok
    std::string message;                          // set when !ok
    int64_t    mib = 0;                           // the requested size, set when ok and not save_seed
    bool       save_seed = false;                 // {"save_seed": true}: write the seed file named at startup (LLAMA_MOE_CACHE_SEED_FILE), set when ok
    bool       ctx_resize = false;                // {"n_ctx": N}: set the context capacity to N tokens, set when ok
    int64_t    n_ctx = 0;                         // the requested capacity in tokens, set when ctx_resize
    bool       kv_tier = false;                   // {"kv_tier": "host"|"device"}: move the KV of the layers to the tier (LLAMA_KV_HOST_MIB), set when ok
    bool       kv_tier_host = false;              // the requested tier is the host, set when kv_tier
    std::vector<int32_t> kv_layers;               // {"layers": [il, ...]}: the model layers, empty = all, set when kv_tier
};

// checks a POST /moe-cache request, in this order:
//   - the endpoint must be enabled (--endpoint-moe-cache)
//   - the control token must be set in the environment of the server (env_token, fail closed) and equal the header
//   - the body must be {"mib": N} with N an integer >= 0, or {"save_seed": true} when the server has a seed file (seed_file, from the environment at startup; without one the key is ignored as it always was)
//     the body never names a path: a request cannot make the server write anywhere but the file its operator chose
//   - N must not exceed the ceiling (ceiling_mib), the token is not a grant to grow the cache past it
//   - or, when ctx_ceiling_tokens > 0, {"n_ctx": N} with N an integer >= 1 and not above ctx_ceiling_tokens, and no other size in the body (a request changes one thing)
//     with ctx_ceiling_tokens <= 0 the key is not looked at, as before it existed
inline server_moe_cache_request server_moe_cache_check_post(
        bool endpoint_enabled,
        const std::string & env_token,
        const std::map<std::string, std::string> & headers,
        const std::string & body,
        int64_t ceiling_mib,
        const std::string & seed_file = "",
        int64_t ctx_ceiling_tokens = 0,
        bool kv_tier_enabled = false) {
    server_moe_cache_request out;
    auto fail = [&out](error_type type, const char * message) {
        out.ok      = false;
        out.type    = type;
        out.message = message;
        return out;
    };

    if (!endpoint_enabled) {
        return fail(ERROR_TYPE_NOT_SUPPORTED, "This server does not support the MoE cache endpoint. Start it with `--endpoint-moe-cache`");
    }
    if (env_token.empty()) {
        return fail(ERROR_TYPE_PERMISSION, "resize disabled: no control token (LLAMA_MOE_CACHE_TOKEN is not set)");
    }
    if (!server_moe_cache_token_equal(env_token, server_moe_cache_header_token(headers))) {
        return fail(ERROR_TYPE_PERMISSION, "resize refused: control token missing or wrong");
    }

    json parsed;
    try {
        parsed = json::parse(body);
    } catch (const std::exception &) {
        return fail(ERROR_TYPE_INVALID_REQUEST, "Request body must be a JSON object {\"mib\": N}");
    }
    // only {"save_seed": true}, and only on a server that has a seed file, is a save request; in every other case the key is not looked at, as before the seed file existed
    // ({"mib": N, "save_seed": false} resizes, with or without a seed file)
    if (!seed_file.empty() && parsed.is_object() && parsed.contains("save_seed") && parsed.at("save_seed").is_boolean() && parsed.at("save_seed").get<bool>()) {
        if (parsed.size() != 1) {
            return fail(ERROR_TYPE_INVALID_REQUEST, "Request body must be exactly {\"save_seed\": true}");
        }
        out.ok        = true;
        out.save_seed = true;
        return out;
    }
    // {"kv_tier": "host"|"device", "layers": [il, ...]} (optional layers): only on a server that has KV tiers (LLAMA_KV_HOST_MIB at startup); otherwise the key is not looked at, as before it existed
    if (kv_tier_enabled && parsed.is_object() && parsed.contains("kv_tier")) {
        for (const auto & [key, value] : parsed.items()) {
            GGML_UNUSED(value);
            if (key != "kv_tier" && key != "layers") {
                return fail(ERROR_TYPE_INVALID_REQUEST, "a kv_tier request has the keys \"kv_tier\" and, optionally, \"layers\"");
            }
        }
        if (!parsed.at("kv_tier").is_string() || (parsed.at("kv_tier").get<std::string>() != "host" && parsed.at("kv_tier").get<std::string>() != "device")) {
            return fail(ERROR_TYPE_INVALID_REQUEST, "\"kv_tier\" must be \"host\" or \"device\"");
        }
        if (parsed.contains("layers")) {
            if (!parsed.at("layers").is_array() || parsed.at("layers").size() > 4096) {
                return fail(ERROR_TYPE_INVALID_REQUEST, "\"layers\" must be an array of model layer numbers");
            }
            for (const auto & l : parsed.at("layers")) {
                if (!l.is_number_integer() || l.get<int64_t>() < 0 || l.get<int64_t>() > INT32_MAX) {
                    return fail(ERROR_TYPE_INVALID_REQUEST, "\"layers\" must be an array of model layer numbers");
                }
                out.kv_layers.push_back((int32_t) l.get<int64_t>());
            }
        }
        out.ok           = true;
        out.kv_tier      = true;
        out.kv_tier_host = parsed.at("kv_tier").get<std::string>() == "host";
        return out;
    }
    if (ctx_ceiling_tokens > 0 && parsed.is_object() && parsed.contains("n_ctx")) {
        if (parsed.contains("mib")) {
            return fail(ERROR_TYPE_INVALID_REQUEST, "a request sets either \"mib\" or \"n_ctx\", not both");
        }
        if (!parsed.at("n_ctx").is_number_integer() || parsed.at("n_ctx").get<int64_t>() < 1) {
            return fail(ERROR_TYPE_INVALID_REQUEST, "\"n_ctx\" must be a whole number of tokens, at least 1");
        }
        const int64_t n_ctx = parsed.at("n_ctx").get<int64_t>();
        if (n_ctx > ctx_ceiling_tokens) {
            return fail(ERROR_TYPE_PERMISSION, "resize refused: above the ceiling (LLAMA_CTX_RESIZE_MAX, default the launch context size)");
        }
        out.ok         = true;
        out.ctx_resize = true;
        out.n_ctx      = n_ctx;
        return out;
    }
    if (!parsed.is_object() || !parsed.contains("mib") || !parsed.at("mib").is_number_integer() || parsed.at("mib").get<int64_t>() < 0) {
        return fail(ERROR_TYPE_INVALID_REQUEST, "\"mib\" must be a whole number of MiB, 0 removes the cache");
    }
    const int64_t mib = parsed.at("mib").get<int64_t>();
    if (mib > ceiling_mib) {
        return fail(ERROR_TYPE_PERMISSION, "resize refused: above the ceiling (--moe-cache-max-mib, default the launch --moe-cache-mib)");
    }

    out.ok  = true;
    out.mib = mib;
    return out;
}
