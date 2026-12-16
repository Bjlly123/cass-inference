#pragma once

// what the memory plan needs to know about a device, taken from the properties that the backend reports and never from a device name:
//   kind:  a device with a memory of its own (a GPU: GGML_BACKEND_DEVICE_TYPE_GPU) or one that uses the memory of the host (an integrated GPU: _IGPU); other types are not planned
//   total / free: the memory of the device now (ggml_backend_dev_memory); on a unified-memory device this is the one pool that the host uses too
//   host_buffer, async, events, buffer_from_host_ptr: the capabilities of the backend (ggml_backend_dev_caps), for the consumers that move data between the domains
// the descriptor is plain data so that tests can make any device (tests/test-mem-plan.cpp); llama_mem_caps_query reads a real one
// the plan reads `unified()` to count the device and the host reservations against one budget (llama-mem-plan.h: uma)

#include "ggml-backend.h"

#include <cstdint>
#include <cstring>
#include <string>

enum llama_mem_kind {
    LLAMA_MEM_KIND_NONE     = 0,   // not planned: a CPU, an accelerator, a tensor-split (meta) device, or a device that did not answer
    LLAMA_MEM_KIND_DISCRETE = 1,   // a memory of its own: the device and the host are two pools
    LLAMA_MEM_KIND_UNIFIED  = 2,   // the memory of the host: the device and the host are one pool
};

struct llama_mem_caps {
    llama_mem_kind kind      = LLAMA_MEM_KIND_NONE;
    uint64_t total           = 0;
    uint64_t free            = 0;
    bool     mem_known       = false;   // the device reported a total
    bool     host_buffer     = false;   // a pinned host buffer type exists
    bool     async           = false;
    bool     events          = false;
    bool     buffer_from_host_ptr = false;
    // the memory that the backend reports in use (total - free) includes host memory that the process allocated with malloc: known for no backend (the Vulkan reading is its own heap), so false:
    // on a unified device the plan then charges the host reservations in full and takes nothing out of the reading
    bool     host_in_reading = false;
    std::string backend;                // the name of the backend of the device ("ROCm", "CUDA", "Vulkan", ...)

    bool unified() const { return kind == LLAMA_MEM_KIND_UNIFIED; }
    bool planned() const { return kind != LLAMA_MEM_KIND_NONE; }
    // the backend captures graphs of its kernels (CUDA graphs, HIP graphs)
    bool graph_backend() const { return backend == "CUDA" || backend == "ROCm" || backend == "MUSA"; }
    // the device that the saving of turning the graphs off was measured on: HIP on a discrete GPU (RX 6800 XT)
    bool measured_graph_backend() const { return backend == "ROCm" && kind == LLAMA_MEM_KIND_DISCRETE; }
};

inline llama_mem_caps llama_mem_caps_make(enum ggml_backend_dev_type type, uint64_t total, uint64_t free, const struct ggml_backend_dev_caps & c, const char * backend) {
    llama_mem_caps r;
    switch (type) {
        case GGML_BACKEND_DEVICE_TYPE_GPU:  r.kind = LLAMA_MEM_KIND_DISCRETE; break;
        case GGML_BACKEND_DEVICE_TYPE_IGPU: r.kind = LLAMA_MEM_KIND_UNIFIED;  break;
        default:                            r.kind = LLAMA_MEM_KIND_NONE;     break;
    }
    r.total     = total;
    r.free      = free < total || total == 0 ? free : total;   // never above the total
    r.mem_known = total > 0;
    r.host_buffer          = c.host_buffer;
    r.async                = c.async;
    r.events               = c.events;
    r.buffer_from_host_ptr = c.buffer_from_host_ptr;
    r.backend              = backend != nullptr ? backend : "";
    return r;
}

// a real device
inline llama_mem_caps llama_mem_caps_query(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return llama_mem_caps();
    }
    struct ggml_backend_dev_props props;
    std::memset(&props, 0, sizeof(props));
    ggml_backend_dev_get_props(dev, &props);
    size_t f = 0, t = 0;
    ggml_backend_dev_memory(dev, &f, &t);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return llama_mem_caps_make(ggml_backend_dev_type(dev), t, f, props.caps, reg != nullptr ? ggml_backend_reg_name(reg) : "");
}
