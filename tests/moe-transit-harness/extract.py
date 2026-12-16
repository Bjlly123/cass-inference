# extracts the read-ahead and transit code from src/llama-moe-cache.cpp for test_transit.cpp (CPU only, no device)
# usage: python -I extract.py <path to llama-moe-cache.cpp> <output dir> [mutant]
import sys
src = open(sys.argv[1], encoding='utf-8', newline='').read().replace('\r\n', '\n')
out = sys.argv[2]
mutant = sys.argv[3] if len(sys.argv) > 3 else ''

def between(a, b):
    i = src.index(a)
    j = src.index(b, i)
    return src[i:j]

reader = between("// reads host experts from the mmap'd model files with O_DIRECT", "// process-wide ref-counted host-buffer registrations")
a = src.index("    // LLAMA_MOE_PREFILL_PROFILE: counters of the large ubatch being copied")
b = src.index("    static constexpr int64_t ra_spec_sel    = 8;\n") + len("    static constexpr int64_t ra_spec_sel    = 8;\n")
members = src[a:b]
# the cumulative counters of the telemetry are not part of what is tested
c = members.index("    // cumulative counters, see llama_moe_stats")
d = members.index("    // LLAMA_MOE_PREFILL_READAHEAD: 0 = off")
members = members[:c] + members[d:]
cached = between("    // the experts of the host tensor w that a large ubatch copies from the cache, starting at expert e", "    int64_t copy_experts(ggml_backend_t backend")
ra = between("    // LLAMA_MOE_PREFILL_PROFILE and LLAMA_MOE_PREFILL_READAHEAD, see llama_moe_cache::prefill_profile", "    // post-prefill warm fill")

# mutants: each removes one ordering the design relies on; the test must fail for it
mutants = {
    # the uploader does not wait for the copy out of a slot before it writes the slot again
    'no-cons-wait': ("ggml_backend_event_wait(up_be.get(), sl.ev_cons);", ""),
    # the copy out does not wait for the upload into the slot
    'no-up-wait': ("ggml_backend_event_wait(be, sl.ev_up);", ""),
    # the slot is free for the uploader as soon as the copy out is issued, before its event is recorded (state 3 -> read as free without the wait)
    'no-cons-flag': ("sl.wait_cons = sl.cons_rec;", "sl.wait_cons = false;"),
}
if mutant:
    old, new = mutants[mutant]
    assert reader.count(old) == 1, mutant
    reader = reader.replace(old, new)

open(out + '/reader.inc', 'w', encoding='utf-8').write(reader)
open(out + '/members.inc', 'w', encoding='utf-8').write(members)
open(out + '/methods.inc', 'w', encoding='utf-8').write(cached + ra)
print(len(reader), len(members), len(cached + ra), mutant)
