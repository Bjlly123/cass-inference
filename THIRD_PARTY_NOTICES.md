# Third-party notices

This distribution is derived from llama.cpp (https://github.com/ggml-org/llama.cpp),
upstream commit a48159cd9903ccaaa585f393ec086a0a921d89b5, with a small set of local changes.
llama.cpp and ggml are licensed under the MIT License, Copyright (c) 2023-2026 The ggml authors;
the original text is in the file LICENSE and must not be altered.

The components below are included by llama.cpp (as shipped upstream at that commit) under their own
licenses. Their license texts are in the files named here and are reproduced unchanged.

- cpp-httplib 0.70.0 (vendor/cpp-httplib/): MIT License, Copyright (c) 2017 yhirose. See vendor/cpp-httplib/LICENSE.
- nlohmann/json 3.12.0 (vendor/nlohmann/): MIT License, Copyright (c) 2013-2025 Niels Lohmann. See licenses/LICENSE-jsonhpp.
  Includes the local patch vendor/nlohmann/json-deep-nesting.patch carried by llama.cpp.
- miniaudio 0.11.26 (vendor/miniaudio/): public domain or MIT-0 (choice of the user), see the end of vendor/miniaudio/miniaudio.h.
- subprocess.h (vendor/sheredom/): Unlicense (public domain dedication), see the header of vendor/sheredom/subprocess.h.
- Wuffs 0.4 (vendor/wuffs/): MIT License or Apache License 2.0, Copyright The Wuffs Authors. See vendor/wuffs/LICENSE.
- xxHash (vendor/hash/xxhash/): BSD 2-Clause, Copyright (c) 2012-2021 Yann Collet. See vendor/hash/xxhash/LICENSE.
- SHA-256 by Igor Pavlov (vendor/hash/sha256/): public domain. See vendor/hash/sha256/LICENSE.
- SHA-1 by Steve Reid (vendor/hash/sha1/): public domain, see the header of vendor/hash/sha1/sha1.c.
- rotate-bits (vendor/hash/rotate-bits/): MIT License, Copyright (c) 2021 William Casarin. See vendor/hash/rotate-bits/LICENSE.md.
- llamafile sgemm (ggml/src/ggml-cpu/llamafile/): MIT-style license, Copyright 2024 Mozilla Foundation, see the file headers.
- Arm KleidiAI integration code (ggml/src/ggml-cpu/kleidiai/): MIT, Copyright 2025-2026 Arm Limited and/or its affiliates (SPDX headers).
- gguf-py (gguf-py/): MIT License, Copyright (c) 2023 Georgi Gerganov. See gguf-py/LICENSE.
- Llama Chat web UI sources (ui/): MIT License, Copyright (c) ggml; vendored JavaScript:
  big-integer (Unlicense), decimal.js (MIT, Michael Mclaughlin), nerdamer-prime (MIT, together-science).
  [This distribution is source only. If you build with the prebuilt UI download enabled, or ship a built UI bundle, the license report of its npm dependencies applies to that bundle.]


LOCAL CHANGES
## CIE's own changes

The changes listed in CIE-PATCHES.md (an opt-in HIP/CUDA graph re-instantiation switch, an in-place MoE expert-cache resize function, a /moe-cache server endpoint, and the distribution documentation and scripts) are offered under the same MIT License as llama.cpp. Copyright (c) 2026 bjlly123

## Runtime libraries not included

CIE's source tree does not include the AMD HIP runtime (amdhip64_*.dll, installed with the AMD GPU driver) or the AMD HIP SDK libraries (hipBLAS, rocBLAS, hipBLASLt, amd_comgr). Windows HIP builds need the AMD HIP SDK for Windows, which is installed and licensed separately by AMD. No model weights are included.

Binary packages made with `scripts/cie-package-windows.ps1` contain the programs and libraries built from this source tree. They contain none of the AMD or Microsoft runtime files above, nor the Microsoft Visual C++ runtime (msvcp140, vcruntime140) or Microsoft's OpenMP runtime (libomp140); those are prerequisites the user installs. The license texts of the third-party code compiled into the binaries are in the package's `licenses/` folder.

## LLVM OpenMP runtime (binary packages built with -LlvmOpenMP only)

A binary package built with `scripts/build-hip-windows.ps1 -LlvmOpenMP` also contains `bin/libomp.dll`, the OpenMP runtime of the LLVM project, unmodified. It is the file from the official `LLVM-22.1.8-win64.exe` release installer (https://github.com/llvm/llvm-project/releases/tag/llvmorg-22.1.8; installer SHA-256 16e5709785fef73c854646241c4a92c5cd574318d1b33c63330dd7721903e55c, libomp.dll SHA-256 1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40), the same file that upstream llama.cpp's `GGML_OPENMP_FETCH` uses for its Windows releases. License: Apache License v2.0 with LLVM Exceptions; the full text, including the additional notices of the OpenMP runtime, is `openmp/LICENSE.TXT` at the tag `llvmorg-22.1.8` and is shipped as `licenses/LLVM-OpenMP-LICENSE.TXT` in the package. The source tree does not contain this file; see docs/cie/OPENMP.md.
