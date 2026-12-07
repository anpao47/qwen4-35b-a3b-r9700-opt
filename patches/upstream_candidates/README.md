# Upstream-Ready Standalone Patch Candidates (`ggml-org/llama.cpp`)

All patches in this directory were extracted cleanly without Qwen4-private coupling and verified with `git apply --check` against upstream `ggml-org/llama.cpp` `master` (`a9d9b7e28`).

1. **`01-load-mode-none-posix-fadv-dontneed.patch`** (origin: `patches/0030`)
   - Evicts Linux page cache via `posix_fadvise(..., POSIX_FADV_DONTNEED)` when streaming GGUF shards under `--load-mode none` (preventing 40+ GiB page-cache bloat and eliminating active swap during GPU idle/D3cold transitions on 64 GiB hosts).
2. **`02-server-reasoning-budget-alias-override.patch`** (origin: `patches/0053`)
   - Accepts per-request `"reasoning_budget"` as an alias alongside `"reasoning_budget_tokens"` and `"thinking_budget_tokens"`, and honors explicit `-1` overrides so a server configured with `--reasoning-budget 896` can still serve deep `-1` or `12288` requests per call.
3. **`03-server-lazy-mmproj-idle-unload.patch`** (origin: `patches/0049`, rebased onto `a9d9b7e28`)
   - Adds `--mmproj-idle-unload <sec>` for lazy on-demand `mmproj` loading with pure-text bypass and automatic idle unloading (0 MiB VRAM/RAM overhead during text-only operation while preserving instant multimodal availability).
4. **`04-vulkan-iq3s-iq3xxs-load-vec-a8.patch`** (origin: `patches/0055`, standalone coopmat1 dequant subset)
   - Switches Vulkan coopmat1 `IQ3_S` and `IQ3_XXS` `load_a_to_shmem` to `LOAD_VEC_A=8` with packed 16-bit loads and branchless sign decoding, delivering `+6.4%` prefill (`p2048`/`p8192`) on AMD RDNA 4 (`gfx1201`) with `100%` `test-backend-ops` parity.
   - *(Note: our full `0047` + `0055` series also adds fused `mul_mm_id_glu_cm1.comp` for Q4_K/Q5_K/IQ3_S/IQ3_XXS MoE prefill; that shader builds atop our graph-fusion hook in `ggml-vulkan.cpp`.)*
