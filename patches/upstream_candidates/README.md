# Upstream-Ready Standalone Patch Candidates (`ggml-org/llama.cpp`)

All 6 patchsets in this directory are extracted cleanly with **zero model-private coupling** and verified with `git apply --check` (individually and combined), a clean Release Vulkan build (`-DGGML_VULKAN=ON`, Vulkan SDK `1.4.363`), and targeted `test-backend-ops -b Vulkan1 -o MUL_MAT` parity against upstream `ggml-org/llama.cpp` `master` (`aa16847d7`).

Ready-to-paste GitHub PR titles, motivation, design notes, R9700 benchmark tables, and verification commands are published in [`PR_DESCRIPTIONS.md`](PR_DESCRIPTIONS.md).

1. **`01-load-mode-none-posix-fadv-dontneed.patch`** (origin: `patches/0030`)
   - Evicts Linux page cache via chunked `posix_fadvise(..., POSIX_FADV_DONTNEED)` when streaming GGUF shards under `--load-mode none`, preventing 40+ GiB page-cache bloat and eliminating active swap during GPU idle/D3cold transitions on 64 GiB hosts.
2. **`02-server-reasoning-budget-alias-override.patch`** (origin: `patches/0053`)
   - Accepts per-request `"reasoning_budget"` as an alias alongside `"reasoning_budget_tokens"` and `"thinking_budget_tokens"`, and honors explicit `-1` overrides so a server started with `--reasoning-budget 896` can still serve deep `-1` or `12288` requests per call.
3. **`03-server-lazy-mmproj-idle-unload.patch`** (origin: `patches/0049`)
   - Adds `--mmproj-idle-unload <sec>` for lazy on-demand `mmproj` loading with pure-text bypass and automatic idle unloading (`0 MiB` VRAM/RAM overhead during text-only operation while preserving instant multimodal availability).
4. **`04-vulkan-iq3s-iq3xxs-load-vec-a8.patch`** (origin: `patches/0055`, standalone coopmat1 dequant subset)
   - Switches Vulkan coopmat1 `IQ3_S` and `IQ3_XXS` `load_a_to_shmem` to `LOAD_VEC_A=8` with packed 16-bit loads and branchless sign decoding, delivering `+6.4%` prefill (`p2048`/`p8192`) on AMD RDNA 4 (`gfx1201`) with `100%` `test-backend-ops` parity.
5. **`05-vulkan-rdna4-zero-spill-midbatch-q8-1.patch`** (origin: `patches/0056`, standalone `matvec_midbatch_q8_1.comp` subset)
   - Adds zero-spill L1-streaming Wave32 integer-dot (`Q8_1`) mid-batch (`n ∈ [5..12]`, `c6`/`c8`/`c12`) `MUL_MAT` shaders for `Q8_0`, `Q6_K`, `Q5_K`, and `IQ4_XS` on discrete Vulkan GPUs, boosting 4-slot concurrent speculative verification (`n=12`) by `+12–16%` (`339.9` / `340.1 agg tok/s` on RDNA 4) with `0` VGPR spilling and `100%` `test-backend-ops` parity.
6. **`06-spec-mtp-strict-prompt-lookup-and-adaptive-longctx.patch`** (origin: `patches/0051` + `0054` + `0062`)
   - Adds (a) an incremental multi-turn exact long-span (`--spec-mtp-lookup-min`, `--spec-mtp-lookup-max`, default `12..14`) prompt-lookup fast-path before `draft-mtp` (`+84%` single-turn code-edit to `517 tok/s`, `+120%` multi-turn refactor to `616 tok/s`, `100%` SHA-256 bit-exact at `temp=0`, skipping inactive dummy backend-sampling chains), and (b) context-adaptive long-context draft capping (`--spec-draft-longctx-pos`, `--spec-draft-longctx-n`, default `24576` / `2`), boosting `32K`/`49K`/`108K` decode by `+17.5%..+24.0%` (`134.1` / `140.7` / `139.5 tok/s`) with `0.0%` short-context regression.
