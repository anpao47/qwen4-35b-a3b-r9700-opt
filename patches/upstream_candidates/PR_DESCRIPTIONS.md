# Upstream `ggml-org/llama.cpp` PR Submission Pack (`aa16847d7`)

All 6 standalone patchsets in `patches/upstream_candidates/` have been verified against upstream `ggml-org/llama.cpp` `master` (`aa16847d7c49c1094d076dc8e1cdd2413b485a98`):
- Individual `git apply --check`: **6 / 6 PASS**
- Combined `git apply` + clean Release Vulkan build (`-DGGML_VULKAN=ON`, Vulkan SDK `1.4.363`, portable AVX2): **PASS**
- Targeted Vulkan backend parity (`test-backend-ops -b Vulkan1 -o MUL_MAT` on AMD Radeon AI PRO R9700 `gfx1201`): **`2,928 / 2,928` PASS (`rc=0`)**

---

## PR 1: `loader : evict Linux page cache via chunked POSIX_FADV_DONTNEED under --load-mode none`
**Patch**: [`01-load-mode-none-posix-fadv-dontneed.patch`](01-load-mode-none-posix-fadv-dontneed.patch) (`4,460 B`)

### Motivation
When loading large multi-shard GGUF models (`23–35 GiB` GPU weights + `20+ GiB` CPU-offloaded embeddings) on 64 GiB Linux workstations with `--load-mode none` (explicitly disabling `mmap` to avoid page-cache retention), standard `read()` calls still populate `20–40 GiB` of kernel page cache. On discrete GPUs that support PCIe runtime D3cold suspend (such as AMD RDNA 4), D3cold evicts `24–28 GiB` of VRAM into host RAM; combined with the stale page cache, this pushes the host into heavy swap thrashing (`> 4–8 GiB` active swap) and causes multi-second wakeup stalls.

### Design Summary
- During sequential weight streaming under `--load-mode none` on Linux (`#ifdef __linux__`), periodically issue `posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)` in page-aligned chunks (and on file close) after tensor data has been uploaded to the target backend buffer.
- Zero behavioral change on non-Linux platforms or under `--load-mode mmap`.

### Verification & R9700 Evidence
| Metric (`UD-Q4_K_XL` `23.0 GiB` + `20.3 GiB` CPU Engram on 64 GiB Linux host) | Before (`--load-mode none`) | After (`POSIX_FADV_DONTNEED`) |
|---|---|---|
| Active host swap delta under load | `> 2,500 MiB` | **`0.0 MiB`** |
| Uninterrupted 65 s idle D3cold (`runtime_status=suspended`) | Swap thrashing / OOM risk | **PASS (`0.0 MiB` active swap, `1.89 s` wakeup)** |
| 60-minute continuous server soak (`1,924` requests) | N/A | **`0.0 MiB` swap delta, `93.1 MiB` flat GTT** |

---

## PR 2: `server : accept per-request reasoning_budget alias and honor explicit -1 override`
**Patch**: [`02-server-reasoning-budget-alias-override.patch`](02-server-reasoning-budget-alias-override.patch) (`1,753 B`)

### Motivation
`llama-server` supports `--reasoning-budget <N>` as a server-wide default (e.g., `896` tokens for fast interactive tool use) and accepts per-request overrides via `reasoning_budget_tokens` / `thinking_budget_tokens`. However:
1. Clients following the CLI flag name naturally send `"reasoning_budget"` in JSON request bodies.
2. Passing an explicit `-1` (unlimited thinking) in a request was ignored when the server had a finite default `--reasoning-budget 896`, preventing per-request deep-reasoning escalation without restarting `llama-server`.

### Design Summary
- Accept `"reasoning_budget"` as a per-request alias alongside `"reasoning_budget_tokens"` and `"thinking_budget_tokens"` in `server-common.cpp`.
- Distinguish omitted vs explicitly specified `-1` so `"reasoning_budget": -1` (or any explicit `N >= 0`) cleanly overrides the server default for that request only.

### Verification & R9700 Evidence
- Verified live on `llama-server --reasoning-budget 896`: default chat calls cap thinking cleanly at `896` tokens, while per-request `"reasoning_budget": 12288` and `"reasoning_budget": -1` cleanly run full deep-reasoning traces (used across `n=90` AIME/LCB and `n=40` Bo2/Bo4 TTS evaluations with `100%` adherence).

---

## PR 3: `server : add --mmproj-idle-unload for lazy on-demand multimodal loading with text-only bypass`
**Patch**: [`03-server-lazy-mmproj-idle-unload.patch`](03-server-lazy-mmproj-idle-unload.patch) (`18,980 B`)

### Motivation
Serving a multimodal `mmproj` (`~1.0–1.5 GiB` BF16) permanently resident in VRAM or host RAM penalizes 95%+ text-only sessions on 24–32 GiB workstation GPUs (reducing KV headroom or D3cold RAM margin), while omitting `--mmproj` breaks multimodal agent capabilities (`modalities.vision == false`).

### Design Summary
- Adds `--mmproj-idle-unload <seconds>` (default `0` = legacy always-loaded behavior).
- Advertises `modalities.vision: true` in `/props` immediately at startup without loading `mmproj` weights until the first multimodal request arrives.
- Pure-text requests bypass `mmproj` loading completely (`0 MiB` VRAM/RAM overhead).
- On the first image/multimodal request, loads `mmproj` on demand (honoring `--no-mmproj-offload` for zero-VRAM CPU offload), serves the request, and automatically unloads `mmproj` after `<seconds>` of multimodal inactivity.

### Verification & R9700 Evidence
| Check (`--mmproj mmproj-BF16.gguf --no-mmproj-offload --mmproj-idle-unload 60`) | Result |
|---|---|
| `/props` `modalities.vision` before first image | `true` |
| Pure-text smoke (`19 * 21`) RSS delta | `+0.3 MiB` (`text_bypassed_mmproj: true`) |
| Vision smoke (on-demand CPU load + inference) | `0.36 s` wall, exact color identification (`0 MiB` VRAM used) |
| After 65 s uninterrupted idle | `mmproj_unloaded: true` (`~880–1,000 MiB` RSS reclaimed), PCIe D3cold `suspended` |
| Post-D3cold Vision wakeup | `1.89 s` wall, exact color identification |

---

## PR 4: `vulkan : optimize coopmat1 IQ3_S and IQ3_XXS load_a_to_shmem with LOAD_VEC_A=8 and branchless sign decode`
**Patch**: [`04-vulkan-iq3s-iq3xxs-load-vec-a8.patch`](04-vulkan-iq3s-iq3xxs-load-vec-a8.patch) (`5,906 B`)

### Motivation
In Vulkan `mul_mm_funcs.glsl`, cooperative-matrix (`coopmat1`) dequantization for `IQ3_S` and `IQ3_XXS` loaded weights at narrow vector width with branchy sign handling, leaving memory-level parallelism and ALU throughput underutilized during prompt prefill (`p2048`–`p8192`) on AMD RDNA 4 (`gfx1201`).

### Design Summary
- Switches Vulkan `coopmat1` `IQ3_S` and `IQ3_XXS` `load_a_to_shmem` paths to `LOAD_VEC_A=8` with packed 16-bit loads and branchless sign bit extraction (`bitfieldExtract` / arithmetic sign application).
- Pure shader optimization in `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_funcs.glsl`; zero host dispatch changes.

### Verification & R9700 Evidence
- `test-backend-ops -b Vulkan1 -o MUL_MAT` on `aa16847d7`: **`2,928 / 2,928` PASS (`rc=0`)**.
- R9700 (`gfx1201`) `GSQ-RCO IQ3_S` prefill (`llama-bench` `pp2048` / `pp8192`): **`+6.4%` prefill throughput** (`~3,832 tok/s` sustained even at `108K` prompt length).

---

## PR 5: `vulkan : add zero-spill L1-streaming Wave32 Q8_1 mid-batch (n=5..12) MUL_MAT shaders`
**Patch**: [`05-vulkan-rdna4-zero-spill-midbatch-q8-1.patch`](05-vulkan-rdna4-zero-spill-midbatch-q8-1.patch) (`24,155 B`)

### Motivation
Under multi-slot speculative decoding (e.g., `4` concurrent slots × `D=2` draft tokens = `n=12` verify tokens, or `2` slots × `D=4` = `n=10`), `MUL_MAT` batch sizes `n ∈ [5..12]` fall into a performance valley between `mul_mat_vec` (`n <= 4`) and cooperative-matrix `mul_mm` (`n >= 16`), where generic `mul_mm` suffers low tile utilization and high register pressure / VGPR spilling on RDNA 4 (`gfx1201`).

### Design Summary
- Adds a dedicated zero-spill L1-streaming Wave32 `Q8_1` integer-dot shader `matvec_midbatch_q8_1.comp` specialized for `c6` (`n=5..6`), `c8` (`n=7..8`), and `c12` (`n=9..12`) across `Q8_0`, `Q6_K`, `Q5_K`, and `IQ4_XS` (`4` Wave32 subgroups / `4` output rows per workgroup, streaming quantized `B` directly from L1 cache with zero shared-memory staging and zero VGPR spills).
- Dispatched cleanly in `ggml_vk_mul_mat()` for discrete Vulkan GPUs with `integer_dot_signed` and Wave32 support (`GGML_VK_DISABLE_MIDBATCH_Q8_1` escape hatch).

### Verification & R9700 Evidence
- `test-backend-ops -b Vulkan1 -o MUL_MAT` on `aa16847d7`: **`2,928 / 2,928` PASS (`rc=0`)**.
- R9700 (`gfx1201`) 4-slot concurrent speculative decode (`D=2`, `n=12` verify batch):
  - `UD-Q4_K_XL` (`4×32K`): **`339.9 agg / 382.7 sum tok/s`** (`temp=0`), **`316.0 / 368.9 tok/s`** (`temp=0.6`) — **`+12–16%`** over `mul_mm` fallback.
  - `IQ3_S` (`4×64K`): **`340.1 agg / 388.9 sum tok/s`** (`temp=0`), **`301.9 / 351.0 tok/s`** (`temp=0.6`).

---

## PR 6: `speculative : strict long-span prompt-lookup fast-path and context-adaptive long-context draft cap for draft-mtp`
**Patch**: [`06-spec-mtp-strict-prompt-lookup-and-adaptive-longctx.patch`](06-spec-mtp-strict-prompt-lookup-and-adaptive-longctx.patch) (`16,624 B`)

### Motivation
Two orthogonal bottlenecks occur with `draft-mtp` in real agentic coding and long-context workflows:
1. **Verbatim code-editing / refactoring**: When editing existing files or quoting logs/diffs, MTP drafting is capped at `D=3..4` tokens per step even when exact multi-line spans from the prompt are being reproduced verbatim. Naive short-span (`< 12` token) prompt lookup causes false matches and regressions on freeform text, while full-prompt re-indexing adds overhead on multi-turn sessions.
2. **Long-context KV bandwidth scaling**: At `D=4` (`n=5` verify tokens), FlashAttention over `32K–108K` KV caches scales linearly with `D+1` while haystack acceptance plateaus around `~2.1 tok/step`, costing `-15%..-20%` decode throughput compared to `D=2` at long contexts even though `D=4` wins `< 16K` by `+6..10%`.

### Design Summary
- **Strict incremental prompt-lookup fast-path (`--spec-mtp-lookup-min`, default `12`, `--spec-mtp-lookup-max`, default `14`, `0 = off`)**:
  - Maintains a lightweight per-sequence hash table indexed incrementally across multi-turn appends (`append_prompt_tokens`) and checks for an exact trailing `>= 12`-token match in the prompt history before invoking `ctx_dft`, emitting up to `14` draft tokens (`0` GPU draft cost, lossless exact verification).
  - Skips inactive dummy backend-sampling chains at runtime in `llm_graph_context::build_sampling()` while preserving full reserve allocation.
- **Context-adaptive long-context draft cap (`--spec-draft-longctx-pos`, default `24576`, `--spec-draft-longctx-n`, default `2`, `0 = off`)**:
  - Caps linear MTP drafting per slot to `min(n_max, longctx_n)` once `max(prompt.size(), dp.pos0) >= longctx_pos`, while leaving the strict `>= 12`-token prompt-lookup fast-path untouched and requiring `0 MiB` extra VRAM.

### Verification & R9700 Evidence (Qwen4-35B-A3B `mtp1207`, `D=4`)
| Workload | Baseline (`lookup=off`, `longctx=off`) | With PR 6 (`lookup 12..14`, `longctx 24576 -> D=2`) | Delta / Parity |
|---|---|---|---|
| Code-Edit Single-Turn (`4` tasks, `temp=0`) | `280.94 tok/s` | **`516.60 tok/s`** | **`+83.88%`** (`6/6` SHA-256 bit-exact) |
| Multi-Turn Iterative Refactor (`temp=0`) | `280.10 tok/s` | **`615.92 tok/s`** | **`+119.89%`** (SHA-256 bit-exact) |
| Freeform Control (`temp=0`) | `167.07 tok/s` | `167.62 tok/s` | `+0.33%` (zero overhead, bit-exact) |
| `32K` Haystack Decode (`UD-Q4` `2×64K`) | `109.48 tok/s` | **`134.07 tok/s`** | **`+22.46%`** |
| `49K` Haystack Decode (`UD-Q4` `2×64K`) | `119.72 tok/s` | **`140.68 tok/s`** | **`+17.51%`** |
| `108K` Haystack Decode (`IQ3_S` `2×128K`) | `112.53 tok/s` | **`139.48 tok/s`** | **`+23.95%`** |
| Short-Context `qualify10` / `sustained_json` | `213.60` / `232.93 tok/s` | `212.56` / `234.18 tok/s` | `±0.5%` (zero regression) |
