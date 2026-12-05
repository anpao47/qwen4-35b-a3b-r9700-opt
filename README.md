# Qwen4-35B-A3B Optimization on AMD Radeon AI PRO R9700 (Vulkan / RDNA 4)

Performance optimization, Vulkan RDNA 4 kernel fusion, and 4-gate certification repository for running **Qwen4-35B-A3B** (`UD-Q4_K_XL` backbone + embedded `Q5_K` MTP in VRAM + `engram-Q8_0` in CPU RAM) on an **AMD Radeon AI PRO R9700** (`Navi 48 / RDNA 4 gfx1201`, `32 GiB` GDDR6, Mesa RADV `Vulkan1`) with `llama.cpp`.

See [`QWEN4_R9700_OPTIMIZATION_REPORT.md`](QWEN4_R9700_OPTIMIZATION_REPORT.md) for the complete Phases 1–9 engineering report and [`CAMPAIGN_PLAN.md`](CAMPAIGN_PLAN.md) for the campaign methodology and promotion gates.

---

## Certified Headline Results (`qwen4-opt9-rc1` vs Phase 8 `qwen4-opt8-rc1` vs Stock `llama.cpp` `78ab1ed22`)

Configuration: `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`), `LLAMA_MTP_DRAFT_VOCAB_MAP=profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin`, `GGML_VK_MMVQ_W32_MIN_N=2`.

| Metric | Stock Default (`mmap`) | Stock Best (`--load-mode none`, `D=2`) | Phase 8 `qwen4-opt8-rc1` | **Phase 9 `qwen4-opt9-rc1`** | Gain vs Phase 8 | Gain vs Best Stock |
|---|---:|---:|---:|---:|---:|---:|
| **`qualify10` Mean Decode** | `86.29 tok/s` | `133.20 tok/s` | `180.93 tok/s` | **`185.39 tok/s`** | **`+2.5%`** | **`+39.2%`** (`+114.8%` vs `mmap`) |
| **`qualify10` Aggregate Decode** | `82.19 tok/s` | `130.47 tok/s` | `176.82 tok/s` | **`181.88 tok/s`** | **`+2.9%`** | **`+39.4%`** (`+121.3%` vs `mmap`) |
| **`qualify10` Peak / Multi-Turn Decode** | `102.71 tok/s` | `149.26 tok/s` | `194.64` / `192.33` | **`202.41` / `196.27 tok/s`** | **`+4.0%` / `+2.0%`** | **`+35.6%`** |
| **12K Context Prefill / Decode** | `2,337` / `102.7` | `2,717` / `128.5` | `3,191` / `167.3` | **`3,375.4` / `175.27 tok/s`** | **`+5.8%` / `+4.8%`** | **`+24.2%` / `+36.4%`** |
| **Server `32K` Prefill / TTFT / Decode** | — | — | `2,846` / `11.464 s` / `133.9` (`15.33 ms`) | **`3,194.1` / `10.217 s` / `139.93 tok/s` (`14.71 ms`)** | **`+12.2%` pp / `-1.25 s` TTFT / `+4.5%` tg** | — |
| **Server `49K` Prefill / TTFT / Decode** | — | — | `2,638` / `18.550 s` / `137.7` (`14.60 ms`) | **`3,130.5` / `15.631 s` / `134.29 tok/s` (`13.97 ms`)** | **`+18.7%` pp / `-2.92 s` TTFT / `-4.3%` step** | — |
| **`dual_32k` Wall / Slow-Slot Stream** | — | — | `25.27 s` (`[106.3, 13.2]`) | **`22.93 s` (`[135.61, 63.31]`, `2/2` PASS)** | **`-9.2%` wall / `4.8×` slow slot** | — |
| **Official Thinking / Sustained JSON (`phase6_suite`)** | — | — | `169.08` (`13.94 ms`) / `140.93` (`16.37 ms`) | **`174.29` (`13.56 ms`) / `189.86 tok/s` (`12.91 ms`)** | **`+3.1%` Think / `+34.7%` JSON** | — |
| **JSON Grammar Smoke (`json_grammar`)** | — | — | `131.82 tok/s` | **`148.67 tok/s`** (`3/3` PASS) | **`+12.8%`** | — |
| **`qualify12` Extended Wall** | — | `36.67 s` | `29.43 s` (`12/12`) | **`28.23 s` (`12/12` PASS, `0.0 MiB` swap)** | **`-4.1%` wall** | **`-23.0%` wall** |
| **ABBA `llama-bench` `tg128` (`d=0` / `d=8192`)** | — | `91.70` / `87.50` | `110.16` / `105.67` (paired) | **`114.94` / `108.73 tok/s`** (`114.59`/`108.71` vs stock) | **`+4.3%` / `+2.9%`** | **`+25.0%` / `+24.3%`** |
| **ABBA `llama-bench` `p8192` (`d=0` / `d=8192`)** | — | `3,827.2` / `3,341.7` | `3,792.1` / `3,318.6` (paired) | **`4,323.3` / `3,839.4 tok/s`** (`4,333.1`/`3,845.9` vs stock) | **`+14.0%` / `+15.7%`** | **`+13.2%` / `+15.1%`** |
| **Long-Context `tg128` (`32K` / `49K` depth)** | — | — | `106.49` / `104.61` | **`108.33` / `106.26 tok/s`** (`pp1024`: `3,434`/`3,160`) | **`+1.7%` / `+1.6%`** | `91.2%` of `d=0` (`116.47`) at `49K` |
| **Vulkan1 `test-backend-ops` Parity** | — | — | `25,721 / 25,721` | **`25,721 / 25,721` (`100%`)** | Full suite certified | Certified |
| **Held-Out Qualification + Smokes** | `10/10` | `22/22` | `22/22` + `3/3` | **`22/22` + `3/3` smokes (`0` hall.)** | Parity | Certified |
| **60-Minute Guarded Soak** | — | — | `1,550/1,550` (`145.7→146.6 tok/s`, `+0.59%`) | **`1,577/1,577` (`161.38→161.79 tok/s`, `+0.25%`, `0.0 MiB` swap)** | **`+10.4%` Q4 tok/s** | Certified |

---

## Repository Layout

```text
├── LICENSE                             # MIT License
├── README.md
├── CAMPAIGN_PLAN.md                    # Multi-phase optimization & 4-gate certification plan
├── QWEN4_R9700_OPTIMIZATION_REPORT.md  # Full Phases 1–9 engineering report, profiles, and results
├── GOAL_STARTING_PROMPT.md             # Campaign specification and invariants
├── model_manifest.json                 # Exact HF commit & SHA-256 checksums for weights
├── patches/                            # Unified git patch series (0001..0035) on llama.cpp 78ab1ed22
├── profiles/                           # Qwen4 DVM2 (64K/128K) and DVM3 (32K/64K/128K) draft vocab maps
├── harness/                            # Standalone Linux amdgpu hardware guard + qualification/soak harness
├── scripts/                            # ABBA llama-bench runner, Phase 6–9 suite, DVM2/DVM3 builder, prewarm
├── builds/qwen4-opt-rc1/SHA256SUMS     # Certified Phase 4 release binary checksums
├── builds/qwen4-opt5-rc1/SHA256SUMS    # Certified Phase 5 release binary checksums
├── builds/qwen4-opt6-rc1/SHA256SUMS    # Certified Phase 6 release binary checksums
├── builds/qwen4-opt7-rc1/SHA256SUMS    # Certified Phase 7 release binary checksums
├── builds/qwen4-opt8-rc1/SHA256SUMS    # Certified Phase 8 release binary checksums
├── builds/qwen4-opt9-rc1/SHA256SUMS    # Certified Phase 9 release binary checksums
├── handoff/phase5-opt5-handoff/        # Phase 5 (qwen4-opt5) specification & handoff package
├── handoff/phase6-opt6-handoff/        # Phase 6 (qwen4-opt6) roadmap & /goal handoff package
├── handoff/phase7-opt7-handoff/        # Phase 7 (qwen4-opt7) roadmap & /goal handoff package
├── handoff/phase8-opt8-handoff/        # Phase 8 (qwen4-opt8) roadmap & /goal handoff package
├── handoff/phase9-opt9-handoff/        # Phase 9 (qwen4-opt9, Tracks 1–3 + Hermes cutover) handoff package
├── handoff/phase10-opt10-handoff/      # Phase 10 (qwen4-opt10, WMMA MUL_MAT_ID + Hermes cache + Thinking sampler) handoff package
└── runs/                               # Structured JSON/JSONL evidence across Phases 1–9
```

---

## Reproducing the Certified Release Build (`qwen4-opt9-rc1`)

Apply the unified patch series (`patches/0001..0035`) onto upstream `llama.cpp` commit `78ab1ed22` using **Vulkan SDK 1.4.363+** (`glslc` with `GL_EXT_integer_dot_product`, `GL_KHR_cooperative_matrix`, and `GL_EXT_bfloat16` support):

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout -b qwen4-opt9 78ab1ed22
git am /path/to/qwen4-35b-a3b-r9700-opt/patches/*.patch

cmake -S . -B build-opt9-rc1 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_CCACHE=OFF \
  -DVulkan_GLSLC_EXECUTABLE=/path/to/vulkan-sdk/x86_64/bin/glslc \
  -DVulkan_INCLUDE_DIR=/path/to/vulkan-sdk/x86_64/include \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON \
  -DGGML_AVX512=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-opt9-rc1 --target llama-server llama-bench llama-cli test-backend-ops -j $(nproc)
```

### Patch Series Summary (`patches/`)
- `0001`–`0006`: Forward-ported RDNA 4 (`gfx1201`) R9700 optimizations (`opt4`–`opt7`): Q8_0 multi-column `B`-preload, FlashAttention `kvsep`/Wave32 tuning, `VkEvent` reclamation, grouped NVFP4/BF16 `MUL_MAT_ID`, Adaptive MTP + `DVM2` nested draft vocab + GDN replay fusion, 2-pass Vulkan `ARGMAX`, and `rbudget` GPU backend sampling.
- `0007`: Wave32 active-expert grouped `Q4_K`/`Q5_K`/`Q6_K` `MUL_MAT_ID` shader (`mul_mat_vec_id_grouped_qk_q8_1.comp`) + 2-op `HC_POST_GATE2` fusion.
- `0008`: Safe 3× `count_experts` caching (`ARGSORT`/`TOP_K`), Qwen4 `DVM2` nested 64K/128K draft head wiring, decode-guarded (`n_tokens <= 16`) K/V+QSA-`kpool`-only MTP catch-up, and `LLAMA_BENCH_PLE` split loader shim.
- `0009`: `SCALE_SILU` fusion in `unary.comp`, pre-sliced 4-op `HC_POST_GATE` in `qwen4exp.cpp`, and grouped `MUL_MAT_ID_MUL` routing-weight fusion across all 40 MoE down-projections.
- `0010`: **Phase 5A** — Fused Wave32 grouped MoE `gate + up + SwiGLU` (`MUL_MAT_ID_GLU`, `NUM_ROWS=2`, `MIN_BATCH=1`) across all 40/40 MoE layers (`-80` dispatches/step).
- `0011`: **Phase 5B** — Hoisted-A multi-column `Q8_0 × F32` MatVec on RDNA 4 bypassing `quantize_q8_1` + barrier (`-300` dispatches/step).
- `0012`: **Phase 5C** — Zero-extra-VRAM 3-tier nested `DVM3` (`32K/64K/128K`) draft vocab head (`ggml_view_2d` prefix slices) with Qwen4-calibrated vocab map (`scripts/build_qwen4_dvm2.py`).
- `0013`: **Phase 5D** — `QWEN4_PLE_GATE` (11-op Engram gate → 1 Wave32 shader), `SIGMOID_MUL_ADD` (40× shared-expert tails), `ADD_SOFTPLUS_MUL` (30× GDN alpha gates), and strided `UNARY_MUL` recovery.
- `0014`: **Phase 6B** — Zero-atomic 4-bit VGPR 1-VRAM-pass Wave32 radix `TOP_K` (`topk_radix_select.comp`, routed for `k >= 256 && ncols > 1024`), 4× unrolled `WG=1024` `TOP_K_MASK`, and per-graph QSA constant `FILL` hoisting (`-27` dispatches, `-205 us` at `49K`).
- `0015`: **Phase 6C-a** — `RMS_NORM_SCALE` (`-60` GDN L2-norm `SCALE` dispatches), `RMS_NORM_MUL_IMROPE` (`-40` QSA `ROPE` dispatches + MTP draft `VIEW_SET_ROWS`), and strided 3D gate `SIGMOID_MUL` (`-10` `CONT` dispatches).
- `0016`: **Phase 6C-b** — Fused `GDN_CONV_REPLAY_SILU` (`gdn_conv_replay_silu.comp`) collapsing 5 GDN conv-state ops (`GET_ROWS + CONCAT + CONT(TRANSPOSE) + CPY + SSM_CONV_SILU`) into 1 shader (`-120` dispatches/step in MTP, `-60` in `llama-bench`, `-839 us` logged).
- `0017`: **Phase 6D-a** — Fused Wave32 `Q8_0_HC_PRE_GATED` (`q8_0_hc_pre_gated.comp`, `m=8192, k=256`, zero LDS/barriers) collapsing `80×` `MUL_MAT_VEC + DSV4_HC_PRE` (`-80` dispatches, `-798 us/step`, 2.48× faster).
- `0018`: **Phase 6D-b** — Fused 2-row-per-WG DP4A `Q8_0_HC_DOWN_SILU` (`q8_0_hc_down_silu.comp`, `m=260, k=8192`, `vec4` B loads + in-register `packSnorm4x8` + `dotPacked4x8EXT`) collapsing `80×` `MUL_MAT_VEC + SCALE_SILU` (`-80` dispatches, `-220 us/step`).
- `0019`: **Phase 6E** — Wave32 decode `LIGHTNING_INDEXER` and native `Q8_0` fused `GET_ROWS_LIGHTNING_INDEXER` (`lightning_indexer_decode.comp`, 4 Wave32s/WG, zero LDS/barriers, cutting `49K` QSA indexer VRAM traffic 8.5× from `143.2 MB → 16.8 MB` and latency from `917 us → ~150 us`).
- `0020`: **Phase 6F** — Guard `SIGMOID_MUL_ADD` against internal `sig`/`mul` reuse in tail `ADD`, fixing a pre-existing Phase 5 edge case for **`25,721 / 25,721` (`100.000%`)** full Vulkan1 `test-backend-ops` parity.
- `0021`: **Phase 7A-1** — 4-lane coalesced Wave32 DP4A `Q8_0_GATE_UP_SILU` (`q8_0_gate_up_silu.comp`, `pack32(i16vec2)` + 2-op `subgroupShuffleXor` `amax` + `packSnorm4x8` + `dotPacked4x8EXT`) fusing shared-expert `gate + up + SwiGLU` across all 40 MoE layers (`-80` dispatches/step, shared-expert cluster `985 → 353 us` / `198 us` warm).
- `0022`: **Phase 7A-2/3** — 32-WG fused `ROUTER_TOPK_MOE` (`router_topk_moe.comp`, 4× unrolled `vec4`, coherent scratch/counter ring with per-wave `memoryBarrierBuffer()`) and Wave32 `DOT_SIGMOID_MUL_ADD` (`dot_sigmoid_mul_add.comp`, folding `40× m=1` shared-expert sigmoid gates into `SIGMOID_MUL_ADD`, `-40` dispatches/step, `465 → 210 us`).
- `0023`: **Phase 7B** — Single-pass Wave32 `rms_norm_vec4_128.comp` (4 rows/WG, zero barriers, `-53%` on `30× (128,32,3)`) and `rms_norm_vec4_2048.comp` (2 `vec4`/thread in registers, `-55%` on `82× (2048,4,3)`, total `-658 us/step` on `RMS_NORM`), `pack32(i16vec2)` in `q8_0_hc_down_silu.comp`, and RDNA 4 `Q8_0`/`Q5_K`/`Q6_K` `NUM_ROWS=2` in `mul_mat_vecq`.
- `0024`: **Phase 7C-1** — 128-bit `uvec4` `block_q4_K_packed128`/`block_q5_K_packed128` + `pack32(u16vec2)` `Q6_K` + `fma` in `mul_mat_vec_id_grouped_qk_q8_1.comp` (keeping `NUM_ROWS=2, MIN_BATCH=1`), and restricting `ROUTER_TOPK_MOE` default to `n_rows == 1` (`GGML_VK_ROUTER_MAX_N=1`).
- `0025`: **Phase 7C-2** — Hardware INT8 DP4A `q8_0_hc_pre_gated.comp` (`vec4` B quantized once via 4-lane `packSnorm4x8` and reused 4× across HC streams via `dotPacked4x8EXT`) and coalesced `vec4` `dsv4_hc_post_v4.comp` (`HAS_COMB==0` fast path for `80× HC_POST_GATE`).
- `0026`: **Phase 8A** — Dedicated coalesced 4-lane-per-block Wave32 DP4A `Q8_0` MatVec shader (`q8_0_matvec_dp4a.comp`, `NUM_ROWS=4, WAVES_PER_WG=8`, bypassing `quantize_q8_1` + barrier) dispatched strictly for `n == 4` (`m >= 1024, k >= 256, k % 32 == 0`).
- `0027`: **Phase 8B** — GDN dispatch collapse (`-90` dispatches/step): `rms_norm_vec4_128_mul_sigmoid.comp` (`RMS_NORM_MUL_SIGMOID_MUL`, `-30` `SIGMOID_MUL`), `gdn_beta_gate_prep.comp` (`GDN_BETA_GATE_PREP`, `-30` standalone `SIGMOID`), and `rms_norm_vec4_128_scale_pair.comp` (`RMS_NORM_SCALE_PAIR`, `-30` back-to-back `q_conv`/`k_conv` L2-norm `RMS_NORM+SCALE` pairs).
- `0028`: **Phase 8C** — Zero-realloc multi-size small-batch `ggml_cgraph` cache in `llama_context` (`SMALL_GRAPH_CACHE_MAX = 4`, configurable via `LLAMA_GRAPH_CACHE_SLOTS`, `n_tokens <= 8`), eliminating per-step `ctx_dft` draft (`n=1`) ↔ catch-up (`n=3`) graph rebuilds/reallocations at only ~25 MiB VRAM overhead.
- `0029`: **Phase 8C Fix** — Validate `graph->leafs[i]` sizes in `ggml_gallocr_needs_realloc()` (`ggml/src/ggml-alloc.c`), fixing a latent upstream-class buffer-overlap bug when unconsumed input leaves (e.g., QSA `pool_mask` in `kv_only` cached graphs) grow across concurrent multi-slot prefill+decode rebuilds.
- `0030`: **Phase 9A-1** — Built-in Linux `posix_fadvise(..., POSIX_FADV_DONTNEED)` incremental chunked page-cache eviction under `--load-mode none` in `src/llama-model-loader.cpp`, guaranteeing `0.0 MiB` startup swap and `0.0%` redundant page-cache residency even immediately after `mmap` runs.
- `0031`: **Phase 9A-2** — GPU-assisted lossless grammar sampling (`include/llama.h`, `src/llama-context.cpp`, `src/llama-sampler.cpp`, `common/sampling.cpp`): lazy single-row raw logits D2H (`llama_get_raw_logits_ith`), GPU top-1 speculative grammar verification (~95.6% accept rate on `sustained_json`), lossless top-K (`128/1024`) greedy fallback, and pure-greedy `temp=0` filter-chain collapse (`sustained_json` `140.93 → 189.86 tok/s`, `+34.7%` / `-3.46 ms/step`, bit-for-bit exact parity; `qualify10` `+4.5 tok/s`, peak `202.41 tok/s`).
- `0032`: **Phase 9B-1a** — Sparse GQA FlashAttention prefill folding (`gqa_ratio = qk_ratio`) in `ggml-vulkan.cpp` gated at the exact empirical breakeven `KV >= max(4096, 9 * n_kv_max)` (zero `0K–16K` regression, `-1.35 s` `49K` TTFT).
- `0033`: **Phase 9B-1c** — `KHR_coopmat` `16×16×16` FP16→FP32 WMMA prefill `LIGHTNING_INDEXER` (`lightning_indexer_cm1.comp`, 4 Wave32s, `BT=32 × BK=32`, causal all-`-inf` tile early-exit, `264/264` parity, `p1024 @ 32K/49K` `+22% / +35%`).
- `0034`: **Phase 9B-1d** — Fused MoE expert weighting `MUL + VIEW + MULTI_ADD` into single-pass `moe_weighted_sum.comp` (`n_exp ∈ [2..15]`), eliminating `5.23 GB`/chunk VRAM round-trips (`-11.6 ms/chunk`, `p8192 @ d=0` `4,333 tok/s`, `ctx_32k` TTFT `10.22 s`, `ctx_49k` TTFT `15.63 s`).
- `0035`: **Phase 9B-2** — Decode-priority prefill interleaving (`K=16` pure decode steps per concurrent long-prompt chunk, configurable via `LLAMA_SERVER_DECODE_PRIO_STEPS`, zero single-slot overhead), boosting `dual_32k` slow-slot streaming **`4.8×`** (`13.2 → 63.31 tok/s`) while cutting total `dual_32k` wall time `25.27 → 22.93 s`.

---

## Operational Notes

- **Engram RAM residency & zero startup swap**: Always launch with `--load-mode none --lazy-mode off` when placing `engram-Q8_0` (`20.27 GiB`) in CPU RAM (`--ple <engram> -ot per_layer_token_embd=CPU`). Patch `0030` automatically evicts Linux page cache via `POSIX_FADV_DONTNEED` during shard reads, keeping startup and steady-state swap at `0.0 MiB`.
- **Idle D3cold safety**: Keep `--cache-ram 0` on 64 GiB-class hosts so `amdgpu` D3cold eviction of the `26.7 GiB` VRAM working set retains `> 8 GiB` free host RAM (`9,234–35,494 MiB` measured) alongside the `20.27 GiB` engram and wakes cleanly (`0.127–1.51 s`).
- **Portable AVX2**: CPU `engram-Q8_0` gather is DDR5 random-row-read bound (`~25–45 us/step`); `AVX-512` yielded `0.0%` speedup in A/B testing, so `qwen4-opt9-rc1` builds with portable `AVX2`.
