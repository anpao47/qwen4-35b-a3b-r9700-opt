# Qwen4-35B-A3B Optimization on AMD Radeon AI PRO R9700 (Vulkan / RDNA 4)

Performance optimization, Vulkan RDNA 4 kernel fusion, and 4-gate certification repository for running **Qwen4-35B-A3B** (`UD-Q4_K_XL` backbone + embedded `Q5_K` MTP in VRAM + `engram-Q8_0` in CPU RAM) on an **AMD Radeon AI PRO R9700** (`Navi 48 / RDNA 4 gfx1201`, `32 GiB` GDDR6, Mesa RADV `Vulkan1`) with `llama.cpp`.

See [`QWEN4_R9700_OPTIMIZATION_REPORT.md`](QWEN4_R9700_OPTIMIZATION_REPORT.md) for the complete Phases 1–6 engineering report and [`CAMPAIGN_PLAN.md`](CAMPAIGN_PLAN.md) for the campaign methodology and promotion gates.

---

## Certified Headline Results (`qwen4-opt6-rc1` vs Phase 5 `qwen4-opt5-rc1` vs Stock `llama.cpp` `78ab1ed22`)

Configuration: `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`), `LLAMA_MTP_DRAFT_VOCAB_MAP=profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin`, `GGML_VK_MMVQ_W32_MIN_N=2`.

| Metric | Stock Default (`mmap`) | Stock Best (`--load-mode none`, `D=2`) | Phase 5 `qwen4-opt5-rc1` | **Phase 6 `qwen4-opt6-rc1`** | Gain vs Phase 5 | Gain vs Best Stock |
|---|---:|---:|---:|---:|---:|---:|
| **`qualify10` Mean Decode** | `86.29 tok/s` | `133.20 tok/s` | `158.00 tok/s` | **`169.99 tok/s`** | **`+7.6%`** | **`+27.6%`** (`+97.0%` vs `mmap`) |
| **`qualify10` Aggregate Decode** | `82.19 tok/s` | `130.47 tok/s` | `153.11 tok/s` | **`168.35 tok/s`** | **`+10.0%`** | **`+29.0%`** |
| **`qualify10` Peak / Multi-Turn Decode** | `102.71 tok/s` | `149.26 tok/s` | `170.75` / `175.12` | **`183.45` / `185.12 tok/s`** | **`+7.4%` / `+5.7%`** | **`+22.9%`** |
| **12K Context Prefill / Decode** | `2,337` / `102.7` | `2,717` / `128.5` | `3,151` / `145.4` | **`3,184` / `167.1 tok/s`** | **`+1.0%` / `+14.9%`** | **`+17.2%` / `+30.0%`** |
| **Server `32K` / `49K` Context Decode** | — | — | `109.5` / `120.9` | **`130.1` / `130.5 tok/s`** | **`+18.9%` / `+7.9%`** | — |
| **Official Thinking / JSON Grammar Smokes** | — | — | `144.95` / `124.13` | **`167.54` / `153.44 tok/s`** | **`+15.6%` / `+23.6%`** | — |
| **`qualify10` Wall Time / GPU Energy** | `34.31 s` / `1.75 Wh` | `21.67 s` / `1.858 Wh` | `15.81 s` / `1.373 Wh` | **`15.67 s` / `1.287 Wh`** | **`-0.9%` / `-6.3%`** | **`-27.7%` / `-30.7%`** |
| **`qualify12` Extended Wall / Wave2 16K** | — | `36.67 s` / `7.80 s` | `29.73 s` / `6.80 s` | **`28.67 s` / `6.42 s`** | **`-3.6%` / `-5.6%`** | **`-21.8%` / `-17.7%`** |
| **ABBA `llama-bench` `tg128` (`d=0` / `d=8192`)** | — | `91.71` / `87.37` | `100.29` / `94.62` | **`110.49` / `103.73 tok/s`** | **`+10.2%` / `+9.6%`** | **`+19.6%` / `+18.8%`** |
| **ABBA `llama-bench` `p3` (`d=0` / `d=8192`)** | — | `158.93` / `158.25` | `173.56` / `178.74` | **`212.14` / `195.61 tok/s`** | **`+13.9%` / `+6.6%`** | **`+33.5%` / `+23.6%`** |
| **ABBA `llama-bench` `p8192` (`d=0` / `d=8192`)** | — | `3,518.3` / `3,114.8` | `3,995.5` / `3,498.5` | **`4,055.8` / `3,550.6 tok/s`** | **`+1.3%` / `+1.4%`** | **`+15.3%` / `+14.0%`** |
| **Long-Context `tg128` (`32K` / `49K` depth)** | — | — | `90.08` / `87.64` | **`101.05` / `100.45 tok/s`** | **`+12.2%` / `+14.6%`** | `91.5%` of `d=0` at `49K` |
| **Vulkan1 `test-backend-ops` Parity** | — | — | `4,200 / 4,200` | **`25,721 / 25,721` (`100%`)** | Full suite certified | Certified |
| **Held-Out Qualification + Smokes** | `10/10` | `22/22` | `22/22` + `3/3` | **`22/22` + `3/3` smokes (`0` hall.)** | Parity | Certified |
| **60-Minute Guarded Soak** | — | — | `1,504/1,504` (`134.5 tok/s`) | **`1,550/1,550` (`143.4 tok/s`, `-0.27%`)** | **`+6.7%` sustained** | Certified |

---

## Repository Layout

```text
├── LICENSE                             # MIT License
├── README.md
├── CAMPAIGN_PLAN.md                    # Multi-phase optimization & 4-gate certification plan
├── QWEN4_R9700_OPTIMIZATION_REPORT.md  # Full Phases 1–6 engineering report, profiles, and results
├── GOAL_STARTING_PROMPT.md             # Campaign specification and invariants
├── model_manifest.json                 # Exact HF commit & SHA-256 checksums for weights
├── patches/                            # Unified git patch series (0001..0020) on llama.cpp 78ab1ed22
├── profiles/                           # Qwen4 DVM2 (64K/128K) and DVM3 (32K/64K/128K) draft vocab maps
├── harness/                            # Standalone Linux amdgpu hardware guard + qualification/soak harness
├── scripts/                            # ABBA llama-bench runner, Phase 6 suite, DVM2/DVM3 builder, prewarm
├── builds/qwen4-opt-rc1/SHA256SUMS     # Certified Phase 4 release binary checksums
├── builds/qwen4-opt5-rc1/SHA256SUMS    # Certified Phase 5 release binary checksums
├── builds/qwen4-opt6-rc1/SHA256SUMS    # Certified Phase 6 release binary checksums
├── handoff/phase5-opt5-handoff/        # Phase 5 (qwen4-opt5) specification & handoff package
├── handoff/phase6-opt6-handoff/        # Phase 6 (qwen4-opt6) roadmap & /goal handoff package
├── handoff/phase7-opt7-handoff/        # Phase 7 (qwen4-opt7) roadmap & /goal handoff package
└── runs/                               # Structured JSON/JSONL evidence across Phases 1–6
```

---

## Reproducing the Certified Release Build (`qwen4-opt6-rc1`)

Apply the unified patch series (`patches/0001..0020`) onto upstream `llama.cpp` commit `78ab1ed22` using **Vulkan SDK 1.4.363+** (`glslc` with `GL_EXT_integer_dot_product`, `GL_KHR_cooperative_matrix`, and `GL_EXT_bfloat16` support):

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout -b qwen4-opt6 78ab1ed22
git am /path/to/qwen4-35b-a3b-r9700-opt/patches/*.patch

cmake -S . -B build-opt6-rc1 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_CCACHE=OFF \
  -DVulkan_GLSLC_EXECUTABLE=/path/to/vulkan-sdk/x86_64/bin/glslc \
  -DVulkan_INCLUDE_DIR=/path/to/vulkan-sdk/x86_64/include \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON \
  -DGGML_AVX512=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-opt6-rc1 --target llama-server llama-bench test-backend-ops -j $(nproc)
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

---

## Operational Notes

- **Engram RAM residency**: Always launch with `--load-mode none --lazy-mode off` when placing `engram-Q8_0` (`20.27 GiB`) in CPU RAM (`--ple <engram> -ot per_layer_token_embd=CPU`). Default `mmap` causes backbone upload to evict ~91% of the engram from Linux page cache.
- **Idle D3cold safety**: Keep `--cache-ram 0` on 64 GiB-class hosts so `amdgpu` D3cold eviction of the `26.7 GiB` VRAM working set retains `> 8 GiB` free host RAM (`9,234–16,072 MiB` measured) alongside the `20.27 GiB` engram and wakes cleanly in `1.51 s`.
- **Portable AVX2**: CPU `engram-Q8_0` gather is DDR5 random-row-read bound; `AVX-512` yielded `0.0%` speedup in A/B testing, so `qwen4-opt6-rc1` builds with portable `AVX2`.
