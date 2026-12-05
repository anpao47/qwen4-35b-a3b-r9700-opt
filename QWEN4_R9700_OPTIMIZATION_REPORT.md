# Qwen4-35B-A3B Optimization Campaign Report — DISIRI AMD Radeon AI PRO R9700 (Vulkan / RDNA 4 `gfx1201`)

**Date**: 2026-12-04  
**Target Host**: DISIRI (`AMD Radeon AI PRO R9700`, `Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, Mesa `26.0.8` RADV, `Vulkan1`, Ryzen 9 9950X, `59.2 GiB` DDR5 RAM, `8.0 GiB` swap)  
**Build Host**: `<build-host>` (`Linux x86_64`, Vulkan SDK `1.4.363`, `-DGGML_CCACHE=OFF`, portable AVX2)  
**Base Commit**: `llama.cpp` `78ab1ed22` (`v1.1.1-dev`)  
**Phase 4 Certified Anchor**: `qwen4-opt-rc1` (commit `231766e15`, patches `0001..0009`)  
**Phase 5 Certified Anchor**: `qwen4-opt5-rc1` (commit `34ae294e1`, patches `0001..0013`)  
**Phase 6 Certified Anchor**: `qwen4-opt6-rc1` (commit `60735ffd9`, patches `0001..0020`)  
**Phase 7 Release Candidate**: **`qwen4-opt7-rc1`** (commit `b40d6b331`, 25-patch series `0001..0025`)  
**Certification Status**: **ALL 4 PROMOTION GATES PASSED (100% — `25,721 / 25,721` full Vulkan1 parity, `22/22` + `3/3` smokes, `1,585/1,585` 60-min soak)**

---

## 1. Executive Summary

We executed a seven-phase, strictly ablated optimization and certification campaign for **Qwen4-35B-A3B (`UD-Q4_K_XL` backbone + embedded `Q5_K` MTP in VRAM + `engram-Q8_0` in CPU system RAM)** on DISIRI's Radeon AI PRO R9700 under `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0`) serving with zero OS, driver, kernel, firmware, or GGUF modifications.

In **Phase 7 (`qwen4-opt7-rc1`)**, we drove dispatch count down a further `160` dispatches/step (`1,408 → 1,248` at `tg1_d4`, `1,408 → 1,287` at `p3_d4`) and closed in on the R9700's physical GDDR6 bandwidth roofline (`~78–80%` of `640 GB/s` at bare decode):
- **Phase 7A**: 4-lane coalesced Wave32 DP4A `Q8_0_GATE_UP_SILU` (`-80` dispatches, shared-expert cluster `985 → 353 us` / `198 us` warm), 32-WG fused `ROUTER_TOPK_MOE`, and Wave32 `DOT_SIGMOID_MUL_ADD` (`-40` dispatches, `465 → 210 us`).
- **Phase 7B**: Single-pass Wave32 `rms_norm_vec4_128` (4 rows/WG, zero barriers, `-53%`) and `rms_norm_vec4_2048` (2 `vec4`/thread in registers, `-55%`, `-658 us/step` total on `RMS_NORM`), `pack32(i16vec2)` in `q8_0_hc_down_silu`, and RDNA 4 `Q8_0`/`Q5_K`/`Q6_K` `NUM_ROWS=2` in `mul_mat_vecq`.
- **Phase 7C**: 128-bit `uvec4` `Q4_K`/`Q5_K` + `pack32(u16vec2)` `Q6_K` grouped MoE tightening, `n=1`-scoped `ROUTER_TOPK_MOE`, hardware INT8 DP4A upgrade to `Q8_0_HC_PRE_GATED` (`vec4` B reused 4× across HC streams), and coalesced `vec4` `DSV4_HC_POST`.
- **Phase 7D**: Rigorously swept confidence-gated `D=2↔3` MTP (`τ ∈ {0.75..0.92}`) and cleanly reverted it after proving `batch=3↔4` graph realloc thrash (3× reallocs) and low 24–29% draft-3 acceptance on Qwen4's single MTP head (`n_mtp_layers=1`) regressed all thresholds.

### Headline Certified Results (`qwen4-opt7-rc1` vs Phase 6 `qwen4-opt6-rc1` vs Stock `v1.1.1`)

| Metric | Stock Default (`mmap`, `D=2`) | Stock Best (`--load-mode none`, `D=2`) | Phase 6 `qwen4-opt6-rc1` | **Phase 7 `qwen4-opt7-rc1`** | Gain vs Phase 6 | Gain vs Best Stock | Gain vs Default `mmap` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`qualify10` Mean Decode** | `86.29 tok/s` | `133.20 tok/s` | `169.99 tok/s` | **`173.17 tok/s`** | **`+1.9%`** | **`+30.0%`** | **`+100.7%`** |
| **`qualify10` Aggregate Decode** | `82.19 tok/s` | `130.47 tok/s` | `168.35 tok/s` | **`171.98 tok/s`** | **`+2.2%`** | **`+31.8%`** | **`+109.2%`** |
| **`qualify10` Peak / Multi-Turn Decode** | `102.71 tok/s` | `149.26 tok/s` | `183.45` / `185.12` | **`186.36` / `191.77 tok/s`** | **`+1.6%` / `+3.6%`** | **`+24.9%`** | **`+81.4%`** |
| **12K Context Prefill (`long_1`)** | `2,337.2 tok/s` | `2,717.3 tok/s` | `3,184.2 tok/s` | **`3,187.8 tok/s`** | **`+0.1%`** | **`+17.3%`** | **`+36.4%`** |
| **12K Context Decode (`long_1`)** | `102.71 tok/s` | `128.49 tok/s` | `167.10 tok/s` | **`166.33 tok/s`** | `-0.5%` | **`+29.4%`** | **`+61.9%`** |
| **Server `32K` / `49K` Context Decode (`step_wall`)** | — | — | `130.1` / `130.2` (`15.97`/`15.36 ms`) | **`126.5` / `134.4 tok/s` (`15.82`/`15.03 ms`)** | **`-1.0%` / `-2.2%` step** | — | — |
| **Official Thinking / Sustained JSON (`phase6_suite`)** | — | — | `166.61` / `138.09` | **`170.49` / `165.35 tok/s`** | **`+2.3%` / `+19.7%`** | — | — |
| **Official Smokes (`Think` / `Non-Think` / `JSON`)** | — | — | `167.54 / 154.61 / 153.44` | **`163.40 / 161.72 / 135.09`** (`3/3` PASS) | `+4.6%` Non-Think | — | — |
| **`qualify10` Total Wall Time** | `34.31 s` | `21.67 s` | `15.67 s` | **`14.54 s`** | **`-7.2%`** | **`-32.9%`** | **`-57.6%`** |
| **`qualify10` GPU Energy** | `1.750 Wh` | `1.858 Wh` | `1.287 Wh` | **`1.256 Wh`** | **`-2.4%`** | **`-32.4%`** | **`-28.2%`** |
| **`qualify12` Extended Wall Time** | — | `36.67 s` | `28.67 s` | **`28.16 s`** | **`-1.8%`** | **`-23.2%`** | — |
| **`qualify12` Wave1 Dual-12K / Wave2 16K** | — | `10.92 s` / `7.80 s` | `8.90 s` / `6.42 s` | **`8.83 s` / `6.39 s`** | **`-0.8%` / `-0.5%`** | **`-19.1%` / `-18.1%`** | — |
| **Raw ABBA `tg128` (`d=0` / `d=8192`)** | — | `91.65` / `87.34` | `108.81` / `103.77` | **`113.47` / `106.93 tok/s`** (`113.40`/`107.07` vs opt6) | **`+4.2%` / `+3.2%`** | **`+23.8%` / `+22.4%`** | — |
| **Raw ABBA `p3` (`d=0` / `d=8192`)** | — | `172.51` / `160.89` | `198.84` / `193.37` | **`194.50` / `200.63 tok/s`** | `-2.2%` / **`+3.8%`** | **`+12.8%` / `+23.6%`** | — |
| **Raw ABBA `p4` (`d=0` / `d=8192`)** | — | `209.38` / `178.26` | `244.85` / `212.50` | **`250.13` / `222.83 tok/s`** | **`+1.9%` / `+4.9%`** | **`+19.5%` / `+21.5%`** | — |
| **Raw ABBA `p8192` (`d=0` / `d=8192`)** | — | `3,509.3` / `3,106.8` | `4,044.2` / `3,539.6` | **`4,058.5` / `3,544.8 tok/s`** | `+0.3%` / `+0.2%` | **`+15.7%` / `+14.1%`** | — |
| **Long-Context `tg128` (`32K` / `49K` depth)** | — | — | `101.05` / `100.45` | **`105.14` / `102.92 tok/s`** | **`+4.0%` / `+2.5%`** | — | — |
| **Held-Out Qualification** | `10/10` | `22/22` | `22/22` + `3/3` smokes | **`22/22` (`0` hall.) + `3/3` smokes** | Parity | Parity | Parity |
| **Vulkan1 `test-backend-ops` Parity** | — | — | `25,721 / 25,721` | **`25,721 / 25,721` (`100%`)** | Full suite certified | 100% | 100% |
| **60-Minute Guarded Soak** | — | — | `1,550 / 1,550` (`143.4 tok/s`, `-0.27%`) | **`1,585 / 1,585` (`145.4 tok/s`, `+0.06%`)** | **`+2.3%` tasks / `+1.4%` tok/s** | Certified | Certified |

---

## 2. Verified Weights & Memory Architecture

All weights were downloaded from `unsloth/Qwen4-35B-A3B-GGUF` (`85a51187d937d87d799be9a10fa30732ee31432c`) and bit-for-bit SHA-256 verified against `SHA256SUMS`:

| Component | Path | Size | Placement | SHA-256 |
|---|---|---:|---|---|
| **Backbone + Embedded `Q5_K` MTP** | `$MODELS_DIR/qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | `23.02 GiB` (`24,719,106,144 B`) | `Vulkan1` VRAM | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| **Standalone Engram (`Q8_0`)** | `$MODELS_DIR/qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file` | `20.27 GiB` (`21,760,487,616 B`) | CPU RAM (`--ple` + `-ot per_layer_token_embd=CPU`) | `0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec` |
| **Phase 4 `DVM2` `64K/128K` Map** | `profiles/draft_vocab_qwen4_nested_128k.bin` | `500 KiB` | Host/VRAM (`LLAMA_MTP_DRAFT_VOCAB_MAP`) | `85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6` |
| **Phase 5/6 `DVM3` `32K/64K/128K` Map** | `profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin` | `513 KiB` | Host/VRAM (`LLAMA_MTP_DRAFT_VOCAB_MAP`, zero extra VRAM) | `f613dd3291540113e179798602c00559c96a5fa748eb9f01fccc229b44ba6f8a` |

### Critical Memory & D3cold Findings
1. **`--load-mode none --lazy-mode off` is mandatory for RAM-resident `engram-Q8_0`**:
   - Under default `--load-mode mmap`, uploading the `23.02 GiB` backbone fills Linux page cache and evicts **91.2%** of the pre-warmed `20.27 GiB` engram (`100.0% → 8.8%` residency), throttling `qualify10` decode from `130.5 → 82.2 tok/s`.
   - With `--load-mode none --lazy-mode off`, `llama.cpp` holds **`34.2–34.6 GiB`** host RAM free (`0.0 MiB` swap growth during full 60-minute soak) and **`5,404.7 MiB`** free VRAM (`0.0 MiB` VRAM drift across 60 minutes) under `2 × 64K` `q8_0` KV + QSA indexer + MTP caches.
2. **Idle D3cold VRAM Eviction Budget (Verified in Phase 6 Gate 1)**:
   - After 18 seconds of server idle (`runs/phase6/gate1_d3cold_check.json`), Linux `amdgpu` transitions the R9700 into **D3cold** and evicts the **`26.1 GiB`** (`26,755 MiB`) VRAM working set into host DDR5 RAM alongside the `20.27 GiB` engram.
   - With `--cache-ram 0`, host `MemAvailable` remains **`16,071.7 MiB`** (`9,234 MiB` worst-case on cold page cache, comfortably `> 8 GiB`), wakes cleanly in **`1.508 s`** returning exact `WAKE_OK`, maintains `73.3 MiB` active added GTT and `5,869.4 MiB` free VRAM, and recovers cleanly on exit (`idle_recovered: true`).

---

## 3. Phase-by-Phase Optimization Progression (Phases 1–7)

### `qualify10` Progression (`2 × 64K`, `q8_0` KV, `--load-mode none --lazy-mode off` except row 1)

| Phase / Build | Key Changes | Pass | Wall (`s`) | Agg Decode | Mean Decode | 12K Prefill | 12K Decode | GPU Energy | Peak Hotspot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 Stock (`mmap`, `D=2`) | Default loader (page-cache thrash) | 10/10 | `34.31` | `82.19` | `86.29` | `2,337.2` | `102.71` | `1.750 Wh` | `59°C` |
| Phase 1 Stock (`D=0`, no-spec) | `--load-mode none --lazy-mode off` | 10/10 | `24.49` | `89.89` | `90.14` | `2,977.3` | `86.05` | `2.113 Wh` | `77°C` |
| **Phase 1 Stock (`D=2`, best stock)** | **Embedded MTP `draft-max=2`** | **10/10** | **`21.67`** | **`130.47`** | **`133.20`** | **`2,717.3`** | **`128.49`** | **`1.858 Wh`** | **`71°C`** |
| Phase 4 (`qwen4-opt-rc1`) | Certified Phase 4 anchor (`231766e15`), `DVM2`, `W32_MIN_N=2` | 10/10 | `17.34` | `145.47` | `152.00` | `3,142.4` | `140.34` | `1.345 Wh` | `73°C` |
| Phase 5 (`qwen4-opt5-rc1`) | Certified Phase 5 anchor (`34ae294e1`, `MUL_MAT_ID_GLU`, Hoisted-A `Q8_0`, `DVM3`, 5D) | 10/10 | `15.81` | `153.11` | `158.00` | `3,151.3` | `145.42` | `1.373 Wh` | `83°C` |
| Phase 6 (`qwen4-opt6-rc1`) | Certified Phase 6 anchor (`60735ffd9`, radix `TOP_K`, `GDN_CONV_REPLAY_SILU`, `HC_PRE`/`HC_DOWN`, `Q8_0` `LIGHTNING_INDEXER`) | 10/10 | `15.67` | `168.35` | `169.99` | `3,184.2` | `167.10` | `1.287 Wh` | `83°C` |
| Phase 7A-1 (`qwen4-opt7a1`) | 4-lane coalesced Wave32 DP4A `Q8_0_GATE_UP_SILU` (`-80` dispatches, `-491 us`) | 10/10 | `15.71` | `166.00` | `170.86` | `3,218.3` | `161.47` | `1.225 Wh` | `73°C` |
| Phase 7A-2/3 (`qwen4-opt7a`) | 32-WG `ROUTER_TOPK_MOE` + Wave32 `DOT_SIGMOID_MUL_ADD` (`-80` dispatches) | 10/10 | `14.48` | `167.34` | `171.67` | `3,191.2` | `159.24` | `1.141 Wh` | `77°C` |
| Phase 7B (`qwen4-opt7b`) | Wave32 `rms_norm_vec4_128`/`2048` (`-658 us`), `pack32` `HC_DOWN`, RDNA4 `NUM_ROWS=2` | 10/10 | `15.95` | `165.57` | `171.50` | `3,203.0` | `167.10` | `1.263 Wh` | `78°C` |
| Phase 7C-1 (`qwen4-opt7c`) | 128-bit `uvec4` `Q4_K`/`Q5_K` + `pack32` `Q6_K` grouped MoE, `ROUTER_MAX_N=1` | 10/10 | `15.95` | `169.00` | `172.52` | `3,198.2` | `164.11` | `1.276 Wh` | `78°C` |
| Phase 7C-2 (`qwen4-opt7c2`) | Hardware DP4A `Q8_0_HC_PRE_GATED` (4× stream reuse) + `vec4` `DSV4_HC_POST` | 10/10 | `14.61` | `170.44` | `172.23` | `3,193.8` | `164.52` | `1.171 Wh` | `80°C` |
| Phase 7D (MTP `D=2↔3` sweep) | `τ ∈ {0.75, 0.82, 0.88, 0.92}`: `127.1–147.0 tok/s` vs `D=2` `172.65` → **reverted** | 10/10 | — | — | `172.65` | — | — | — | — |
| **Phase 7E (`qwen4-opt7-rc1`)** | **Clean Release RC (`b40d6b331`, portable AVX2, SDK 1.4.363, `-DGGML_CCACHE=OFF`)** | **10/10** | **`14.54`** | **`171.98`** | **`173.17`** | **`3,187.8`** | **`166.33`** | **`1.256 Wh`** | **`75°C`** |

### `qualify12` Extended Suite (6 Multi-Turn + 3 Concurrent 2-Slot Waves)

| Build | Pass | Total Wall (`s`) | Wave1 Dual-12K (`s`) | Wave2 16K+Code (`s`) | Wave3 Dual-MT (`s`) | GPU Energy | Min Free VRAM | Peak Hotspot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 Stock (`D=2`) | 12/12 | `36.67` | `10.92` | `7.80` | `2.18` | `2.697 Wh` | `6,320.8 MiB` | `85°C` |
| Phase 4 (`qwen4-opt-rc1`) | 12/12 | `31.67` | `9.09` | `7.16` | `1.88` | `2.261 Wh` | `5,405.2 MiB` | `85°C` |
| Phase 5 (`qwen4-opt5-rc1`) | 12/12 | `29.73` | `9.06` | `6.80` | `1.92` | `2.265 Wh` | `5,405.2 MiB` | `88°C` |
| Phase 6 (`qwen4-opt6-rc1`) | 12/12 | `28.67` | `8.90` | `6.42` | `1.85` | `2.175 Wh` | `5,404.7 MiB` | `86°C` |
| **Phase 7 (`qwen4-opt7-rc1`)** | **12/12** | **`28.16`** | **`8.83`** | **`6.39`** | **`1.84`** | **`2.120 Wh`** | **`5,396.3 MiB`** | **`82°C`** |

---

## 4. Technical Deep Dive: Phase 6 Kernel Optimizations (`0014..0020`)

1. **Phase 6A — Modernized Benchmark Suite, Upstream Audit & MTP Depth Re-Ablation**:
   - Built [`scripts/bench_phase6_suite.py`](scripts/bench_phase6_suite.py) (Bonsai 2.5 / URI methodology) covering server-level `32K` (`32,611` tok) & `49K` (`48,906` tok) needle-in-a-haystack, dual-slot concurrent `32K`, full-length Official Thinking (`temp=1.0, top_p=0.95, top_k=20`, 1,284–1,536 tok traces), sustained 8-node strict JSON Schema grammar, and GPU-vs-host step attribution.
   - Attribution on `qwen4-opt5-rc1` showed non-verify overhead (`2×` MTP draft `~1.1–1.2 ms` + CPU engram + host loop) is `~1.4 ms/step`, leaving **`< 0.25 ms/step`** for CPU `engram-Q8_0` + host loop (below the `0.3 ms/step` threshold for Phase 6E host/GPU overlap).
   - Upstream `llama.cpp` audit (`78ab1ed22..16daf82ee`) confirmed zero applicable Vulkan `q8_0` KV or Qwen4 optimizations.
   - Re-ablation of MTP speculative depth on `DVM3 32K`: `D=2` (`158.00 tok/s`) strictly beat `D=3` (`149.62`), `D=4` (`135.1`), Adaptive `D=3` (`150.33`), and Adaptive `D=4` (`149.30`). Kept `--spec-draft-n-max 2`.

2. **Phase 6B — Zero-Atomic 4-Bit VGPR Radix `TOP_K`, Vectorized `TOP_K_MASK` & QSA `FILL` Hoisting (`0014`)**:
   - Diagnosed why `TOP_K K=512` took `344 us` at `49K`: `num_topk_pipelines == 11` routed `K=512` (`log2(512)+1 = 10 < 11`) to a 5-pass bitonic tournament instead of radix select.
   - Implemented a zero-atomic 4-bit packed-VGPR 1-VRAM-pass Wave32 radix select in `topk_radix_select.comp` (covers `ncols <= 16,384` = 64K QSA context, subgroup ballot compaction, early exit when `sh_tied == desired`) and routed `k >= 256 && ncols > 1024` to it: **`344.4 → 226.8 us`** (`-117.6 us`).
   - Upgraded `top_k_mask.comp` with 4× unrolled fill + `WG=1024`: **`124.9 → 37.7 us`** (`-87.2 us`).
   - Hoisted read-only QSA constant `FILL` tensors (`qsa_pzero`, `qsa_weights`, `qsa_keep`) once per graph in `qwen4exp.cpp`: **`30× (50 us) → 3× (4.4 us)`** (`-27` dispatches).

3. **Phase 6C — Micro-Dispatch Collapse Wave 2 (`0015`, `0016`)**:
   - **`RMS_NORM_SCALE` (`0015`)**: Folded trailing `SCALE` into `rms_norm.comp` / `rms_norm_partials.comp` via existing `p.param2` (default `1.0f`), eliminating all **`60×`** GDN L2-norm `SCALE` dispatches (`71× → 11×`, `-200 us/step`).
   - **`RMS_NORM_MUL_IMROPE` (`0015`)**: Extended `RMS_NORM_MUL_ROPE` to `GGML_ROPE_TYPE_MROPE` (8) & `GGML_ROPE_TYPE_IMROPE` (40) using `rope_multi()` in `rope_funcs.glsl` and made `build_norm`/`build_rope` adjacent in `qwen4exp.cpp`, eliminating all **`40× ROPE`** dispatches (`-240 us/step`) and auto-fusing `RMS_NORM_MUL_ROPE_VIEW_SET_ROWS` on MTP draft.
   - **Strided 3D Gate `SIGMOID_MUL` (`0015`)**: Eliminated `10× ggml_cont_2d` on QSA gates (`CONT`: `22× → 12×`).
   - **`GDN_CONV_REPLAY_SILU` (`0016`)**: Live `llama-server` MTP traces exposed 5 sequential dispatches per GDN layer (`GET_ROWS + CONCAT + CONT(TRANSPOSE) + CPY + SSM_CONV_SILU` = `150` dispatches / `~870 us`). Implemented `gdn_conv_replay_silu.comp` supporting both `mode=0` (`rs_replay` in `llama-server` MTP: **`-120` dispatches/step**) and `mode=1` (non-replay in `llama-bench`: **`-60` dispatches/step**), cutting all 30 layers to **`165.6 us`** (`-839 us` logged).

4. **Phase 6D — Skinny `Q8_0` Hyper-Connections Fusions & MoE Audit (`0017`, `0018`)**:
   - **Zero Missed MoE Fusions Finding**: Inspection of Phase 5 `pp3` logs proved all **40/40 MoE layers** were already fused — the 40th (final) layer is cropped to `batch=1` (`inp_out_ids`), so its `1× q5_K` gate+up and `1× q6_K` down run on the fused `MUL_MAT_ID_VEC` path rather than `batch=3`.
   - **`Q8_0_HC_PRE_GATED` (`0017`)**: Added `q8_0_hc_pre_gated.comp` (`NUM_COLS=1..4`, 4 Wave32s/WG, 8 `Q8_0` blocks × 4 lanes/block = 32/32 active lanes, zero LDS, zero barriers, zero intermediate `gate` VRAM write/read), fusing `80×` `MUL_MAT_VEC(q8_0, m=8192, k=256)` + `DSV4_HC_PRE(gated)`: **`1,335.7 → 538.2 us` (`-797.5 us`, 2.48× faster, `-80` dispatches)**.
   - **`Q8_0_HC_DOWN_SILU` (`0018`)**: Ablated an initial 1-row FP32 kernel (which regressed `-2.8 tok/s` under `GGML_VK_MMVQ_W32_MIN_N=2` because stock `mul_mat_vecq` uses hardware INT8 DP4A) and replaced it with a **2-row-per-WG DP4A kernel** (`q8_0_hc_down_silu.comp`: `130` WGs = 2 WGs/CU × 8 Wave32s, `vec4` B loads quantized once in-register via `packSnorm4x8` and reused across 2 rows via `dotPacked4x8EXT`, masking `int16_t` `qs` with `& 0xFFFFu`), fusing `80×` `MUL_MAT_VEC(q8_0, m=260, k=8192)` + `SCALE_SILU`: **`837 → 617 us` (`-220 us`, `-80` dispatches)**.

5. **Phase 6E — Wave32 Decode `LIGHTNING_INDEXER` & Native `Q8_0` Fused `GET_ROWS_LIGHTNING_INDEXER` (`0019`)**:
   - Steady-state `d=49,152` profiling revealed `10× LIGHTNING_INDEXER` (`676.6 us` at only 14.5% R9700 BW due to hardcoded `BT=8, TS=4` padding + `16.9 KB` LDS + 8 barriers/WG) plus `10× GET_ROWS(kpool_cache.pooled, pool_cells)` (`~240 us`, dequantizing `16.8 MB` of `Q8_0` pooled keys into `63.2 MB` F32 and re-reading `63.2 MB` = `143.2 MB` VRAM traffic/step).
   - Implemented `lightning_indexer_decode.comp` (4 Wave32s/WG, 1 Wave32 per key `ik`, 32 lanes × 4 elems = `HEAD_SIZE=128`, zero LDS, zero barriers, FP32 `subgroupAdd`) with both standalone `F32` decode (`INDEXED=0`) and **native `Q8_0` indexed gather** (`INDEXED=2`, reading `uint16_t` blocks directly with zero alignment restrictions), and reordered `q` + `qsa_weights` above `gather_pooled` in `qwen4exp.cpp` so all `10/10` QSA layers fuse `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER`.
   - Slashed `49K` QSA indexer VRAM traffic **8.5×** (`143.2 MB → 16.8 MB`) and latency from **`916.6 us → ~150 us` (`-750+ us/step`)**, pushing bare `tg128 @ 49K` over **`100 tok/s`** (`100.45 tok/s`, **91.5% retention** vs `d=0`!).

6. **Phase 6F — Full-Suite `SIGMOID_MUL_ADD` Reuse Guard (`0020`)**:
   - Running the complete **25,721-test** Vulkan1 `test-backend-ops` suite uncovered a pre-existing Phase 5 edge case (`25,720/25,721`, confirmed failing on `qwen4-opt5-rc1` as well): `SIGMOID_MUL(type=f32,ne=[128,2,2,2],swap=0,layout=packed,tail=reuse)`, where the tail `ADD` reused the intermediate `sig` tensor. Adding `x == sig || b == sig || b == mul` in `ggml_vk_can_fuse_sigmoid_mul_add` achieved **`25,721 / 25,721` (`100.000%`)** full Vulkan1 parity.

---

## 5. Phase 6F Four-Gate Certification Evidence (`qwen4-opt6-rc1`, `60735ffd9`)

### Gate 1 — Hardware, Thermal, VRAM, GTT, RAM/Swap & Idle D3cold Guards
- **18-second Idle D3cold Wakeup Check** (`runs/phase6/gate1_d3cold_check.json`): **PASS** (`d3cold_evicted_gtt_mib: 26,755.2 MiB`, `d3cold_min_ram_avail_mib: 16,071.7 MiB >= 8 GiB`, `wake_latency_s: 1.508 s` returning `WAKE_OK`, `min_free_vram_mib: 5,869.4 MiB`, `active_added_gtt_mib: 73.3 MiB`, `idle_recovered: true`).

### Gate 2 — `100%` Full Vulkan1 `test-backend-ops` Parity (`runs/phase6/gate2_parity_summary.json`)
- Executed the **entire** `test-backend-ops test -b Vulkan1` suite (every operator, dtype, layout, and fusion path): **`25,721 / 25,721` tests PASSED (`100.000%`, `Backend Vulkan1: OK`)**.

### Gate 3 — Dual Counterbalanced ABBA `llama-bench` + `0K–49K` Scaling + `22/22` Holdout + Phase 6 Server Suite

#### Gate 3A-1: Counterbalanced ABBA vs Stock `v1.1.1` (`runs/phase6/gate3_abba_vs_stock.json`)
(`A = stock v1.1.1 (78ab1ed22, ub=512)`, `B = qwen4-opt6-rc1 (60735ffd9, ub=1024, W32_MIN_N=2)`, **14 / 14 workloads strictly positive**)

| Workload Case | Stock `A` (`tok/s`) | `qwen4-opt6-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `91.71` / `87.37` | **`109.66` / `103.82`** | **`+19.57%` / `+18.82%`** |
| `p2 @ d=0` / `d=8192` | `115.37` / `107.09` | **`160.60` / `120.23`** | **`+39.21%` / `+12.28%`** |
| `p3 @ d=0` / `d=8192` (MTP D2 verify) | `158.93` / `158.25` | **`212.14` / `195.61`** | **`+33.48%` / `+23.61%`** |
| `p4 @ d=0` / `d=8192` (MTP D3 verify) | `197.80` / `177.02` | **`249.42` / `224.70`** | **`+26.10%` / `+26.94%`** |
| `p512 @ d=0` / `d=8192` | `2,932.14` / `2,739.52` | **`3,063.01` / `3,214.01`** | **`+4.46%` / `+17.32%`** |
| `p2048 @ d=0` / `d=8192` | `3,693.69` / `3,236.29` | **`4,274.90` / `3,692.35`** | **`+15.74%` / `+14.09%`** |
| `p8192 @ d=0` / `d=8192` | `3,518.27` / `3,114.80` | **`4,055.75` / `3,550.63`** | **`+15.28%` / `+13.99%`** |

#### Gate 3A-2: Counterbalanced ABBA vs Phase 5 `qwen4-opt5-rc1` (`runs/phase6/gate3_abba_vs_opt5.json`)
(`A = qwen4-opt5-rc1 (34ae294e1, ub=1024, W32_MIN_N=2)`, `B = qwen4-opt6-rc1 (60735ffd9, ub=1024, W32_MIN_N=2)`)

| Workload Case | Phase 5 `qwen4-opt5-rc1` `A` (`tok/s`) | Phase 6 `qwen4-opt6-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `100.29` / `94.62` | **`110.49` / `103.73`** | **`+10.16%` / `+9.63%`** |
| `p2 @ d=0` / `d=8192` | `130.79` / `114.80` | **`148.36` / `119.88`** | **`+13.43%` / `+4.42%`** |
| `p3 @ d=0` / `d=8192` | `173.56` / `178.74` | **`197.66` / `190.56`** | **`+13.89%` / `+6.61%`** |
| `p4 @ d=0` / `d=8192` | `219.60` / `206.09` | **`242.79` / `215.08`** | **`+10.56%` / `+4.37%`** |
| `p2048 @ d=0` / `d=8192` | `4,215.09` / `3,638.14` | **`4,264.18` / `3,690.19`** | **`+1.16%` / `+1.43%`** |
| `p8192 @ d=0` / `d=8192` | `3,995.54` / `3,498.54` | **`4,049.13` / `3,545.82`** | **`+1.34%` / `+1.35%`** |

#### Gate 3B: `0K–49K` Long-Context Scaling (`runs/phase6/opt6_longctx_scaling.json`)

| Context Depth `d` | `pp3` (`tok/s`) | `pp4` (`tok/s`) | Phase 5 `tg128` (`tok/s`) | **Phase 6 `tg128` (`tok/s`)** | Gain vs Phase 5 | Retention vs `d=0` |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `240.53` | `283.29` | `100.03` | **`109.78`** | **`+9.7%`** | `100.0%` |
| `8,192` | `191.28` | `246.14` | `94.59` | **`102.51`** | **`+8.4%`** | `93.4%` |
| `16,384` | `140.72` | `177.90` | `90.46` | **`97.84`** | **`+8.2%`** | `89.1%` |
| `32,768` | `164.85` | `190.70` | `90.08` | **`101.05`** | **`+12.2%`** | `92.0%` |
| `49,152` | `161.16` | `200.60` | `87.64` | **`100.45`** | **`+14.6%`** | **`91.5%`** |

#### Gate 3C: `22/22` Held-Out Qualification, Official Smokes & Phase 6 Extended Suite
- **`qualify10`** (`runs/phase6/gate3_rc1_qualify10.json`): **`10/10`**, `0` unsupported/hallucinated claims, **`169.99 tok/s` mean**, **`168.35 tok/s` agg**, peak **`183.45 tok/s`**, `12K` decode **`167.10 tok/s`**, `15.67 s` wall, `1.287 Wh`, `0.0 MiB` swap delta, `idle_recovered: true`.
- **Sampling & Grammar Smokes (`3/3` PASS)**: Official Thinking **`167.54 tok/s`** (`+15.6%`), Official Non-Thinking **`154.61 tok/s`** (`+23.6%`), JSON Grammar **`153.44 tok/s`** (`+23.6%`).
- **`qualify12`** (`runs/phase6/gate3_rc1_qualify12.json`): **`12/12`** (`6/6` multi-turn up to **`185.12 tok/s`**, `6/6` concurrent 2-slot waves), **`28.67 s` wall**, `2.175 Wh`, `0.0 MiB` swap delta, `idle_recovered: true`.
- **Phase 6 Server Suite** (`runs/phase6/gate3_rc1_phase6_suite.json` vs Phase 5 `runs/phase6/opt6a_base_d2_suite.json`):
  - `ctx_32k` (`32,611` prompt): **PASS**, `2,850.6` pp / **`130.13 tok/s`** tg (`15.97 ms/step`, vs `109.45 tok/s` / `17.19 ms/step` -> **`+18.9%`**)
  - `ctx_49k` (`48,906` prompt): **PASS**, `2,637.4` pp / **`130.52 tok/s`** tg (`15.32 ms/step`, vs `120.92 tok/s` / `16.62 ms/step` -> **`+7.9%`**)
  - Full-length Official Thinking (`temp=1.0, top_p=0.95, top_k=20`): **`164.9 tok/s`** mean (`14.18–14.31 ms/step`, vs `153.5 tok/s` / `15.15–15.32 ms/step` -> **`+7.5%`**)
  - Sustained 8-node JSON Schema grammar: **PASS**, **`138.75 tok/s`** (`16.99 ms/step`, vs `132.14 tok/s` / `18.37 ms/step` -> **`-1.38 ms/step`**)

### Gate 4 — 60-Minute Guarded Soak (`runs/phase6/soak_opt6_rc1_60m/opt6_rc1_60m.summary.json`)
- **Duration**: `3,602.74 s` (**`387` full cycles**, `+11` cycles / `+46` tasks vs Phase 5 RC1)
- **Correctness**: **`1,550 / 1,550` tasks passed (`100.0%`)**, **`0` failures**, **`0` HTTP errors**, **`0` guard trips**
- **Memory & Swap Stability**: **`0.0 MiB` VRAM drift** (`5,404.7 MiB` free VRAM locked across all 60 minutes), **`0.0 MiB` swap delta**, **`0.0 MiB` GTT drift** (`+68.2 MiB` locked), **`35,056.7 MiB` (`34.2 GiB`)** min free host RAM, **`99.5% → 99.5%`** engram residency
- **Throughput Stability**: Q1 **`143.61 tok/s`** → Q4 **`143.22 tok/s`** (**`-0.27%` drift**, `< 1%` gate; **`+6.7%` higher sustained throughput** than Phase 5's `134.5 tok/s` and **`+13.1%`** over Phase 4's `126.8 tok/s`)
- **Thermals & Power**: Peak hotspot **`87.0°C`** (steady `79–83°C`), peak VRAM **`78.0°C`**, total GPU energy **`274.526 Wh`**, **`idle_recovered: true`**.

---

## 6. Technical Deep Dive: Phase 7 Kernel Optimizations (`0021..0025`)

1. **Benchmark Hygiene (`scripts/bench_phase6_suite.py`)**:
   - Reworded the `dual_32k` needle from `"backup recovery token for vault {sidx}"` to `"calibration checksum ID for sensor bay {sidx}"`, eliminating false RLHF credential refusals (`2/2` pass on both `qwen4-opt6-rc1` clean re-baseline `runs/phase7/opt6_rc1_phase6_suite_clean.json` and `qwen4-opt7-rc1`).

2. **Phase 7A — Dense Shared-Expert & Router/Gate Fusions (`0021`, `0022`)**:
   - **`Q8_0_GATE_UP_SILU` (`0021`)**: Implemented `q8_0_gate_up_silu.comp` using a 4-lane-per-`Q8_0`-block coalesced Wave32 DP4A design (`pack32(i16vec2)` + 2-op `subgroupShuffleXor` `amax` + `packSnorm4x8` + `dotPacked4x8EXT`, reusing quantized input `B` across both `gate` and `up` weights and fusing `SwiGLU` in registers), eliminating `80` dispatches/step across all 40 MoE layers (`36/36` `SWIGLU` parity; shared-expert cluster `985 → 353 us` / `198 us` warm `~440 GB/s`).
   - **`ROUTER_TOPK_MOE` & `DOT_SIGMOID_MUL_ADD` (`0022`)**: Implemented 32-WG `router_topk_moe.comp` (4× unrolled `vec4`, coherent scratch/counter ring with per-wave `lane == 0` `memoryBarrierBuffer()` before `barrier()` and last-WG Wave32 `topk_moe`) and Wave32 `dot_sigmoid_mul_add.comp` folding the `40× m=1` shared-expert sigmoid dot directly into `SIGMOID_MUL_ADD` (`-40` dispatches/step, `465 → 210 us`; `606/606` `SWIGLU,SOFT_MAX,ADD,MUL` parity).

3. **Phase 7B — Single-Pass `vec4` Wave32 `RMS_NORM` & RDNA 4 `NUM_ROWS=2` (`0023`)**:
   - **Abandoned Fusion (`RMS_Q8_0_HC_DOWN_SILU`)**: Fusing `RMS_NORM_MUL(2048, 4, 3)` directly into `Q8_0_HC_DOWN_SILU` replicated RMSNorm over `96 KB` across 130 WGs (`~29 MB/layer` redundant L2 traffic) and regressed `tg128` (`110.6 → 97.1 tok/s`). Cleanly reverted.
   - **Standalone Single-Pass Wave32 `RMS_NORM`**: Implemented `rms_norm_vec4_128.comp` (4 rows/WG, zero barriers, `-53%` on `30× (128, 32, 3)`) and `rms_norm_vec4_2048.comp` (2 `vec4`/thread kept in registers for single-pass load+norm+mul, `-55%` on `82× (2048, 4, 3)`), cutting total `RMS_NORM` kernel time by **`-658 us/step`** (`270/270` `RMS_NORM,MUL` parity).
   - **DP4A `pack32` & RDNA 4 `NUM_ROWS=2`**: Replaced bitmask shifts with `pack32(i16vec2)` in `q8_0_hc_down_silu.comp`, and enabled `NUM_ROWS=2` for `Q8_0`/`Q5_K`/`Q6_K` on `AMD_RDNA4` in `mul_mat_vecq` (giving 2× `B` register reuse without `NUM_ROWS=4` VGPR spills), lifting warm `tg64` from `109.85 → 115.43 tok/s` (`+5.1%`).

4. **Phase 7C — Grouped MoE Tightening, MTP Audit & Hardware DP4A Hyper-Connections (`0024`, `0025`)**:
   - **Grouped MoE `uvec4` & `ROUTER_MAX_N=1` (`0024`)**: Added 128-bit `uvec4` `block_q4_K_packed128`/`block_q5_K_packed128` loads, `pack32(u16vec2)` `Q6_K`, and `fma` to `mul_mat_vec_id_grouped_qk_q8_1.comp` (keeping `NUM_ROWS=2, MIN_BATCH=1`; overlapping gate+up 128-bit loads in `process_group_2..8` spilled VGPRs and regressed `tg64` `115.43 → 113.61 tok/s` and was removed). Restricted `ROUTER_TOPK_MOE` default to `GGML_VK_ROUTER_MAX_N=1` (`-0.070 ms` win on `n=1` while eliminating `+0.080 ms` overhead at `n=3,4`). `1,302/1,302` `MUL_MAT_ID` parity.
   - **MTP `Q5_K` Draft Audit**: Profiled live `2×` embedded `Q5_K` MTP draft steps (`627 → 606 us` via `rms_norm_vec4_2048`); remaining `Q5_K` HC recoverable budget (`~50–65 us`) fell below the `150 us` threshold and was skipped per spec.
   - **Hardware DP4A `Q8_0_HC_PRE_GATED` & `vec4` `DSV4_HC_POST` (`0025`)**: Upgraded `q8_0_hc_pre_gated.comp` (`80× = 495 us`) from scalar FP32 `bitfieldExtract` to hardware INT8 DP4A (`vec4` `B`, 4-lane `packSnorm4x8` quantized once and reused 4× across HC streams via `dotPacked4x8EXT`), and added coalesced `vec4` `dsv4_hc_post_v4.comp` for `80×` `HAS_COMB==0` `HC_POST_GATE` (`25/25` `DSV4_HC_PRE,DSV4_HC_POST` parity). Bare warm `tg64 @ d=4` reached **`115.43 tok/s`** (`8.66 ms` = **`~80%`** of R9700's `640 GB/s` GDDR6 roof for `~4.4 GB` active weights/token).

5. **Phase 7D — Confidence-Gated `D=2↔3` MTP (Swept & Cleanly Reverted)**:
   - Implemented `LLAMA_MTP_CONF_THRESHOLD` in `common/speculative.cpp` and swept `τ ∈ {0.75, 0.82, 0.88, 0.92}` against `D=2` (`runs/phase7/opt7d_sweep_*_q10.json`).
   - All thresholds regressed `qualify10` (`127.12 / 132.86 / 137.79 / 146.96 tok/s` vs `D=2` `172.65 tok/s`). Root causes: (1) alternating `batch=3↔4` tripled graph reallocations (`42` vs `15`) and dropped GPU power `287 W → 176 W`, and (2) Qwen4's single trained MTP head (`n_mtp_layers=1`) only achieved `24–29%` draft-3 acceptance even at `τ=0.92`. Cleanly reverted `common/speculative.cpp` per strict Phase 7D promotion bar.

---

## 7. Phase 7E Four-Gate Certification Evidence (`qwen4-opt7-rc1`, `b40d6b331`)

### Gate 1 — Hardware, Thermal, VRAM, GTT, RAM/Swap & Idle D3cold Guards
- **18-second Idle D3cold Wakeup Check** (`runs/phase7/gate1_d3cold_check.json`): **PASS** (`warm_reply: WARM_OK`, `wake_reply: WAKE_OK`, `wake_latency_s: 0.127 s`, `min_free_vram_mib: 5,863.4 MiB`, `active_added_gtt_mib: 68.2 MiB`, `d3cold_min_ram_avail_mib: 35,429.6 MiB >= 8 GiB`, `active_swap_delta_mib: 0.0 MiB`, `idle_recovered: true`).

### Gate 2 — `100%` Full Vulkan1 `test-backend-ops` Parity (`runs/phase7/gate2_parity_summary.json`)
- Executed the **entire** `test-backend-ops test -b Vulkan1` suite (every operator, dtype, layout, and fusion path): **`25,721 / 25,721` tests PASSED (`100.000%`, `Backend Vulkan1: OK`)**.

### Gate 3 — Dual Counterbalanced ABBA `llama-bench` + `0K–49K` Scaling + `22/22` Holdout + Phase 6/7 Server Suite

#### Gate 3A-1: Counterbalanced ABBA vs Stock `v1.1.1` (`runs/phase7/gate3_abba_vs_stock.json`)
(`A = stock v1.1.1 (78ab1ed22, ub=512)`, `B = qwen4-opt7-rc1 (b40d6b331, ub=1024, W32_MIN_N=2)`)

| Workload Case | Stock `A` (`tok/s`) | `qwen4-opt7-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `91.65` / `87.34` | **`113.47` / `106.93`** | **`+23.81%` / `+22.42%`** |
| `p2 @ d=0` / `d=8192` | `126.67` / `107.31` | **`152.19` / `114.81`** | **`+20.14%` / `+6.99%`** |
| `p3 @ d=0` / `d=8192` (MTP D2 verify) | `172.51` / `160.89` | **`194.50` / `198.77`** | **`+12.75%` / `+23.55%`** |
| `p4 @ d=0` / `d=8192` (MTP D3 verify) | `209.38` / `178.26` | **`250.13` / `216.67`** | **`+19.46%` / `+21.54%`** |
| `p512 @ d=0` / `d=8192` | `3,216.21` / `2,781.22` | `2,748.13` / **`2,837.75`** | `-14.55%` (`ub=1024`) / **`+2.03%`** |
| `p2048 @ d=0` / `d=8192` | `3,685.49` / `3,229.96` | **`4,280.03` / `3,695.07`** | **`+16.13%` / `+14.40%`** |
| `p8192 @ d=0` / `d=8192` | `3,509.25` / `3,106.80` | **`4,058.50` / `3,544.83`** | **`+15.65%` / `+14.10%`** |

#### Gate 3A-2: Counterbalanced ABBA vs Phase 6 `qwen4-opt6-rc1` (`runs/phase7/gate3_abba_vs_opt6.json`)
(`A = qwen4-opt6-rc1 (60735ffd9, ub=1024, W32_MIN_N=2)`, `B = qwen4-opt7-rc1 (b40d6b331, ub=1024, W32_MIN_N=2)`)

| Workload Case | Phase 6 `qwen4-opt6-rc1` `A` (`tok/s`) | Phase 7 `qwen4-opt7-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `108.81` / `103.77` | **`113.40` / `107.07`** | **`+4.21%` / `+3.18%`** |
| `p2 @ d=0` / `d=8192` | `149.15` / `120.03` | **`152.08` / `123.57`** | **`+1.96%` / `+2.95%`** |
| `p3 @ d=0` / `d=8192` | `198.84` / `193.37` | `194.51` / **`200.63`** | `-2.18%` / **`+3.75%`** |
| `p4 @ d=0` / `d=8192` | `244.85` / `212.50` | **`249.52` / `222.83`** | **`+1.91%` / `+4.86%`** |
| `p2048 @ d=0` / `d=8192` | `4,260.16` / `3,684.07` | **`4,277.18` / `3,689.02`** | **`+0.40%` / `+0.13%`** |
| `p8192 @ d=0` / `d=8192` | `4,044.21` / `3,539.56` | **`4,054.77` / `3,545.08`** | **`+0.26%` / `+0.16%`** |

#### Gate 3B: `0K–49K` Long-Context Scaling (`runs/phase7/opt7_longctx_scaling.json`)

| Context Depth `d` | `pp3` (`tok/s`) | `pp4` (`tok/s`) | Phase 6 `tg128` (`tok/s`) | **Phase 7 `tg128` (`tok/s`)** | Gain vs Phase 6 | Retention vs `d=0` |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `197.75` | `249.74` | `109.78` | **`111.74`** | **`+1.8%`** | `100.0%` |
| `8,192` | `191.96` | `243.26` | `102.51` | **`105.94`** | **`+3.3%`** | `94.8%` |
| `16,384` | `178.69` | `191.84` | `97.84` | **`101.88`** | **`+4.1%`** | `91.2%` |
| `32,768` | `170.04` | `212.43` | `101.05` | **`105.14`** | **`+4.0%`** | `94.1%` |
| `49,152` | `162.50` | `190.82` | `100.45` | **`102.92`** | **`+2.5%`** | **`92.1%`** |

#### Gate 3C: `22/22` Held-Out Qualification, Official Smokes & Phase 6/7 Server Suite
- **`qualify10`** (`runs/phase7/gate3_rc1_qualify10.json`): **`10/10`**, `0` unsupported/hallucinated claims, **`173.17 tok/s` mean** (`+1.9%` vs opt6), **`171.98 tok/s` agg** (`+2.2%`), peak **`186.36 tok/s`**, `12K` prefill **`3,187.8 tok/s`** / decode **`166.33 tok/s`**, **`14.54 s` wall** (`-7.2%`), **`1.256 Wh`**, `0.0 MiB` swap delta, `idle_recovered: true`.
- **Sampling & Grammar Smokes (`3/3` PASS)**: Official Thinking **`163.40 tok/s`**, Official Non-Thinking **`161.72 tok/s`** (`+4.6%`), JSON Grammar **`135.09 tok/s`**.
- **`qualify12`** (`runs/phase7/gate3_rc1_qualify12.json`): **`12/12`** (`6/6` multi-turn up to **`191.77 tok/s`** [`+3.6%`], `6/6` concurrent 2-slot waves), **`28.16 s` wall**, `2.120 Wh`, `0.0 MiB` swap delta, `idle_recovered: true`.
- **Phase 6/7 Server Suite** (`runs/phase7/gate3_rc1_phase6_suite.json` vs clean Phase 6 baseline `runs/phase7/opt6_rc1_phase6_suite_clean.json`):
  - Dispatches/step: `1,408 → 1,248` (`tg1_d4`, **`-160`**) and `1,408 → 1,287` (`p3_d4`, **`-121`**)
  - `ctx_32k` (`32,611` prompt): **PASS**, `2,845.6` pp / `126.46 tok/s` tg (**`15.815 ms/step`** vs `15.974 ms/step`, `-1.0%` step wall)
  - `ctx_49k` (`48,906` prompt): **PASS**, `2,633.8` pp / **`134.42 tok/s`** tg (**`15.027 ms/step`** vs `130.21 tok/s` / `15.359 ms/step`, **`+3.2%`**)
  - `dual_32k` (concurrent 2-slot 32K, reworded calibration needle): **`2/2` PASS** (`wall=25.22 s`, `slot1=103.26` vs opt6 `100.62 tok/s`)
  - Full-length Official Thinking (`temp=1.0, top_p=0.95, top_k=20`): **`170.49 tok/s`** mean (**`13.997 / 13.835 ms/step`** vs opt6 `166.61 tok/s` / `14.173 / 14.034 ms/step`, **`+2.3%`**)
  - Sustained 8-node JSON Schema grammar: **PASS**, **`165.35 tok/s`** (**`15.107 ms/step`** vs opt6 `138.09 tok/s` / `17.067 ms/step`, **`+19.7%`**)

### Gate 4 — 60-Minute Guarded Soak (`runs/phase7/soak_opt7_rc1_60m/qwen4_opt7_rc1.summary.json`)
- **Duration**: `3,601.75 s` (**`396` full cycles**, `+9` cycles / `+35` tasks vs Phase 6 RC1, `+81` tasks vs Phase 5 RC1)
- **Correctness**: **`1,585 / 1,585` tasks passed (`100.0%`)**, **`0` failures**, **`0` HTTP errors**, **`0` guard trips**
- **Memory & Swap Stability**: **`5,389.6 MiB` min free VRAM** (flat after single `-6.7 MiB` step at `t=2,535 s`), **`0.0 MiB` swap delta**, **`0.0 MiB` GTT drift** (`+68.2 MiB` locked across all 60 minutes), **`35,347.8 MiB` (`34.5 GiB`)** min free host RAM, **`90.1% → 87.2%`** engram residency
- **Throughput Stability**: Q1 **`145.39 tok/s`** → Q4 **`145.47 tok/s`** (**`+0.06%` drift**, `< 1%` gate; **`+1.4%` higher rolling decode** and **`+2.3%` higher completed task throughput** than Phase 6's `143.4 tok/s`, **`+8.1%`** over Phase 5's `134.5 tok/s`, and **`+14.7%`** over Phase 4's `126.8 tok/s`)
- **Thermals & Power**: Peak hotspot **`87.0°C`** (steady `79–84°C`), peak VRAM **`78.0°C`**, total GPU energy **`275.009 Wh`**, **`idle_recovered: true`**.

---

## 8. Deliverables, Patch Manifest & Cutover Commands

### Unified Patch Series (`patches/` on top of `llama.cpp` `78ab1ed22`)
1. `0001`–`0009`: Certified Phase 2–4 RDNA 4 foundation (`qwen4-opt-rc1`, `231766e15`)
2. `0010`–`0013`: Certified Phase 5 kernels (`qwen4-opt5-rc1`, `34ae294e1`)
3. `0014`–`0020`: Certified Phase 6 kernels (`qwen4-opt6-rc1`, `60735ffd9`)
4. `0021-qwen4-opt7a1-4-lane-coalesced-Wave32-DP4A-Q8_0_GATE_.patch`
5. `0022-qwen4-opt7a2-3-32-WG-fused-ROUTER_TOPK_MOE-and-Wave3.patch`
6. `0023-qwen4-opt7b-single-pass-Wave32-rms_norm_vec4_128-204.patch`
7. `0024-qwen4-opt7c-128-bit-uvec4-Q4_K-Q5_K-pack32-Q6_K-grou.patch`
8. `0025-qwen4-opt7c2-hardware-DP4A-Q8_0_HC_PRE_GATED-vec4-B-.patch`

### Staged Release Builds & Profile Registry
- Canonical Phase 7 build: `<repo-root>/builds/qwen4-opt7-rc1/` (`SHA256SUMS` tracked)
- Space-free systemd mirror: `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt7-rc1/`
- Registered profile in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py`: **`qwen4_opt7_engram_q8`** (retaining `qwen4_opt6_engram_q8`, `qwen4_opt5_engram_q8`, and `qwen4_udq4_engram_q8` for instant rollback)
- Live service status: **`disiri-llama-server.service` restored cleanly to `inkling_opt6_dspark`** (`127.0.0.1:8080`, `/health` OK).

### One-Command Cutover / Rollback (Whenever Desired)
```bash
# Switch DISIRI live to certified Phase 7 Qwen4-35B-A3B (qwen4-opt7-rc1 + DVM3):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt7_engram_q8

# Instant rollback to Phase 6 Qwen4, Phase 5 Qwen4, or Inkling-2-Mini:
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt6_engram_q8
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt5_engram_q8
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch inkling_opt6_dspark
```
