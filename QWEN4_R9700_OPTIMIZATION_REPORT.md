# Qwen4-35B-A3B Optimization Campaign Report — DISIRI AMD Radeon AI PRO R9700 (Vulkan / RDNA 4 `gfx1201`)

**Date**: 2026-12-04  
**Target Host**: DISIRI (`AMD Radeon AI PRO R9700`, `Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, Mesa `26.0.8` RADV, `Vulkan1`, Ryzen 9 9950X, `59.2 GiB` DDR5 RAM, `8.0 GiB` swap)  
**Build Host**: `<build-host>` (`Linux x86_64`, Vulkan SDK `1.4.363`, `-DGGML_CCACHE=OFF`, portable AVX2)  
**Base Commit**: `llama.cpp` `78ab1ed22` (`v1.1.1-dev`)  
**Release Candidate**: `qwen4-opt-rc1` (commit `231766e15`, 9-patch series `0001..0009`)  
**Certification Status**: **ALL 4 PROMOTION GATES PASSED (100%)**

---

## 1. Executive Summary

We executed an end-to-end, four-phase optimization and certification campaign for **Qwen4-35B-A3B (`UD-Q4_K_XL` backbone in VRAM + `engram-Q8_0` in CPU system RAM)** on DISIRI's Radeon AI PRO R9700 under `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0`) serving with zero OS, driver, kernel, firmware, or GGUF modifications.

### Headline Certified Results (`qwen4-opt-rc1` vs Stock `v1.1.1`)

| Metric | Stock Default (`mmap`, `D=2`) | Stock Best (`--load-mode none`, `D=2`) | Certified `qwen4-opt-rc1` (`D=2`, `DVM2`, `W32_MIN_N=2`) | Gain vs Best Stock | Gain vs Default `mmap` |
|---|---:|---:|---:|---:|---:|
| **`qualify10` Mean Decode** | `86.29 tok/s` | `133.20 tok/s` | **`152.00 tok/s`** | **`+14.1%`** | **`+76.2%`** |
| **`qualify10` Peak Task Decode** | `102.71 tok/s` | `149.26 tok/s` | **`170.64 tok/s`** | **`+14.3%`** | **`+66.1%`** |
| **Official Thinking (`temp=1.0, top_k=20`)** | — | — | **`160.76 tok/s`** | — | — |
| **12K Context Prefill (`long_1`)** | `2,337.2 tok/s` | `2,717.3 tok/s` | **`3,142.4 tok/s`** | **`+15.6%`** | **`+34.5%`** |
| **12K Context Decode (`long_1`)** | `102.71 tok/s` | `128.49 tok/s` | **`140.34 tok/s`** | **`+9.2%`** | **`+36.6%`** |
| **`qualify10` Total Wall Time** | `34.31 s` | `21.67 s` | **`17.34 s`** | **`-20.0%`** | **`-49.5%`** |
| **`qualify10` GPU Energy** | `1.750 Wh` | `1.858 Wh` | **`1.345 Wh`** | **`-27.6%`** | **`-23.1%`** |
| **`qualify12` Extended Wall Time** | — | `36.67 s` | **`31.67 s`** | **`-13.6%`** | — |
| **`qualify12` Wave1 Dual-12K Concurrent** | — | `10.92 s` | **`9.09 s`** | **`-16.8%`** | — |
| **`qualify12` GPU Energy** | — | `2.697 Wh` | **`2.261 Wh`** | **`-16.2%`** | — |
| **Raw `llama-bench` `tg128` (`d=0` / `d=8192`)** | — | `91.32` / `87.22 tok/s` | **`96.90` / `92.05 tok/s`** | **`+6.1%` / `+5.5%`** | — |
| **Raw `llama-bench` `p8192` (`d=0` / `d=8192`)** | — | `3,497.6` / `3,098.9 tok/s` | **`3,821.5` / `3,373.4 tok/s`** | **`+9.3%` / `+8.9%`** | — |
| **Raw `llama-bench` `p3` / `p4` @ `d=8192`** | — | `161.53` / `181.55 tok/s` | **`171.87` / `203.52 tok/s`** | **`+6.4%` / `+12.1%`** | — |
| **Held-Out Qualification** | `10/10` | `22/22` | **`22/22` (`0` hallucinations) + `3/3` smokes** | Parity | Parity |
| **Vulkan1 `test-backend-ops` Parity** | — | — | **`2,937 / 2,937` (`100%`)** | 100% | 100% |
| **60-Minute Guarded Soak** | — | — | **`1,422 / 1,422` (`0` errs, `0.0 MiB` drift, `-0.09%` Q1→Q4)** | Certified | Certified |

---

## 2. Verified Weights & Memory Architecture

All weights were downloaded from `unsloth/Qwen4-35B-A3B-GGUF` (`85a51187d937d87d799be9a10fa30732ee31432c`) and bit-for-bit SHA-256 verified against `SHA256SUMS`:

| Component | Path | Size | Placement | SHA-256 |
|---|---|---:|---|---|
| **Backbone + Embedded `Q5_K` MTP** | `$MODELS_DIR/qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | `23.02 GiB` (`24,719,106,144 B`) | `Vulkan1` VRAM | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| **Standalone Engram (`Q8_0`)** | `$MODELS_DIR/qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file` | `20.27 GiB` (`21,760,487,616 B`) | CPU RAM (`--ple` + `-ot per_layer_token_embd=CPU`) | `0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec` |
| **Nested `DVM2` 64K/128K Vocab Map** | `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/profiles/draft_vocab_qwen4_nested_128k.bin` | `500 KiB` | Host/VRAM (`LLAMA_MTP_DRAFT_VOCAB_MAP`) | `85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6` |

### Critical Memory & D3cold Findings
1. **`--load-mode none --lazy-mode off` is mandatory for RAM-resident `engram-Q8_0`**:
   - Under default `--load-mode mmap`, uploading the `23.02 GiB` backbone fills Linux page cache and evicts **91.2%** of the pre-warmed `20.27 GiB` engram (`100.0% → 8.8%` residency), throttling `qualify10` decode from `130.5 → 82.2 tok/s`.
   - With `--load-mode none --lazy-mode off`, `llama.cpp` allocates anonymous CPU RAM directly for the engram, holding **`34.5–34.9 GiB`** host RAM free (`0.0 MiB` active swap growth during inference) and **`5,405 MiB`** free VRAM under `2 × 64K` `q8_0` KV + QSA indexer + MTP caches.
2. **Idle D3cold VRAM Eviction Budget (Measured Live in Gate 1D)**:
   - After 15 seconds of server idle, Linux `amdgpu` transitions the R9700 into **D3cold** (`runtime_status: suspended`) and evicts the **`26.4 GiB`** VRAM working set into host DDR5 RAM alongside the `20.27 GiB` engram (`46.7 GiB` total).
   - With `--cache-ram 0`, host `MemAvailable` remains **`8.18 GiB`** during full D3cold suspension (zero OOM, `407.6 MiB` cold-page swap transient), wakes cleanly in **`1.54 s`**, restores `34.9 GiB` available RAM, and returns exact inference (`"42"`).
   - **Operational rule**: Keep `--cache-ram 0` enforced in the production Qwen4 profile so D3cold always retains `> 8 GiB` host RAM safety margin on 59.2 GiB hosts.

---

## 3. Phase-by-Phase Optimization Progression

### `qualify10` Progression (`2 × 64K`, `q8_0` KV, `--load-mode none --lazy-mode off` except row 1)

| Phase / Build | Key Changes | Pass | Wall (`s`) | Agg Decode | Mean Decode | 12K Prefill | 12K Decode | GPU Energy | Peak Hotspot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 Stock (`mmap`, `D=2`) | Default loader (page-cache thrash) | 10/10 | `34.31` | `82.19` | `86.29` | `2,337.2` | `102.71` | `1.750 Wh` | `59°C` |
| Phase 1 Stock (`D=0`, no-spec) | `--load-mode none --lazy-mode off` | 10/10 | `24.49` | `89.89` | `90.14` | `2,977.3` | `86.05` | `2.113 Wh` | `77°C` |
| Phase 1 Stock (`D=1`) | Embedded MTP `draft-max=1` | 10/10 | `22.93` | `119.18` | `120.73` | `2,699.9` | `114.40` | `1.983 Wh` | `82°C` |
| **Phase 1 Stock (`D=2`, best stock)** | **Embedded MTP `draft-max=2`** | **10/10** | **`21.67`** | **`130.47`** | **`133.20`** | **`2,717.3`** | **`128.49`** | **`1.858 Wh`** | **`71°C`** |
| Phase 1 Stock (`D=3`) | Embedded MTP `draft-max=3` | 10/10 | `22.53` | `123.49` | `126.13` | `2,736.0` | `123.49` | `2.059 Wh` | `84°C` |
| Phase 2 (`qwen4-opt1`, `ub=1024`) | Forward-port `opt4–opt7` (`0001..0006`) + `--backend-sampling` | 10/10 | `17.96` | `133.82` | `136.58` | `3,103.1` | `130.48` | `1.724 Wh` | `80°C` |
| Phase 3A (`qwen4-opt2`) | Wave32 grouped `Q4_K/Q5_K/Q6_K` `MUL_MAT_ID` + `HC_POST_GATE2` | 10/10 | `18.08` | `136.74` | `137.61` | `3,124.1` | `128.26` | `1.606 Wh` | `76°C` |
| Phase 3B (`qwen4-opt3`) | Qwen4 `DVM2` nested 64K/128K draft head + safe `count_experts` cache | 10/10 | `17.55` | `142.52` | `145.19` | `3,131.9` | `134.11` | `1.712 Wh` | `75°C` |
| Phase 3C (`qwen4-opt4`, default W32) | `SCALE_SILU` + 4-op `HC_POST_GATE` + grouped `MUL_MAT_ID_MUL` + 3× `count_experts` + decode KV-only MTP | 10/10 | `17.17` | `147.04` | `149.31` | `3,151.2` | `138.67` | `1.315 Wh` | `67°C` |
| **Phase 4 (`qwen4-opt-rc1` + `W32_MIN_N=2`)** | **Clean RC1 release (`231766e15`), `GGML_VK_MMVQ_W32_MIN_N=2`** | **10/10** | **`17.34`** | **`145.47`** | **`152.00`** | **`3,142.4`** | **`140.34`** | **`1.345 Wh`** | **`73°C`** |

### `qualify12` Extended Suite (6 Multi-Turn + 3 Concurrent 2-Slot Waves)

| Build | Pass | Total Wall (`s`) | Wave1 Dual-12K (`s`) | Wave2 16K+Code (`s`) | Wave3 Dual-MT (`s`) | GPU Energy | Min Free VRAM | Peak Hotspot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 Stock (`D=2`) | 12/12 | `36.67` | `10.92` | `7.80` | `2.18` | `2.697 Wh` | `6,320.8 MiB` | `85°C` |
| Phase 3B (`qwen4-opt3`) | 12/12 | `30.67` | `9.54` | `7.23` | `1.94` | `2.222 Wh` | `5,404.5 MiB` | `86°C` |
| **Phase 4 (`qwen4-opt-rc1`)** | **12/12** | **`31.67`** | **`9.09`** | **`7.16`** | **`1.88`** | **`2.261 Wh`** | **`5,405.2 MiB`** | **`85°C`** |

---

## 4. Technical Deep Dive: Profile-Driven Qwen4 Optimizations

Every optimization in `0007..0009` was driven directly by `GGML_VK_PERF_LOGGER=1` traces on the R9700:

1. **Wave32 Active-Expert Grouped `Q4_K`/`Q5_K`/`Q6_K` `MUL_MAT_ID` + Fused `MUL_MAT_ID_MUL` (`0007`, `0009`)**:
   - Qwen4's 40 MoE layers route `top_k = 8` out of `256` experts per token (`m=512, k=2048` gate/up in 24× `q4_K` + 16× `q5_K`; `m=2048, k=512` down in 24× `q6_K` + 16× `q5_K`).
   - Stock Vulkan iterated over `nei1` sequentially (`mul_mat_vec_id_q_f16`), re-reading shared expert weights across tokens in `M=2..4` MTP verify batches, and rejected `MUL_MAT_ID_MUL` fusion whenever `probs->ne[2] > 1` (falling back to 40 standalone `MUL` dispatches).
   - We implemented `mul_mat_vec_id_grouped_qk_q8_1.comp` (Wave32 `dotPacked4x8EXT`, `count_experts` active-tile compaction, optional binding-4 `probs` multiply folded before final writeout) and wired `ggml_vk_can_mul_mat_vec_id_grouped_qk` so `ffn_down_exps` fuses `MUL_MAT_ID + MUL` across all 40 layers at `batch >= 2`.
   - Verified in perf trace: `48× q4_K` (`26.96 us`, `1,867 GFLOPS/s`), `32× q5_K` (`33.74 us`), `16× MUL_MAT_ID_MUL q5_K` (`33.48 us`), `24× MUL_MAT_ID_MUL q6_K` (`39.45 us`).

2. **Safe 3× `count_experts` Caching (`0008`)**:
   - In every MoE layer, `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` share the exact same `selected_experts` (`TOP_K`/`ARGSORT`) tensor.
   - Caching `prealloc_split_k_last_ids` (only when `ids_root->op` is `ARGSORT` or `TOP_K`, preserving `skip=1` correctness) and invalidating strictly at buffer writers and graph boundaries (not `ggml_vk_sync_buffers`) eliminates **80 redundant `count_experts` dispatches and 80 pipeline barriers per step**.

3. **Hyper-Connections `SCALE_SILU` + Pre-Sliced 4-Op `HC_POST_GATE` (`0007`, `0009`)**:
   - Upstream's `hc_post_gate_pattern` (`{SCALE, SIGMOID, SCALE, DSV4_HC_POST}`) missed all 80 Qwen4 Hyper-Connection blocks because merged `w_down_inject` applied `ggml_scale(1/hc)` *before* `ggml_view_2d`.
   - Pre-slicing `lo` and `inject` in `src/models/qwen4exp.cpp`, deferring `inject`'s `1/hc` scale to `build_hc_combine`, and adding `SCALE_SILU` fusion in `unary.comp` (`op_silu` folding `p.param1`) fused **80× 4-op `HC_POST_GATE`** (`3.25 us` each) and **81× `SCALE_SILU`** (`3.67 us` each), eliminating **240 standalone dispatches per verify step**.

4. **Qwen4 `248K` `DVM2` Nested `64K/128K` Draft Vocab Head (`0008`)**:
   - Vocabulary inspection confirmed **248,320 / 248,320 (100.0000%)** token-ID identity between Qwen3.8-27B and Qwen4-35B-A3B.
   - Wiring `mtp_output_pruned_64k` / `mtp_output_pruned` into `llama_model_qwen4exp::graph_mtp` cut the MTP draft LM-head (`q6_K m=248320`, 60.6% of draft latency) from **`678.9 us` → `355.2 us`** (`128K` tier) / **`~180 us`** (`64K` tier) with **zero acceptance-rate loss** (`204/308`, `144/206` identical token-for-token).

5. **Decode-Guarded K/V + QSA `kpool`-Only MTP Catch-Up (`0008`)**:
   - Added `build_layer_attn_kv_only` to `llama_model_qwen4exp::graph_mtp` guarded to decode catch-up (`n_outputs == 0 && n_tokens <= 16`), updating both the attention KV cache and QSA indexer `kpool` state while skipping unused `Q`/FA/`wo`/FFN/LM-head work.
   - Verified in perf trace: MTP catch-up dropped from **`509.88 us` → `243.20 us` (`-52.3%`)**.

6. **Wave32 `mul_mat_vecq` Activation (`GGML_VK_MMVQ_W32_MIN_N=2`)**:
   - Setting `GGML_VK_MMVQ_W32_MIN_N=2` in the Qwen4 profile engages Wave32 `mul_mat_vecq` during `M=3` MTP verification (`q8_0` GDN/HC projections), adding `+2.7 tok/s` mean decode (`149.3 → 152.0 tok/s`) and lifting `long_1` 12K decode to `140.3 tok/s`.

---

## 5. Four-Gate Certification Evidence

### Gate 1 — Hardware, Thermal, VRAM, GTT, RAM/Swap & D3cold Guards
- Every benchmark, qualification, ABBA, and soak run enforced `disiri_guard.py` (`hotspot < 100°C`, `VRAM < 95°C`, `free VRAM >= 512 MiB`, `added GTT <= 512 MiB`, idle recovery).
- **15-second Idle D3cold Wakeup Check** (`runs/phase4/gate1_d3cold_check.json`): verified `active → suspended` transition, `8.18 GiB` host RAM headroom during `26.4 GiB` VRAM eviction, clean `1.54 s` wakeup, exact output (`"42"`), and `idle_recovered: true`.

### Gate 2 — `100%` `test-backend-ops -b Vulkan1` Parity (`2,937 / 2,937`)
- Core touched ops (`ARGMAX, TOP_K, GET_ROWS, GATED_DELTA_NET, DSV4_HC_PRE, DSV4_HC_POST, POOL_1D, SILU, SIGMOID, SCALE, RMS_NORM, CPY`): **`1,619 / 1,619` PASSED** (`runs/phase4/gate2_ops_core.log`).
- `MUL_MAT_ID` (`q4_K, q5_K, q6_K, q8_0, bf16, f16, f32`, including `skip=1`): **`511 / 511` PASSED** (`runs/phase4/gate2_ops_mmid.log`).
- `MUL_MAT` (`q4_K, q5_K, q6_K, q8_0, bf16` × `f32`): **`602 / 602` PASSED** (`runs/phase4/gate2_ops_mm.log`).
- `FLASH_ATTN_EXT` (`hsk=128/256`, `q8_0/f16`): **`205 / 205` PASSED** (`runs/phase4/gate2_ops_fa.log`).

### Gate 3 — Counterbalanced ABBA `llama-bench` + `22/22` Holdout + Sampling Smokes

#### Gate 3A: Counterbalanced ABBA `llama-bench` (`A1 → B1 → B2 → A2`, CPU `engram-Q8_0` via `LLAMA_BENCH_PLE`)
(`A = stock v1.1.1 (78ab1ed22, ub=512)`, `B = qwen4-opt-rc1 (231766e15, ub=1024, W32_MIN_N=2)`, `runs/phase4/gate3_abba_bench.json`):

| Workload Case | Stock `A` (`tok/s`) | RC1 `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` | `91.32` | **`96.90`** | **`+6.11%`** |
| `tg128 @ d=8192` | `87.22` | **`92.05`** | **`+5.53%`** |
| `p3 @ d=8192` (MTP D2 verify) | `161.53` | **`171.87`** | **`+6.40%`** |
| `p4 @ d=8192` (MTP D3 verify) | `181.55` | **`203.52`** | **`+12.10%`** |
| `p512 @ d=8192` | `2,775.30` | **`3,044.72`** | **`+9.71%`** |
| `p2048 @ d=0` | `3,674.23` | **`4,007.85`** | **`+9.08%`** |
| `p2048 @ d=8192` | `3,221.04` | **`3,542.54`** | **`+9.98%`** |
| `p8192 @ d=0` | `3,497.60` | **`3,821.48`** | **`+9.26%`** |
| `p8192 @ d=8192` | `3,098.86` | **`3,373.39`** | **`+8.86%`** |

*(All 4 ABBA arms had `idle_recovered: true`, peak hotspot `84–85°C`, `0.0 MiB` swap delta.)*

#### Gate 3B: `22/22` Held-Out Qualification + Official Sampling & Grammar Smokes
- **`qualify10`** (`runs/phase4/gate3_rc1_qualify10.json`): **`10/10`**, `0` unsupported/hallucinated claims, **`152.00 tok/s` mean decode**, peak **`170.64 tok/s`**.
- **Sampling & Grammar Smokes (`3/3` PASS)**:
  - Qwen4 Official Thinking (`temp=1.0, top_p=0.95, top_k=20`): **PASS**, **`160.76 tok/s`** (`--backend-sampling` GPU active because `top_k=20 <= 256`).
  - Qwen4 Official Non-Thinking (`temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`): **PASS**, **`119.15 tok/s`**.
  - JSON Schema Grammar Constrained Output: **PASS**, **`134.46 tok/s`**.
- **`qualify12`** (`runs/phase4/gate3_rc1_qualify12.json`): **`12/12`** (`6/6` multi-turn up to `161.6 tok/s`, `6/6` concurrent 2-slot waves), **`31.67 s` wall**, `0` guard trips, `idle_recovered: true`.

### Gate 4 — 60-Minute Guarded Soak (`runs/phase4/soak_rc1_60m/qwen4_rc1_soak_60m.summary.json`)
- **Duration**: `3,601.65 s` (`355` full cycles)
- **Correctness**: **`1,422 / 1,422` tasks passed (`100.0%`)**, **`0` failures**, **`0` HTTP errors**, **`0` guard trips**
- **Memory Stability**: **`0.0 MiB` VRAM drift** (`5,405.2 MiB` free locked across all 60 checkpoints), **`0.0 MiB` GTT drift** (`+68.2 MiB` locked), **`34,709.8 MiB` (`33.9 GiB`)** min free host RAM, **`99.9% → 99.9%`** engram residency, `max_swap_delta: 8.4 MiB` (`0.0 MiB` growth after minute 1)
- **Throughput Stability**: Q1 **`126.83 tok/s`** → Q4 **`126.72 tok/s`** (**`-0.09%` drift**, well within `< 1%` gate)
- **Thermals & Power**: Peak hotspot **`87.0°C`** (steady `78–80°C`), peak VRAM **`76.0°C`**, total GPU energy **`262.0 Wh`**, **`idle_recovered: true`** (byte-exact VRAM recovery).

---

## 6. Deliverables, Patch Manifest & Cutover Commands

### Unified Patch Series (`patches/` on top of `78ab1ed22`)
1. `0001-port-opt4-RDNA-4-R9700-optimizations-Q8_0-multi-col-.patch`
2. `0002-opt5-r9700-BAKI-V4-fast-checkpoint-URI-RDNA4-FA-kvse.patch`
3. `0003-ggml-vulkan-reclaim-completed-VkEvents-in-event_reco.patch`
4. `0004-opt6-r9700-expert-grouped-NVFP4-BF16-MUL_MAT_ID-128-.patch`
5. `0005-opt6-r9700-Phase-2-Qwen3.8-Adaptive-MTP-v4-DVM2-nest.patch`
6. `0006-opt7-r9700-Tier-1-2-pass-Vulkan-ARGMAX-106x-DSpark-D.patch`
7. `0007-qwen4-opt2-Wave32-grouped-Q4_K-Q5_K-Q6_K-MUL_MAT_ID-.patch`
8. `0008-qwen4-opt3-safe-count_experts-cache-Qwen4-DVM2-decod.patch`
9. `0009-qwen4-opt4-SCALE_SILU-fusion-pre-sliced-HC_POST_GATE.patch`

### Staged Release Build & Checksums
- Canonical build: `<repo-root>/builds/qwen4-opt-rc1/` (`SHA256SUMS` verified)
- Space-free systemd mirror: `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt-rc1/`
- Registered profile in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py`: **`qwen4_udq4_engram_q8`**
- Live service status: **`disiri-llama-server.service` restored cleanly to `inkling_opt6_dspark`** (`127.0.0.1:8080`, `/health` OK).

### One-Command Cutover / Rollback (Whenever Desired)
```bash
# Switch DISIRI live to certified Qwen4-35B-A3B (UD-Q4_K_XL + engram-Q8_0):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_udq4_engram_q8

# Instant rollback to Inkling-2-Mini:
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch inkling_opt6_dspark
```
