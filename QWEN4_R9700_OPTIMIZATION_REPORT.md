# Qwen4-35B-A3B Optimization Campaign Report — DISIRI AMD Radeon AI PRO R9700 (Vulkan / RDNA 4 `gfx1201`)

**Date**: 2026-12-04  
**Target Host**: DISIRI (`AMD Radeon AI PRO R9700`, `Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, Mesa `26.0.8` RADV, `Vulkan1`, Ryzen 9 9950X, `59.2 GiB` DDR5 RAM, `8.0 GiB` swap)  
**Build Host**: `<build-host>` (`Linux x86_64`, Vulkan SDK `1.4.363`, `-DGGML_CCACHE=OFF`, portable AVX2)  
**Base Commit**: `llama.cpp` `78ab1ed22` (`v1.1.1-dev`)  
**Phase 4 Certified Anchor**: `qwen4-opt-rc1` (commit `231766e15`, patches `0001..0009`)  
**Phase 5 Release Candidate**: **`qwen4-opt5-rc1`** (commit `34ae294e1`, 13-patch series `0001..0013`)  
**Certification Status**: **ALL 4 PROMOTION GATES PASSED (100%)**

---

## 1. Executive Summary

We executed an end-to-end, five-phase optimization and certification campaign for **Qwen4-35B-A3B (`UD-Q4_K_XL` backbone + embedded `Q5_K` MTP in VRAM + `engram-Q8_0` in CPU system RAM)** on DISIRI's Radeon AI PRO R9700 under `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0`) serving with zero OS, driver, kernel, firmware, or GGUF modifications.

### Headline Certified Results (`qwen4-opt5-rc1` vs Phase 4 `qwen4-opt-rc1` vs Stock `v1.1.1`)

| Metric | Stock Default (`mmap`, `D=2`) | Stock Best (`--load-mode none`, `D=2`) | Phase 4 `qwen4-opt-rc1` (`DVM2`) | **Phase 5 `qwen4-opt5-rc1` (`DVM3`)** | Gain vs `qwen4-opt-rc1` | Gain vs Best Stock | Gain vs Default `mmap` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`qualify10` Mean Decode** | `86.29 tok/s` | `133.20 tok/s` | `152.00 tok/s` | **`158.00 tok/s`** | **`+3.9%`** | **`+18.6%`** | **`+83.1%`** |
| **`qualify10` Aggregate Decode** | `82.19 tok/s` | `130.47 tok/s` | `145.47 tok/s` | **`153.11 tok/s`** | **`+5.3%`** | **`+17.4%`** | **`+86.3%`** |
| **`qualify10` Peak Task Decode** | `102.71 tok/s` | `149.26 tok/s` | `170.64 tok/s` | **`170.75 tok/s`** (`175.12` MT) | **`+0.1%`** | **`+14.4%`** | **`+66.2%`** |
| **12K Context Prefill (`long_1`)** | `2,337.2 tok/s` | `2,717.3 tok/s` | `3,142.4 tok/s` | **`3,151.3 tok/s`** | **`+0.3%`** | **`+16.0%`** | **`+34.8%`** |
| **12K Context Decode (`long_1`)** | `102.71 tok/s` | `128.49 tok/s` | `140.34 tok/s` | **`145.42 tok/s`** | **`+3.6%`** | **`+13.2%`** | **`+41.6%`** |
| **`qualify10` Total Wall Time** | `34.31 s` | `21.67 s` | `17.34 s` | **`15.81 s`** | **`-8.8%`** | **`-27.0%`** | **`-53.9%`** |
| **`qualify10` GPU Energy** | `1.750 Wh` | `1.858 Wh` | `1.345 Wh` | **`1.373 Wh`** | `+2.1%` | **`-26.1%`** | **`-21.5%`** |
| **`qualify12` Extended Wall Time** | — | `36.67 s` | `31.67 s` | **`29.73 s`** | **`-6.1%`** | **`-18.9%`** | — |
| **`qualify12` Wave1 Dual-12K / Wave2 16K** | — | `10.92 s` / `7.80 s` | `9.09 s` / `7.16 s` | **`9.06 s` / `6.80 s`** | **`-0.3%` / `-5.0%`** | **`-17.0%` / `-12.8%`** | — |
| **Raw ABBA `tg128` (`d=0` / `d=8192`)** | — | `91.43` / `87.16 tok/s` | `96.88` / `92.06 tok/s` | **`100.07` / `94.47 tok/s`** | **`+3.3%` / `+2.6%`** | **`+9.5%` / `+8.4%`** | — |
| **Raw ABBA `p8192` (`d=0` / `d=8192`)** | — | `3,500.4` / `3,101.0` | `3,817.1` / `3,368.9` | **`3,990.0` / `3,493.0 tok/s`** | **`+4.4%` / `+3.6%`** | **`+14.0%` / `+12.6%`** | — |
| **Raw ABBA `p3` (`d=0` / `d=8192`)** | — | `157.40` / `159.41` | `170.26` / `169.52` | **`189.11` / `181.33 tok/s`** | **`+11.1%` / `+7.0%`** | **`+10.8%` / `+13.2%`** | — |
| **Held-Out Qualification** | `10/10` | `22/22` | `22/22` + `3/3` smokes | **`22/22` (`0` hall.) + `3/3` smokes** | Parity | Parity | Parity |
| **Vulkan1 `test-backend-ops` Parity** | — | — | `2,937 / 2,937` | **`4,200 / 4,200` (`100%`)** | Expanded | 100% | 100% |
| **60-Minute Guarded Soak** | — | — | `1,422 / 1,422` (`126.8 tok/s`, `-0.09%`) | **`1,504 / 1,504` (`134.5 tok/s`, `+0.06%`)** | **`+6.0%` sustained** | Certified | Certified |

---

## 2. Verified Weights & Memory Architecture

All weights were downloaded from `unsloth/Qwen4-35B-A3B-GGUF` (`85a51187d937d87d799be9a10fa30732ee31432c`) and bit-for-bit SHA-256 verified against `SHA256SUMS`:

| Component | Path | Size | Placement | SHA-256 |
|---|---|---:|---|---|
| **Backbone + Embedded `Q5_K` MTP** | `$MODELS_DIR/qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | `23.02 GiB` (`24,719,106,144 B`) | `Vulkan1` VRAM | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| **Standalone Engram (`Q8_0`)** | `$MODELS_DIR/qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file` | `20.27 GiB` (`21,760,487,616 B`) | CPU RAM (`--ple` + `-ot per_layer_token_embd=CPU`) | `0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec` |
| **Phase 4 `DVM2` `64K/128K` Map** | `profiles/draft_vocab_qwen4_nested_128k.bin` | `500 KiB` | Host/VRAM (`LLAMA_MTP_DRAFT_VOCAB_MAP`) | `85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6` |
| **Phase 5 `DVM3` `32K/64K/128K` Map** | `profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin` | `513 KiB` | Host/VRAM (`LLAMA_MTP_DRAFT_VOCAB_MAP`, zero extra VRAM) | `f613dd3291540113e179798602c00559c96a5fa748eb9f01fccc229b44ba6f8a` |

### Critical Memory & D3cold Findings
1. **`--load-mode none --lazy-mode off` is mandatory for RAM-resident `engram-Q8_0`**:
   - Under default `--load-mode mmap`, uploading the `23.02 GiB` backbone fills Linux page cache and evicts **91.2%** of the pre-warmed `20.27 GiB` engram (`100.0% → 8.8%` residency), throttling `qualify10` decode from `130.5 → 82.2 tok/s`.
   - With `--load-mode none --lazy-mode off`, `llama.cpp` allocates anonymous CPU RAM directly for the engram, holding **`34.9–35.3 GiB`** host RAM free (`0.0 MiB` swap growth during full 60-minute soak) and **`5,399–5,420 MiB`** free VRAM under `2 × 64K` `q8_0` KV + QSA indexer + MTP caches.
2. **Idle D3cold VRAM Eviction Budget (Verified in Phase 5 Gate 1)**:
   - After 18 seconds of server idle, Linux `amdgpu` transitions the R9700 into **D3cold** (`runtime_status: suspended`) and evicts the **`26.4 GiB`** VRAM working set into host DDR5 RAM alongside the `20.27 GiB` engram (`46.7 GiB` total).
   - With `--cache-ram 0`, host `MemAvailable` remains **`8,318.7 MiB` (`8.12 GiB`)** during full D3cold suspension (`46.1 MiB` cold-page swap transient, zero OOM), wakes cleanly in **`1.56 s`**, restores `35.1 GiB` available RAM, returns exact inference (`"42"` at `103.6 tok/s`), and recovers to `57.1 MiB` VRAM on exit (`idle_recovered: true`).
   - **Operational rule**: Keep `--cache-ram 0` enforced in all production Qwen4 profiles on 64 GiB-class hosts.

---

## 3. Phase-by-Phase Optimization Progression (Phases 1–5)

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
| Phase 3C (`qwen4-opt4`) | `SCALE_SILU` + 4-op `HC_POST_GATE` + grouped `MUL_MAT_ID_MUL` + 3× `count_experts` | 10/10 | `17.17` | `147.04` | `149.31` | `3,151.2` | `138.67` | `1.315 Wh` | `67°C` |
| **Phase 4 (`qwen4-opt-rc1`)** | **Certified Phase 4 anchor (`231766e15`), `GGML_VK_MMVQ_W32_MIN_N=2`** | **10/10** | **`17.34`** | **`145.47`** | **`152.00`** | **`3,142.4`** | **`140.34`** | **`1.345 Wh`** | **`73°C`** |
| Phase 5A (`qwen4-opt5a`) | Fused Wave32 grouped MoE `gate + up + SwiGLU` (`MUL_MAT_ID_GLU`, `NR=2`) | 10/10 | `17.21` | `147.46` | `153.33` | `3,131.3` | `143.75` | `1.260 Wh` | `74°C` |
| Phase 5B (`qwen4-opt5b`) | Hoisted-A multi-column `Q8_0 × F32` MatVec on RDNA 4 (`-300 quantize_q8_1`) | 10/10 | `17.50` | `150.92` | `156.82` | `3,127.0` | `154.74` | `1.375 Wh` | `78°C` |
| Phase 5C (`qwen4-opt5c`) | Qwen4-calibrated 3-tier nested `DVM3` (`32K/64K/128K`, zero extra VRAM) | 10/10 | `17.36` | `152.32` | `157.39` | `3,125.7` | `156.25` | `1.645 Wh` | `79°C` |
| Phase 5D (`qwen4-opt5d`) | `QWEN4_PLE_GATE` (11→1), `SIGMOID_MUL_ADD`, `ADD_SOFTPLUS_MUL`, strided `UNARY_MUL` | 10/10 | `15.70` | `153.87` | `158.55` | `3,176.2` | `145.31` | `1.595 Wh` | `73°C` |
| Phase 5E (`AVX-512` A/B — rejected) | `ggml-cpu` AVX-512 (DDR5 random-read bound: zero gain, hurts portability) | 10/10 | `15.72` | `153.89` | `158.20` | `3,164.7` | `143.98` | `1.461 Wh` | `78°C` |
| **Phase 5F (`qwen4-opt5-rc1`)** | **Clean Release RC (`34ae294e1`, portable AVX2, `DVM3`, `W32_MIN_N=2`)** | **10/10** | **`15.81`** | **`153.11`** | **`158.00`** | **`3,151.3`** | **`145.42`** | **`1.373 Wh`** | **`83°C`** |

### `qualify12` Extended Suite (6 Multi-Turn + 3 Concurrent 2-Slot Waves)

| Build | Pass | Total Wall (`s`) | Wave1 Dual-12K (`s`) | Wave2 16K+Code (`s`) | Wave3 Dual-MT (`s`) | GPU Energy | Min Free VRAM | Peak Hotspot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 Stock (`D=2`) | 12/12 | `36.67` | `10.92` | `7.80` | `2.18` | `2.697 Wh` | `6,320.8 MiB` | `85°C` |
| Phase 3B (`qwen4-opt3`) | 12/12 | `30.67` | `9.54` | `7.23` | `1.94` | `2.222 Wh` | `5,404.5 MiB` | `86°C` |
| Phase 4 (`qwen4-opt-rc1`) | 12/12 | `31.67` | `9.09` | `7.16` | `1.88` | `2.261 Wh` | `5,405.2 MiB` | `85°C` |
| **Phase 5 (`qwen4-opt5-rc1`)** | **12/12** | **`29.73`** | **`9.06`** | **`6.80`** | **`1.92`** | **`2.265 Wh`** | **`5,405.2 MiB`** | **`88°C`** |

---

## 4. Technical Deep Dive: Phase 2–4 & Phase 5 Kernel Optimizations

### Phase 2–4 Foundations (`0001..0009`)
1. **Wave32 Active-Expert Grouped `Q4_K`/`Q5_K`/`Q6_K` `MUL_MAT_ID` + Fused `MUL_MAT_ID_MUL` (`0007`, `0009`)**: Active-tile compaction with `count_experts` and folded binding-4 `probs` multiply on all 40 `ffn_down_exps` layers.
2. **Safe 3× `count_experts` Caching (`0008`)**: Reuses `count_experts` across `gate`, `up`, and `down` (`ARGSORT`/`TOP_K` guarded, preserving `skip=1` correctness), eliminating 80 dispatches + 80 barriers per step.
3. **Hyper-Connections `SCALE_SILU` + Pre-Sliced 4-Op `HC_POST_GATE` (`0007`, `0009`)**: Fused 80× 4-op `HC_POST_GATE` and 81× `SCALE_SILU`, eliminating 240 dispatches per step.
4. **Qwen4 `248K` `DVM2` Nested `64K/128K` Draft Vocab Head (`0008`)** & **Decode-Guarded K/V + QSA `kpool`-Only MTP Catch-Up (`0008`)**: Cut MTP catch-up `-52.3%` (`509.9 us → 243.2 us`).
5. **Wave32 `mul_mat_vecq` Activation (`GGML_VK_MMVQ_W32_MIN_N=2`)**: Engages Wave32 `mul_mat_vecq` during `M=3` MTP verify.

### Phase 5 Breakthroughs (`0010..0013`) — Logged `pp3` Step Cut `-22.8%` (`18.84 ms → 14.54 ms`)

1. **Phase 5A — Fused Wave32 Grouped MoE `gate + up + SwiGLU` (`0010`, `MUL_MAT_ID_GLU`)**:
   - Extended `mul_mat_vec_id_grouped_qk_q8_1.comp` with a `FUSED_SWIGLU` specialization that reuses binding 4 for `A_up`, loads quantized `B_q8_1` once per K-block, computes dual `gate`/`up` accumulators (`NUM_ROWS=2` optimal on RDNA 4 Wave32; `NUM_ROWS=4` spilled VGPRs and regressed), and applies `SwiGLU(gate, up)` before writing out.
   - Protected the fused triple in `ggml_vk_graph_optimize` (`need_alloc_dep=true`) and enabled `MIN_BATCH=1` so both single-token decode (`tg128`) and MTP verify (`pp3`/`pp4`) benefit across all **40/40 MoE layers** (`24× q4_K` + `16× q5_K`), eliminating **80 dispatches + 80 barriers** per step.
   - Ablation gain: `pp3` `206.50 → 218.67 tok/s` (`+5.9%`), `qualify10` `152.00 → 153.33 tok/s`.

2. **Phase 5B — Hoisted-A Multi-Column `Q8_0 × F32` MatVec on RDNA 4 (`0011`)**:
   - Profiled small-`M` `Q8_0` MatVecs (`80× HC w_down_inject m=260,k=8192`, `100× m=512,k=2048`, `80× m=8192,k=256`).
   - Ablated intra-WG multi-wave (`wg=128/256`) and 2-pass `split_k=4/8` — **both regressed on RDNA 4** due to LDS barriers and second-dispatch+global-barrier overhead (`~3.5 us`) outweighing CU-occupancy savings.
   - Instead, hoisted `Q8_0` A-dequantization across `NUM_COLS=2..8` in `mul_mat_vec.comp` (with B preload) and tuned `ggml_vk_should_use_mmvq` on RDNA 4 to bypass `quantize_q8_1` + barrier for `Q8_0` whenever `n <= 3 || (n <= 8 && (k <= 512 || m <= 512))`.
   - Eliminated **~300 `quantize_q8_1` dispatches + barriers per verify step** and cut every `Q8_0` MatVec (`m=260,k=8192`: `10.9 → 8.88 us`; `m=512,k=2048`: `6.8 → 4.93 us`; `m=8192,k=256`: `11.3 → 9.23 us`; `m=2048,k=4096`: `24.5 → 19.97 us`), dropping logged `pp3` from `18.84 ms → 15.03 ms` and jumping `qualify10` to `156.82 tok/s` (`12K` decode `154.74 tok/s`).

3. **Phase 5C — Qwen4-Calibrated 3-Tier Nested `DVM3` (`32K/64K/128K`) Draft Vocab Head (`0012`)**:
   - Built [`scripts/build_qwen4_dvm2.py`](scripts/build_qwen4_dvm2.py), reading Qwen4's `248,320`-token GGUF vocab and collecting empirical frequencies on disjoint synthetic calibration prompts + 18 Python stdlib modules (zero held-out leakage).
   - Identified that Qwen4 has `128,030` pure ASCII-BPE tokens across `248,320` (`35,844` above ID `131,072`) + `33` special tokens (`248044..248076`). A 2-tier `32K/128K` map promoted prompts with `>= 3` out-of-tier tokens straight to `128K`.
   - Implemented **zero-extra-VRAM 3-tier `DVM3` (`32K/64K/128K`)** via `ggml_view_2d` prefix slices (`mtp_output_pruned_32k`, backward-compatible with `DVM1`/`DVM2`), achieving `100.000%` calibration coverage in Tier 1 (`32K`), `127,787 / 128,030` pure ASCII-BPE tokens in Tier 3 (`128K`), **bit-exact draft acceptance (`1,096 / 1,574 = 69.63%`)**, and zero extra VRAM (`min_free_vram_mib: 5,419.7 MiB`).

4. **Phase 5D — Dispatch-Count Collapse Fusions (`0013`)**:
   - **`qwen4_ple_gate.comp` (`QWEN4_PLE_GATE`)**: Added `ggml_build_forward_expand` of `value, key, query` in `src/models/qwen4exp.cpp` so all 11 ops of `build_ple`'s Engram gate are strictly contiguous, collapsing **11 dispatches → 1 Wave32 shader** (`4.44 us`).
   - **`sigmoid_mul_add.comp` (`SIGMOID_MUL_ADD`)**: Fused all **40/40 shared-expert output tails** (`sigmoid(g) * x + y`), removing 40 `ADD` dispatches + barriers.
   - **`add_softplus_mul.comp` (`ADD_SOFTPLUS_MUL`)**: Fused all **30/30 GDN alpha gates** (`-exp(A_log) * softplus(a + dt_bias)`) using numerically stable `utils.glsl` `log1p(exp(x))`, removing 30 `ADD` dispatches + barriers.
   - **Strided `UNARY_MUL` Recovery**: Relaxed `ggml_vk_can_fuse_unary_mul` from `ggml_is_contiguous_1` to `ggml_is_contiguous_rows` and protected `UNARY+MUL` in `ggml_vk_graph_optimize`, recovering **41/41 `SIGMOID_MUL` fusions** (`30×` GDN + `10×` QSA + `1×`) at both `batch=1` and `batch >= 2`.
   - Total Phase 5D result: logged `pp3` dropped to **`14.54 ms`** (`-22.8%` vs Phase 4 RC1 `18.84 ms`), raw `tg128` crossed **100 tok/s** (`100.14 tok/s`), and `qualify10` wall dropped to **`15.70–15.81 s`**.

5. **Phase 5E — Ryzen 9 9950X `AVX-512` A/B & `0K..49K` Long-Context QSA Scaling**:
   - **CPU `AVX-512` vs `AVX2` A/B** (`runs/phase5/opt5e_avx512_qualify10.json`): Built `libggml-cpu.so` with `AVX-512 + VBMI + VNNI + BF16`. Results were statistically identical (`pp2048`: `4,218.2` vs `4,218.6`; `pp8192`: `3,999.8` vs `3,998.2`; `tg128`: `100.04` vs `100.14`; `qualify10`: `158.20` vs `158.55 tok/s`). Because `engram-Q8_0` (`20.27 GiB`) gather is 100% DDR5 random-row-read bound, **we kept portable `AVX2`** for `qwen4-opt5-rc1`.
   - **`0K..49K` Long-Context Scaling (`runs/phase5/opt5e_longctx_scaling.json`)**:

| Context Depth `d` | `p2048` (`tok/s`) | `p8192` (`tok/s`) | `tg128` (`tok/s`) | `tg128` Retention vs `d=0` |
|---:|---:|---:|---:|---:|
| `0` | `4,186.28` | `3,989.87` | **`100.03`** | `100.0%` |
| `8,192` | `3,645.17` | `3,493.26` | **`94.59`** | `94.6%` |
| `16,384` | `3,220.88` | `3,119.17` | **`90.46`** | `90.4%` |
| `32,768` | `2,664.34` | `2,614.15` | **`90.08`** | `90.1%` |
| `49,152` | `2,316.81` | `2,288.87` | **`87.64`** | `87.6%` |

   - At `d=49,152` decode (`n=1`, `GGML_VK_PERF_LOGGER=1`), `FLASH_ATTN_EXT` takes only `782.3 us` (`4.6%` of the `17.03 ms` logged step) and `LIGHTNING_INDEXER` takes `653.5 us` (`3.8%`); at `d=49,152` `ub=1024` prefill, `FLASH_ATTN_EXT` sustains **`63.0 TFLOPS/s`** (`130.8 ms / 424.6 ms`).

---

## 5. Phase 5F Four-Gate Certification Evidence (`qwen4-opt5-rc1`)

### Gate 1 — Hardware, Thermal, VRAM, GTT, RAM/Swap & Idle D3cold Guards
- Every benchmark, qualification, ABBA, and soak run enforced `harness/amdgpu_guard.py` (`hotspot < 100°C`, `VRAM < 95°C`, `free VRAM >= 512 MiB`, `added GTT <= 512 MiB`, byte-exact idle recovery).
- **18-second Idle D3cold Wakeup Check** (`runs/phase5/gate1_d3cold_check.json`): **PASS** (`runtime_status: active → suspended`, `8,318.7 MiB` available RAM during full `26.4 GiB` VRAM eviction, `46.1 MiB` swap transient, `1.56 s` wakeup returning `"42"` at `103.6 tok/s`, `57.1 MiB` VRAM after exit, `idle_recovered: true`).

### Gate 2 — `100%` `test-backend-ops -b Vulkan1` Parity (`4,200 / 4,200`, `runs/phase5/gate2_parity_summary.json`)
- Core + Phase 5D ops (`ARGMAX, TOP_K, GET_ROWS, GATED_DELTA_NET, DSV4_HC_PRE, DSV4_HC_POST, POOL_1D, SILU, SIGMOID, SOFTPLUS, SCALE, RMS_NORM, CPY, ADD, MUL, REPEAT, CLAMP, SQRT, SUM_ROWS, GLU`): **`2,031 / 2,031` PASSED**
- `MUL_MAT_ID` (`q4_K, q5_K, q6_K, q8_0, bf16, f16, f32`, including `skip=1`): **`511 / 511` PASSED**
- `MUL_MAT` (`q4_K, q5_K, q6_K, q8_0, bf16` × `f32`): **`602 / 602` PASSED**
- `FLASH_ATTN_EXT` (`hsk=128/256`, `type_K=q8_0/f16`): **`1,056 / 1,056` PASSED**

### Gate 3 — Dual Counterbalanced ABBA `llama-bench` + `22/22` Holdout + Sampling Smokes

#### Gate 3A-1: Counterbalanced ABBA vs Stock `v1.1.1` (`runs/phase5/gate3_abba_vs_stock.json`)
(`A = stock v1.1.1 (78ab1ed22, ub=512)`, `B = qwen4-opt5-rc1 (34ae294e1, ub=1024, W32_MIN_N=2)`, `A1 → B1 → B2 → A2`)

| Workload Case | Stock `A` (`tok/s`) | `qwen4-opt5-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` | `91.43` | **`100.07`** | **`+9.45%`** |
| `tg128 @ d=8192` | `87.16` | **`94.47`** | **`+8.39%`** |
| `p2 @ d=0` / `d=8192` | `114.03` / `105.17` | **`131.05` / `114.91`** | **`+14.92%` / `+9.26%`** |
| `p3 @ d=0` / `d=8192` (MTP D2 verify) | `157.40` / `159.41` | **`174.43` / `180.42`** | **`+10.82%` / `+13.18%`** |
| `p4 @ d=0` / `d=8192` (MTP D3 verify) | `196.24` / `179.60` | **`220.51` / `206.65`** | **`+12.37%` / `+15.06%`** |
| `p2048 @ d=0` / `d=8192` | `3,677.33` / `3,220.65` | **`4,210.82` / `3,629.13`** | **`+14.51%` / `+12.68%`** |
| `p8192 @ d=0` / `d=8192` | `3,500.44` / `3,101.03` | **`3,989.96` / `3,492.96`** | **`+13.98%` / `+12.64%`** |

#### Gate 3A-2: Counterbalanced ABBA vs Phase 4 `qwen4-opt-rc1` (`runs/phase5/gate3_abba_vs_rc1.json`)
(`A = qwen4-opt-rc1 (231766e15, ub=1024, W32_MIN_N=2)`, `B = qwen4-opt5-rc1 (34ae294e1, ub=1024, W32_MIN_N=2)` — **14 / 14 workloads strictly positive**)

| Workload Case | Phase 4 `qwen4-opt-rc1` `A` (`tok/s`) | Phase 5 `qwen4-opt5-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `96.88` / `92.06` | **`100.04` / `94.42`** | **`+3.26%` / `+2.57%`** |
| `p2 @ d=0` / `d=8192` | `121.16` / `109.59` | **`143.98` / `113.93`** | **`+18.83%` / `+3.95%`** |
| `p3 @ d=0` / `d=8192` | `170.26` / `169.52` | **`189.11` / `181.33`** | **`+11.07%` / `+6.97%`** |
| `p4 @ d=0` / `d=8192` | `214.15` / `195.89` | **`228.35` / `198.97`** | **`+6.63%` / `+1.57%`** |
| `p512 @ d=0` / `d=8192` | `2,788.51` / `2,932.29` | **`3,161.45` / `3,047.77`** | **`+13.37%` / `+3.94%`** |
| `p2048 @ d=0` / `d=8192` | `4,003.40` / `3,535.55` | **`4,202.49` / `3,628.13`** | **`+4.97%` / `+2.62%`** |
| `p8192 @ d=0` / `d=8192` | `3,817.09` / `3,368.88` | **`3,984.87` / `3,489.54`** | **`+4.40%` / `+3.58%`** |

*(All 8 ABBA arms across both suites had `idle_recovered: true`, peak hotspot `83–86°C`, `0.0 MiB` swap delta.)*

#### Gate 3B: `22/22` Held-Out Qualification + Official Sampling & Grammar Smokes
- **`qualify10`** (`runs/phase5/gate3_rc1_qualify10.json`): **`10/10`**, `0` unsupported/hallucinated claims, **`158.00 tok/s` mean decode**, **`153.11 tok/s` agg decode**, peak **`170.75 tok/s`**, `15.81 s` total wall, `0.0 MiB` swap delta, `idle_recovered: true`.
- **Sampling & Grammar Smokes (`3/3` PASS)**:
  - Qwen4 Official Thinking (`temp=1.0, top_p=0.95, top_k=20`): **PASS**, **`144.95 tok/s`** (`--backend-sampling` GPU active).
  - Qwen4 Official Non-Thinking (`temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`): **PASS**, **`125.08 tok/s`**.
  - JSON Schema Grammar Constrained Output: **PASS**, **`124.13 tok/s`**.
- **`qualify12`** (`runs/phase5/gate3_rc1_qualify12.json`): **`12/12`** (`6/6` multi-turn up to **`175.12 tok/s`**, `6/6` concurrent 2-slot waves), **`29.73 s` wall**, `0` guard trips, `0.0 MiB` swap delta, `idle_recovered: true`.

### Gate 4 — 60-Minute Guarded Soak (`runs/phase5/soak_opt5_rc1_60m/qwen4_opt5_rc1_soak_60m.summary.json`)
- **Duration**: `3,606.69 s` (**`376` full cycles**, `+21` cycles / `+82` tasks vs Phase 4 RC1)
- **Correctness**: **`1,504 / 1,504` tasks passed (`100.0%`)**, **`0` failures**, **`0` HTTP errors**, **`0` guard trips**
- **Memory & Swap Stability**: **`0.0 MiB` swap delta**, **`0.0 MiB` GTT drift** (`+68.2 MiB` locked across all 60 checkpoints), **`5,398.5 MiB`** min free VRAM (`5,405.3 → 5,398.5 MiB` one-time 6.8 MiB pool expansion at minute 25, then `0.0 MiB` drift for the remaining 35 min), **`34,924.5 MiB` (`34.1 GiB`)** min free host RAM, **`100.0% → 100.0%`** engram residency
- **Throughput Stability**: Q1 **`134.44 tok/s`** → Q4 **`134.52 tok/s`** (**`+0.06%` drift**, **`+6.0%` higher sustained throughput** than Phase 4 RC1's `126.83 → 126.72 tok/s`)
- **Thermals & Power**: Peak hotspot **`87.0°C`** (steady `80–83°C`), peak VRAM **`78.0°C`**, total GPU energy **`274.53 Wh`**, **`idle_recovered: true`** (byte-exact VRAM recovery).

---

## 6. Deliverables, Patch Manifest & Cutover Commands

### Unified Patch Series (`patches/` on top of `llama.cpp` `78ab1ed22`)
1. `0001-port-opt4-RDNA-4-R9700-optimizations-Q8_0-multi-col-.patch`
2. `0002-opt5-r9700-BAKI-V4-fast-checkpoint-URI-RDNA4-FA-kvse.patch`
3. `0003-ggml-vulkan-reclaim-completed-VkEvents-in-event_reco.patch`
4. `0004-opt6-r9700-expert-grouped-NVFP4-BF16-MUL_MAT_ID-128-.patch`
5. `0005-opt6-r9700-Phase-2-Qwen3.8-Adaptive-MTP-v4-DVM2-nest.patch`
6. `0006-opt7-r9700-Tier-1-2-pass-Vulkan-ARGMAX-106x-DSpark-D.patch`
7. `0007-qwen4-opt2-Wave32-grouped-Q4_K-Q5_K-Q6_K-MUL_MAT_ID-.patch`
8. `0008-qwen4-opt3-safe-count_experts-cache-Qwen4-DVM2-decod.patch`
9. `0009-qwen4-opt4-SCALE_SILU-fusion-pre-sliced-HC_POST_GATE.patch`
10. `0010-qwen4-opt5a-fused-Wave32-grouped-MoE-gate-up-SwiGLU-.patch`
11. `0011-qwen4-opt5b-hoisted-A-multi-column-Q8_0-F32-MatVec-o.patch`
12. `0012-qwen4-opt5c-3-tier-nested-DVM3-32K-64K-128K-draft-vo.patch`
13. `0013-qwen4-opt5d-QWEN4_PLE_GATE-SIGMOID_MUL_ADD-ADD_SOFTP.patch`

### Staged Release Builds & Profile Registry
- Canonical Phase 5 build: `<repo-root>/builds/qwen4-opt5-rc1/` (`SHA256SUMS` tracked)
- Space-free systemd mirror: `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt5-rc1/`
- Registered profile in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py`: **`qwen4_opt5_engram_q8`** (retaining `qwen4_udq4_engram_q8` for Phase 4 rollback)
- Live service status: **`disiri-llama-server.service` restored cleanly to `inkling_opt6_dspark`** (`127.0.0.1:8080`, `/health` OK).

### One-Command Cutover / Rollback (Whenever Desired)
```bash
# Switch DISIRI live to certified Phase 5 Qwen4-35B-A3B (qwen4-opt5-rc1 + DVM3):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt5_engram_q8

# Instant rollback to Inkling-2-Mini:
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch inkling_opt6_dspark
```
