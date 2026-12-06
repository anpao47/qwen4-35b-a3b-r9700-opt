# Phase 13 Handoff Package — `qwen4-opt13` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt12-rc1`** (commit `ab271cc81`, patches `0001..0044` on upstream `llama.cpp` `78ab1ed22`, repo commit `f119e5c`).  
**Target Host**: AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, Mesa RADV `Vulkan1`), Ryzen 9 9950X (`Vulkan0` RDNA 2 iGPU UMA), `59.2 GiB` DDR5 RAM, `8.0 GiB` swap.  
**Live Production Profile (`qwen4_opt12_dynamic_t2cd`)**: `Qwen4-35B-A3B` (`UD-Q4_K_XL` `23.02 GiB` VRAM + `engram-Q8_0` `20.27 GiB` CPU RAM + embedded `Q5_K` MTP `D=2` with `DVM3` + `loop_qwen4_35b_t2.gguf` `22.50 MiB` with `--loop-cd-omega 0.20 --loop-auto-thinking`), `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`).  
**Mission**: Execute **Phase 13 (`qwen4-opt13`, Tracks 1–4)** in strict dependency order — landing the largest profiled long-context & short-context Vulkan prefill bottlenecks first, followed by CU-starved `T=2+CD` decode micro-kernels, zero-VRAM lazy-unload always-on Vision + 3-tier dynamic depth, and full 4-gate certification:
1. **Track 1 (`13A` — Lossless Vulkan Prefill Breakthroughs)**: Attack the top 3 profiled `pp1024` GPU bottlenecks — `FLASH_ATTN_EXT` at `d=32K` (**`60.03 ms`, `22.45%`** despite `QSA top-k=512`!) via direct-index `KHR_coopmat` sparse FlashAttention (`13A-1`), sequential `GATED_DELTA_NET` prefill (**`14.40 ms`, `6.95%`** at `d=0`) via chunked WY / `KHR_coopmat` parallelization (`13A-2`), and unfused `MUL_MAT_ID` `gate+up+SiLU` prefill (**`69.48 ms`, `33.52%`** at `d=0`) (`13A-3`).
2. **Track 2 (`13B` — `T=2+CD` & `T=1` Decode Micro-Kernel Bottlenecks)**: Fix CU under-occupancy on `Q8_0_HC_DOWN_SILU` (`m=260, n=3, k=8192`: **`1,218 us/step`, `6.42%`** of `T=2+CD`, running at only `~200 GB/s`) via split-K / Wave32 reduction (`13B-1`), and audit/eliminate the **`441.8 us/step`** unfused `MUL_MAT_ID` + **`458.1 us/step`** unfused `f32` MoE router (`m=256, n=3`) appearing in `T=2+CD` decode (`13B-2`).
3. **Track 3 (`13C` — Always-On Zero-VRAM Vision & Paired Large-N `T=1`/`T=2`/`T=2+CD` Routing Validation)**: Add lazy idle-unload to CPU `--no-mmproj-offload` (`0 MiB` R9700 VRAM, `0.81–1.03 s` `3/3` vision smokes) so Vision clears the `>= 8 GiB` uninterrupted 20s D3cold cold-RAM gate and merges into the default profile (`13C-1`); run a statistically meaningful paired LiveCodeBench v6 + AIME 2025 eval on local `UD-Q4_K_XL` comparing `T=1` vs `T=2` (`LoopCD off`) vs `T=2+CD (ω=0.20)` to ground our default routing policy in local data (deprioritizing dual-sidecar `T=3` engineering for now while retaining `qwen4_opt12_loop_t3_2x64k` for future revisit if warranted) (`13C-2`).
4. **Track 4 (`13D` — Clean Release `qwen4-opt13-rc1`, 4-Gate Certification, Publish & Cutover)**: Certify the unified winner across Gates 1–4, export patches `0045+`, register `qwen4_opt13_*` profiles in `disiri_model_ctl.py`, and cut over `disiri-llama-server.service` + Hermes.

---

## 1. Certified `qwen4-opt12-rc1` Baseline & Phase 13 Targets

| Metric | `T=1` (`qwen4_opt12_engram_q8`, `2×64K`) | **`qwen4_opt12_dynamic_t2cd` (`2×64K`, Live Default)** | `qwen4_opt12_loop_t3_2x64k` (`2×64K`, KV-Split) | **Phase 13 Target (`qwen4-opt13-rc1`)** |
|---|---:|---:|---:|---:|
| **24-Problem 8K Eval (`quality24`)** | `18/24` (`code 4/10`, `178.2 tok/s`) | **`21–22/24` (`code 7–8/10`, `140.23 tok/s`, `70.21%` MTP)** | **`22/24` (`code 8/10`, `112.61 tok/s`, `69.99%` MTP)** | **`>= 22/24`** (`T=2+CD` `>= 146 tok/s`) + **Large-N `LCB v6 + AIME 2025` routing validation (`13C-2`)** |
| **`qualify10` Mean / Peak / `qualify12` Peak MT** | `183.5` / `198.5` / `200.7 tok/s` | **`140.46` / `151.23` / `155.87 tok/s`** (`22/22` + `3/3`) | — | **`T=2+CD` mean `>= 146` / peak MT `>= 162 tok/s`** (`13B`) |
| **Server `32K` Prefill / TTFT / Decode** | `3,436` / `9.499 s` / `135.4 tok/s` | **`3,436` / `9.499 s` (`T=1`) · `2,505` / `13.02 s` (`T=2`)** | `17.8 s` / `89.8 tok/s` | **`T=1 <= 7.8 s` (`>= 4,150`), `T=2+CD <= 10.6 s`** (`13A`) |
| **Server `49K` Prefill / TTFT / Decode** | `3,366` / `14.538 s` / `140.4 tok/s` | **`3,366` / `14.538 s` (`T=1`) · `2,446` / `20.00 s` (`T=2`)** | — | **`T=1 <= 11.2 s` (`>= 4,350`), `T=2+CD <= 15.2 s`** (`13A-1`) |
| **`dual_32k` Wall / Slot Streams** | `21.202 s` (`[137.7, 75.8]`) | **`21.202 s` (`[137.71, 75.78]`, `2/2` PASS)** | `30.49 s` (`2/2` PASS) | **`<= 17.5 s`** (`T=1`) / **`<= 24.0 s`** (`T=2+CD`) |
| **Official Thinking (`T=2+CD`) / Sustained JSON (`T=1`)** | `174.1` / `192.6 tok/s` | **`131.98` (`17.5 ms`) / `191.66 tok/s` (`12.94 ms`)** | — | **Thinking `>= 138 tok/s` (`<= 16.5 ms`) / JSON `>= 196 tok/s`** |
| **Hermes Mixed-Depth Cache (`5/5` Scenarios)** | `59.9 ms` / `99.5%` | **`5/5` PASS (`99.98%` 11K ret., `0` xdepth leak, `202.7` JSON)** | — | **`5/5` PASS, `0` cross-depth leak** |
| **ABBA `tg128` (`d=0` / `d=8192`)** | `114.35` / `108.57 tok/s` | — | — | `T=1 >= 115.0` / `>= 109.0 tok/s` (`0%` regression) |
| **ABBA `p2048` / `p8192` (`d=0`) / `pp1024 @ d=32K`** | `4,949.5` / `4,703.4` / `3,693.9 tok/s` | — | — | **`p2048 >= 5,400`, `p8192 >= 5,200`, `d=32K >= 4,600 tok/s`** |
| **Vision Co-Residency (`mmproj-BF16`)** | — | Opt-in `Vulkan1`: `3/3` (`0.46–1.71 s`), `3,846 MiB` free VRAM, `6.44 GiB` cold RAM | — | **Default-on lazy CPU `--no-mmproj-offload`**: `3/3` (`<= 1.1 s`), **`>= 5,000 MiB` free VRAM**, **`>= 8.0 GiB` cold RAM** |
| **Gate 1 Uninterrupted 20s D3cold** | `5,846` VRAM / `79.6` GTT / `8,713 MiB` RAM | **`5,084` VRAM / `105.0` GTT / `8,322 MiB` cold RAM** | `4,347` VRAM / **`131.1` GTT** / `7,572 MiB` RAM | **`>= 8,192 MiB` cold RAM**, `<= 150 MiB` GTT, `0.0 MiB` active swap |
| **Gate 4 60-Min Guarded Soak** | `1,662/1,662` (`163.26`, `+0.02%`) | **`1,158/1,158` (`124.43→124.11`, `-0.26%`, `5,199` VRAM, `98.2` GTT, `0.0` swap)** | — | `100%` pass, `0` errs, `0.0 MiB` swap, flat GTT, `< 1%` drift |

---

## 2. Fresh Pre-Phase-13 Empirical Evidence (`qwen4-opt12-rc1`)

### A. `GGML_VK_PERF_LOGGER=1` Kernel Breakdown (`builds/qwen4-opt12-rc1`)

1. **Short-Context Prefill — `T=1 pp1024 @ d=0` (`207.30 ms/chunk`, `4,868.4 tok/s`)**:
   | Rank | Kernel / Op Family | `ms/chunk` | Share | Exact Dominant Shapes / Notes |
   |---:|---|---:|---:|---|
   | 1 | **`MUL_MAT_ID`** | **`69.48 ms`** | **`33.52%`** | `q4_K m=512 k=2048` (`25.47 ms`), `q6_K m=2048 k=512` (`16.82 ms`), `q5_K m=512 k=2048` (`16.54 ms`), `q5_K m=2048 k=512` (`10.65 ms`); **`gate`+`up`+`SiLU` is unfused at `batch=1024`!** |
   | 2 | **`MUL_MAT` (dense `q8_0`)** | `68.34 ms` | `32.97%` | `m=12288 k=2048` (`24.47 ms`), `m=260 k=8192` (`13.21 ms`), `m=2048 k=4096` (`10.85 ms`), `m=512 k=2048` (`5.70 ms`), `m=8192 k=2048` (`5.59 ms`) — already INT8/FP16 `KHR_coopmat` |
   | 3 | **`GDN_DIRECT_STATE_STORE`** | **`14.40 ms`** | **`6.95%`** | Sequential token-by-token `GATED_DELTA_NET` recurrence across `1,024` tokens (`30` GDN layers; `42` layers = `~20.2 ms` at `T=2`) |
   | 4 | `Q8_0_HC_PRE_GATED` | `9.34 ms` | `4.50%` | Patch `0037` fused WMMA (`36.4 TFLOPS` effective) |
   | 5 | `HC_POST_GATE` | `8.60 ms` | `4.15%` | `dsv4_hc_post_v4.comp` already VRAM-bandwidth saturated at `703 GB/s` |
   | 6 | `RMS_NORM_MUL` / `MOE_WEIGHTED_SUM` / `IM2COL` / `CONCAT` / `SSM_CONV_SILU` | `5.01 / 4.94 / 3.82 / 3.54 / 3.35 ms` | `9.96%` | Remaining elementwise & conv kernels |

2. **Long-Context Prefill — `T=1 pp1024 @ d=32768` (`267.33 ms/chunk`, `3,693.9 tok/s`) — #1 Phase 13 Opportunity**:
   | Rank | Kernel / Op Family | `ms/chunk` | Share | Diagnosis |
   |---:|---|---:|---:|---|
   | 1 | `MUL_MAT` (dense `q8_0`) | `65.47 ms` | `24.49%` | Constant vs `d=0` |
   | 2 | `MUL_MAT_ID` | `65.45 ms` | `24.48%` | Constant vs `d=0` |
   | 3 | **`FLASH_ATTN_EXT`** | **`60.03 ms`** | **`22.45%`** | **MASSIVE BOTTLENECK!** `6.0 ms/layer` across 10 `QSA` layers despite `TOP_K K=512` masking **98.5%** of the `33,792` KV positions! Sparse `Q @ K^T + P @ V` for `top-k=512` is only `85.9 GFLOPs` total (`~2–4 ms` on WMMA), yet `FLASH_ATTN_EXT` currently takes `60.03 ms` because: (a) Patch `0032` folds `gqa_ratio=8` into scalar `N=8` (disabling `KHR_coopmat` WMMA) and requires `KV >= 16*n_kv_max`, and (b) `TOP_K` (`2.76 ms`) → `TOP_K_MASK` (`1.30 ms`) expands `512` indices into a dense `KV×1024` `-inf` mask only for `fa_sparse_compact` to re-scan the entire dense mask back into indices! |
   | 4 | `GDN_DIRECT_STATE_STORE` | `14.09 ms` | `5.27%` | Same sequential GDN prefill bottleneck |
   | 5 | `LIGHTNING_INDEXER` + `TOP_K` + `TOP_K_MASK` | `8.15 + 2.76 + 1.30 = 12.21 ms` | `4.57%` | `TOP_K_MASK` (`1.30 ms`) becomes completely unnecessary once `FLASH_ATTN_EXT` consumes `TOP_K` `int32` indices directly! |

3. **Steady-State Decode — `T=2+CD` MTP Verify (`n=3`, `18.96 ms` profiled GPU time / `~17.5 ms` unprofiled) vs `T=1 p3` (`12.31 ms`)**:
   | Rank | Kernel / Op Family | `T=2+CD` (`us/step`) | Share | `T=1 p3` (`us/step`) | Phase 13 Optimization Opportunity |
   |---:|---|---:|---:|---:|---|
   | 1 | `MUL_MAT_VEC` (`q8_0` / `q6_K` / `f32`) | `7,043.7 us` | `37.14%` | `4,319.7 us` | Mostly bandwidth-bound (`q8_0 m=12288`: `2.57 ms`, `q8_0 m=2048 k=4096`: `1.23 ms`, `q6_K lm_head`: `753 us`), **EXCEPT unfused `f32` MoE router `m=256 n=3 k=2048` (`458.1 us`, `2.42%`) running at only `~245 GB/s`!** |
   | 2 | `MUL_MAT_ID_GLU` + `MUL_MAT_ID_MUL` | `3,994.3 us` | `21.06%` | `3,347.0 us` | Already fused `q4_K`/`q5_K`/`q6_K` MoE decode kernels |
   | 3 | **`Q8_0_HC_DOWN_SILU` (`m=260, n=3, k=8192`)** | **`1,217.9 us`** | **`6.42%`** | **`587.3 us`** (`4.77%`) | **CU-STARVED (`~200 GB/s`, 31% of R9700 peak)!** `112` calls × `2.1 MB` = `238 MB` taking `1,165 us` because `m=260` launches too few workgroups to saturate 64 RDNA 4 CUs! Split-K over `k=8192` targets **`-400..600 us/step` on `T=2+CD`** (`-200..300 us/step` on `T=1`) |
   | 4 | `Q8_0_HC_PRE_GATED` + `HC_POST_GATE` | `1,057.2 us` | `5.58%` | `704.1 us` | `649.7 us` + `407.5 us` |
   | 5 | `RMS_NORM_MUL` | `614.2 us` | `3.24%` | `355.9 us` | `82+` calls of `RMS_NORM(2048,4,3,1)` |
   | 6 | **`MUL_MAT_ID` (UNFUSED!)** | **`441.8 us`** | **`2.33%`** | **`0.0 us`** | **Anomaly!** `441.8 us/step` of unfused `MUL_MAT_ID` fires in `T=2+CD` server decode while `T=1 p3` has `0 us` — audit graph fusion eligibility on virtual/MTP layers! |

### B. Pre-Phase-13 Quick Test 1 — `--spec-draft-n-max 3` Ablation on `T=2+CD` (**Ruled Out**)
Tested on `qwen4_opt12_dynamic_t2cd` (`builds/qwen4-opt12-rc1/llama-server`, `runs/phase13_probes/d2_vs_d3_t2cd/summary.json`):

| Arm | `qualify10` Mean / Agg / Wall | `ctx_32k` Decode | `ctx_49k` Decode | Official Thinking (`T=2+CD`) | Sustained JSON (`T=1`) |
|---|---:|---:|---:|---:|---:|
| **`D=2` (Production)** | **`140.36` / `137.48` / `19.71 s`** | **`133.78 tok/s`** (`15.03 ms`, `2.02 tok/step`) | **`139.33 tok/s`** (`14.28 ms`, `2.00 tok/step`) | **`131.67 tok/s`** (`17.58 ms`, `2.32 tok/step`) | **`192.49 tok/s`** (`12.89 ms`) |
| `D=3` (Static) | `133.81` / `132.24` / `21.56 s` (`-6.55`) | `114.36 tok/s` (`-19.4`) | `115.60 tok/s` (`-23.7`) | `126.65 tok/s` (`-5.0`, `19.86 ms`, `2.52 tok/step`) | `179.90 tok/s` (`-12.6`) |
| `D=3` + `LLAMA_MTP_ADAPTIVE=1` | `133.74` / `132.09` / `21.58 s` (`-6.62`) | `114.58 tok/s` (`-19.2`) | `114.92 tok/s` (`-24.4`) | `129.00 tok/s` (`-2.7`, `19.35 ms`, `2.50 tok/step`) | `178.98 tok/s` (`-13.5`) |

- **Conclusion**: **`D=2` (`--spec-draft-n-max 2`) is strictly optimal on BOTH `T=1` and `T=2+CD`**. Even at `70.5%` `D=2` acceptance and `17.5 ms` `T=2+CD` step wall, the 3rd MTP draft + `n=4` verify adds `+2.3–2.5 ms/step` (`+13–14%`) for only `+8–10%` more tokens/step. **Do NOT retry `D=3` (static or adaptive).**

### C. Pre-Phase-13 Quick Test 2 — Zero-VRAM Vision (`--no-mmproj-offload` CPU vs `--mmproj-device Vulkan0` iGPU)
Tested on `qwen4_opt12_dynamic_t2cd` (`2×64K`, `runs/phase13_probes/mmproj_offload/results.json`) vs Phase 12C-2 `Vulkan1` baseline:

| Placement | R9700 Free VRAM (Active / Post-Vis) | R9700 GTT | Vision Smokes (`3/3`) Wall (`prompt_ms`) | 20s Uninterrupted D3cold Min RAM / Swap | Post-D3cold Wakeup |
|---|---:|---:|---|---:|---:|
| `Vulkan1` R9700 (Phase 12C-2) | `3,846` / `3,846 MiB` (`-1,229 MiB`) | `95.4→98.9 MiB` | `3/3`: `0.46 / 1.71 / 0.70 s` (`313 / 373 / 246 ms`) | `6,435.8 MiB` / `+38.0 MiB` | `1.76 s` PASS |
| **`--no-mmproj-offload` (9950X CPU)** | **`5,104.7` / `4,996.6 MiB` (`0 MiB` VRAM!)** | **`95.4→103.9 MiB`** | **`3/3`: `0.81 / 0.86 / 1.03 s` (`596 / 586 / 734 ms`)** | `6,482.9 MiB` / `+119.3 MiB` | `1.56 s` PASS |
| `--mmproj-device Vulkan0` (iGPU UMA) | `5,104.7` / `4,996.5 MiB` (`0 MiB` VRAM!) | `95.4→104.0 MiB` | `3/3`: `2.75 / 2.74 / 3.52 s` (`2,503 / 2,399 / 3,245 ms`) | `7,642.0 MiB` / `+180.3 MiB` | `1.66 s` PASS |

- **Conclusion**: **`--no-mmproj-offload` (CPU) is the decisive winner** — `0 MiB` R9700 VRAM overhead (`+1,259 MiB` free VRAM vs `Vulkan1`), `3.3–4.4×` faster vision encoding than `Vulkan0` iGPU, sub-1-second total vision latency (`0.81–1.03 s`, `3/3` PASS), and `0%` text-only impact. The *only* barrier to merging Vision into the default `dynamic_t2cd` profile is that keeping the `861 MiB` `mmproj-BF16.gguf` permanently allocated in host RAM drops 20s uninterrupted D3cold `MemAvailable` from `8,322 MiB` down to `6,483 MiB` (`< 8 GiB`). Adding `--mmproj-idle-unload` (releasing `mtmd_context` after idle timeout and reloading in `~0.15 s` on-demand when an image arrives) solves this completely!

### D. External Paired Reality Check (`akhilaaa3/qwen4-35b-looped-vs-stock-eval`, `n=475`)
An independent H100 paired evaluation of `Qwen4-35B-A3B-FP8` (`T=1`) vs `Looped-Qwen4-35B-A3B` (`T=3`, `ckpt_best_alesha_v3`, **`LoopCD off`**, `temp=0.6`, `max_tokens=28,672`) across 950 traces found:
- **AIME 2024 (`n=150`)**: `89.33%` vs `89.33%` (`0.00 pp`, `+5/-5`, `p=1.00`)
- **AIME 2025 (`n=150`)**: `89.33%` → `85.33%` (`-4.00 pp`, `+4/-10`, `p=0.18`)
- **LiveCodeBench v6 (`n=175`)**: `57.14%` → `60.57%` (`+3.43 pp`, `+13/-7`, `p=0.26`)
- **Combined Micro (`n=475`)**: `77.47%` vs `77.47%` (`+22/-22`, `p=1.00`) at `2.06×` slower; released Step-40 adapter gates (`loop_adapter_mlx.safetensors`) measured `1.46–1.53%` on `L12` entry and `0.08–0.12%` (`99.9%` residual) on `QSA` mixers.
- **Strategic takeaway for Phase 13**: Because that eval used `FP8` + `LoopCD off` + `T=3` (whereas we run 4-bit `UD-Q4_K_XL` + `LoopCD ω=0.20` + `T=2` at `1.3×` cost), we do **not** prematurely write off `T=2+CD` or `T=3` — instead we **deprioritize dual-sidecar `T=3` engineering for now** (retaining certified `qwen4_opt12_loop_t3_2x64k` to revisit later if warranted) and add a grounded local paired eval (`13C-2`) on our own `UD-Q4_K_XL` comparing `T=1` vs `T=2` (`LoopCD off`) vs `T=2+CD (ω=0.20)` on LiveCodeBench v6 + AIME 2025 to decide our default routing policy empirically!

### E. Phases 5–12 Dead Ends & Hard Invariants — Do NOT Retry / Break
- **Dead ends (never retry)**:
  - Phases 5–11: `q8_0_matvec_dp4a` (`n=1..3`), `mul_mat_vec_q8_0_f32_f32` `NR=2/4`/Wave32, 4-lane `q8_0_hc_down_silu_v4`, `MUL_MAT_ID_GLU NR=4/1` or dual gate+up overlap, `RMS_Q8_0_HC_DOWN_SILU`, `AVX-512` `ggml-cpu`, CPU `engram-Q8_0` async overlap, GPU-resident MTP draft-1→draft-2 chaining, `LM_HEAD+ARGMAX` fusion, linear `D=3/4` (now ruled out on BOTH `T=1` and `T=2+CD`, static & adaptive!), confidence-gated `D=2↔3`, flat suffix N-gram, GDN 1-branch tree verification, naive prompt-lookup, `--cache-ram 1024`, ROCm HIP on `gfx1201`, and `mlock` on `engram-Q8_0`.
  - Phase 12: Prefill `Q8_0_HC_DOWN_SILU` WMMA/dual-output fusion (`12A-2` — stock `quantize_q8_1_x4` + INT8 `mul_mmq_cm1` + `split_k` is already optimal, and dual-output `rms_norm` evicted `33.6 MB` `xn` from the 64 MB L2 cache!), `HC_POST_GATE` prefill micro-tuning (already `703 GB/s`), `--loop-cd-mode thinking` as default (`12B-1`, regressed `qualify10` & MTP acc), EchoLock innovation-gated `r_t` `T=2↔3` halting (`12B-3`, `r_t` failed to separate hard vs easy tasks + broke pass-3 recurrent state), truncating `loop_qwen4_35b_t3.gguf` to `loop_depth=2` (degraded coding vs `loop_qwen4_35b_t2.gguf`), and `UD-Q5_K_M` (`12C-1`, failed D3cold swap `+254..992 MiB` and scored `20/24` vs `UD-Q4_K_XL` `21–22/24`).
- **Critical invariants to preserve**:
  - Keep patches `0029` (`ggml_gallocr_needs_realloc`), `0030` (`POSIX_FADV_DONTNEED`), `0038` (Hermes static prefix anchor + `--slot-prompt-similarity 0.50`), `0040` (zero `T=1` regression when `--loop-adapter` omitted), `0041` (`<= 768 MiB` KV buffer split), `0042`–`0043` (`gl_NumSubgroups`-portable `LoopBridge` epilogue), and `0044` (dynamic `loop_depth` + strict depth-tagged slot affinity + `il_w` RoPE fix) strictly intact.
  - Always configure CMake with Vulkan SDK `1.4.363+` (`glslc` & `include`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`), `-DGGML_CCACHE=OFF`, portable AVX2.
  - Zero OS/driver/kernel/firmware/GGUF edits. Keep all committed repo files free of hardcoded local user paths, private hostnames/IPs, secrets, `.log` files, or compiled binaries.
  - Always stop `disiri-llama-server.service` before guarded R9700 runs (`<= 512 MiB` VRAM idle) and ALWAYS restore it when done.

---

## 3. Ordered Execution Plan (`qwen4-opt13`, Tracks 1–4)

### Phase 13A — Track 1: Lossless Vulkan Prefill Breakthroughs (Run First)
1. **13A-1 (Direct-Index Sparse `KHR_coopmat` `FLASH_ATTN_EXT` Prefill for `QSA` `top-k=512` — `60.03 ms` / `22.45%` target at `d=32K`)**:
   - **Audit first**: Inspect why `FLASH_ATTN_EXT` takes `60.03 ms` (`6.0 ms/layer`) at `pp1024 @ d=32768` (`ggml-vulkan.cpp` `ggml_vk_flash_attn` + `flash_attn*.comp` + `src/models/qwen4exp.cpp` `build_qsa_sel`). Confirm whether `q8_0` KV is hitting dense `flash_attn_cm1` or scalar `N=8` `sparse_prefill_gqa`, and measure exact `fa_sparse_compact` vs `flash_attn` split.
   - **Implement**:
     1. Pass `TOP_K`'s `int32[512, N]` sparse indices directly into `FLASH_ATTN_EXT` (eliminating `TOP_K_MASK` `1.30 ms` + `69 MB/layer` dense mask + `fa_sparse_compact` dense scan), OR lower/fix the `q8_0` sparse threshold and add a **`KHR_coopmat` WMMA sparse-gather FlashAttention prefill path** (gathering `K/V` blocks indexed by `sparse_idx[0..511]` into shared memory and executing `16×16×16` WMMA across the 8 GQA Q-heads / token blocks).
     2. Verify exact `causal` + `sink` / `s_lse` parity on `test-backend-ops -b Vulkan1 -o FLASH_ATTN_EXT` AND real `ctx_32k` / `ctx_49k` needle retrieval!
   - **Pass/Revert Gate**: `100%` `FLASH_ATTN_EXT` parity, `>= +15%` `pp1024 @ d=32K` (`>= 4,250 tok/s`) and `>= -1.5 s` on `ctx_32k` / `>= -2.5 s` on `ctx_49k` TTFT (for both `T=1` and `T=2+CD`), `0%` `d=0` or decode regression; otherwise revert.
2. **13A-2 (Chunked WY / Parallel `KHR_coopmat` `GATED_DELTA_NET` Prefill — `14.40 ms` / `6.95%` target at `d=0`, `~20 ms` at `T=2`)**:
   - Inspect `gated_delta_net.comp` and `ggml_vk_gated_delta_net` (`ggml/src/ggml-vulkan/`) for `n_tokens >= 64` (prefill chunks of `1024`). Currently runs sequential token-by-token recurrence across `1024` tokens per head (`14.40 ms` across 30 layers).
   - Implement chunked WY representation (`chunk_size = 64`): parallel intra-chunk lower-triangular solve + `KHR_coopmat` / tiled intra-chunk attention + chunk-level state recurrence (`16` chunk steps instead of `1,024` token steps!), keeping `n <= 4` decode completely untouched.
   - **Pass/Revert Gate**: `100%` `test-backend-ops -b Vulkan1 -o GATED_DELTA_NET` parity (`<= 1e-4` vs sequential reference), `>= 6 ms/chunk` saved on `pp1024 @ d=0` (`>= +3%` net prefill on BOTH `llama-bench` `p2048/p8192` AND real-text `ctx_32k`/`ctx_49k`), and `0%` decode regression; otherwise revert.
3. **13A-3 (Prefill `MUL_MAT_ID` `gate+up+SiLU` Fusion — `69.48 ms` / `33.52%` target at `d=0`)**:
   - At `batch=1024`, `MUL_MAT_ID` (`q4_K` `25.47 ms`, `q5_K` `16.54 ms`, `q6_K` `16.82 ms`, `q5_K` down `10.65 ms`) is the #1 short-context prefill kernel (`33.52%`), running separate `gate` and `up` `mul_mm_id` dispatches plus a separate `SiLU + MUL` pass over `1024 × 8 × 512` intermediates (`16 MiB` × `40` layers = `640 MiB` round-trip).
   - Evaluate fusing `gate + up + SiLU` in `mul_mm_id` (`KHR_coopmat` `128×64`, Patch `0036`) for `n_tokens >= 32` (reusing `row_ids`, `count_experts`, and `B` activations once for both `gate` and `up`!).
   - **Pass/Revert Gate**: `100%` `MUL_MAT_ID` parity (`1,302/1,302`), `>= +2.5%` net prefill gain on both `llama-bench` (`p2048/p8192`) and `ctx_32k`/`ctx_49k`, and `0%` decode regression; otherwise revert.

### Phase 13B — Track 2: `T=2+CD` & `T=1` Decode Micro-Kernel Bottlenecks (Run Second)
1. **13B-1 (Split-K High-Occupancy `Q8_0_HC_DOWN_SILU` for `n=1..4` — `1,218 us/step` / `6.42%` of `T=2+CD`)**:
   - `Q8_0_HC_DOWN_SILU` (`m=260, n=3, k=8192`) currently runs at `~200 GB/s` (31% of R9700 bandwidth) due to low workgroup count (`m=260` across 64 CUs).
   - Implement a split-K (`split_k = 4` or `8` over `k=8192`, `260 × 4 = 1,040` workgroups → 16 WGs/CU!) or Wave32 1-row-per-subgroup shader with lightweight reduction + `SiLU` epilogue (keeping `k`-loop contiguous in `q8_0` blocks). Benchmark `split_k ∈ {2, 4, 8}` via `GGML_VK_PERF_LOGGER=1` on `T=1 p3` and `T=2+CD`.
   - **Pass/Revert Gate**: `100%` Vulkan1 parity, `>= 300 us/step` saved on `T=2+CD` (`>= 150 us/step` on `T=1 p3`), measurable net `qualify10` & `official_thinking` speedup, and `0%` prefill regression; otherwise revert.
2. **13B-2 (Diagnose Unfused `MUL_MAT_ID` `442 us/step` & `f32` MoE Router `m=256 n=3` `458 us/step` on `T=2+CD`)**:
   - **Audit 1**: Trace the exact tensor/layer emitting `441.8 us/step` of unfused `MUL_MAT_ID` during `T=2+CD` decode (`0 us` in `T=1 p3`). If it is a fusion-matcher miss on virtual looped layers or the MTP draft head, extend the `MUL_MAT_ID_GLU`/`MUL_MAT_ID_MUL` matcher so it fuses cleanly (`target: -150..250 us/step`).
   - **Audit 2**: Inspect why `ROUTER_MAX_N > 1` previously failed in Phase 10, and test EITHER a clean multi-row `ROUTER_TOPK_MOE` (`n=2..4`) OR a split-K `f32` `m=256 k=2048` matvec (`112 MB` across 56 layers currently taking `458 us` = `245 GB/s` due to `m=256` CU starvation!).
   - **Pass/Revert Gate**: `100%` parity (exact Top-K indices & normalized weights), `>= 200 us/step` net savings on `T=2+CD` (`>= 100 us/step` on `T=1`), and net gain on `qualify10` + `official_thinking`; revert any sub-item that misses parity or fails to beat baseline.

### Phase 13C — Track 3: Always-On Zero-VRAM Vision & Large-N `UD-Q4_K_XL` Routing Validation (Run Third)
1. **13C-1 (Lazy Idle-Unload CPU Vision `--no-mmproj-offload --mmproj-idle-unload <sec>`)**:
   - Implement `--mmproj-idle-unload <seconds>` (e.g., `15` s, or `0` = always resident) in `tools/server/server-context.cpp` so `mtmd_context` loads lazily on the first multimodal request (or unloads `mmproj-BF16.gguf` `861 MiB` CPU buffer after `<seconds>` without image requests, while preserving `/props` / multimodal capability advertisement and reloading cleanly in `~0.15–0.3 s` when the next image arrives!).
   - **Pass/Revert Gate**: Under `--no-mmproj-offload --mmproj-idle-unload 15` on `dynamic_t2cd` (`2×64K`): (a) `3/3` vision smokes pass in `<= 1.3 s` (including cold lazy reload!), (b) uninterrupted 20s D3cold clears Gate 1 with **`>= 8,192 MiB` cold `MemAvailable`**, `<= 110 MiB` GTT, `>= 5,000 MiB` free VRAM, and `0.0 MiB` active swap, and (c) `0%` text-only regression on `qualify10` & `bench_hermes_cache.py`. If all 3 pass, **merge always-on Vision directly into the default `qwen4_opt13_*` production profile!**
2. **13C-2 (Paired Large-N `UD-Q4_K_XL` Quality & Routing Policy Eval — `T=1` vs `T=2` vs `T=2+CD`)**:
   - Build a clean, reproducible harness (`scripts/bench_lcb_aime_paired.py`) drawing a stratified slice of **LiveCodeBench v6 (`n=60–100`) + AIME 2025 (`n=30`)** at official thinking sampling (`temp=0.6, top_p=0.95, top_k=20`, deterministic seed per problem) on our local `UD-Q4_K_XL` + `engram-Q8_0` server to separate:
     1. **`T=1` (Stock)** — `183–201 tok/s`, `5,846 MiB` free VRAM, `8.71 GiB` cold RAM
     2. **`T=2` (`LoopCD off`, `ω=0.0`)** — isolates the loop adapter weights alone on 4-bit `UD-Q4_K_XL`
     3. **`T=2 + LoopCD (ω=0.20)`** — isolates whether `LoopCD` drives quantization-error recovery and/or coding gains on `UD-Q4_K_XL`
     *(Optionally spot-check `T=3` (`qwen4_opt12_loop_t3_2x64k`) on the same slice if `T=2+CD` demonstrates a clear statistically meaningful lift; dual-sidecar `T=3` engineering remains deprioritized for now and can be revisited in Phase 14 if local data or a newer adapter justifies it.)*
   - **Decision Gate for Track 4 Default Profile**:
     - If `T=2+CD` delivers a statistically meaningful paired win on `UD-Q4_K_XL` (especially coding, without hurting math): keep **`--loop-auto-thinking` (`T=1` non-thinking, `T=2+CD` thinking)** as the promoted default (`qwen4_opt13_dynamic_t2cd`).
     - If `T=2+CD` is statistically flat vs `T=1` (or hurts math while barely moving coding): set **`T=1` as the default** (`--loop-default-depth 1`, preserving instant per-request `loop_depth: 2` override for explicit coding/deep-reasoning requests!), recovering `+30–40 tok/s` thinking speed, `-3.5 s` thinking `32K` TTFT, and `+760 MiB` free VRAM in daily use.

### Phase 13D — Track 4: Clean Release Build (`qwen4-opt13-rc1`), 4-Gate Certification, Publish & Cutover (Run Last)
1. Clean Release build `qwen4-opt13-rc1` (`-DGGML_CCACHE=OFF`, portable AVX2, Vulkan SDK `1.4.363+`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`), staged to `builds/qwen4-opt13-rc1/` and `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt13-rc1/` with `SHA256SUMS`.
2. Pass all **4 Promotion Gates** on the promoted production profile (`qwen4_opt13_dynamic_t2cd` — including lazy Vision if `13C-1` passes):
   - **Gate 1**: Uninterrupted 20s idle D3cold wakeup (`runtime_status: suspended`, `>= 8,192 MiB` cold `MemAvailable`, `<= 150 MiB` GTT, `0.0 MiB` active swap, `idle_recovered: true`).
   - **Gate 2**: Full `test-backend-ops -b Vulkan1` (`100%` pass, including all touched/new `FLASH_ATTN_EXT`, `GATED_DELTA_NET`, `MUL_MAT_ID`, `Q8_0_HC_DOWN_SILU`, `ROUTER_TOPK_MOE` ops) and `scripts/verify_loop_math.py` (`<= 1e-4`).
   - **Gate 3**: Counterbalanced ABBA (`T=1` vs `qwen4-opt12-rc1`, `ub=1024`), `0K..49K` scaling, `22/22` holdout + `3/3` smokes, `bench_phase6_suite.py --measure-attribution`, mixed-depth `bench_hermes_cache.py`, `bench_loop_quality24.py` (`>= 22/24`), and `3/3` Vision smokes (if `13C-1` merged).
   - **Gate 4**: 60-minute guarded soak (`100%` pass, `0` HTTP errs, `0` guard trips, `0.0 MiB` swap, flat GTT, `< 1%` Q1→Q4 drift).
3. Export `0045+` patches into `patches/`, update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, register `qwen4_opt13_*` profiles in `disiri_model_ctl.py` (preserving all prior certified profiles for instant rollback), pass strict privacy/binary/`.log` audit, commit cleanly on `main`, and cut over `disiri-llama-server.service` + Hermes.
