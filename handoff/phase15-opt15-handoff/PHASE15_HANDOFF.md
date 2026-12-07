# Phase 15 Handoff Package — `qwen4-opt15` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt14-rc1`** + Hotfix **Patch `0052`** (commit `f79b2ba13`, patches `0001..0052` on upstream `llama.cpp` `78ab1ed22`, repo commit `93b99fa` + Phase 15 prep commit).  
**Target Host**: AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, Mesa RADV `Vulkan1`), Ryzen 9 9950X (`Vulkan0` RDNA 2 iGPU UMA), `59.2 GiB` DDR5 RAM, `8.0 GiB` swap.  
**Live Production Profile (`qwen4_opt14_dynamic_t2cd`)**: `Qwen4-35B-A3B` (`UD-Q4_K_XL` `23.02 GiB` VRAM + `engram-Q8_0` `20.27 GiB` CPU RAM + embedded `Q5_K` MTP `D=2` with `DVM3` + `--spec-mtp-lookup-min 12` + `loop_qwen4_35b_t2.gguf` `22.50 MiB` with `--loop-cd-omega 0.20 --loop-auto-thinking` + always-on zero-VRAM lazy CPU Vision `--mmproj mmproj-BF16.gguf --no-mmproj-offload --mmproj-idle-unload 60`), `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50 --spec-type draft-mtp --spec-draft-n-max 2 --spec-mtp-lookup-min 12 --backend-sampling`).

**Mission**: After 14 phases, single-token / `D=2` decode on `UD-Q4_K_XL` is `~85–90%` GDDR6 bandwidth-saturated (`640 GB/s`), and prefill is `5.0–5.3K tok/s` (`0K`) / `4.1–4.4K tok/s` (`32K–49K`). Phase 15 (`qwen4-opt15`, Tracks 1–5) targets the **four highest-ROI remaining levers** grounded in Phase 14 + Step 1 `GSQ-RCO IQ3_S` empirical evidence:
1. **Track 1 (`15A` — De-Confounded Thinking-Budget Rescue & Phase-Split Temperature)**: Eliminate the **`20/60` (`33.3%`) LCB v6 truncation failures** (`0/20` passed when hitting the 16K cap inside `<think>`) via native `--reasoning-budget` / `--reasoning-budget-message`, and strictly de-confound whether phase-split temperature (`think 0.9 / answer 0.6` vs `0.6 / 0.6` under the exact same budget cap) adds real accuracy or reduces thinking length on `n=90` (`AIME 2025 30` + `LCB v6 60`).
2. **Track 2 (`15B` — Scaling Patch `0051` Prompt-Lookup to `max_draft=8..12` + Multi-Turn Corpus Indexing)**: Push lossless code-editing/refactoring decode from **`357 tok/s` (`max_draft=6`) → `450–550 tok/s`** (`max_draft=8..12`) at **0.0% overhead** on standard workloads (thanks to inactive sampler chain skipping + Patch `0052`), and index prior conversation/tool turns while excluding current-turn self-repetition.
3. **Track 3 (`15C` — RDNA 4 `IQ3_S` Fused MoE Kernels + High-Capacity `GSQ-RCO IQ3_S` Tier `4×64K` / `2×128K`)**: Grounded in our Step 1 `GSQ-RCO IQ3_S` evaluation (`runs/phase15_prep/gsq_rco_iq3_s/`), keep `UD-Q4_K_XL` as the primary `2×64K` accuracy default, and unlock `GSQ-RCO IQ3_S` (`+8.25 GiB` free VRAM, `2×` D3cold cold RAM, faster decode out of the box, `+15 pp` on LCB Medium) as a certified **High-Capacity / High-Concurrency Tier** (`4×64K` for Best-of-4 TTS / 4-agent swarms OR `2×128K` ultra-long context + permanent GPU Vision) by adding `IQ3_S` support to our RDNA 4 MoE prefill (`0036`/`0047`, removing the `57.0 ms/chunk` `29.4%` bottleneck!) and grouped `MUL_MAT_ID_GLU` decode (`0007`/`0010`) shaders.
4. **Track 4 (`15D` — Productionizing Parallel Slot-2 / Slot-4 TTS & Adaptive Depth Routing in Hermes)**: Turn Phase 14B-3's **`+10.0 pp` (`35% → 45%`, Hard `2×`, `+7%` wall time)** Slot-2 Best-of-2 + unit-test verification into a reusable Hermes workflow, benchmark **Best-of-4 TTS** (`4×32K` on `UD-Q4_K_XL` and `4×64K` on `GSQ-RCO IQ3_S`), and test adaptive `T=1` ↔ `T=2+CD` complexity escalation.
5. **Track 5 (`15E` — Clean Release `qwen4-opt15-rc1`, 4-Gate Certification, Publish & Cutover)**: Certify `qwen4-opt15-rc1` across Gates 1–4 for both primary `qwen4_opt15_dynamic_t2cd` (`UD-Q4_K_XL`) and optional `qwen4_opt15_iq3s_*` profiles, export patches `0053+`, commit cleanly on `main`, and cut over `disiri-llama-server.service` + Hermes.

---

## 1. Empirical Baseline (`qwen4-opt14-rc1` + Patch `0052`) & Step 1 `GSQ-RCO IQ3_S` Findings

### A. Critical Hotfix Already Landed: Patch `0052` (`f79b2ba13`)
During Phase 15 prep (running 2 concurrent `temp=0.6` thinking slots on `qwen4-opt14-rc1`), we discovered and fixed a real concurrent probabilistic backend-sampling crash (`src/llama-sampler.cpp:1351: GGML_ASSERT(!sctx->inp_uniforms.empty()) failed`):
- **Root Cause**: Patch `0051`'s runtime skipping of inactive sampler chains interacted with `SMALL_GRAPH_CACHE_MAX = 8` when Slot 0 and Slot 1 alternated, because `llm_graph_input_sampling::can_reuse()` did not check per-sequence `sampling_rows` and rebuilding a sibling graph called `backend_reset()` on shared `llama_sampler_dist` objects, invalidating `inp_uniforms` pointers cached by other slots.
- **Fix (`patches/0052-qwen4-opt14-fix-concurrent-backend-sampling-graph-reuse.patch`)**:
  1. Store and verify exact `sampling_rows` in `llm_graph_input_sampling::can_reuse()`.
  2. In `build_sampling()`, return early before `backend_reset` when `ubatch.data != nullptr && n_rows == 0` (so intermediate prefill chunks with 0 output tokens never touch active samplers).
  3. In `src/llama-context.cpp`, invalidate sibling cached graphs (`free_sched=false`, keeping VRAM allocations intact) whenever a freshly built graph has `!gparams.samplers.empty() && gparams.n_outputs > 0`.
- **Verification**: `4/4` concurrent `temp=0.6` `T=2+CD` thinking requests passed immediately, followed by the full 90-problem 2-slot concurrent `16K` paired run (`3,488 s`, `0` errors, `0` guard trips). Patch `0052` is already committed on the build host's `qwen4-opt14` branch (`f79b2ba13`), exported to `patches/0052-*.patch`, and staged into `builds/qwen4-opt14-rc1/`.

### B. Empirical Step 1 Evaluation: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_S`, 3.50 bpw)
Artifact directory: `runs/phase15_prep/gsq_rco_iq3_s/`  
Model file (separate directory, SHA-256 verified `8f6eca998b30c253110c9916abcdc6d3ce659e771036feed1d918c92e92beb6e`, `16,613,949,728` bytes = `15.473 GiB`): `$HOME/Models/qwen4-35b-a3b/gsq-rco-iq3-s/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, paired with existing `engram-Q8_0` (`20.27 GiB`) + `loop_qwen4_35b_t2.gguf`.

| Metric (All Measured on `qwen4-opt14-rc1` + Patch `0052`, Same `engram-Q8_0`) | `UD-Q4_K_XL` (Certified Default) | **`GSQ-RCO IQ3_S` (Out-of-Box, No `IQ3_S` Kernels Yet)** | Delta / Takeaway |
|---|---:|---:|---|
| **Active VRAM / Free VRAM (`2×64K`, `dynamic_t2cd`)** | `27,614` / `5,010 MiB` | **`19,163` / `13,461 MiB` (`13.15 GiB` free!)** | **`+8.25 GiB` more free VRAM** |
| **Gate 1 20s D3cold Cold RAM / Swap / Wakeup** | `7,479 MiB` / `0.0 MiB` / `1.6–2.4 s` | **`15,392 MiB` (`15.03 GiB`) / `0.0 MiB` / `1.189 s`** | **`2.06×` cold RAM, faster wake** |
| **Warm `llama-bench` `tg128` (`d=0` / `d=8192`)** | `113.82` / `107.0 tok/s` | **`119.79` (`+5.2%`) / `113.77 tok/s` (`+6.3%`)** | **Already faster decode!** |
| **Warm `llama-bench` `p2048` / `p8192` (`d=0`)** | `5,259.8` / `4,991.5 tok/s` | `3,937.9` (`-25.1%`) / `3,847.1 tok/s` (`-22.9%`) | **Missing `IQ3_S` WMMA `0036`/`0047`** |
| **`qualify10` (`dynamic_t2cd`, `2×64K`)** | `10/10` (`138.14` mean / `135.37` agg) | **`10/10` (`141.09` mean `+2.1%` / `137.68` agg `+1.7%`)** | **Faster live decode, `67.8%` `Q4_K` MTP** |
| **Paired `16K` `n=90` Overall (`t2_w0.20`, exact seeds)** | **`64/90` (`71.11%`)** (`25` trunc) | `61/90` (`67.78%`) (`24` trunc, `88.4 tok/s`) | `-3.33 pp` (`+6/-9`, `p=0.607`) |
| **Paired `16K` AIME 2025 (`n=30`)** | **`28/30` (`93.33%`)** | `24/30` (`80.00%`) (`6` trunc) | `UD-Q4` wins `4–0` (`p=0.125`) |
| **Paired `16K` LCB v6 Overall (`n=60`)** | `36/60` (`60.00%`) (`20` trunc) | **`37/60` (`61.67%`)** (`18` trunc) | **`IQ3_S` wins `+1.67 pp` (`+6/-5`)** |
| **Paired `16K` LCB Easy / Medium / Hard (`20` each)** | `19/20` / `11/20` / **`6/20`** | **`20/20` (`100%`) / `14/20` (`70%`, `+15 pp`)** / `3/20` (`13` trunc) | **IQ3_S wins Easy+Med `34/40` vs `30/40`; `UD-Q4` wins Hard `3–0`** |

**Exact Vulkan Prefill Profile on `GSQ-RCO IQ3_S` (`vkperf_iq3_s.log`, `n=1024`, Total `194.015 ms`)**:
- `MUL_MAT_ID iq3_s m=512 n=8 k=2048` (52 calls, unfused `gate` + `up`): **`28.741 ms` (`14.8%`, `31.1 TFLOPS`)** + `GLU` (`2.921 ms`)
- `MUL_MAT_ID iq3_s m=2048 n=8 k=512` (36 calls, `down_exps`): **`20.967 ms` (`10.8%`, `29.5 TFLOPS`)**
- `MUL_MAT_ID iq3_xxs m=512 n=8 k=2048` (14 calls): **`7.292 ms` (`3.8%`, `33.0 TFLOPS`)**
- **Total unfused `IQ3_S`/`IQ3_XXS` MoE prefill = `57.0 ms/chunk` (`29.4%` of total prefill!)** running at `~30 TFLOPS` vs `65+ TFLOPS` with our `Q4_K`/`Q5_K` Patches `0036`/`0047`. Meanwhile `hc_*` (`160× Q8_0`), `shexp` (`120× Q8_0`), `output.weight` (`Q6_K`), and `mtp_blk40` (`17× Q4_K`) **already hit 100% of our fused RDNA 4 kernels** (and `MUL_MAT_ID_MUL` already fired on `iq3_s` decode!).

**Strategic Conclusion from Step 1**:
- **Primary Default (`2×64K`)**: **Retain `UD-Q4_K_XL`** (`qwen4_opt15_dynamic_t2cd`) — undefeated on precision-sensitive AIME25 (`28/30`) and LCB Hard (`6/20`).
- **High-Capacity / High-Concurrency Tier**: **Promote `GSQ-RCO IQ3_S` after Track `15C` kernels** (`qwen4_opt15_iq3s_4x64k` and/or `qwen4_opt15_iq3s_2x128k`) — its `+8.25 GiB` freed VRAM and `15.0 GiB` D3cold cold RAM make **`4×64K` (Best-of-4 TTS / 4 concurrent Hermes agents)** and **`2×128K` (256K total context + resident GPU Vision)** cleanly possible on a single 32 GiB R9700 with `0.0 MiB` swap!

---

## 2. Phase 15 Targets & Promotion Gates

| Metric | Phase 14 `qwen4-opt14-rc1` (`f79b2ba13`) | **Phase 15 Target (`qwen4-opt15-rc1`)** |
|---|---|---|
| **Paired `16K` `n=90` (`UD-Q4_K_XL` `t2_w0.20`)** | `64/90` (`71.11%`: AIME `28/30`, LCB `36/60`, `25` trunc) | **`>= 68/90` (`>= 75.5%`)**, LCB `>= 40/60`, AIME `>= 27/30`, trunc `<= 5` (`15A`) |
| **Code-Edit Speculative Decode (`bench_code_edit_spec.py`)** | `357.15 tok/s` mean (`+86.14%`, `max_draft=6`, `5/5` bit-exact) | **`>= 450 tok/s` mean (`>= +135%`, `max_draft=8..12`, `5/5` bit-exact)** + `0.0%` regression on `qualify10`/`phase6_suite`/`hermes` (`15B`) |
| **`GSQ-RCO IQ3_S` Prefill (`p2048` / `p8192` `d=0`)** | `3,937.9` / `3,847.1 tok/s` (out-of-box) | **`>= 4,900` (`+24%`) / `>= 4,750 tok/s` (`+23%`)** (`15C`) |
| **`GSQ-RCO IQ3_S` Decode (`tg128` `d=0` / `qualify10` mean)** | `119.79` / `141.09 tok/s` | **`>= 126` / `>= 148 tok/s`** (`15C`) |
| **High-Concurrency / Ultra-Long Tier (`15C`/`15D`)** | `2×64K` (`UD-Q4_K_XL`) | Certified **`4×64K`** (Best-of-4 TTS) & **`2×128K`** on `IQ3_S`, plus **`4×32K`** on `UD-Q4_K_XL`, all `0.0 MiB` swap D3cold |
| **Hermes Parallel TTS (`LCB v6` Med+Hard `n=40`)** | `18/40` (`45.0%`, `+10.0 pp`, Slot-2 Bo2) | **`>= 20/40` (`>= 50.0%`, Bo4 or Bo2+budget)** + live Hermes TTS tool/wrapper (`15D`) |
| **Gate 1 Uninterrupted 20s D3cold** | `5,010 MiB` free VRAM (`UD-Q4`), `0.0 MiB` swap | **`0.0 MiB` active swap**, `mmproj_unloaded: true` (or resident GPU on `IQ3_S`), clean wakeup |
| **Gate 2 Parity** | `25,721 / 25,721` Vulkan1 + bit-exact `t2`/`t3` | **`100%` `test-backend-ops -b Vulkan1` (`rc=0`)** including all `IQ3_S`/`IQ3_XXS` `MUL_MAT_ID` + bit-exact `t2`/`t3` + concurrent `temp=0.6` stress |
| **Gate 4 60-Min Guarded Soak** | `1,040/1,040` (`122.43→122.38`, `-0.04%`, `0.0` swap) | `100%` pass, `0` errors/trips, `0.0 MiB` swap, flat GTT, `< 1%` drift |

---

## 3. Ordered Track Specifications

### Track 1 (`15A`) — De-Confounded Thinking-Budget Rescue & Phase-Split Temperature (Run First)
**Goal**: Eliminate the `20/60` LCB v6 truncation failures and test whether phase-split temperature (`think 0.9 / answer 0.6` vs `0.6 / 0.6`) has real, unconfounded benefit.

1. **15A-1 — Verify & Wire Native `--reasoning-budget`**:
   - Confirm how `--reasoning-budget N` and `--reasoning-budget-message` interact with `--spec-type draft-mtp --spec-draft-n-max 2 --spec-mtp-lookup-min 12 --backend-sampling` (note: reasoning-budget logit forcing uses a sampler/grammar hook; verify it preserves MTP throughput and does not fall back to slow CPU sampling during `<think>`!).
   - If per-request `reasoning_budget` is not already exposed in `tools/server/server-task.cpp` JSON parsing, wire optional per-request `reasoning_budget` and `reasoning_budget_message` cleanly so clients/benchmarks can set it per request without restarting the server.
2. **15A-2 — Strictly De-Confounded Paired `n=90` (`16K` Cap) Ablation**:
   - Extend `scripts/bench_lcb_aime_paired.py` to support `--reasoning-budget <N>` and optional two-phase or native `--think-temp / --answer-temp`.
   - Run on `UD-Q4_K_XL` (`t2_w0.20`, exact same seeds as Phase 14B-1):
     - **Arm A (Control — already measured)**: `temp=0.6`, unrestricted (`64/90`: AIME `28/30`, LCB `36/60`, `25` trunc)
     - **Arm B (Pure Budget Rescue)**: `temp=0.6`, `reasoning_budget=12288` (reserving `4,096` tokens for final code/answer) with `--reasoning-budget-message "\nI need to wrap up my reasoning now and output the final complete solution.\n"`
     - **Arm C (Split Temp + Same Budget)**: `think_temp=0.9`, `answer_temp=0.6`, exact same `reasoning_budget=12288` (plus optionally `think_temp=0.8 / answer_temp=0.4` if Arm C shows clear signal)
   - Also run Arm B on the `20` truncated LCB problems of `GSQ-RCO IQ3_S` (`13` LCB Hard + `5` LCB Medium!) to see how much of `IQ3_S`'s `3/20` Hard score was pure truncation vs quant loss.
3. **15A-3 (Conditional Native Phase-Split Temp)**:
   - Promote native single-pass `--temp-thinking` / per-request `thinking_temperature` (switching temperature inside `server-context.cpp` / `common_sampler` when `</think>` token `248069` is emitted, reusing Patch `0044`'s thinking-state tracker + Patch `0039`'s `fused_prob_sampler.comp`) **ONLY IF** Arm C beats Arm B by `>= +2.0 pp` on `n=90` (or cuts mean wall time `>= 15%` at equal-or-better accuracy).
   - **Promotion Gate for Default `--reasoning-budget`**: Promote as default in `qwen4_opt15_dynamic_t2cd` **ONLY IF** AIME 2025 stays `>= 27/30` AND LCB v6 improves `>= +4 pp` (`>= 40/60`) with `<= 1%` decode speed overhead; otherwise keep it opt-in / per-request.

---

### Track 2 (`15B`) — Scaling Patch `0051` Prompt-Lookup (`max_draft=8..12`) + Multi-Turn Corpus Lookup (Run Second)
**Goal**: Push code-editing/refactoring throughput past `450 tok/s` while keeping **100% SHA-256 bit-exact output** and **0.0% overhead** on non-matching workloads.

1. **15B-1 — Configurable `--spec-mtp-lookup-max <N>` Sweep (`6, 8, 10, 12`)**:
   - In `common/common.h`, `common/arg.cpp`, `common/speculative.cpp`, parameterize `max_draft` (currently hardcoded `6`) via `--spec-mtp-lookup-max <N>` (default `10` or `12`), scaling `need_n_rs_seq()` and `common_speculative_n_max()` accordingly.
   - Verify VRAM delta (`< 12 MiB` for `N=12` under Qwen4 `rs_replay`), and check `small_graph_cache` / `ubatch.n_tokens <= 8` threshold in `src/llama-context.cpp`!
     - **CRITICAL DETAIL**: Notice `src/llama-context.cpp` line 1887 currently caps `use_small_cache` at `ubatch.n_tokens <= 8`! If `max_draft > 7`, verify-batch size is `max_draft + 1 = 9..13`, which would miss `small_graph_cache` and trigger per-step graph rebuilds unless we raise the `use_small_cache` cap from `8` to `16` (and verify VRAM stays within `< 50 MiB`!).
   - Benchmark `N ∈ {6, 8, 10, 12}` on `scripts/bench_code_edit_spec.py` (verifying **5/5 SHA-256 bit-exact parity** at `temp=0`), `qualify10`, `phase6_suite` (`sustained_json`), and `hermes_mixed_depth`.
2. **15B-2 — Prior-Turn / Tool-Output Indexing (Zero Self-Match Regressions)**:
   - Extend `mtp_lookup_index` in `common/speculative.cpp` so incremental prompt appends across multi-turn Hermes conversations (e.g., prior assistant code blocks + tool outputs now in the prompt history) are indexed cleanly via `append_prompt_tokens()`, while continuing to **exclude tokens generated during the current active turn** (preserving `sustained_json` at `>= 188 tok/s`).
   - Add a multi-turn iterative refactor scenario to `scripts/bench_code_edit_spec.py` to verify the multi-turn speedup (`>= +70%` and 100% bit-exact).

---

### Track 3 (`15C`) — RDNA 4 `IQ3_S` Fused MoE Kernels & High-Capacity `GSQ-RCO IQ3_S` Tier (Run Third)
**Goal**: Close the `-23%..-25%` prefill gap (`57.0 ms/chunk` unfused `iq3_s`/`iq3_xxs` MoE) and accelerate `IQ3_S` decode further, unlocking certified **`4×64K`** and **`2×128K`** profiles on a single 32 GiB R9700.

1. **15C-1 — RDNA 4 `IQ3_S` (and `IQ3_XXS`) Prefill `KHR_coopmat` WMMA + `gate+up+SwiGLU` Fusion**:
   - Inspect why `MUL_MAT_ID iq3_s` ran at only `29.5–31.1 TFLOPS` (`57.0 ms/chunk`) in `vkperf_iq3_s.log`:
     - Check whether `ggml-vulkan.cpp` routed `iq3_s` into our `128×64 Wave64` RDNA 4 WMMA `mul_mm_id` tile (`0036`) or fell back to scalar/Wave32/small-tile `mul_mm`, and check `dequant_funcs.glsl` LUT layout for `IQ3_S` (`iq3s_grid` 512-entry table in LDS/UBO).
     - Extend `mul_mm_id_glu_cm1.comp` (`0047`) and `ggml-vulkan.cpp` (`0036`) to support `GGML_TYPE_IQ3_S` (covering `54/80` gate/up and `37/40` down MoE tensors = **76% of all MoE layers!**), plus `GGML_TYPE_IQ3_XXS` if clean (`+16` tensors = **89% coverage**).
     - Verify `100%` `test-backend-ops -b Vulkan1 -o MUL_MAT_ID` + standalone CPU-vs-Vulkan1 `IQ3_S` GLU parity (`NMSE < 1e-4`).
2. **15C-2 — Wave32 Grouped `IQ3_S` `MUL_MAT_ID_GLU` Decode (`0007`/`0010`)**:
   - Add `IQ3_S` support to `mul_mat_vec_id_grouped_qk_q8_1.comp` (`0007`/`0010`, fusing `gate+up+SwiGLU` on `54/80` MoE layers for `n ∈ [1..8]`, especially impactful under `D=2` MTP `n=3` and batched `B=4` decode `n=12`!).
   - Also audit `B=3..4` concurrent decode (`n_ubatch = 6..12`) shader dispatch thresholds (`q8_0_matvec_dp4a`, `mul_mat_vec_id_grouped`, `Q8_0_HC_PRE_GATED`) so 4-slot concurrent generation scales efficiently instead of falling back to slow ungrouped paths.
3. **15C-3 — High-Capacity `GSQ-RCO IQ3_S` Profiles (`4×64K` & `2×128K` + Resident GPU Vision)**:
   - Measure Gate 1 uninterrupted 20s D3cold, `qualify10`, `qualify12`, `phase6_suite` (`32K`, `49K`, `dual_32k`, and `ctx_96k` on `2×128K`), and 4-slot concurrent aggregate throughput for:
     - **`qwen4_opt15_iq3s_4x64k`**: `--ctx-size 262144 --parallel 4` (256K total KV = `4×64K`, `loop_t2`, `mmproj-BF16` GPU-resident or lazy `60s`), strictly requiring `>= 2,500 MiB` free VRAM and **`0.0 MiB` active swap** during 20s D3cold!
     - **`qwen4_opt15_iq3s_2x128k`**: `--ctx-size 262144 --parallel 2` (`2×128K` ultra-long context per slot, verifying Patch `0041` KV split keeps GTT `<= 160 MiB` and `0.0 MiB` swap!).
   - **Keep ONLY if** `15C` passes `100%` `test-backend-ops` parity, lifts `IQ3_S` `p2048`/`p8192` to `>= 4,750–4,900 tok/s`, improves `IQ3_S` live decode (`qualify10 >= 148 tok/s`), and passes Gate 1 zero-swap D3cold!

---

### Track 4 (`15D`) — Productionizing Parallel Slot-2 / Slot-4 TTS & Adaptive Depth Routing in Hermes (Run Fourth)
**Goal**: Capture Phase 14B-3's `+10.0 pp` (and potential Best-of-4 `+15 pp`) test-time scaling gains in real coding & math workflows.

1. **15D-1 — Best-of-4 TTS Benchmark (`LCB v6` Med+Hard `n=40`)**:
   - Extend `scripts/bench_tts_best_of_2.py` to arbitrary `--k 2|4` (Best-of-4 across `--parallel 4`).
   - Run paired Best-of-2 vs Best-of-4 on:
     - `UD-Q4_K_XL` at `4×32K` (`--ctx-size 131072 --parallel 4`, zero extra KV VRAM!)
     - `GSQ-RCO IQ3_S` at `4×64K` (`--ctx-size 262144 --parallel 4`, with `15A` thinking budget if promoted!)
   - Compare pass@1, oracle capture, and total wall time (expecting Best-of-4 to add only `~25–35%` wall time over `1×` thanks to 4-way weight-read amortization!).
2. **15D-2 — Reusable Hermes TTS Helper & Adaptive Escalation**:
   - Ship a clean, self-contained CLI/library tool (`scripts/hermes_tts_solve.py`) supporting parallel Best-of-K coding with sandboxed test verification AND Best-of-K math majority voting against `http://127.0.0.1:8080/v1`, plus optional escalation (`T=1` fast first pass → `T=2+CD` Slot-2 retry on test failure).

---

### Track 5 (`15E`) — Clean Release `qwen4-opt15-rc1`, Full 4-Gate Certification, Publish & Cutover (Run Last)
1. Clean Release build `build-opt15-rc1` (`-DGGML_CCACHE=OFF`, portable AVX2, Vulkan SDK `1.4.363+`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`).
2. Stage binaries + `SHA256SUMS` to `builds/qwen4-opt15-rc1/` and `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt15-rc1/`.
3. Full 4-gate certification on primary **`qwen4_opt15_dynamic_t2cd`** (`UD-Q4_K_XL` `2×64K`):
   - **Gate 1**: Uninterrupted 20s D3cold + `60s` lazy Vision unload & wakeup (`0.0 MiB` swap).
   - **Gate 2**: Full `test-backend-ops -b Vulkan1` (`100%`, `rc=0`) + `scripts/verify_loop_math.py` (`t2`/`t3`) + concurrent `temp=0.6` 4-slot stress test.
   - **Gate 3**: ABBA vs `qwen4-opt14-rc1`, `0K..49K` scaling, `22/22` (`qualify10` + `qualify12`), `phase6_suite` (`T=1` & `dynamic_t2cd`), `5/5` consecutive `dual_32k`, `5/5` mixed-depth `hermes_cache` (`0` leaks), `quality24`, and `bench_code_edit_spec.py` (`5/5` bit-exact).
   - **Gate 4**: 60-minute guarded soak (`100%` pass, `< 1%` drift, `0.0 MiB` swap, flat GTT, `idle_recovered: true`).
4. Gate 1 + Gate 3 certification of optional **`qwen4_opt15_iq3s_4x64k`** / **`qwen4_opt15_iq3s_2x128k`** profiles (if `15C` meets promotion criteria).
5. Export unified patches `0053+` into `patches/`, register `qwen4_opt15_*` profiles in `disiri_model_ctl.py` (retaining Phases 10–14 profiles intact), update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, pass strict privacy/binary/`.log` audit, commit cleanly on `main`, and cut over `disiri-llama-server.service` + Hermes with live `/health`, `/props`, `T=1`, `T=2+CD`, concurrent `temp=0.6`, and Vision verification.

---

## 4. Hard Invariants & Proven Dead Ends (Do NOT Retry)

### Hard Invariants
1. Zero OS/driver/kernel/firmware edits; never edit existing GGUFs in place.
2. Never push to external upstream `llama.cpp` remotes (branch `qwen4-opt15` locally off `f79b2ba13` on build host; export unified `.patch` files `0053+` into `patches/`).
3. Always configure CMake with Vulkan SDK `1.4.363+`, `-DGGML_CCACHE=OFF`, portable AVX2.
4. Always stop `disiri-llama-server.service` before guarded R9700 runs (`<= 512 MiB` VRAM idle) and **ALWAYS restore/cut over `disiri-llama-server.service` and verify `/health` OK when done**.
5. Preserve `--load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50` (`0.0 MiB` active swap, D3cold safe), keep all committed repo files free of hardcoded local user paths, private hostnames/IPs, secrets, `.log` files, `.ckpt.json` files, or compiled binaries.

### Proven Dead Ends (Phases 5–14 — Do NOT Re-Attempt)
- Static/adaptive `D=3` linear MTP or confidence-gated `D=2↔3`, or 1-branch top-2 MTP tree (GDN `rs_replay` state cost).
- Short-span (`< 12`-token) or current-turn-indexed naive prompt-lookup (haystack / JSON boilerplate regressions).
- Native `Q8_0` direct unpack inside `flash_attn_sparse_union_cm1.comp` (`14A`: `dequant_transpose[Q8_0]` is only `160–240 us/layer` and head-major `f16` pays for itself across `~900K` row reads/layer).
- Global `UD-Q5_K_M` or `+1.1–2.2 GiB` selective hybrid GGUFs (`12C`, `14C`: breaks Gate 1 zero-swap D3cold on 64 GiB host for `< +0.3 pp` MTP gain).
- Micro-tuning `< 100 us/step` decode ops (`router_topk_moe` 64-WG atomics `13B-2`, `ARGMAX` `10C-2`, `engram` CPU thread overlap `9A-3`, `Q8_0_HC_DOWN_SILU` WMMA prefill `12A-2`).
- `--loop-cd-mode thinking`, EchoLock `r_t`, truncating `t3` sidecar weights to `T=2`, or simultaneous dual-sidecar `T=3` default (`14B-2`: `t3_w0.20` trailed `t2_w0.20` on both AIME25 and LCB Hard).
