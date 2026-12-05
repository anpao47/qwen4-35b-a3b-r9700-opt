# Phase 12 Handoff Package — `qwen4-opt12` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt11-rc1`** (commit `a59a65af0`, patches `0001..0040` on upstream `llama.cpp` `78ab1ed22`, repo commit `f890b3a`).  
**Target Host**: AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, Mesa RADV `Vulkan1`), Ryzen 9 9950X, `59.2 GiB` DDR5 RAM, `8.0 GiB` swap.  
**Model**: `Qwen4-35B-A3B` (`UD-Q4_K_XL` `23.02 GiB` VRAM + `engram-Q8_0` `20.27 GiB` CPU RAM + embedded `Q5_K` MTP `D=2` with `DVM3` + opt-in zero-LoRA BF16 loop sidecars `loop_qwen4_35b_t2.gguf` `22.50 MiB` / `loop_qwen4_35b_t3.gguf` `22.82 MiB`), `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`).  
**Mission**: Execute **Phase 12 (`qwen4-opt12`, Tracks 1–4)** in strict dependency order — landing pure lossless engine & memory wins first so every subsequent adaptive-depth and model-upgrade experiment runs on the fastest, GTT-clean baseline:
1. **Track 1 (`12A` — Pure Lossless Engine & Memory Foundation)**: Unlock `T=3` at full `2×64K` with `<= 256 MiB` GTT by splitting `> 2 GiB` KV buffer allocations (`12A-1`), add `KHR_coopmat` WMMA prefill `Q8_0_HC_DOWN_SILU` + `HC_POST_GATE` audit for both `T=1` and `T=2/3` (`12A-2`), and conditionally fuse the `~269–510 us/step` Wave32 `LoopBridge` shaders (`12A-3`).
2. **Track 2 (`12B` — Adaptive / Request-Aware Recurrent Depth & Thinking-Gated LoopCD)**: Highest daily-use UX ROI — ablate thinking-span-gated `LoopCD-Hidden` (`12B-1`), add zero-restart per-request dynamic `loop_depth ∈ {1, 2}` routing with depth-safe prefix-cache isolation in `llama-server` (`12B-2`), and run a gated exploratory ablation of EchoLock-style adaptive `T=2 ↔ T=3` halting (`12B-3`).
3. **Track 3 (`12C` — Model Precision & Multimodal Co-Residency on `32 GiB` VRAM)**: Independently evaluate **`UD-Q5_K_M`** (`25.16 GiB`, `+2.14 GiB` VRAM, reusing `engram-Q8_0` + loop sidecars) (`12C-1`) and **`mmproj-BF16.gguf`** (`0.90 GiB` Vision projector) co-resident with `T=2+CD` at `2×64K` (`12C-2`).
4. **Track 4 (`12D` — Clean Release `qwen4-opt12-rc1`, 4-Gate Certification, Publish & Live Cutover)**: Certify the unified winner across Gates 1–4, export patches `0041+`, register profiles in `disiri_model_ctl.py`, and optionally cut over `disiri-llama-server.service` + Hermes.

---

## 1. Certified `qwen4-opt11-rc1` Baseline & Phase 12 Targets

| Metric | `T=1` (`qwen4-opt11-rc1`, `2×64K`) | **`T=2 + LoopCD (ω=0.20)` (`2×64K`, Certified)** | `T=3` (`2×48K`, Gate 1 Certified) | **Phase 12 Target (`qwen4-opt12-rc1`)** |
|---|---:|---:|---:|---:|
| **24-Problem 8K Eval (`quality24`)** | `18/24` (`code 4/10`, `math 8/8`, `agent 6/6`) | **`22/24` (`code 8/10`, `+4/-0` paired)** | **`22/24` (`code 8/10`, solves `code_1`)** | **`>= 22/24` (`23/24` stretch via `12B-3` or `UD-Q5_K_M`)** |
| **Stock `Q5_K` MTP Acceptance (`quality24`)** | `67.32%` (`178.20 tok/s`) | **`70.46%` (`+3.14 pp`, `137.81 tok/s`, `-3.4%` tok)** | `70.31%` (`111.67 tok/s`) | **`>= 70.5%`** (`T=2+CD`) |
| **`qualify10` Mean / Peak / `qualify12` Peak MT** | `183.50` / `198.45` / `200.69 tok/s` | **`139.83` / `148.78` / `151.58 tok/s`** | — | `T=1 >= 184` / `T=2+CD >= 142` / **`>= 154` peak MT** |
| **Server `32K` Prefill / TTFT / Decode** | `3,451` / `9.455 s` / `135.1 tok/s` | **`2,505` / `13.02 s` / `101.3 tok/s`** | `17.84 s` / `89.8 tok/s` | **`T=1 <= 8.9 s`, `T=2+CD <= 12.2 s`** (`12A-2`) |
| **Server `49K` Prefill / TTFT / Decode** | `3,375` / `14.500 s` / `141.2 tok/s` | **`2,446` / `20.00 s` / `109.1 tok/s`** | — | **`T=1 <= 13.7 s`, `T=2+CD <= 18.8 s`** (`12A-2`) |
| **`dual_32k` Wall / Slot Streams** | `21.133 s` (`[137.9, 76.1]`) | **`29.06 s` (`[45.64, 106.72]`, `2/2`)** | — | `T=1 <= 20.0 s`, `T=2+CD <= 27.5 s` |
| **Official Thinking / Sustained JSON** | `174.12` (`13.28 ms`) / `192.63 tok/s` | **`133.31` (`17.53 ms`) / `143.70 tok/s`** | — | `T=2+CD >= 136` / `>= 146 tok/s`; **Dynamic `T=1` JSON `>= 192 tok/s`** |
| **Hermes Cache (Warm NT / Think / Sys-Mut / Aux)** | `63.5` / `70.3 ms` / `93.8%` / `99.8%` | **`51.8` / `72.0 ms` / `93.75%` / `99.83%`** | — | **Mixed `T=1`+`T=2` server: `>= 99%` warm hit, `0` cross-depth leak** |
| **ABBA `tg128` (`d=0` / `d=8192`)** | `114.36` / `108.56 tok/s` | — | — | `T=1 >= 114.3` / `>= 108.5 tok/s` (`0%` regression) |
| **ABBA `p2048` / `p8192` (`d=0`)** | `4,954.6` / `4,704.7 tok/s` | — | — | **`p2048 >= 5,150`, `p8192 >= 4,900 tok/s`** (`12A-2`) |
| **Gate 1 Idle D3cold (`18 s`, Free VRAM / GTT / Swap)** | `7,140` / `68` / `0.0 MiB` (`34.5 GiB` RAM) | **`4,663` / `95.3` / `0.0 MiB` (`34.3 GiB` RAM)** | `5,370` / `122.4` / `0.0 MiB` (`2×48K`) | **`T=3 @ 2×64K`: `<= 256 MiB` GTT**, `>= 8 GiB` cold RAM, `0.0 MiB` swap |
| **Gate 4 60-Min Guarded Soak** | `1,662/1,662` (`163.26`, `+0.02%`) | **`1,217/1,217` (`123.02→123.14`, `+0.10%`)** | — | `100%` pass, `0` errs, `0.0 MiB` swap, flat GTT, `< 1%` drift |

---

## 2. Empirical Evidence Driving Phase 12

### A. `T=3` Full `2×64K` GTT Spill Root Cause (`2,448 MiB > 2 GiB` Single Allocation)
- During Phase 11, running `T=3` at `--ctx-size 131072` (`2×64K`) worked cleanly in VRAM except for **`1,019 MiB` GTT spill**, whereas dropping to `--ctx-size 98304` (`2×48K`) immediately eliminated the spill (`22.8–122.4 MiB` GTT, `5,370 MiB` free VRAM).
- **Root cause**: `T=3` allocates 18 QSA KV layers (`10` physical + `8` virtual across passes 2 and 3). At `131,072` tokens (`q8_0` K/V), the single combined `llama_kv_cache` Vulkan buffer reaches **`2,448 MiB` (`> 2,048 MiB` RADV VRAM placement threshold)**, forcing Mesa RADV to place a chunk in GTT even though `> 2.5 GiB` of VRAM remains free! At `98,304` tokens, the same buffer is `1,836 MiB` (`< 2 GiB`) and stays 100% in VRAM.
- Splitting `llama_kv_cache` buffers into `<= 1.5 GiB` sub-buffers (e.g., grouping KV layers across 2 Vulkan buffer allocations when total KV size exceeds `1.5 GiB` in `src/llama-kv-cache.cpp`) unlocks full `2×64K` `T=3` with `<= 256 MiB` GTT and zero math changes.

### B. Remaining Prefill & Loop-Bridge Kernel Profile (`GGML_VK_PERF_LOGGER=1`)
1. **Prefill HC Down-Projection + Post-Gate (`~15–20 ms/chunk` on `p1024 @ d=0`)**:
   - Patch `0037` (`q8_0_hc_pre_gated_mm_cm1.comp`) fused prefill `Q8_0_HC_PRE_GATED` (`n >= 5`) via `16×16×16` `KHR_coopmat` WMMA and slashed its cost from `22.26 → 9.31 ms/chunk` (`-12.95 ms/chunk`, `-762 ms` on `32K` TTFT).
   - The symmetric tail — **`79× Q8_0_HC_DOWN_SILU` (`m=260, k=8192, n=1024`) + `80× HC_POST_GATE`** — still runs via unfused prefill GEMM/elementwise ops (`~15–20 ms/chunk`), slowing BOTH `T=1` (`9.46 s` `32K` TTFT) and `T=2+CD` (`13.02 s` `32K` TTFT, which runs `L12..27` twice).
2. **Unfused Recurrent-Depth Loop Bridges (`~269 us/step` at `T=2`, `~510 us/step` at `T=3`)**:
   - Measured on `T=2+CD` (`n=3` MTP decode): all 5 bridges (`HCWorkspaceEntry` + `4× HCCrossPassMixer`) + `LoopCD-Hidden` consume `~269 us/step` across ~30 small dispatches (`MEAN` `87.9 us`, `bf16` matvecs `86.8 us`, `RMS_NORM` `19.1 us`, elementwise `~75 us`).
   - Fusing `HCWorkspaceEntry`, `HCCrossPassMixer` (including `delta_rms_match`), and `LoopCD-Hidden` into Wave32 Vulkan shaders recovers `~180–220 us/step` at `T=2` (`+1.5–2.5 tok/s`) and `~380–420 us/step` at `T=3` (`+4–5 tok/s`) without altering `T=1`.

### C. Why Dynamic Depth (`T=1` / `T=2+CD` in One Server) Is the Highest Daily-Use Win
- Phase 11 proved `T=2 + LoopCD (ω=0.20)` doubles hard algorithmic coding accuracy on `UD-Q4_K_XL` (`4/10 → 8/10`, `+4/-0` paired wins, `22/24` overall) and lifts stock `Q5_K` MTP acceptance (`67.32% → 70.46%`), while passing 60-min soak at `123.1 tok/s` (`4,511 MiB` free VRAM, `98.2 MiB` locked GTT, `0.0 MiB` swap).
- However, `T=2` adds `~30–35%` compute latency (`183.5 → 139.8 tok/s`, `32K` TTFT `9.46 → 13.02 s`) even on trivial tool calls, JSON formatting, summaries, and 41-token auxiliary requests that do not benefit from recurrent depth.
- Because `qwen4-opt11-rc1` already shares 100% of physical backbone weights between `T=1` and `T=2` and keeps `4.55 GiB` free VRAM with `T=2` virtual caches pre-allocated, adding per-request `loop_depth ∈ {1, 2}` + `loop_cd_omega` (with strict depth-tagged slot affinity) lets one live `llama-server` serve fast/non-thinking requests at `~185+ tok/s` (`9 s` `32K` TTFT) and thinking/coding requests at `T=2+CD` (`22/24`, `~142+ tok/s`) with **zero restart**.

### D. `32 GiB` VRAM & `59.2 GiB` RAM Headroom for `UD-Q5_K_M` and `mmproj-BF16`
- Current `T=2+CD` (`2×64K`) uses `27.96 GiB` VRAM (`4,663 MiB` free) and `34.3 GiB` free host RAM (`9.67 GiB` free under full cold D3cold eviction at `T=1`).
- **`mmproj-BF16.gguf` (`0.90 GiB`)** fits trivially inside `T=2+CD` (`2×64K`) with `~3.6 GiB` VRAM still free.
- **`UD-Q5_K_M` (`25.16 GiB`, `+2.14 GiB` over `UD-Q4_K_XL`)** fits comfortably at `T=1` (`~4.9 GiB` free VRAM) and tightly at `T=2+CD` (`~2.4 GiB` free at `2×64K` or `~3.0 GiB` at `2×48K`), making an empirical `UD-Q5_K_M` vs `UD-Q4_K_XL` `quality24` + full cold D3cold RAM test directly actionable.

### E. Phases 5–11 Dead Ends & Critical Gotchas — Do NOT Retry / Break
- **Dead ends (never retry)**:
  - `q8_0_matvec_dp4a` for `n=1..3`, `mul_mat_vec_q8_0_f32_f32` `NR=2/4` or `Wave32`, 4-lane `q8_0_hc_down_silu_v4`, `MUL_MAT_ID_GLU NR=4/1` or dual gate+up overlap, `RMS_Q8_0_HC_DOWN_SILU`, `ROUTER_MAX_N > 1`, `AVX-512` `ggml-cpu`, CPU `engram-Q8_0` async overlap (`~25–45 us/step`), GPU-resident MTP draft-1→draft-2 chaining, `LM_HEAD`+`ARGMAX` fusion (`ARGMAX` = `32.56 us/step`).
  - Linear `D=3/4`, confidence-gated `D=2↔3`, flat suffix N-gram, GDN 1-branch tree verification, naive prompt-lookup (`min_match ∈ {6, 8}`), `--cache-ram 1024` (0× speedup over static anchor at higher GTT/RAM risk), ROCm HIP on `gfx1201`, and `mlock` on `engram-Q8_0`.
- **Critical invariants & gotchas to preserve**:
  - Keep patches `0029` (`ggml_gallocr_needs_realloc` leaf validation), `0030` (`POSIX_FADV_DONTNEED`), `0038` (Hermes static prefix anchor + `--slot-prompt-similarity 0.50`), and `0040` (zero `T=1` regression when `--loop-adapter` omitted) strictly intact.
  - `GroupedRMSNorm` in `Looped-Qwen4-35B-A3B` uses `(1.0 + weight)` (already pre-baked by `scripts/convert_loop_adapter_gguf.py`); never double-add `1.0` in fused bridge shaders!
  - `test-backend-ops -b Vulkan1` has a known upstream random-seed FP16 tolerance flake on `MUL_MAT_ADD(type_a=f16,m=2048,n=8,k=2048,mode=b+=mm)` (confirmed identical on `opt10-rc1`); always verify every touched/new op passes `100%` standalone (`-o <OP>`) in addition to the full sweep.
  - `harness/qwen4_eval.py` and `scripts/bench_phase6_suite.py` require `--extra-arg=--flag` (with `=`) and explicit MTP flags (`--spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`) to match production.

---

## 3. Ordered Execution Plan (Tracks 1–4)

### Phase 12A — Track 1: RDNA 4 Engine, `T=3` `2×64K` KV Split & Loop-Bridge Polish (Run First)
1. **12A-1 (`T=3` `2×64K` KV Buffer Split in `src/llama-kv-cache.cpp`)**:
   - Inspect `llama_kv_cache` buffer allocation when `n_layer_kv()` × `ctx_size` exceeds `1.5 GiB` (e.g., `18` QSA layers at `131,072` = `2,448 MiB`). Split KV layer allocations across multiple Vulkan backend buffers capped at `<= 1.5 GiB` per buffer (grouped cleanly by layer range so zero shader or graph logic changes).
   - **Pass/Revert Gate**: `T=3` at `--ctx-size 131072 --parallel 2` passes Gate 1 18s D3cold with `GTT <= 256 MiB`, `free VRAM >= 2,000 MiB`, `0.0 MiB` swap, `MemAvailable >= 8 GiB` under full cold D3cold, and `0%` `T=1`/`T=2` latency regression.
2. **12A-2 (Prefill `KHR_coopmat` WMMA `Q8_0_HC_DOWN_SILU` + `HC_POST_GATE` Audit)**:
   - Profile `p1024 @ d=0` with `GGML_VK_PERF_LOGGER=1` on `qwen4-opt11-rc1` (`T=1` and `T=2+CD`) to confirm exact `Q8_0_HC_DOWN_SILU` + `HC_POST_GATE` ms/chunk.
   - Implement `q8_0_hc_down_silu_mm_cm1.comp` (`16×16×16` FP16→FP32 WMMA, `n >= 5`, mirroring Patch `0037`'s `q8_0_hc_pre_gated_mm_cm1.comp`) and ablate coalesced prefill `HC_POST_GATE` (`dsv4_hc_post_v4.comp` for `n >= 5`).
   - **Pass/Revert Gate**: `100%` `test-backend-ops` parity, `>= +3%` net prefill gain on BOTH `llama-bench` (`p2048/p8192`) AND real-text server `ctx_32k`/`ctx_49k` (for both `T=1` and `T=2+CD`), and `0%` decode regression; otherwise revert.
3. **12A-3 (Conditional — Fused Wave32 `LoopBridge` Shaders)**:
   - Implement Wave32 Vulkan fusion for `HCWorkspaceEntry`, `HCCrossPassMixer` (per-stream `rms_match` + `delta_rms_match` + `bf16` low-rank projection), and `LoopCD-Hidden` (`norm_a` / `norm_b` / `tanh` blend).
   - **Pass/Revert Gate**: `<= 1e-4` max numerical diff vs `scripts/verify_loop_math.py`, `100%` Vulkan1 op parity, `>= 150 us/step` measured decode savings at `T=2` (`>= 300 us/step` at `T=3`), and `0%` `T=1` regression; otherwise revert.

### Phase 12B — Track 2: Adaptive / Request-Aware Recurrent Depth & Thinking-Gated LoopCD (Run Second)
1. **12B-1 (Thinking-Token-Gated `LoopCD-Hidden` Ablation)**:
   - Add opt-in `--loop-cd-mode always|thinking` (default `always` for backward compatibility). When `thinking`, track `<think>`/`</think>` state per slot/sequence so `ω` applies inside reasoning spans and drops to `0.0` during final answer/code/JSON emission.
   - **Pass/Revert Gate**: Benchmark on `scripts/bench_loop_quality24.py` + `phase6_suite` (`sustained_json`, `official_thinking`) + `qualify10`. Promote to default ONLY if `quality24 >= 22/24` (`code >= 8/10`) AND strictly improves or matches `sustained_json` tok/s, MTP acceptance, and `qualify10` with zero regressions.
2. **12B-2 (Per-Request Dynamic `loop_depth ∈ {1, 2}` & `loop_cd_omega` in `llama-server`)**:
   - Pre-allocate virtual caches up to `--loop-depth 2` (at `2×64K`), and allow per-request JSON overrides (`loop_depth`: `1` or `2`, `loop_cd_omega`: `0.0..0.5`, plus optional server flag `--loop-auto-thinking` that routes non-thinking / short auxiliary requests to `T=1` and `enable_thinking=true` requests to `T=2+CD`).
   - **CRITICAL SLOT-ISOLATION INVARIANT**: Tag each `server_slot` with its active cached `loop_depth` (and `loop_cd_omega` if affecting cached hidden states — note `LoopCD-Hidden` only applies post-loop after `L40` so it does NOT alter `L0..40` KV/GDN caches, whereas `loop_depth=1` vs `loop_depth=2` DOES alter `L28..40` and virtual `L41..56` caches!). Slot matching MUST require `slot.cached_loop_depth == req.loop_depth` to reuse prefix cache, or else fall back to another slot / clean re-prefill — NEVER mix `T=1` and `T=2` prefixes in one slot!
   - Verify `llama_context` small-graph cache (`SMALL_GRAPH_CACHE_MAX`, Patch `0028`) keys on `(n_tokens, loop_depth)` so `T=1 ↔ T=2` switching triggers zero graph reallocation thrashing.
   - **Pass/Revert Gate**: Extend `scripts/bench_hermes_cache.py` with a mixed-depth scenario (`11K` `T=2+CD` Hermes session + `41-tok` `T=1` aux request + `T=1` fast JSON request) proving `>= 99%` warm cache retention on the `T=2+CD` session, `0` cross-depth corruption, `T=1` requests at `~183+ tok/s`, and `T=2+CD` requests at `~140+ tok/s` (`22/24` on `quality24`) from a single server instance!
3. **12B-3 (Exploratory Ablation — EchoLock Adaptive `T=2 ↔ T=3` Halting)**:
   - Measure per-token relative innovation `r_t = ||m_1 - m_0|| / (||m_1|| + ε)` on `quality24` (especially `code_1_min_window_subseq`, which `T=3` solved and `T=2+CD` missed).
   - **State-Consistency Guard**: Because pass 3 maintains virtual GDN/KV caches (`L57..72`), skipping pass 3 mid-sequence desynchronizes pass-3 recurrent state unless handled cleanly (e.g., request/turn-level escalation, or testing whether stateless pass-3 / synced-state EchoLock preserves coherence + MTP `rs_replay` rollback).
   - **Pass/Revert Gate**: Keep ONLY if it beats `T=2+CD` on `quality24` (`>= 23/24` or `code >= 9/10`), maintains `MTP acceptance >= 69%`, keeps decode within `<= 10%` of `T=2+CD` (`>= 126 tok/s`), and passes Gate 1 D3cold + zero MTP state bugs; otherwise document the findings cleanly and revert.

### Phase 12C — Track 3: Model Precision (`UD-Q5_K_M`) & Vision (`mmproj-BF16`) Upgrades (Run Third)
1. **12C-1 (`UD-Q5_K_M` `25.16 GiB` Backbone A/B Evaluation)**:
   - Acquire/verify `Qwen4-35B-A3B-UD-Q5_K_M.gguf` in `$MODELS_DIR/qwen4-35b-a3b/`, reusing the exact same `engram-Q8_0` (`20.27 GiB`) and `loop_qwen4_35b_t{2,3}.gguf`.
   - Run Gate 1 D3cold check (`T=1` `2×64K`, `T=2+CD` `2×64K` and `2×48K` — verifying `GTT <= 256 MiB`, `MemAvailable >= 8 GiB` under full cold eviction, `0.0 MiB` swap).
   - Run `scripts/bench_loop_quality24.py` (`T=1` and `T=2+CD`) + `qualify10` + `phase6_suite` (`ctx_32k`, `official_thinking`).
   - **Pass/Revert Gate**: Register optional profile `qwen4_opt12_q5km_t2cd` (and/or `qwen4_opt12_q5km_t1`) in `disiri_model_ctl.py` ONLY if Gate 1 passes with `0.0 MiB` swap and `UD-Q5_K_M` shows measurable accuracy gain (`>= +1` on `quality24` or hard coding win) while staying `>= 115 tok/s` at `T=2+CD`.
2. **12C-2 (Multimodal Vision `mmproj-BF16.gguf` `0.90 GiB` Co-Residency)**:
   - Verify/fetch `mmproj-BF16.gguf` in `$MODELS_DIR/qwen4-35b-a3b/` and launch `UD-Q4_K_XL` + `engram-Q8_0` + `T=2+CD` (`2×64K`) with `--mmproj`.
   - Verify Gate 1 18s D3cold (`free VRAM >= 3.0 GiB`, `GTT <= 150 MiB`, `MemAvailable >= 8 GiB` cold, `0.0 MiB` swap), run a multimodal image-understanding smoke suite (architecture diagram / code screenshot / chart OCR), and verify `0%` text-only `qualify10` / `bench_hermes_cache` regression.
   - **Pass/Revert Gate**: If zero text regression and clean Gate 1, add `mmproj` support to a certified profile (`qwen4_opt12_vision_t2cd` or directly into the unified dynamic profile).

### Phase 12D — Track 4: Clean Release Build (`qwen4-opt12-rc1`), 4-Gate Certification, Publish & Cutover (Run Last)
1. Clean Release build `qwen4-opt12-rc1` (`-DGGML_CCACHE=OFF`, portable AVX2, Vulkan SDK `1.4.363+`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`), staged to `builds/qwen4-opt12-rc1/` and `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt12-rc1/` with `SHA256SUMS`.
2. Pass all **4 Promotion Gates** on the promoted production configuration (covering `T=1`, `T=2+CD`, dynamic `12B-2` if landed, and `T=3` `2×64K` if `12A-1` landed):
   - **Gate 1**: 18s idle D3cold wakeup (`>= 8 GiB` cold host RAM headroom, `0.0 MiB` swap, `<= 256 MiB` GTT, `idle_recovered: true`).
   - **Gate 2**: Full Vulkan1 `test-backend-ops -b Vulkan1` (`100%` on all touched/new ops + full sweep) and `scripts/verify_loop_math.py` (`<= 1e-4`).
   - **Gate 3**: Counterbalanced ABBA (`T=1` vs `qwen4-opt11-rc1` & `stock`), `0K..49K` scaling, `22/22` holdout + `3/3` smokes, `bench_phase6_suite.py --measure-attribution`, `bench_hermes_cache.py` (incl. mixed-depth isolation), and `bench_loop_quality24.py` (`>= 22/24`, `code >= 8/10`).
   - **Gate 4**: 60-minute guarded soak (`100%` pass, `0` HTTP errs, `0` guard trips, `0.0 MiB` swap, flat GTT, `< 1%` Q1→Q4 drift).
3. Export `0041+` patches into `patches/`, update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, register `qwen4_opt12_*` profiles in `disiri_model_ctl.py` (retaining `qwen4_opt11_*`, `qwen4_opt10_engram_q8`, `qwen4_opt9_engram_q8`..`qwen4_udq4_engram_q8` & `inkling_opt6_dspark`), pass strict privacy/binary/`.log` audit, commit cleanly on `main`, and cut over `disiri-llama-server.service` + Hermes if certified winner.
