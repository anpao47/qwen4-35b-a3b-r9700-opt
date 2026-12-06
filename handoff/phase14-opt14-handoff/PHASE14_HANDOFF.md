# Phase 14 Handoff Package — `qwen4-opt14` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt13-rc1`** (commit `bc8344bfb`, patches `0001..0050` on upstream `llama.cpp` `78ab1ed22`, repo commit `b9bf807`).  
**Target Host**: AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, Mesa RADV `Vulkan1`), Ryzen 9 9950X (`Vulkan0` RDNA 2 iGPU UMA), `59.2 GiB` DDR5 RAM, `8.0 GiB` swap.  
**Live Production Profile (`qwen4_opt13_dynamic_t2cd`)**: `Qwen4-35B-A3B` (`UD-Q4_K_XL` `23.02 GiB` VRAM + `engram-Q8_0` `20.27 GiB` CPU RAM + embedded `Q5_K` MTP `D=2` with `DVM3` + `loop_qwen4_35b_t2.gguf` `22.50 MiB` with `--loop-cd-omega 0.20 --loop-auto-thinking` + always-on zero-VRAM lazy CPU Vision `--mmproj mmproj-BF16.gguf --no-mmproj-offload --mmproj-idle-unload 10`), `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`).

**Mission**: After 13 phases, single-token / `D=2` decode is `~85–90%` GDDR6 bandwidth-saturated (`13B-2` confirmed remaining decode micro-kernels are `< 0.2%` slivers). Phase 14 (`qwen4-opt14`, Tracks 1–5) shifts focus to the **four highest-ROI remaining levers** in strict dependency order:
1. **Track 1 (`14A` — Native `Q8_0` Block-Union Sparse FlashAttention Prefill)**: Eliminate the remaining `O(KV)` `use_dequant_kv` (`dequant_transpose`) pass on QSA prefill by reading `Q8_0` KV rows directly on the fly for only the `~4–6%` unique rows active in each `G=8` block union — cutting `32K–64K` QSA KV bandwidth `10–20×`, freeing `~134 MiB` `prealloc_x`, and removing the `N >= 64` fallback (`0050`).
2. **Track 2 (`14B` — Untruncated `16K` Paired Sweep, `ω` Tuning, Simultaneous `T=1/2/3` Routing & Slot-2 Test-Time Scaling)**: Remove the `6,144`-token truncation wall that clipped **36/90 (40%)** of problems in `13C-2`, sweep `ω ∈ {0.15, 0.20, 0.25, 0.30}` and `T=3` at `max_tokens=16384` on `scripts/bench_lcb_aime_paired.py`, add simultaneous dual-sidecar `T=1/2/3` per-request routing (`+22.8 MiB` VRAM, zero restarts) if `T=3` earns a paired win, and benchmark Slot-2 best-of-2 / unit-test-verified retry on hard coding.
3. **Track 3 (`14C` — Targeted Weight Precision Within Unused `4.5–5.0 GiB` VRAM)**: Evaluate a strictly bounded (`<= +1.8–2.2 GiB` vs `UD-Q4_K_XL`) selective mixed-precision candidate GGUF upgrading only the highest-sensitivity tensors — embedded MTP head (`Q5_K → Q8_0`), QSA/GDN projections, and `L12..27` looped core — strictly gated on Gate 1 uninterrupted 20s D3cold (`0.0 MiB` active swap) and paired `n=90` + MTP acceptance gains.
4. **Track 4 (`14D` — Strict Long-Span Prompt-Lookup + MTP Hybrid for Agentic Code Editing)**: Add a zero-overhead (`min_match >= 12` tokens) exact-span prompt-lookup fast path in front of `draft-mtp` that bypasses `ctx_dft` during code edits, diff rewrites, and tool-output quoting (`4–6 tok/step`, `250–400 tok/s`) while remaining `100%` bit-identical (`0.0%` overhead) on freeform/math/thinking spans.
5. **Track 5 (`14E` — Clean Release `qwen4-opt14-rc1`, 4-Gate Certification, Publish & Cutover)**: Certify the winning stack across Gates 1–4, export patches `0051+`, register `qwen4_opt14_*` profiles in `disiri_model_ctl.py` (retaining Phases 10–13 for rollback), commit cleanly on `main`, and cut over `disiri-llama-server.service` + Hermes.

---

## 1. Certified `qwen4-opt13-rc1` Baseline & Phase 14 Targets

| Metric | Phase 13 `qwen4-opt13-rc1` (`bc8344bfb`, Live Default) | **Phase 14 Target (`qwen4-opt14-rc1`)** |
|---|---:|---:|
| **ABBA `p2048` / `p8192` (`d=0`)** | `5,284.1` / `4,997.4 tok/s` | `>= 5,300` / `>= 5,020 tok/s` (`0%` regression) |
| **Warm `pp1024` (`d=32K` / `d=49K`)** | `4,240.6` / `4,046.4 tok/s` | **`>= 4,600` (`+8.5%`) / `>= 4,500 tok/s` (`+11%`)** (`14A`) |
| **Server `32K` / `49K` TTFT (`T=1` & `dynamic_t2cd`)** | `8.476 s` (`8.516 s`) / `12.814 s` | **`<= 7.6 s` / `<= 11.2 s`** (`14A`) |
| **Server `dual_32k` Wall (`2/2` PASS)** | `19.402 s` (`19.466 s`) | **`<= 17.5 s` (`5/5` consecutive PASS)** (`14A`) |
| **Paired `n=90` (`AIME25 30` + `LCB v6 60`)** | `53/90` (`58.89%` at `6K` cap; `36/90` truncated!) | **Untruncated `16K` baseline + `>= +5 pp` via optimal `ω` / `T=3` / Slot-2 TTS / `14C` precision** (`14B`, `14C`) |
| **Dynamic Depth Routing (Zero Restart)** | `T=1` + `T=2+CD` (`--loop-auto-thinking`) | **`T=1` / `T=2+CD` / `T=3` simultaneous dual-sidecar** (if `14B-1` shows `T=3` lift) |
| **Code-Edit / Refactoring Decode (`14D`)** | `~135–190 tok/s` (`2.4–2.5 tok/step`) | **`>= 250 tok/s` (`>= +35%`) on edit spans, `0.0%` regression on freeform/JSON/thinking** |
| **Always-On Lazy CPU Vision (`mmproj-BF16`)** | `0 MiB` VRAM, `3/3` (`1.09–1.12 s`), `10 s` idle unload | Keep `0 MiB` VRAM, tune `--mmproj-idle-unload 60` (fewer back-to-back reloads, still unloads cleanly before D3cold) |
| **Gate 1 Uninterrupted 20s D3cold** | `5,012 MiB` free VRAM, `95.4 MiB` GTT, `mmproj_unloaded: true` | **`>= 2,800 MiB` free VRAM (or `>= 5,000` if keeping `UD-Q4_K_XL`), `<= 150 MiB` GTT, `0.0 MiB` active swap** |
| **Gate 2 Full `test-backend-ops -b Vulkan1` + Loop Math** | `25,721 / 25,721` (`100%`) + bit-exact `t2`/`t3` | **`100%` PASS (`rc=0`) + bit-exact `t2`/`t3`** |
| **Gate 4 60-Min Guarded Soak** | `1,128/1,128` (`122.54→122.57`, `+0.02%`, `98.2` GTT, `0.0` swap) | `100%` pass, `0` errors/trips, `0.0 MiB` swap, flat GTT, `< 1%` drift |

---

## 2. Empirical Motivation & Dead-End Guardrails

### A. Why These 4 Tracks (Grounded in Phase 13 Data)
1. **Why `14A` (Native `Q8_0` Union Sparse FA) is the last big prefill win**:
   - In `qwen4-opt13-rc1`, `flash_attn_sparse_union_cm1` (`0045`) only accepts `F16` K/V (`!sparse_cm1_direct_q8`), forcing `ggml_vk_flash_attn` to run `use_dequant_kv` (`pipeline_dequant_transpose[GGML_TYPE_Q8_0]`) across **all `KV` rows** (`32,768` or `49,152` rows × `2` heads × `256` dims × `2` tensors × `10` QSA layers) into `prealloc_x` on **every** `1024`-token chunk — even though the `G=8` block union only touches `~1,200–2,000` unique rows (`~4–6%` of the cache!).
   - At `49K` context, eliminating `dequant_transpose` saves `~1.0 GB` of wasted VRAM read+write per `1024`-token chunk across 10 QSA layers (`~14–20 ms/chunk` → `~1.0–1.7 s` on `49K` TTFT!) while keeping `-ctk q8_0 -ctv q8_0` VRAM/D3cold intact and removing the `N >= 64` restriction (`0050`).
2. **Why `14B` (`16K` Budget + `ω` + `T=3` + Slot-2 TTS) is the biggest intelligence lever**:
   - `runs/phase13_opt13/13c2/paired_aime25_lcbv6.json` proved `T=2+CD (ω=0.20)` beat `T=1` by **`+8.89 pp`** (`53/90` vs `45/90`, discordant `14–6`) and beat `T=2 (ω=0)` by **`+3.33 pp`** (`53/90` vs `50/90`, discordant `10–7`), **yet `36/90` (40%) of traces hit `max_tokens=6144`** (`11/30` AIME 2025, `17/20` LCB Hard on `T=2+CD`).
   - We have not yet measured: (a) untruncated `16K` accuracy across `T=1`, `T=2+CD`, and `T=3`, (b) `ω` sensitivity (`0.15 / 0.20 / 0.25 / 0.30`), or (c) parallel Slot-2 best-of-2 / unit-test-verified retry on hard coding.
3. **Why `14C` (Targeted Selective Precision) avoids Phase 12's `UD-Q5_K_M` failure**:
   - `qwen4_opt13_dynamic_t2cd` now has **`5,012 MiB` free VRAM** (thanks to `13C-1` moving Vision to `0 MiB` VRAM). `UD-Q5_K_M` failed in Phase 12 because it added `+4.4 GiB` globally and broke 20s D3cold host RAM. A targeted `+1.5–2.2 GiB` upgrade focused solely on MTP (`Q5_K → Q8_0`), QSA/GDN projections, and the looped `L12..27` core tests whether selective precision lifts both accuracy and MTP acceptance while staying safely inside the D3cold RAM budget.
4. **Why `14D` (Long-Span `>= 12`-Token Prompt-Lookup + MTP Hybrid) avoids Phases 5–11 dead ends**:
   - Earlier `naive prompt-lookup` and `flat suffix N-gram` failed because short-span (`3–5` token) matches fired on freeform text with low acceptance (`< 50%`) and wasted verify cycles. Requiring an **exact `>= 12`-token trailing match** in prompt/tool context ensures `~0%` false triggers on freeform/math/thinking (`0.0%` regression!) while skipping `ctx_dft` completely and drafting `4–6` tokens at `> 95%` acceptance during Hermes file edits, diffs, and tool-output quoting.

### B. Dead Ends & Hard Invariants — Do NOT Retry / Break
- **Dead ends (never retry)**:
  - Phases 5–12: `D=3` linear MTP (static or adaptive `LLAMA_MTP_ADAPTIVE=1` on `T=1` or `T=2+CD`), confidence-gated `D=2↔3`, short-span (`< 12` tok) naive prompt-lookup / flat suffix N-gram, `12A-2` prefill `Q8_0_HC_DOWN_SILU` WMMA/dual-output, `HC_POST_GATE` prefill tuning, `--loop-cd-mode thinking` default, EchoLock `r_t` halting, truncating `t3` weights to `loop_depth=2`, global `UD-Q5_K_M`, `--cache-ram 1024`, ROCm HIP on `gfx1201`, `mlock` on `engram-Q8_0`, `AVX-512` `ggml-cpu`.
  - Phase 13: `13B-2` fused 64-WG atomic `router_topk_moe.comp` (`15.36 us` vs `8.46 us` unfused due to RADV device-scope atomic L2 flush overhead) and `12`-layer `MUL_MAT_ID` + `MOE_WEIGHTED_SUM` realignment (`< 0.2%` potential).
- **Hard Invariants**:
  1. Zero OS/driver/kernel/firmware edits; never modify existing GGUF files in place (any `14C` candidate GGUF must be written to a separate directory and compared against stock `UD-Q4_K_XL`). Never push to external upstream `llama.cpp` remotes (branch `qwen4-opt14` off `bc8344bfb` locally on the build host and export unified `.patch` files `0051+` into `patches/`).
  2. Always configure CMake with Vulkan SDK `1.4.363+` (`glslc` & `include`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`), `-DGGML_CCACHE=OFF`, portable AVX2.
  3. Stop `disiri-llama-server.service` before guarded R9700 runs (`<= 512 MiB` VRAM idle), and **ALWAYS restore/cut over `disiri-llama-server.service` and verify `/health` OK when done**.
  4. Keep patches `0029`, `0030`, `0038`, `0040`, `0041`, `0042`, `0043`, `0044`, `0045`–`0050` strictly intact (except cleanly superseding `0050`'s `N >= 64` guard for `Q8_0` once `14A` removes `use_dequant_kv` on QSA sparse prefill, while keeping the `GGML_ASSERT` invariant!).
  5. Preserve `--load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50` (`0.0 MiB` active swap, D3cold safe), and keep all committed repo files strictly free of hardcoded local user paths, private hostnames/IPs, secrets, `.log` files, or compiled binaries.

---

## 3. Ordered Execution Plan (`qwen4-opt14`, Tracks 1–5)

### Phase 14A — Track 1: Native `Q8_0` Block-Union Sparse FlashAttention Prefill (Run First)
1. **Audit (`GGML_VK_PERF_LOGGER=1` on `qwen4-opt13-rc1` `pp1024 @ d=32768` & `d=49152`)**:
   - Measure exact `ms/chunk` spent in `dequant_transpose[Q8_0]` (`use_dequant_kv`) vs `fa_sparse_union_from_topk` vs `fa_sparse_union_cm1` across the 10 QSA layers. Confirm exact savings headroom before coding.
2. **Implement Native `Q8_0` Cooperative Load in `flash_attn_sparse_union_cm1.comp` (and `flash_attn_sparse_cm1.comp` default-on)**:
   - Add `#if defined(FA_KV_Q8_0)` support to `flash_attn_sparse_union_cm1.comp` (matching `flash_attn_sparse_cm1.comp`'s `block_q8_0_packed16` unpacking into `kvsh` as packed `f16` `uvec2` pairs — `4` lanes per 32-element `Q8_0` block, 32 lanes = full `HSK/HSV=256` row in one coalesced wave load!).
   - In `ggml_vk_fa_sparse_cm1_eligible` (`ggml-vulkan.cpp`), enable direct `Q8_0` (`use_q8 = true` by default when `k->type == GGML_TYPE_Q8_0`, gated by `GGML_VK_FA_SPARSE_Q8_DISABLE` escape hatch), bypassing `use_dequant_kv` completely for eligible QSA sparse prefill (`N >= 32` now works cleanly for `Q8_0` too, with zero `prealloc_x` scratch!).
   - Keep the `0050` `GGML_ASSERT` proving `direct_sparse_topk_masks` can never fall through to dense FlashAttention!
3. **Verify & Pass/Revert Gate**:
   - `test-backend-ops -b Vulkan1 -o FLASH_ATTN_EXT` (`6,030/6,030` PASS) + `TOP_K_MASK` (`38/38` PASS).
   - **5/5 consecutive `dual_32k` PASS** on BOTH `T=1` and `dynamic_t2cd` (`0` corrupted tokens).
   - **Pass Gate**: `>= +7%` on `pp1024 @ d=32K` (`>= 4,550 tok/s`) and `>= +10%` on `pp1024 @ d=49K` (`>= 4,450 tok/s`), `ctx_32k <= 7.8 s` & `ctx_49k <= 11.6 s`, `0%` `d=0` or decode regression; otherwise revert cleanly.

### Phase 14B — Track 2: Untruncated `16K` Paired Sweep, `ω` Tuning, Simultaneous `T=1/2/3` Routing & Slot-2 TTS (Run Second)
1. **14B-1 (Untruncated `16K` Paired Evaluation on `scripts/bench_lcb_aime_paired.py`)**:
   - Extend `scripts/bench_lcb_aime_paired.py` to support `--max-tokens 16384`, custom `--omega`, and a `t3` arm (`loop_qwen4_35b_t3.gguf`).
   - Run paired arms on the exact same `n=90` benchmark (`AIME 2025 n=30` + stratified `LCB v6 n=60`, `temp=0.6, top_p=0.95, top_k=20`, deterministic per-problem seeds):
     - `T=1` (`16K`)
     - `T=2+CD` at `ω ∈ {0.15, 0.20, 0.25, 0.30}` (`16K`)
     - `T=3` (`ω=0.0`, and `ω=0.15` or `0.20` if `T=2+CD` shows strong `ω` benefit) (`16K`)
   - Record McNemar paired stats, truncation rates (`36/90 → ?`), mean tokens, and wall time per solved problem. Set the optimal default `--loop-cd-omega` empirically!
2. **14B-2 (Simultaneous Dual-Sidecar `T=1 / T=2+CD / T=3` Per-Request Routing — Conditional on `14B-1`)**:
   - **Condition**: Implement ONLY if `T=3` achieves a clear paired win over the best `T=2+CD` arm on AIME 2025 or LCB v6 Hard in `14B-1` (e.g., `>= +3 pp` overall or `>= +5 pp` on AIME/LCB Hard).
   - **Design**: Add `--loop-adapter-t3 <gguf>` alongside `--loop-adapter <t2.gguf>` (`+22.8 MiB` VRAM, keeping `t2` and `t3` weights cleanly isolated — never truncating `t3` to `T=2`!), allocating Patch `0041` split `T=3` KV caches when both are loaded, and routing per-request `loop_depth ∈ {1, 2, 3}` with Patch `0044` strict depth-tagged slot affinity (`0` cross-depth leaks on 3-way mixed-depth `bench_hermes_cache.py`!). Check Gate 1 20s D3cold headroom carefully; if dual-sidecar `T=3` KV pushes cold RAM below safe margin, keep `T=3` as its own opt-in profile (`qwen4_opt14_loop_t3_2x64k`) instead of forcing it into the default!
3. **14B-3 (Slot-2 Test-Time Scaling & Lazy Vision Idle-Unload Tuning)**:
   - Write `scripts/bench_tts_best_of_2.py` to measure parallel 2-slot Best-of-2 / unit-test-verified retry (using public example tests from LCB v6) on the hardest LCB medium/hard slice using `--parallel 2` — quantifying real wall-time vs accuracy gain for Hermes coding workflows.
   - Bump `--mmproj-idle-unload` default from `10 → 60` seconds (eliminating `380 ms` cold reloads across back-to-back screenshots while still unloading cleanly before 20s-post-unload D3cold).

### Phase 14C — Track 3: Targeted Weight Precision Evaluation Within Unused `4.5–5.0 GiB` VRAM (Run Third)
1. **14C-1 (Selective Mixed-Precision Candidate GGUF — Strictly `<= +1.8–2.2 GiB` over `UD-Q4_K_XL`)**:
   - Audit whether BF16/higher-precision source shards or a clean community `Q4_K_L` / `IQ4_NL` / custom `llama-quantize --tensor-type` candidate exists that stays `<= 25.2 GiB` (`<= +2.2 GiB` over `UD-Q4_K_XL`'s `23.02 GiB`) while upgrading ONLY:
     - Embedded MTP head (`Q5_K → Q8_0`, `~+100 MiB`)
     - QSA/GDN attention projections & shared experts / `L12..27` looped core (`~+1.4–1.8 GiB`)
   - **Hard Gate**:
     1. Must pass Gate 1 uninterrupted 20s D3cold with **`0.0 MiB` active swap** and `>= 2,800 MiB` free VRAM on `dynamic_t2cd` (`2×64K`).
     2. Must demonstrate a clear paired lift on `14B-1`'s `n=90` benchmark (`>= +2.5 pp`) AND/OR `>= +2.0 pp` higher `D=2` MTP acceptance (`qualify10`/`quality24`) with `<= 3%` throughput regression.
     3. If no clean candidate clears both Gate 1 D3cold and the paired quality/MTP gate, keep `UD-Q4_K_XL` as the certified default and document the honest finding.
2. **14C-2 (Optional QSA-Only `F16` KV Cache Spot-Check)**:
   - Only run if `14A` left any measurable long-context (`32K–49K`) perplexity/needle gap; otherwise skip since `14A` native `Q8_0` union sparse FA already eliminates `dequant_transpose` at `0 MiB` extra VRAM.

### Phase 14D — Track 4: Strict Long-Span (`>= 12`-Token) Prompt-Lookup + MTP Hybrid (Run Fourth)
1. **Implement Exact Long-Span Prompt-Lookup Fast-Path (`--spec-mtp-lookup-min <N>`, default `12`, `0` = off)**:
   - Inside `tools/server/server-context.cpp` (or `common/speculative.cpp`) right before `ctx_dft` drafts `D=2` MTP tokens:
     - Maintain a lightweight rolling hash/index over the slot's prompt + generated token history (`O(1)` lookup, `< 10 us` CPU).
     - **ONLY** if the trailing `>= 12` tokens match an exact prior span (with `>= 3` continuation tokens available), emit `min(avail, 6)` draft tokens directly and **skip `ctx_dft` entirely** for that step; otherwise fall straight through to stock `D=2` `draft-mtp` with zero GPU overhead!
   - Build a reproducible agentic code-editing & tool-quoting benchmark (`scripts/bench_code_edit_spec.py`: real multi-function Python/C++ file edits, diff rewrites, and JSON/log quoting).
2. **Verify & Pass/Revert Gate**:
   - **100% lossless bit-exact parity** at `temp=0` vs `--spec-mtp-lookup-min 0` (exact same token sequence!).
   - **`>= +35%` decode speedup** on `scripts/bench_code_edit_spec.py` (target `250–400 tok/s`).
   - **`0.0%` regression (`within ±0.5%`)** on `qualify10`, `phase6_suite` (`sustained_json`, `official_thinking`, `ctx_32k`, `ctx_49k`), and `bench_hermes_cache.py`; otherwise revert cleanly.

### Phase 14E — Track 5: Clean Release `qwen4-opt14-rc1`, 4-Gate Certification, Publish & Cutover (Run Last)
1. Clean Release build `qwen4-opt14-rc1` (branch `qwen4-opt14` off `bc8344bfb`, `-DGGML_CCACHE=OFF`, portable AVX2, Vulkan SDK `1.4.363+`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`), staged to `builds/qwen4-opt14-rc1/` and `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt14-rc1/` with fresh `SHA256SUMS`.
2. Pass all **4 Promotion Gates** on the promoted production profile (`qwen4_opt14_dynamic_t2cd` / `qwen4_opt14_dynamic_t123` if `14B-2` promoted):
   - **Gate 1**: Uninterrupted 20s idle D3cold wakeup (`runtime_status: suspended`, `<= 150 MiB` GTT, `0.0 MiB` active swap, `mmproj_unloaded: true`, `3/3` Vision smokes PASS, post-D3cold Vision wakeup PASS, `idle_recovered: true`).
   - **Gate 2**: Full `test-backend-ops -b Vulkan1` (`100%` PASS, `rc=0`) + `scripts/verify_loop_math.py` (`t2` & `t3`, bit-exact PASS).
   - **Gate 3**: Counterbalanced ABBA (`T=1` vs `qwen4-opt13-rc1`, `ub=1024`), `0K..49K` scaling, `22/22` holdout, `bench_phase6_suite.py --measure-attribution` (`T=1` + default profile, + 5/5 consecutive `dual_32k` PASS), mixed-depth `bench_hermes_cache.py` (`5/5`, `0` leaks), `bench_loop_quality24.py`, `scripts/bench_code_edit_spec.py` (if `14D` kept), and `3/3` Vision smokes.
   - **Gate 4**: 60-minute guarded soak (`100%` pass, `0` HTTP errors, `0` guard trips, `0.0 MiB` swap delta, flat GTT, `< 1%` Q1→Q4 drift, `idle_recovered: true`).
3. Export unified patches `0051+` into `patches/`, update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, register `qwen4_opt14_*` profiles in `disiri_model_ctl.py` (retaining all Phase 10–13 profiles for instant rollback), pass strict privacy/binary/`.log` audit, commit cleanly on `main`, and cut over `disiri-llama-server.service` + Hermes (verifying `systemctl --user is-active`, `/health`, `/props`, live `T=1`, `T=2+CD` / `T=3`, and Vision smokes).
