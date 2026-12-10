# Phase 19 Handoff Package — `qwen4-opt19` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt18-rc1`** (`llama.cpp` commit `ed7210eb5`, 63-patch series `0001..0063` on upstream `78ab1ed22`, repo commit `daaed97` on `main`, tagged `qwen4-opt18-rc1`, manifest in `runs/phase18_opt18/MANIFEST.json`).  
**Target Host**: AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, Mesa RADV `Vulkan1`), Ryzen 9 9950X (`Vulkan0` RDNA 2 iGPU UMA), `59.2 GiB` DDR5 RAM, `8.0 GiB` swap.  
**Current Live Production Profile (`qwen4_opt18_t1_mtp1207`)**: `Qwen4-35B-A3B` (`UD-Q4_K_XL` `mtp1207` `df7f699d...` `23.02 GiB` VRAM + `engram-Q8_0` `20.27 GiB` CPU RAM + embedded `1207` `Q5_K` MTP `D=4` with `DVM3` + `--spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14` + `--spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2` + pure `T=1` Stock + always-on zero-VRAM `60s` lazy CPU Vision `mmproj-BF16.gguf`), `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50 --spec-type draft-mtp --spec-draft-n-max 4 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2 --backend-sampling`).

**Origin & Mission**: Inspired by a technical audit of [`Niko1221/Strata#9141`](https://github.com/Niko1221/Strata/pull/9141) (a purpose-built Qwen4-35B-A3B inference engine PR), Phase 19 (`qwen4-opt19`) systematically evaluates the **five highest-potential non-CUDA / RDNA 4-adaptable ideas** on our `llama.cpp` Vulkan R9700 stack, executed in strict ROI and dependency order with hard go/no-go ablation gates:
1. **Track 1 (`19A` — Serving Concurrency & Unified Speculative Backoff — Run First)**:
   - **`19A-1` Busy-Aware Dynamic Prefill Chunk Cap** (adapted from Strata `#9041`, extending Patch `0035`): Dynamically cap per-step prompt-admission chunk size to an ITL latency budget (`target_ms * ewma_prefill_tok_s`) ONLY while at least one other slot is actively decoding — cutting concurrent worst-case ITL freeze from `~500–600 ms` to `~100–150 ms` with `0%` single-user prefill regression.
   - **`19A-2` Batch-Aware Dynamic Speculative `D` Auto-Backoff** (adapted from Strata `#9076`, extending Patch `0062`): Dynamically cap per-slot linear MTP `D` based on active concurrent decoding slots (`B <= 2 → D=4`, `B >= 3 → D=2`), allowing 4-slot servers (`4×32K`, `4×64K`) to run at full `D=4` single-user speed (`~212–230 tok/s`) when 1–2 users are active and automatically stay inside our zero-spill RDNA 4 `n <= 12` sweet spot under 4-slot burst load.
2. **Track 2 (`19B` — Online Cost-Aware `DraftPolicy` for Prompt-Lookup vs MTP — Run Second)**:
   - Adapted from Strata `#9072` (`draft_policy.hpp` / `DraftPolicy::choose`), extending Patches `0051`/`0054`/`0062`: Learn online EWMA `expected_committed_tokens / measured_step_ms` across prompt-lookup match-length buckets and candidate widths (`8..24`), probing wider lookup windows when long-match acceptance `q >= 0.85` (strictly prompt-only `min >= 12`, with deterministic fixed-cost mode and `6/6` SHA-256 bit-exact parity).
3. **Track 3 (`19C` — Profile-First Hyper-Connection (`HC`) `Q8_0` SoA128 Weight Repacking — Run Third)**:
   - Adapted from Strata `#9069` (`STRATA_HC_SOA128`): **Profile first** to measure exact `us/step` of all HC ops (`Q8_0_HC_PRE_GATED`, `Q8_0_HC_DOWN_SILU`, `HC_UP`) on R9700 `Vulkan1` at `n=1/3/5`. Proceed to zero-extra-VRAM load-time in-place `Q8_0` SoA128 repacking + Wave32 `uvec4` DP4A shaders **ONLY if** total HC time clears the `>= 350 us/step` go/no-go floor; otherwise record the profile and skip cleanly.
4. **Track 4 (`19D` — `UD-IQ4_XS` Quant Tier Evaluation & RDNA 4 Kernel Audit — Run Fourth)**:
   - Motivated by Strata Axis 3 KL-vs-`Q8_0` Pareto data (`UD-IQ4_XS`: `KL=0.08168`, `90.87%` top-1, `19.11 GiB` shard 1 vs `UD-Q4_K_XL` `KL=0.07250`, `91.87%`, `23.02 GiB` vs `GSQ-RCO-IQ3_S` `KL=0.1314`, `88.77%`, `16.3 GiB`): Non-destructively acquire `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS`, audit RDNA 4 Vulkan `IQ4_XS` kernels (`MUL_MAT_ID`, fused gate-up SwiGLU, `LOAD_VEC_A=8`), and benchmark `4×64K`, `2×128K` + GPU Vision, `v2.2 T=3` hybrid headroom, and `LCB v6` Med+Hard (`n=40`) `Bo4+Repair+CodeT` accuracy vs `UD-Q4_K_XL` (`29/40 = 72.5%`) and `IQ3_S` (`23/40 = 57.5%`).
5. **Track 5 (`19E` — Clean Release `qwen4-opt19-rc1`, Full 4-Gate Certification, Upstream PR Pack Update, Push & Cutover — Run Last)**:
   - Build & stage `builds/qwen4-opt19-rc1/` + `SHA256SUMS` (for promoted engine changes), export `patches/0064-*.patch`+, refresh `patches/upstream_candidates/` with any newly promoted standalone PRs (`07`/`08`, read-only verified against `upstream/master` — NEVER push to external upstream remotes), complete full 4-Gate certification, register `qwen4_opt19_*` profiles (retaining ALL Phases 10–18 profiles intact), pass privacy/binary/log audit, push `main` + tag `qwen4-opt19-rc1`, and cut over `disiri-llama-server.service` + Hermes with live verification.

---

## 1. Empirical Baseline (`qwen4-opt18-rc1`, Commit `daaed97`, `llama.cpp` `ed7210eb5`)

| Metric (`qwen4-opt18-rc1`, Certified & Live) | Primary Default (`qwen4_opt18_t1_mtp1207`, `UD-Q4` `2×64K`, `D=4` → `24K:D=2`) | Multi-Slot, Hybrid & Ultra-Long Tiers |
|---|---|---|
| **Gate 1 Uninterrupted Idle D3cold (`6/6` PASS)** | **`5,808.7 MiB` free VRAM**, `88.4 MiB` GTT, `0.0 MiB` swap, `mmproj_unloaded=true`, `1.795 s` wake | `4,254.9` (`hybrid_t1_v22` / `v22_t3`) / `5,858.2` (`udq4_4x32k`) / `11,614.0` (`iq3s_4x64k`) / `10,226.6 MiB` (`iq3s_2x128k` + GPU Vision) |
| **Gate 2 Full Parity (`100%`)** | **`25,721 / 25,721` Vulkan1** (`rc=0`) + `6/6` `mtp1207` bit-exact | `v2.2` `t2`/`t3` bit-exact (`verify_loop_math.py`) |
| **4-Slot Concurrent Aggregate Decode (`D=2`, `n=12`)** | — | **`UD-Q4 4×32K`**: `302.89` agg / `358.89` sum (`temp=0.6`); **`IQ3_S 4×64K`**: `305.60` (peak `343.21`) / `354.70` sum (`temp=0.6`) |
| **`22/22` Holdout + `3/3` Smokes** | **`212.62 tok/s` mean (`q10`), `24.23 s` (`q12`), `0.0 MiB` swap** | `hybrid_t1_v22 q10`: **`212.32 tok/s`** (`-0.11%`); `IQ3_S q10`: **`230.22 tok/s`** (`D=4`) |
| **Server `32K` / `49K` / `108K` / `dual_32k` / JSON** | `32K`: **`133.45 tok/s`** (`+22.1%`); `49K`: **`140.79 tok/s`** (`+18.5%`); `5/5 dual_32k`: **`18.33–18.55 s`**; JSON: **`234.88 tok/s`** | `IQ3_S 2×128K` `108K` haystack: **`139.48 tok/s`** (`+23.95%`, `10,948 MiB` free VRAM) |
| **Code-Edit & Multi-Turn Lookup (`N=14`, `D=4`, `temp=0`)** | **`280.97` off / `519.95` on (`+85.1%`) / `617.11 tok/s` MT (`+120.3%`, `6/6` bit-exact)** | `IQ3_S`: `238.26` off / `517.39` on / `611.63 tok/s` MT (`6/6` bit-exact) |
| **Hermes Cache (`T=1` & `hybrid_t1_v22` Mixed-Depth)** | `T=1`: `A..D` PASS (`99.25–99.84%` hit) | `hybrid_t1_v22`: **`5/5` PASS (`98.94%` 11K, `0` leaks, `t1_json 288.44 tok/s`, `t3 133.9 tok/s`)** |
| **Live TTS (`LCB v6` Med+Hard `n=40`, `budget=12288`)** | Adaptive `1× → (1× Fresh + 1× Repair)`: **`28/40` (`70.0%`, Hard `10/20 = 50%`, `89.3 s`)** | **`UD-Q4 4×32K` `Bo4+Repair+CodeT`**: **`29/40` (`72.5%`, Hard `11/20 = 55%`, oracle `30/40 = 75%`, `132.3 s`)** |
| **Gate 4 60-Minute Guarded Soak** | **`1,922 / 1,922` PASS (`197.45→197.52 tok/s`, `+0.04%`, `5,638.5 MiB` free VRAM, `93.1 MiB` GTT, `0.0 MiB` swap, `261.33 Wh`)** | — |

**Registered Phase 18 Profiles in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py`** (plus all retained Phases 10–17 profiles):
- `qwen4_opt18_t1_mtp1207` (`UD-Q4_K_XL mtp1207`, `2×64K`, `T=1`, `D=4` + `24K→D=2`, current live default)
- `qwen4_opt18_hybrid_t1_v22` (`UD-Q4_K_XL mtp1207`, `2×64K`, `v2.2 T=3` loaded, `--loop-default-depth 1`, per-request `"loop_depth": 3`)
- `qwen4_opt18_v22_t3_2x64k` (`UD-Q4_K_XL mtp1207`, `2×64K`, `v2.2 T=3+CD ω=0.20`, `--loop-auto-thinking`)
- `qwen4_opt18_udq4_4x32k` (`UD-Q4_K_XL mtp1207`, `4×32K`, `T=1`, `D=2`)
- `qwen4_opt18_iq3s_4x64k` (`GSQ-RCO IQ3_S mtp1207`, `4×64K`, `T=1`, `D=2`)
- `qwen4_opt18_iq3s_2x128k` (`GSQ-RCO IQ3_S mtp1207`, `2×128K`, `T=1`, `D=4` + `24K→D=2`, GPU-resident Vision)

---

## 2. Phase 19 Targets & Promotion Gates

| Metric | Phase 18 Baseline (`qwen4-opt18-rc1`) | **Phase 19 Target (`qwen4-opt19-rc1`)** |
|---|---|---|
| **Concurrent Prefill ITL Freeze (`19A-1`)** | Full `n_batch=2048` chunks stall active decode `~500–600 ms` per chunk | **`>= -30%` max & p99 ITL freeze** (target `<= 180 ms` p99 / `<= 250 ms` max during concurrent `16K–32K` admission), `<= +2%` `dual_32k` wall, `0.0%` (`±0.5%`) single-user prefill & `q10` regression |
| **4-Slot Dynamic `D` Auto-Backoff (`19A-2`)** | Static `D=2` on `4×32K`/`4×64K` caps single-user speed (`~185–208 tok/s`) | **`>= +8%` `B=1` speed** (`~212+` `UD-Q4` / `~228+` `IQ3_S`) on 4-slot servers while keeping **`B=4` aggregate parity (`±1.0%`)** (`>= 302 agg` `temp=0.6`, `>= 339 agg` `temp=0`) |
| **Online Cost-Aware `DraftPolicy` (`19B`)** | Fixed `min=12, max=14`: `520.0` edit / `617.1 tok/s` MT | **Promote ONLY if** edit or MT improves **`>= +8%`** (`>= 560` edit or `>= 665` MT) with **`6/6` SHA-256 bit-exact**, **`0.0%` (`±0.5%`)** short/long-ctx non-edit regression, and `<= 32 MiB` VRAM delta |
| **HC `Q8_0` SoA128 Repacking (`19C`)** | Standard AoS `block_q8_0` (`34 B` stride) HC shaders | **Profile gate first**: proceed ONLY if total HC op time **`>= 350 us/step`**; promote ONLY if end-to-end `tg128` improves **`>= +2.0%`** at `+0.0 MiB` VRAM & `100%` Vulkan1 parity |
| **`UD-IQ4_XS` Quant Tier (`19D`)** | Gap between `UD-Q4` (`23.0 GiB`, `4×32K`) and `IQ3_S` (`16.3 GiB`, `4×64K`, Hard `6/20`) | Non-destructive `UD-IQ4_XS` (`19.1 GiB`, `~8.5 GiB` free at `4×64K`) passing `22/22`, Gate 1 D3cold, and **`LCB v6` `Bo4+Repair+CodeT >= 27/40` (`>= 67.5%`, Hard `>= 9/20`)** |
| **Gate 1–4 Full Certification (`19E`)** | `6/6` Gate 1, `25,721/25,721` Gate 2, `22/22` Gate 3, `1,922/1,922` Gate 4 | `100%` Gate 1 (`0.0 MiB` active swap), `100%` Gate 2 (`rc=0`), `100%` Gate 3, `100%` Gate 4 60-min soak (`< 1%` drift, `0.0 MiB` swap, `idle_recovered: true`) |

---

## 3. Ordered Track Specifications

### Track 1 (`19A`) — Serving Concurrency & Unified Speculative Backoff (Run First)
**Goal**: Land the two highest-ROI, smallest, 100% backend-agnostic serving optimizations adapted from Strata `#9041` and `#9076`. Branch `qwen4-opt19` locally off `ed7210eb5` on the build host (keeping patches `0001..0063` strictly intact).

1. **`19A-1` — Busy-Aware Dynamic Prefill Chunk Cap (Adapted from Strata `#9041`, Extending Patch `0035`)**:
   - **Root Cause**: Our Patch `0035` (`LLAMA_SERVER_DECODE_PRIO_STEPS`, default `16`) interleaves `16` pure decode steps between incoming prompt chunks when another slot is decoding, **but each admitted prompt chunk still runs at full `n_batch` (`2048` tokens)**, which takes `~500–600 ms` on R9700 (`~3,500–4,000 tok/s` prefill) and creates a noticeable half-second streaming freeze on active decode slots.
   - **Implementation (`tools/server/server-context.cpp`, `common/common.h`, `common/arg.cpp`)**:
     - Add clean CLI flags (and env vars):
       - `--prefill-itl-target-ms N` (`LLAMA_ARG_PREFILL_ITL_TARGET_MS`, default `0 = off` initially for clean ablation, then promoted value if passed)
       - `--prefill-itl-min-chunk N` (`LLAMA_ARG_PREFILL_ITL_MIN_CHUNK`, default `512`)
     - Maintain a lightweight EWMA of measured prompt-prefill throughput `ewma_prefill_tok_s` (updated from completed prompt-batch `llama_decode` wall times when `n_prompt_tokens >= 256`, initialized conservatively to `3500.0 tok/s`).
     - In `server_context_impl::update_slots()` when `has_decoding_slots && prefill_itl_target_ms > 0`:
       - Compute the dynamic prompt-chunk cap:
         ```cpp
         int32_t cap = (int32_t) (ewma_prefill_tok_s * (prefill_itl_target_ms / 1000.0));
         cap = (cap / 256) * 256; // align to 256 tokens for clean coopmat/FA tiling
         cap = std::clamp(cap, prefill_itl_min_chunk, n_batch);
         ```
       - Cap only the tokens added from `SLOT_STATE_PROCESSING_PROMPT` / `SLOT_STATE_STARTED` slots in that batch so active decoding slots are unaffected, while **idle servers (`!has_decoding_slots`) run 100% full `n_batch` (`2048`) chunks unchanged**!
     - Also check interaction with Patch `0035` `decode_prio_k`: with smaller `512`-token chunks (`~125–150 ms` each), `decode_prio_k=16` (`~220 ms` of decode per `125 ms` of prefill) may be too generous to decode and slow down `dual_32k` TTFT; ablate `(target_ms, decode_prio_k)` pairs: `(0, 16)` baseline vs `(100, 8)`, `(100, 16)`, `(150, 8)`, `(150, 16)`!
   - **Benchmark (`runs/phase19_opt19/19a1/`)**:
     - Create `scripts/bench_concurrent_itl.py`: starts slot 0 streaming a long decode response (`max_tokens=1024`), injects a `16K` and `32K` prompt on slot 1 mid-stream, and records per-token SSE inter-token latency (`p50`, `p95`, `p99`, `max` ITL freeze in `ms`), slot-0 decode tok/s, and slot-1 TTFT — plus `dual_32k` wall time and single-user `32K` prefill tok/s (verifying `0.0%` idle prefill regression).
     - **Promote ONLY if**: Max & p99 ITL freeze drop by **`>= 30%`** (target `<= 180 ms` p99 / `<= 250 ms` max), `dual_32k` wall stays within `<= +2%`, and single-user `32K` prefill & `qualify10` show `0.0%` (`±0.5%`) regression. Export unified patch `patches/0064-qwen4-opt19a-busy-aware-prefill-itl-cap.patch`.

2. **`19A-2` — Batch-Aware Dynamic Speculative `D` Auto-Backoff (Adapted from Strata `#9076`, Extending Patch `0062`)**:
   - **Root Cause**: On R9700 RDNA 4, `D=4` (`n=5` verify) wins at `B=1..2` (`n <= 10`, inside our Patch `0056` zero-spill `n=5..12` mid-batch kernel sweet spot!), whereas at `B=3..4`, `D=4` pushes verify batches to `15..20` tokens (causing VGPR/fallback slowdown we measured in `17C-2`), forcing us to statically hobble our 4-slot profiles (`4×32K`, `4×64K`) to `D=2` even when only 1 user is active!
   - **Implementation (`common/common.h`, `common/arg.cpp`, `common/speculative.cpp`, `tools/server/server-context.cpp`)**:
     - Add two clean CLI flags:
       - `--spec-draft-batch-slots N` (`LLAMA_ARG_SPEC_DRAFT_BATCH_SLOTS`, default `2`, `0 = disabled`)
       - `--spec-draft-batch-n D` (`LLAMA_ARG_SPEC_DRAFT_BATCH_N`, default `2`, clamped to `1..n_max`)
     - In `server-context.cpp`, count `n_active_decode_slots` (slots actively generating/verifying in the current step; note `common_speculative_draft` already receives the batch of active slots — check `draft_params.size()` directly inside `common_speculative_impl_draft_mtp::draft` OR pass `n_active_decode_slots` from `server-context.cpp` when slots draft individually!).
     - Combine cleanly with Patch `0062`:
       ```cpp
       int n_draft_limit = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
       if (params.longctx_pos > 0 && params.longctx_n > 0 && cur_pos >= params.longctx_pos) {
           n_draft_limit = std::min(n_draft_limit, std::max<int32_t>(1, params.longctx_n));
       }
       if (params.batch_slots > 0 && params.batch_n > 0 && active_slots > params.batch_slots) {
           n_draft_limit = std::min(n_draft_limit, std::max<int32_t>(1, params.batch_n));
       }
       ```
       Leave the strict `min >= 12` prompt-lookup fast-path untouched, and verify `need_n_rs_seq()` / VRAM allocation (`0 MiB` extra VRAM if `mtp_lookup_max=14` is already active!).
   - **Ablation (`runs/phase19_opt19/19a2/`)**:
     - Test on **`UD-Q4_K_XL 4×32K`** and **`GSQ-RCO IQ3_S 4×64K`** configured with `--spec-draft-n-max 4 --spec-draft-batch-slots 2 --spec-draft-batch-n 2 --spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2`:
       - Measure `B=1` (`qualify10`, `phase6_suite` `sustained_json` + `32K`), `B=2` (`dual_32k` / 2-slot concurrent), `B=3`, and `B=4` (`bench_concurrent_4slot.py` at `temp=0.6` and `temp=0`) vs static `D=2` baseline AND static `D=4` baseline.
       - Also verify `B=1..2` on `2×64K` (`qwen4_opt18_t1_mtp1207`) shows `0.0%` regression (exact same behavior when `active_slots <= 2`).
     - **Promote ONLY if**: `B=1` on `4×32K`/`4×64K` gains **`>= +8%`** (`UD-Q4` `>= 210 tok/s`, `IQ3_S` `>= 226 tok/s`), `B=4` aggregate matches static `D=2` within `±1.0%` (`>= 302 agg` `temp=0.6`, `>= 339 agg` `temp=0`), `0` errors, and `6/6` bit-exact `code_edit_spec`. Export unified patch `patches/0065-qwen4-opt19a-batch-aware-mtp-draft-backoff.patch`.

---

### Track 2 (`19B`) — Online Cost-Aware `DraftPolicy` for Prompt-Lookup vs MTP (Run Second)
**Goal**: Evaluate adapting Strata `#9072`'s online cost-aware `DraftPolicy` (`engine/include/strata/spec/draft_policy.hpp` & commit `4179c749f`) into `common/speculative.cpp` to safely unlock wider (`16..24`-token) prompt-lookup bursts on repetitive multi-turn code edits without ever regressing ordinary prose, JSON, or long-context recall.

1. **Critical Engineering Constraints (Respecting Dead Ends `17C-1` & `17C-2`)**:
   - **Keep prompt-lookup strictly prompt-only (`mtp_lookup_min >= 12`)**: NEVER index generated tokens from the current turn (Phase `17C-1` proved self-copy breaks bit-exactness and hurts `sustained_json` `-8.9%`).
   - **Mind the RDNA 4 `n=5..12` vs `n>12` verify cost cliff**: On R9700 Vulkan, `n <= 12` hits our zero-spill L1-streaming mid-batch shader (`0056`), while `n > 12` switches to coopmat/prefill matmul. An online cost-learner measuring real `ms/round` per verify width `T` will automatically discover whether `T ∈ {16, 20, 24}` beats `T=15` (`D=14`) on this hardware!
   - **Deterministic Replay Mode**: Include a fixed-cost/deterministic option (just like Strata's `set_fixed_costs()`) so greedy (`temp=0`) verification stays **100% SHA-256 bit-exact** (`6/6` on `code_edit_spec --multiturn`).
2. **Implementation (`common/speculative.cpp`, `common/common.h`, `common/arg.cpp`)**:
   - Add opt-in flags:
     - `--spec-mtp-lookup-adaptive` (default `false` during ablation; enables online `DraftPolicy` over candidate lookup widths up to `--spec-mtp-lookup-max`, raising `mtp_lookup_max` cap from `15` to `24` when enabled).
     - Verify `common_params_speculative::need_n_rs_seq()` and `llama_batch` / KV rollback sizing when `mtp_lookup_max` is `16..24` (measure exact VRAM delta; must be `<= 32 MiB`).
   - Implement lightweight `MtpLookupPolicy` inside `common_speculative_impl_draft_mtp`:
     - Tracks EWMA of MTP committed tokens `E_mtp` & round time `cost_ms[T]`, plus lookup acceptance rate `q` in 4 match-length buckets (`12..19`, `20..39`, `40..79`, `80+`).
     - Computes expected accepted tokens `E(k) = 1 + q + q^2 + ... + q^k` for candidate allowed widths `k ∈ {8, 12, 14, 18, 24}` (capped to available match continuation `lookup_k` and `mtp_lookup_max`).
     - Picks lookup width `best_k` only when `E(best_k) / cost_ms[best_k+1] > E_mtp / cost_ms[T_mtp] * (1.0 + margin)` (`margin = 0.05`).
     - Implements Strata `#9072`'s **unmeasured/stale wider-size probe**: if a shorter lookup width already beats MTP AND `q >= 0.85` AND `t_full` has `< 3` measurements (or is stale), probe `t_full` so pessimistic priors never lock out `k=18..24` on high-hit multi-turn code edits.
     - Automatically falls back to `mtp_lookup_max <= 14` when `active_slots > 1` (preventing multi-slot batch explosion) unless ablated otherwise.
3. **Ablation & Promotion Gate (`runs/phase19_opt19/19b/`)**:
   - Ablate `fixed max=14` (Phase 18 baseline) vs `adaptive max ∈ {18, 22, 24}` on:
     - `scripts/bench_code_edit_spec.py --multiturn` (verify **`6/6` SHA-256 bit-exact** + edit & multi-turn tok/s)
     - `qualify10`, `qualify12`, `phase6_suite` (`sustained_json`, `official_thinking`, `ctx_32k`, `ctx_49k`, `dual_32k`), and `bench_hermes_cache.py`.
   - **Promote ONLY if**: `code_edit_spec` edit OR multi-turn speed improves **`>= +8%`** (e.g., edit `>= 560` or MT `>= 665 tok/s`), **`6/6` SHA-256 bit-exact PASS**, **`0.0%` (`±0.5%`) regression** on all non-edit suites, and `<= 32 MiB` VRAM overhead. Otherwise **revert cleanly**, document the RDNA 4 `T=15..25` verify-cost curve in `runs/phase19_opt19/19b/draft_policy_ablation.json`, and move to Track 3.

---

### Track 3 (`19C`) — Profile-First Hyper-Connection (`HC`) `Q8_0` SoA128 Weight Repacking (Run Third)
**Goal**: Determine with hard profiler numbers whether Hyper-Connection (`HC`) `Q8_0` matrix ops (`blk.*.hc_down`, `blk.*.hc_up`, `hc_pre_gated`) still consume enough of an R9700 decode step to justify zero-extra-VRAM in-place SoA128 repacking (Strata `#9069` `STRATA_HC_SOA128`), and implement it ONLY if the profiler proves meaningful headroom.

1. **`19C-1` — Mandatory Vulkan Op-Level Profiling Gate (Before Writing Any Shader!)**:
   - Run `GGML_VK_PERF_LOGGER=1` (or `llama-bench` with per-op Vulkan GPU timestamps) on `UD-Q4_K_XL mtp1207` for `tg128` at `n=1`, `n=3` (`D=2`), and `n=5` (`D=4`), `d=0` and `d=8192`.
   - Aggregate exact per-step GPU time (`us/step` and `% of total step`) for:
     - `DSV4_HC_PRE_GATED` / `Q8_0_HC_PRE_GATED`
     - `Q8_0_HC_DOWN_SILU`
     - `HC_UP` / remaining `hc_*` `MUL_MAT` / `ADD` / `RMS_NORM` ops
     - Compare against MoE `MUL_MAT_ID`, GDN, QSA/FA, and `output.weight`.
   - Save full op breakdown to `runs/phase19_opt19/19c/hc_vulkan_profile.json`.
   - **Hard Go/No-Go Rule**:
     - If combined HC `Q8_0` matvec time is **`< 350 us/step`** (`< ~2.5%` of a `~14 ms` `D=4` verify step), **STOP `19C` immediately** (per our proven `< 100 us` net-gain dead-end rule) — log the finding cleanly and proceed straight to Track 4!
     - If combined HC `Q8_0` matvec time is **`>= 350 us/step`**, proceed to `19C-2`.
2. **`19C-2` — Conditional Load-Time In-Place `Q8_0` SoA128 Repacking + Wave32 Coalesced Shader**:
   - **Never edit GGUFs on disk** (Hard Invariant #1). Instead, during `ggml-vulkan` buffer upload (opt-in env var `GGML_VK_HC_SOA128=1`), repack `blk.*.hc_down.weight` and `blk.*.hc_up.weight` (`Q8_0`) in-place in device/staging memory (`+0.0 MiB` VRAM!) from AoS `34 B` blocks (`2B d + 32B qs`) into 16-byte aligned SoA128 layout (contiguous `uvec4` quantized weights + packed `f16` scale vector) and register pointers in a lightweight per-device lookup set (cleaned up on buffer free).
   - Update our Wave32 `Q8_0_HC_DOWN_SILU` / `Q8_0_HC_PRE_GATED` / HC-up GLSL shaders with a coalesced `uvec4` DP4A fast-path when the weight buffer is SoA128-repacked.
   - **Verification & Promotion Gate**:
     - `test-backend-ops -b Vulkan1`: **`100%` PASS (`rc=0`)** + greedy bit-exact / `< 1e-5` parity vs AoS path.
     - Paired ABBA `llama-bench` (`tg128` at `d=0`, `d=8192`) + `qualify10` + `phase6_suite`: **Promote ONLY if** end-to-end decode improves **`>= +2.0%`** at **`+0.0 MiB` VRAM** with `0` regressions on `pp2048`/`pp8192` or `code_edit_spec`. Otherwise revert cleanly and log results.

---

### Track 4 (`19D`) — `UD-IQ4_XS` Quant Tier Evaluation & RDNA 4 Acceleration Check (Run Fourth)
**Goal**: Evaluate **`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS`** (`19.11 GiB` shard 1, `KL=0.08168`, `90.87%` top-1 vs `Q8_0`) as a potential high-fidelity `4×64K` / `2×128K` / `v2.2 T=3` hybrid tier bridging the `3.9 GiB` VRAM gap between `UD-Q4_K_XL` (`23.02 GiB`) and `GSQ-RCO IQ3_S` (`16.3 GiB`).

1. **`19D-1` — Non-Destructive Download, `engram-Q8_0` Linking & `mtp1207` Verification**:
   - Download `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (`20,516,282,464 B`, HF LFS SHA-256 prefix `9ac1d6d207656af4...`) from `unsloth/Qwen4-35B-A3B-GGUF` into a **brand-new** folder `$MODELS_DIR/qwen4-35b-a3b/unsloth-ud-iq4-xs/` (leaving ALL existing GGUFs 100% untouched!).
   - Inspect GGUF metadata & tensor table (`gguf-dump` / python GGUF header reader):
     - Confirm whether `blk.40.*` MTP tensors already match the Dec 7 `1207` release (compare tensor SHA-256s against `MTP/mtp-Qwen4-35B-A3B-*.gguf` or `UD-Q4_K_XL mtp1207`); if `UD-IQ4_XS` carries older MTP weights, create a non-destructive copy (`unsloth-ud-iq4-xs-mtp1207/`) and graft matching `1207` MTP tensors only if names/shapes/types match 100% bit-for-bit.
     - Check `00002-of-00002.gguf` (Engram shard): verify whether symlinking our existing `Qwen4-35B-A3B-engram-Q8_0.gguf` (`20.27 GiB` CPU RAM, `0d6fdae2...`) as shard 2 works cleanly with zero VRAM overhead (matching our `UD-Q4_K_XL` and `GSQ-RCO IQ3_S` setup!). Record exact SHA-256s in `runs/phase19_opt19/19d/ud_iq4_xs_audit.json`.
2. **`19D-2` — RDNA 4 Vulkan `IQ4_XS` Kernel Audit & Micro-Benchmarks**:
   - Inspect `ggml/src/ggml-vulkan/` to verify which fast paths `IQ4_XS` currently hits on RDNA 4:
     - Check `matvec_midbatch_q8_1.comp` (Patch `0056` already includes `IQ4_XS` for `n=5..12`!).
     - Check Wave32 grouped MoE `MUL_MAT_ID` + fused gate-up SwiGLU (`0007`/`0010`/`0024`/`0047`) and coopmat1 prefill `LOAD_VEC_A` (`0055`) for `IQ4_XS`: note if any high-leverage gap (e.g., `IQ4_XS` `LOAD_VEC_A` prefill or grouped `MUL_MAT_ID` fusion) exists — if a small (`< 100 LOC`), clean, `100%` `test-backend-ops` parity speedup is obvious, ablate it as `19D-2b`!
   - Run guarded `llama-bench` (`tg128`, `p2048`, `p8192` at `d=0` & `d=8192`) on `UD-IQ4_XS` vs `UD-Q4_K_XL` and `GSQ-RCO IQ3_S` (`runs/phase19_opt19/19d/llama_bench_compare.json`).
3. **`19D-3` — Full Tier & Accuracy Evaluation (`4×64K`, `2×128K`, `v2.2 T=3`, `LCB v6 n=40`)**:
   - Measure free VRAM, Gate 1 D3cold readiness, and throughput on:
     - **`UD-IQ4_XS 4×64K`** (with `19A-2` dynamic `D=4 → B>=3:D=2` if promoted, else `D=2`): `qualify10` + `3/3` smokes, `qualify12`, `phase6_suite` (`32K`, `49K`, `dual_32k`, JSON), `code_edit_spec --multiturn`, and `bench_concurrent_4slot.py` (`temp=0.6` & `temp=0`).
     - **`UD-IQ4_XS 2×128K` + GPU-Resident Vision** (`D=4` + `24K→D=2`): `108K` haystack recall & free VRAM check.
     - **`UD-IQ4_XS` + `v2.2 T=3+CD` Hybrid (`2×64K` or `4×32K`)**: quick `bench_structured_planning_bugfix.py` check verifying `v2.2` adapter compatibility on `UD-IQ4_XS` (`~8 GiB` free VRAM!).
   - **Critical Accuracy Test — `LCB v6` Med+Hard (`n=40`, `budget=12288`)**:
     - Run `scripts/bench_tts_repair.py --k 4 --arm t1` (`Bo4 + Repair + CodeT`) on **`UD-IQ4_XS 4×64K`** and compare head-to-head against:
       - `UD-Q4_K_XL 4×32K` (`29/40 = 72.5%`, Med `18/20`, Hard `11/20 = 55%`, `132.3 s`)
       - `GSQ-RCO IQ3_S 4×64K` (`23/40 = 57.5%`, Hard `6/20 = 30%`)
     - Save results to `runs/phase19_opt19/19d/bo4_repair_codet_ud_iq4_xs_4x64k_lcb40.json`.
   - **Promotion Gate**: Promote `UD-IQ4_XS` tiers (`qwen4_opt19_iq4xs_4x64k`, `qwen4_opt19_iq4xs_2x128k`, and optionally `qwen4_opt19_iq4xs_hybrid_v22`) ONLY if `22/22` holdout passes, Gate 1 D3cold passes (`0.0 MiB` swap), and **`LCB v6` `Bo4+Repair+CodeT >= 27/40` (`>= 67.5%`, Hard `>= 9/20`)** with competitive throughput. Keep `UD-Q4_K_XL` as primary default unless `UD-IQ4_XS` matches `UD-Q4_K_XL` accuracy (`>= 29/40`) AND wins decisively on speed/capacity.

---

### Track 5 (`19E`) — Clean Release `qwen4-opt19-rc1`, Full 4-Gate Certification, Upstream PR Pack Refresh, Push & Cutover (Run Last)
1. **Build, Patches & Manifest**:
   - If any engine patches (`19A-1`, `19A-2`, `19B`, `19C`, or `19D-2b`) were promoted:
     - Clean Release build `build-opt19-rc1` on the build host (`-DGGML_CCACHE=OFF`, portable AVX2, Vulkan SDK `1.4.363+`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`).
     - Export unified patches `patches/0064-*.patch`+ (retaining `0001..0063` strictly intact!).
     - Stage `builds/qwen4-opt19-rc1/` (mirror to `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt19-rc1/`) + `SHA256SUMS`, and update `.gitignore` to track `!builds/qwen4-opt19-rc1/SHA256SUMS`.
   - **Upstream PR Pack Refresh (`patches/upstream_candidates/`)**:
     - If `19A-1` (busy-aware prefill ITL cap) and/or `19A-2` (batch-aware dynamic MTP `D` backoff) promoted, extract clean zero-coupling patchsets (`07-server-busy-aware-prefill-itl-cap.patch`, `08-spec-mtp-batch-aware-auto-backoff.patch`), verify `git apply --check` + clean build on read-only `upstream/master` in a temporary scratch worktree (cleaned up after verification; **NEVER push to external upstream remotes!**), and append their PR descriptions & R9700 benchmarks to `patches/upstream_candidates/PR_DESCRIPTIONS.md`.
   - Write complete `runs/phase19_opt19/MANIFEST.json`.
2. **Full 4-Gate Certification**:
   - **Gate 1**: Uninterrupted idle D3cold + Vision wakeup across all active Phase 19 profiles (`qwen4_opt19_t1_mtp1207`, `qwen4_opt19_hybrid_t1_v22`, `qwen4_opt19_v22_t3_2x64k`, `qwen4_opt19_udq4_4x32k`, `qwen4_opt19_iq3s_4x64k`, `qwen4_opt19_iq3s_2x128k`, plus any promoted `qwen4_opt19_iq4xs_*` profiles).
   - **Gate 2**: Full `test-backend-ops -b Vulkan1` (`100%`, `rc=0`, if rebuilt) + `verify_loop_math.py` (`v2.2` `t2`/`t3`) + 4-slot concurrent `temp=0.6` stress (`0` errors, verifying `19A-2` dynamic backoff under 4-slot burst!).
   - **Gate 3**: `22/22` (`qualify10 + 3/3 smokes` + `qualify12`), `phase6_suite` (`32K`, `49K`, `dual_32k`, Thinking, JSON), `5/5` consecutive `dual_32k`, `bench_concurrent_itl.py` (verifying bounded ITL freeze!), `hermes_cache` (`T=1` + mixed-depth `A..E` `0` leaks), and `code_edit_spec --multiturn` (`6/6` SHA-256 bit-exact).
   - **Gate 4**: 60-minute guarded soak on the winning primary live default (`100%` pass, `0` errors/trips, `< 1%` drift, `0.0 MiB` swap, flat GTT, `idle_recovered: true`).
3. **Register, Audit, Push & Live Cutover**:
   - Register all certified `qwen4_opt19_*` profiles in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py` (retaining ALL Phases 10–18 profiles intact), update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, pass strict privacy/binary/`.log`/`.ckpt.json` audit (`0` hits), commit & push `main` + annotated tag `qwen4-opt19-rc1`, and cut over `disiri-llama-server.service` + Hermes with live `/health`, `/props`, `T=1`, `reasoning_budget`, `2`-slot `temp=0.6`, Vision, and concurrent ITL verification.

---

## 4. Hard Invariants & Proven Dead Ends (Do NOT Retry)

### Hard Invariants
1. Zero OS/driver/kernel/firmware edits; **NEVER edit existing GGUFs in place** (`85a5118`, `mtp1207`, `gsq-rco-iq3-s`, `v1`, and `v2.2` files remain 100% untouched; any new `UD-IQ4_XS` files go into their own new directory).
2. **NEVER push to external upstream `llama.cpp` remotes** (all upstream PR verification is read-only fetch + local `git apply --check` / local scratch worktree build + `.patch` files in `patches/upstream_candidates/`). Keep `patches/0001..0063` strictly intact.
3. Always configure CMake with Vulkan SDK `1.4.363+`, `-DGGML_CCACHE=OFF`, portable AVX2 (`GGML_NATIVE=OFF`, AVX2+FMA+F16C+BMI2, AVX512=OFF).
4. Always stop `disiri-llama-server.service` before guarded R9700 runs (`<= 512 MiB` VRAM idle), and **ALWAYS restore/cut over `disiri-llama-server.service` and verify `/health` OK when done**.
5. Preserve `--load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50` (`0.0 MiB` active swap, D3cold safe), and keep all committed repo files strictly free of hardcoded local user paths (`/home/<user>`), private hostnames/IPs, secrets, `.log` files, `.ckpt.json` files, or compiled binaries.

### Proven Dead Ends (Phases 5–18 & Strata `#9141` Non-Transferables — Do NOT Re-Attempt)
- **Strata `#9141` CUDA-only items**: CUDA Green Contexts (`cuGreenCtxCreate`), Free-Half `m16n8k32` INT8 MMA QSA attention (Phase `14A` already proved direct-`Q8_0` FA loses on RDNA 4 Vulkan), `cp.async.cg`/PDL `GDN Pipe T8`, `cudaLimitStackSize`, CUDA Graph scratch realloc, `STRATA_ROPE_TABLE_SKIP` (`llama.cpp` Vulkan RoPE has no table), `STRATA_NATIVE_DENSE_ARENA` (`ggml-vulkan` already sub-allocates large buffers).
- **Track `17C-1` (`--spec-mtp-lookup-self`, same-turn self-copy)**: Failed bit-exact parity (`2/4`) and regressed `sustained_json` `-8.86%`; keep `19B` strictly prompt-only (`min >= 12`).
- **Track `17C-2` (`matvec_midbatch_q8_1` `n <= 20` + `use_small_cache <= 20`)**: Regressed winning 4-slot `D=2` (`UD-Q4` `339.9 → 310.0`, `IQ3_S` `340.1 → 322.9`); use `19A-2` batch-aware `D` backoff to stay inside `n <= 12` under 4-slot load instead!
- **Forcing looping on open-ended Olympiad math / competition coding**: Replicated `p = 1.00` tie (`61/90` vs `62/90`) at `1.58×` wall-clock; reserve `v2.2 T=3+CD` strictly for structured planning & bug repair.
- **1-loop self-speculative drafting (`inkling-selfspec`)**, **`LoopD` cross-depth pipelining/tree early-exit**, **VGPR-spilling `NUM_ROWS=2, NUM_COLS=12` mid-batch shaders**, **`mul_mat_vec_id_grouped_qk_q8_1` `C<=3` streaming**, **short-span `<12`-tok lookup**, **native `Q8_0` sparse FA (`14A`)**, **`UD-Q5_K_M` / larger hybrid GGUFs (`12C`, `14C`)**, **phase-split temperature `0.9/0.6` (`15A-3`)**, **per-WG LDS `iq3s_grid` copy (`15C`)**, **`--loop-cd-mode thinking`**, **EchoLock**, **unbudgeted reasoning evals**, and **micro-tuning `< 100 us/step` ops**.
