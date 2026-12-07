# Phase 16 Handoff Package — `qwen4-opt16` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt15-rc1`** (commit `e9143e01e`, 55-patch series `0001..0055` on upstream `llama.cpp` `78ab1ed22`, repo commit `b7e180c` on `main`).  
**Target Host**: AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, Mesa RADV `Vulkan1`), Ryzen 9 9950X (`Vulkan0` RDNA 2 iGPU UMA), `59.2 GiB` DDR5 RAM, `8.0 GiB` swap.  
**Live Production Profile (`qwen4_opt15_dynamic_t2cd`)**: `Qwen4-35B-A3B` (`UD-Q4_K_XL` `23.02 GiB` VRAM + `engram-Q8_0` `20.27 GiB` CPU RAM + embedded `Q5_K` MTP `D=2` with `DVM3` + `--spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14` + `loop_qwen4_35b_t2.gguf` `22.50 MiB` with `--loop-cd-omega 0.20 --loop-auto-thinking` + always-on zero-VRAM `60s` lazy CPU Vision `mmproj-BF16.gguf`), `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50 --spec-type draft-mtp --spec-draft-n-max 2 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14 --backend-sampling`).

**Mission**: After 15 phases, single-stream decode and prefill on R9700 are near hardware ceilings (`113.5–123.4 tok/s` bare `tg128`, `5,274–5,309 tok/s` `p2048`, `4,126 tok/s` `49K` warm prefill, `490.7 / 588.9 tok/s` bit-exact code-edit/multi-turn decode, `1,124/1,124` 60-minute soak at `-0.06%` drift). Chasing another `~1%` in single-stream micro-kernels has hit diminishing returns. Phase 16 (`qwen4-opt16`, Pre-Flight + Tracks 1–5) targets the **four highest-leverage remaining frontiers** in priority order:
0. **Pre-Flight (`16.0` — Remote Backup & Release Tagging)**: Push `main` (`b7e180c`+) to `origin` and tag `qwen4-opt15-rc1` so the full 15-phase certified campaign is safely backed up remotely before starting Phase 16.
1. **Track 1 (`16A` — Hermes Intelligence Integration & Verifier-Guided TTS)**: Wire Phase 15's biggest accuracy wins (`reasoning_budget=12288` `+10.0 pp` LCB v6, Best-of-2/4 TTS `+15..+20 pp`) directly into Hermes, close the **`Bo4 (60%) → Oracle@4 (70% / 100% LCB Medium)` verifier gap** via **2-stage `Bo2 → stderr-guided Bo2 repair`** (fits inside the live `2×64K` `UD-Q4_K_XL` default!) and **CodeT-style self-generated edge-case test cross-voting**, and certify/register `qwen4_opt15_udq4_4x32k`.
2. **Track 2 (`16B` — Mid-Batch `n = 6..24` Multi-Slot / Swarm RDNA 4 Vulkan Kernels)**: Attack the untouched 4-to-8-slot concurrent decode regime (`n = 6..24` under `D=2` MTP) via multi-column `B`-reusing Wave32 `MUL_MAT_ID` / `MUL_MAT_ID_GLU` (or skinny `32×64` WMMA tile) and extending `q8_0_matvec_dp4a` beyond `n == 4` to `n ∈ [4..16]`, targeting **`223–240 tok/s → 300–400+ tok/s`** 4-slot concurrent aggregate throughput at `0.0%` single-slot regression.
3. **Track 3 (`16C` — Upstream `llama.cpp` Rebase Audit & Clean Upstreamable Patchsets)**: Audit upstream `ggml-org/llama.cpp` commits since `78ab1ed22`, test-rebase our patch series in an isolated build-host branch (never pushing upstream), and extract clean standalone PR-ready patchsets for our highest-value general RDNA 4 / server wins.
4. **Track 4 (`16D` — Frontier Model / Dual-Model Co-Residency Evaluation, Optional/Gated)**: Evaluate either a newly dropped Qwen4/MoE frontier checkpoint on this RDNA 4 stack OR zero-swap dual-model co-residency (e.g., `iq3s_4x64k` with `10 GiB` free VRAM + local embedding/reranker/vision specialist).
5. **Track 5 (`16E` — Clean Release `qwen4-opt16-rc1`, Full 4-Gate Certification, Publish, Push & Cutover)**: Certify `qwen4-opt16-rc1` across Gates 1–4 (adding a 4-slot concurrent stability gate), export patches `0056+`, update `disiri_model_ctl.py` (retaining Phases 10–15 profiles), update docs, pass strict privacy/binary/`.log` audit, commit & push `main` + tag `qwen4-opt16-rc1`, and cut over `disiri-llama-server.service` + Hermes with live endpoint verification.

---

## 1. Empirical Baseline (`qwen4-opt15-rc1`, Commit `e9143e01e`, 55 Patches)

| Metric (`qwen4-opt15-rc1`, Certified & Live) | Primary Default (`qwen4_opt15_dynamic_t2cd`, `UD-Q4_K_XL` `2×64K`) | High-Capacity `GSQ-RCO IQ3_S` Tier (`4×64K` / `2×128K`) |
|---|---:|---:|
| **Active Free VRAM / GTT / Active Swap** | `5,038 MiB` / `123.4 MiB` / `0.0 MiB` | `10,054 MiB` (`4×64K`) / `8,773 MiB` (`2×128K` + GPU Vision) / `0.0 MiB` |
| **Gate 1 Uninterrupted Idle D3cold** | `PASS` (`7,564 MiB` cold RAM, `mmproj_unloaded=true`, `1.95 s` wake) | `PASS` (`11,722` / `10,450 MiB` cold RAM, `1.47` / `1.37 s` wake) |
| **Gate 2 Parity & Concurrent Stress** | **`25,721/25,721` Vulkan1** + bit-exact `t2`/`t3` + `4/4` `temp=0.6` (`223 tok/s`) | **`1,302/1,302` `MUL_MAT_ID`** (shared binary) |
| **Warm `llama-bench` `p2048` / `p8192` / `tg128` (`d=0`)** | `5,273.8` / `4,992.0` / `113.54 tok/s` | **`5,308.5` / `5,035.1` / `123.35 tok/s`** |
| **Long-Context `pp1024` / `tg128` (`32K` / `49K` / `109K`)** | `4,349.4` / `4,125.6` (`106.1` / `104.3 tok/s`) | `108,872`-tok haystack @ **`3,903.4` pp / `118.12` tg** (exact recall) |
| **`qualify10` Mean / Peak + `qualify12`** | **`22/22` PASS** (`138.29` mean / `152.32` peak) | **`10/10` PASS** (`147.24` mean / `157.36` peak, `12,925 MiB` free VRAM) |
| **Code-Edit & Multi-Turn Lookup (`N=14`, `temp=0`)** | **`490.65` edit (`+155.2%`) / `588.89 tok/s` MT (`+205.4%`)**, `6/6` SHA-256 bit-exact | Shared binary (`--spec-mtp-lookup-max 14`) |
| **Hermes Mixed-Depth Cache (`A..E`) & `dual_32k` (`5×`)** | **`5/5` PASS** (`98.92%` 11K, `0` leaks) & **`5/5` `dual_32k`** (`19.54–19.73 s`) | `phase6_suite` `dual_32k` `2/2` (`19.08 s`) |
| **Paired `16K` `n=90` (`t2_w0.20`, `budget=12288`)** | **`68/90` (`75.56%`)**: AIME `26/30` (`28/30` unrestr.), **LCB `42/60` (`70.0%`, `0` trunc)** | LCB Easy+Med `36/40` with budget rescue; Hard quant-limited |
| **Parallel Best-of-4 TTS (`LCB v6` Med+Hard `n=40`, `budget=12288`)** | **`24/40` (`60.0%`, `+20 pp`, `oracle@4 = 28/40 = 70%`, Med `20/20 = 100%`)** at `4×32K` (`+9.8%` wall, `223 tok/s` 4-slot) | **`23/40` (`57.5%`, `100%` `oracle@2`)** Bo2 / `27/40` (`67.5%`) `oracle@4` at `4×64K` (`239.9 tok/s` 4-slot) |
| **Gate 4 60-Minute Guarded Soak** | **`1,124/1,124` PASS (`123.20→123.12 tok/s`, `-0.06%`, `4,462 MiB` free, `126.2 MiB` GTT, `0.0` swap)** | — |

**Registered Phase 15 Profiles in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py`** (plus all 32 retained Phases 10–14 profiles):
- `qwen4_opt15_dynamic_t2cd` (`UD-Q4_K_XL`, `2×64K`, live default)
- `qwen4_opt15_engram_q8` (`UD-Q4_K_XL`, `2×64K`, pure `T=1`)
- `qwen4_opt15_loop_t3_2x64k` (`UD-Q4_K_XL`, `2×64K`, `T=3` `ω=0.20`)
- `qwen4_opt15_iq3s_4x64k` (`GSQ-RCO IQ3_S`, `4×64K`, lazy `60s` CPU Vision)
- `qwen4_opt15_iq3s_2x128k` (`GSQ-RCO IQ3_S`, `2×128K`, GPU-resident Vision)

---

## 2. Phase 16 Targets & Promotion Gates

| Metric | Phase 15 Baseline (`qwen4-opt15-rc1`) | **Phase 16 Target (`qwen4-opt16-rc1`)** |
|---|---|---|
| **Remote Backup & Tagging (`16.0`)** | Committed locally (`b7e180c`) | Pushed to `origin/main` + annotated tag `qwen4-opt15-rc1` |
| **LCB v6 Med+Hard (`n=40`, `2×64K` Live Default, `16A`)** | `16/40` (`40%`) `1×` / `22/40` (`55%`) Bo2 / `24/40` (`60%`) Bo4 | **`>= 26/40` (`>= 65.0%`)** via 2-stage `Bo2 → stderr-repair` + CodeT self-tests (`<= 2.2×` wall on `2×64K` or `<= 1.3×` on `4×32K`) |
| **Hermes Production TTS Integration (`16A`)** | Standalone CLI `scripts/hermes_tts_solve.py` | Installed Hermes skill/tool (`$HOME/.hermes/skills/software-development/disiri-tts-solve/`) + adaptive `reasoning_budget` (`896` vs `12288`) + `qwen4_opt15_udq4_4x32k` certified |
| **4-Slot Concurrent Aggregate Decode (`16B`, `n = 12` `D=2` MTP)** | `223 tok/s` (`UD-Q4` `4×32K`) / `240 tok/s` (`IQ3_S` `4×64K`) | **`>= 275 tok/s` (`+23%`) on `UD-Q4` `4×32K`** and **`>= 300 tok/s` (`+25%`) on `IQ3_S` `4×64K`** at `0.0%` (`±0.5%`) single-slot regression |
| **Upstream Rebase / PR Audit (`16C`)** | Anchored on `78ab1ed22` (`55` patches) | Documented upstream delta audit + isolated test-rebase verdict + clean standalone upstreamable patchsets in `patches/upstream_prs/` (if warranted) |
| **Gate 1 Uninterrupted D3cold** | `3/3` profiles PASS (`0.0 MiB` active swap) | All active Phase 16 profiles PASS (`0.0 MiB` active swap, `mmproj_unloaded=true` for lazy profiles, clean wakeup) |
| **Gate 2 Full Parity** | `25,721 / 25,721` Vulkan1 + bit-exact `t2`/`t3` | **`100%` `test-backend-ops -b Vulkan1` (`rc=0`)** + bit-exact `t2`/`t3` + 4-slot concurrent `temp=0.6` stress (`0` errors) |
| **Gate 4 60-Min Guarded Soak** | `1,124/1,124` (`-0.06%`, `0.0 MiB` swap) | `100%` pass, `0` errors/trips, `0.0 MiB` swap, flat GTT, `< 1%` drift, `idle_recovered: true` |

---

## 3. Ordered Track Specifications

### Pre-Flight (`16.0`) — Push & Tag `qwen4-opt15-rc1` (Run First)
1. Verify `git status` is clean of unintended staged files and push `main` (`b7e180c`+) to `origin` (`git push origin main`).
2. Create and push an annotated tag `qwen4-opt15-rc1` on `b7e180c` (`git tag -a qwen4-opt15-rc1 b7e180c -m "..." && git push origin qwen4-opt15-rc1`).
3. Confirm live `disiri-llama-server.service` is healthy on `qwen4_opt15_dynamic_t2cd` before beginning guarded experiments (stopping it whenever running guarded R9700 benchmarks, and always restoring it afterward).

---

### Track 1 (`16A`) — Hermes Intelligence Integration & Verifier-Guided TTS (Run Second)
**Goal**: Turn Phase 15's proven `+10..+20 pp` test-time scaling gains into automatic daily Hermes intelligence and close the `60% → 70%` (`oracle@4`) verifier gap without changing model weights.

1. **16A-1 — Close the Verifier Gap (`Bo2 → Stderr-Guided Bo2 Repair` & CodeT Self-Tests)**:
   - Extend `scripts/bench_tts_best_of_2.py` (or create `scripts/bench_tts_repair.py`) to benchmark two high-leverage strategies on `LCB v6` Med+Hard (`n=40`, `UD-Q4_K_XL`, `t2_w0.20`, `reasoning_budget=12288`):
     - **Arm 1 — 2-Stage Iterative Repair on `2×64K` (Fits Live Default!)**: Stage 1 generates `k=2` parallel candidates; run public tests in sandbox. If any candidate passes, return immediately (fast path, `~55%` of problems!). If BOTH fail, feed the best candidate's code + exact failing test input/expected/actual/stderr into Stage 2 (`k=2` parallel targeted repair candidates, `reasoning_budget=8192`) and verify again.
     - **Arm 2 — CodeT Self-Generated Edge-Case Cross-Voting (`4×32K` or `2×64K`)**: When `>= 2` candidates pass public tests (the exact failure mode that caused `4/40` `Bo4` losses vs `oracle@4`!), prompt a fast `T=1` pass to synthesize `5–10` boundary/corner-case `assert` tests from the problem statement and pick the candidate passing the highest consensus cluster of `(public + self-generated)` tests.
   - **Promotion Gate**: Keep and integrate into `scripts/hermes_tts_solve.py` ONLY if verified pass@1 beats Phase 15 Bo2 (`22/40 = 55%`) on `2×64K` by `>= +5 pp` (`>= 24/40`) and/or beats Phase 15 Bo4 (`24/40 = 60%`) by `>= +5 pp` (`>= 26/40 = 65%`) with reasonable wall time.
2. **16A-2 — Certify & Register `qwen4_opt15_udq4_4x32k` (`UD-Q4_K_XL` `4×32K`)**:
   - Run Gate 1 uninterrupted 20s D3cold + 4-slot concurrent smoke on `UD-Q4_K_XL` (`--parallel 4 --ctx-size 131072`, `context_length: 32768`, lazy `60s` CPU Vision).
   - Register `qwen4_opt15_udq4_4x32k` (and `qwen4_opt16_udq4_4x32k` after `16E`) in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py` for accuracy-max Best-of-4 coding sprints.
3. **16A-3 — Native Hermes Skill & Adaptive `reasoning_budget` Wiring**:
   - Upgrade `scripts/hermes_tts_solve.py` with the winning `16A-1` strategy (`--mode code-repair`, `--mode code-codet`, `--mode math`, `--reasoning-budget`, `--escalate`).
   - Create a clean Hermes skill under `$HOME/.hermes/skills/software-development/disiri-tts-solve/SKILL.md` documenting when and how Hermes invokes `hermes_tts_solve.py` against `http://127.0.0.1:8080/v1`, including:
     - Fast interactive chat / tool calls: default `reasoning_budget: 896` (`T=1` for non-thinking, `T=2+CD` for thinking).
     - Deep algorithmic coding / math / architecture tasks: per-request `reasoning_budget: 12288` (via Patch `0053` alias) or `hermes_tts_solve.py --escalate --repair`.
     - Multi-agent / Best-of-4 bursts: switching to `qwen4_opt15_udq4_4x32k` or `qwen4_opt15_iq3s_4x64k`.
   - Live-verify end-to-end against active `disiri-llama-server.service` (`T=1`, `T=2+CD`, `code-repair`, and `math` majority vote).

---

### Track 2 (`16B`) — Mid-Batch `n = 6..24` Multi-Slot / Swarm RDNA 4 Vulkan Kernels (Run Third)
**Goal**: Accelerate 4-to-8-slot concurrent decode (`ubatch n = 6..24` under `D=2` MTP) from `223–240 tok/s` toward `300–400+ tok/s` aggregate without regressing single-slot `n = 1..3` decode or `n >= 64` prefill.

1. **16B-1 — Exact `GGML_VK_PERF_LOGGER=1` Attribution at `n = 6, 12, 16`**:
   - Capture GPU op-level profiles at `n = 6` (`2`-slot `D=2` MTP), `n = 12` (`4`-slot `D=2` MTP), and `n = 16` (`4`-slot `D=3`/prompt-lookup or `8`-slot `D=1`) on BOTH `UD-Q4_K_XL` and `GSQ-RCO IQ3_S`.
   - Quantify exact `ms/step` spent in:
     1. `MUL_MAT_ID` / `MUL_MAT_ID_GLU` / `MUL_MAT_ID_MUL` (`Q4_K`, `Q5_K`, `Q6_K`, `IQ3_S`, `IQ3_XXS`)
     2. Dense `Q8_0` projections (`Q8_0_HC_PRE_GATED`, `Q8_0_HC_DOWN_SILU`, `Q8_0_GATE_UP_SILU`, `Q8_0` attention/GDN projections)
     3. Multi-sequence `LIGHTNING_INDEXER`, `GATED_DELTA_NET`, and `FLASH_ATTN_EXT`
2. **16B-2 — Multi-Column `B`-Reusing Wave32 Grouped `MUL_MAT_ID` / `MUL_MAT_ID_GLU` (or Skinny `32×64` WMMA Tile for `n ∈ [6..24]`)**:
   - Currently, `mul_mat_vec_id_grouped_qk_q8_1.comp` processes `1` token column per workgroup invocation (re-reading expert weights from GDDR6 for every token in `n = 6..16` that routes to the same expert), while `mul_mm_id` WMMA tiles (`128×64`) only kick in for larger `n` where per-expert token count is large.
   - Measure real expert token-sharing histogram at `n = 12` (256 experts × top-8 = 96 expert-token pairs → average ~0.375 tokens/expert overall, but hot experts receive `2–6` tokens per `n=12` batch!) and implement:
     - **Batched multi-column grouped Wave32 `MUL_MAT_ID` / `MUL_MAT_ID_GLU`** (processing `2–4` tokens routed to the same expert in a single weight read using `q8_1` `B` registers), AND/OR
     - **Skinny `KHR_coopmat` `mul_mm_id` tile** if profiling shows dense non-MoE or shared-expert layers dominate at `n = 12`.
3. **16B-3 — Extend `q8_0_matvec_dp4a.comp` (`0026`) & Fused `Q8_0` Kernels to `n = 6..16`**:
   - Right now `q8_0_matvec_dp4a.comp` is strictly gated to `n == 4` (falling back to `quantize_q8_1` + `mul_mat_vecq` or `mul_mm` at `n = 6..16`!).
   - Extend `q8_0_matvec_dp4a.comp` (plus check `q8_0_gate_up_silu.comp`, `q8_0_hc_pre_gated.comp`, `q8_0_hc_down_silu.comp`) with register-tiled multi-column `B` (`NUM_COLS = 2..4` or `loop over col blocks`) for `n ∈ [5..16]` where weight reuse across `4` tokens cuts GDDR6 bandwidth by up to `4×` on all `40×` shared experts, `80×` HC projections, and `40×` attention/GDN dense weights!
4. **Strict `16B` Promotion Gate**:
   - `100%` `test-backend-ops -b Vulkan1` parity (`rc=0`) + `verify_loop_math.py` bit-exact `t2`/`t3`.
   - **`>= +20%` 4-slot concurrent aggregate decode** on `UD-Q4_K_XL` `4×32K` (`>= 268 tok/s`) and/or `GSQ-RCO IQ3_S` `4×64K` (`>= 288 tok/s`) measured with live 4-slot concurrent benchmark (and improved `Bo4` wall time!).
   - **`0.0%` (`±0.5%`) regression** on single-slot `tg128`, `p2048`/`p8192`, `qualify10`, `phase6_suite`, `code_edit_spec`, and `hermes_mixed_depth`. Revert any sub-kernel that misses these bars.

---

### Track 3 (`16C`) — Upstream `llama.cpp` Rebase Audit & Clean Upstreamable PR Patchsets (Run Fourth)
**Goal**: Avoid drifting indefinitely on `78ab1ed22` and evaluate whether upstream `ggml-org/llama.cpp` has landed useful Vulkan/RDNA 4/Qwen4/server improvements worth rebasing onto—plus extract clean upstreamable patchsets.

1. **16C-1 — Upstream Delta Audit (`78ab1ed22..origin/master`)**:
   - Fetch latest upstream `ggml-org/llama.cpp` on the build host (read-only fetch; **NEVER push to upstream!**).
   - Inspect commit log touching `ggml/src/ggml-vulkan/`, `src/models/qwen4*.cpp`, `src/llama-context.cpp`, `common/speculative.cpp`, and `tools/server/`.
   - Classify which of our 55+ patches have been superseded/simplified upstream vs which remain unique RDNA 4 wins.
2. **16C-2 — Isolated Test-Rebase & Decision Gate**:
   - Only if the audit identifies concrete upstream gains (e.g., new Vulkan coopmat2/RDNA4 improvements, upstream Qwen4 fixes, or server/MTP fixes), create an isolated branch `qwen4-opt16-rebase` on the build host, rebase cleanly, run `test-backend-ops -b Vulkan1` + ABBA `llama-bench` vs `qwen4-opt15-rc1` + `qualify10` + `code_edit_spec`.
   - **Promote the rebased tree ONLY IF** `100%` Vulkan1 parity AND `>= 0%` (zero regression) across ABBA, `qualify10`, `phase6_suite`, `hermes_mixed_depth`, and `code_edit_spec`. Otherwise document the audit findings in `runs/phase16_opt16/16c/upstream_audit.md` and keep `78ab1ed22` as the stable base for `qwen4-opt16-rc1`.
3. **16C-3 — Curate Upstream-Ready Standalone Patchsets**:
   - Export clean, self-contained, minimal-diff patchsets (without Qwen4-private coupling) into `patches/upstream_candidates/` for the top portable wins:
     1. `IQ3_S` / `IQ3_XXS` `LOAD_VEC_A=8` + fused `mul_mm_id_glu_cm1`
     2. `POSIX_FADV_DONTNEED` `--load-mode none` page-cache eviction (`0030`)
     3. Lazy CPU `--mmproj-idle-unload` (`0049`)
     4. `reasoning_budget` alias & `-1` override (`0053`)

---

### Track 4 (`16D`) — Frontier Model / Dual-Model Co-Residency Evaluation (Optional / Time-Boxed)
Run only after `16A`–`16C` are complete (or skip straight to `16E` if no candidate model is staged locally):
- **Option 4a — Dual-Model Co-Residency on `iq3s_4x64k` (`10 GiB` Free VRAM)**: Test co-hosting a lightweight local embedding/reranker or fast draft/helper server alongside `qwen4_opt16_iq3s_4x64k` under strict Gate 1 zero-swap D3cold verification (`>= 2,500 MiB` free VRAM remaining, `0.0 MiB` swap).
- **Option 4b — New Frontier Checkpoint Eval**: If a newer Qwen4 or RDNA 4 MoE GGUF is present in `$HOME/Models/`, run our standardized Step 1 battery (Gate 1 D3cold + warm `llama-bench` + `qualify10` + paired `16K` `n=90`) and compare apples-to-apples against `UD-Q4_K_XL` and `GSQ-RCO IQ3_S`.

---

### Track 5 (`16E`) — Clean Release `qwen4-opt16-rc1`, 4-Gate Certification, Publish, Push & Cutover (Run Last)
1. Clean Release build `build-opt16-rc1` (`-DGGML_CCACHE=OFF`, portable AVX2, Vulkan SDK `1.4.363+`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`).
2. Stage binaries + `SHA256SUMS` to `builds/qwen4-opt16-rc1/` and `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt16-rc1/`.
3. **Full 4-Gate Certification** on primary **`qwen4_opt16_dynamic_t2cd`** (`UD-Q4_K_XL` `2×64K`) + Gate 1/3 certification of **`qwen4_opt16_udq4_4x32k`**, **`qwen4_opt16_iq3s_4x64k`**, and **`qwen4_opt16_iq3s_2x128k`**:
   - **Gate 1**: Uninterrupted 20s/65s idle D3cold + lazy/GPU Vision wakeup (`0.0 MiB` active swap).
   - **Gate 2**: Full `test-backend-ops -b Vulkan1` (`100%`, `rc=0`) + `verify_loop_math.py` (`t2`/`t3`) + 4-slot concurrent `temp=0.6` stress (`0` errors).
   - **Gate 3**: ABBA vs `qwen4-opt15-rc1`, `0K..49K` scaling, `22/22` (`qualify10` + `qualify12`), `phase6_suite` (`T=1` & `dynamic_t2cd`), `5/5` consecutive `dual_32k`, `5/5` mixed-depth `hermes_cache` (`0` leaks), `quality24`, `bench_code_edit_spec.py --multiturn` (`6/6` bit-exact), and 4-slot concurrent aggregate throughput (`UD-Q4` `4×32K` + `IQ3_S` `4×64K`).
   - **Gate 4**: 60-minute guarded soak (`100%` pass, `0` errors/trips, `< 1%` drift, `0.0 MiB` swap, flat GTT, `idle_recovered: true`).
4. Export unified patches `0056+` into `patches/`, register `qwen4_opt16_*` profiles in `disiri_model_ctl.py` (retaining ALL Phases 10–15 profiles intact), update `.gitignore`, `QWEN4_R9700_OPTIMIZATION_REPORT.md`, and `README.md`, pass strict privacy/binary/`.log`/`.ckpt.json` audit, commit cleanly on `main`, push `main` + tag `qwen4-opt16-rc1`, and cut over `disiri-llama-server.service` + Hermes with live `/health`, `/props`, `T=1`, `T=2+CD`, `reasoning_budget`, concurrent `temp=0.6`, Vision, and Hermes TTS skill verification.

---

## 4. Hard Invariants & Proven Dead Ends (Do NOT Retry)

### Hard Invariants
1. Zero OS/driver/kernel/firmware edits; never edit existing GGUFs in place.
2. Never push to external upstream `llama.cpp` remotes (branch `qwen4-opt16` locally off `e9143e01e` on build host; export unified `.patch` files `0056+` into `patches/`).
3. Always configure CMake with Vulkan SDK `1.4.363+`, `-DGGML_CCACHE=OFF`, portable AVX2.
4. Always stop `disiri-llama-server.service` before guarded R9700 runs (`<= 512 MiB` VRAM idle) and **ALWAYS restore/cut over `disiri-llama-server.service` and verify `/health` OK when done**.
5. Preserve `--load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50` (`0.0 MiB` active swap, D3cold safe), keep all committed repo files strictly free of hardcoded local user paths (`/home/<user>`), private hostnames/IPs, secrets, `.log` files, `.ckpt.json` files, or compiled binaries.

### Proven Dead Ends (Phases 5–15 — Do NOT Re-Attempt)
- Static/adaptive `D=3` linear MTP, confidence-gated `D=2↔3`, or 1-branch top-2 MTP tree (GDN `rs_replay` state cost).
- Short-span (`< 12`-token) or current-turn-indexed naive prompt-lookup (haystack / JSON boilerplate regressions).
- Native `Q8_0` direct unpack inside `flash_attn_sparse_union_cm1.comp` (`14A`).
- Global `UD-Q5_K_M` or `+1.1–2.2 GiB` selective hybrid GGUFs (`12C`, `14C`: breaks Gate 1 zero-swap D3cold on 64 GiB host).
- Micro-tuning `< 100 us/step` single-slot decode ops (`13B-2` atomic router, `10C-2` `ARGMAX`, `9A-3` CPU engram overlap, `12A-2` HC WMMA prefill).
- `--loop-cd-mode thinking`, EchoLock `r_t`, truncating `t3` sidecar weights to `T=2`, or simultaneous dual-sidecar `T=3` default (`14B-2`).
- **Phase-split temperature (`think_temp=0.9 / answer_temp=0.6`) under thinking budget (`15A-3`)**: strictly lost `-5.56 pp` (`63/90` vs `68/90`) and `+17%` wall time vs uniform `temp=0.6` + `reasoning_budget=12288`.
- **Copying `iq3s_grid` (2 KB) to LDS inside every 2-row Wave32 WG (`15C`)**: regressed `n=1` `IQ3_S` decode `-2%`; keep zero-LDS L1-cached `iq_grid[]` reads + `min_batch=2` for `IQ3` `for_glu`.
