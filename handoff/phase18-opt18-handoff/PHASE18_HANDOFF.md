# Phase 18 Handoff Package — `qwen4-opt18` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt17-rc1`** (`llama.cpp` commit `f7d35daee`, 61-patch series `0001..0061` on upstream `78ab1ed22`, repo commit `149c0d6` on `main`, tagged `qwen4-opt17-rc1`, manifest in `runs/phase17_opt17/MANIFEST.json`).  
**Target Host**: AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, Mesa RADV `Vulkan1`), Ryzen 9 9950X (`Vulkan0` RDNA 2 iGPU UMA), `59.2 GiB` DDR5 RAM, `8.0 GiB` swap.  
**Current Live Production Profile (`qwen4_opt17_t1_mtp1207`)**: `Qwen4-35B-A3B` (`UD-Q4_K_XL` `mtp1207` `df7f699d...` `23.02 GiB` VRAM + `engram-Q8_0` `20.27 GiB` CPU RAM + embedded `1207` `Q5_K` MTP `D=4` with `DVM3` + `--spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14` + pure `T=1` Stock + always-on zero-VRAM `60s` lazy CPU Vision `mmproj-BF16.gguf`), `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50 --spec-type draft-mtp --spec-draft-n-max 4 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14 --backend-sampling`).

**Mission**: With low-level Vulkan kernel optimization on Qwen4-35B-A3B now saturated near the R9700's `640 GB/s` GDDR6 bandwidth ceiling (both Track `17C` micro-optimizations regressed primary paths and were reverted), Phase 18 (`qwen4-opt18`) pivots cleanly to the **three highest-ROI remaining engineering tracks**, executed in strict dependency order:
1. **Track 1 (`18A` — Surgical Engine Polish: Context-Adaptive Long-Context `D` Cap & Zero-Restart Hybrid `T=1`/`v2.2 T=3` Evaluation — Run First)**:
   - Close the single remaining throughput tradeoff uncovered in Phase 17A (`D=4` wins `< 16K` by `+6..10%`, while `D=2` is `+18–21%` faster on `32K/49K` haystack recall `128.7 / 143.3` vs `109.3 / 118.8 tok/s` because `32K–49K` KV attention scales linearly with `D+1`) via a minimal, lossless `--spec-draft-longctx-pos` / `--spec-draft-longctx-n` cap (`0062`).
   - Evaluate a zero-restart hybrid profile (`--loop-adapter loop_qwen4_35b_v22_t3.gguf --loop-depth 1 --loop-cd-omega 0.20`, NO `--loop-auto-thinking`) allowing default `T=1` even on thinking turns with per-request `"loop_depth": 3` escalation for structured planning/bug-repair.
2. **Track 2 (`18B` — Agentic Verifier-Guided TTS, Repo Workflow Integration & `Bo4+Repair` Scaling — Run Second)**:
   - Upgrade `scripts/hermes_tts_solve.py` with **workspace-aware multi-file patch/verification (`--repo-dir`, clean snapshot/rollback)** and **adaptive `1× Fast → 2× Parallel Repair` escalation**, measuring accuracy vs wall-clock savings on `LCB v6` Med+Hard (`n=40`, `2×64K`).
   - Benchmark **`Bo4 + Repair`** (`k=4`, `reasoning_budget=12288`) on our upgraded `4-slot` `mtp1207` tiers (`UD-Q4 4×32K` & `IQ3_S 4×64K`, `316–340 agg tok/s`) on `LCB v6` Med+Hard (`n=40`) to establish the local R9700 accuracy ceiling (`>= 30/40 = 75%` target).
   - Upgrade the native Hermes skill (`disiri-tts-solve` `v3.0.0`) and run an end-to-end live multi-file repo bug-fix test against `http://127.0.0.1:8080/v1`.
3. **Track 3 (`18C` — Upstream `llama.cpp` PR Patchset Refresh, Expansion & Submission Pack — Run Third)**:
   - Re-verify our 4 existing standalone patchsets against latest upstream `ggml-org/llama.cpp` `master` (read-only fetch; NEVER push to external upstream remotes) AND extract 2 new high-value standalone PR patchsets: (5) zero-spill RDNA 4 `n=5..12` mid-batch `Q8_1` matvec (`0056`), and (6) strict `min>=12` prompt-lookup + context-adaptive long-ctx `D` cap (`0051`/`0054`/`0062`).
   - Verify all 6 patchsets with `git apply --check`, isolated clean builds, and targeted parity checks, and publish ready-to-review PR descriptions + benchmark tables in `patches/upstream_candidates/PR_DESCRIPTIONS.md`.
4. **Track 4 (`18D` — Clean Release `qwen4-opt18-rc1`, Full 4-Gate Certification, Publish, Push & Cutover — Run Last)**:
   - Stage `builds/qwen4-opt18-rc1/` (if `0062` is promoted) + export `patches/0062-*.patch`, complete full 4-Gate certification (Gate 1 D3cold across all active Phase 18 profiles, Gate 2 full `test-backend-ops -b Vulkan1` + `v2.2` math + 4-slot `temp=0.6`, Gate 3 `22/22` + `phase6_suite` verifying recovered `32K/49K` decode + `5/5 dual_32k` + `5/5 hermes_cache` + `6/6 code_edit_spec`, Gate 4 60-minute guarded soak), register `qwen4_opt18_*` profiles (retaining ALL Phases 10–17 profiles intact), pass privacy/binary/log audit, push `main` + tag `qwen4-opt18-rc1`, and cut over `disiri-llama-server.service` + Hermes with live verification.

---

## 1. Empirical Baseline (`qwen4-opt17-rc1`, Commit `149c0d6`, `llama.cpp` `f7d35daee`)

| Metric (`qwen4-opt17-rc1`, Certified & Live) | Primary Default (`qwen4_opt17_t1_mtp1207`, `UD-Q4` `2×64K`, `D=4`) | Multi-Slot & Opt-In Tiers (`v22_t3_2x64k`, `udq4_4x32k`, `iq3s_4x64k`, `iq3s_2x128k`) |
|---|---|---|
| **Gate 1 Uninterrupted Idle D3cold (`5/5` PASS)** | **`5,808.7 MiB` free VRAM**, `88.4 MiB` GTT, `0.0 MiB` active swap, `mmproj_unloaded=true`, `1.89 s` wake | `4,254.9` (`v22_t3`) / `5,858.2` (`udq4_4x32k`) / `11,614.0` (`iq3s_4x64k`) / `10,226.6 MiB` (`iq3s_2x128k` + GPU Vision) |
| **Gate 2 Full Parity (`100%`)** | **`25,721 / 25,721` Vulkan1** (`rc=0`) + `6/6` `mtp1207` bit-exact | `v2.2` `t2`/`t3` bit-exact (`verify_loop_math.py`) |
| **4-Slot Concurrent Aggregate Decode (`D=2`, `n=12`)** | — | **`UD-Q4 4×32K`**: `315.98` agg / `368.94` sum (`temp=0.6`), **`339.86` / `382.71`** (`temp=0`); **`IQ3_S 4×64K`**: `301.85` / `351.03` (`temp=0.6`), **`340.11` / `388.91`** (`temp=0`) |
| **`22/22` Holdout + `3/3` Smokes** | **`213.60` mean / `259.88` peak (`q10`), `23.725 s` (`q12`, peak `282.5`)**, `json 225.5` | `IQ3_S q10`: **`230.22` mean / `276.5` peak** (`D=4`); `v2.2 T=3 q10`: **`138.28 tok/s`** |
| **Server `32K` / `49K` / `dual_32k` / JSON (`phase6_suite`)** | `32K`: `4,076 pp / 109.25 tg` (`D=4`); `49K`: `4,061 pp / 118.84 tg` (`D=4`); `5/5 dual_32k`: `18.56–18.87 s`; JSON: **`233.3 tok/s`** | *(Phase 16 `D=2` reference: `32K 128.66 tg`, `49K 143.32 tg` — Track `18A-1` recovery target!)* |
| **Code-Edit & Multi-Turn Lookup (`N=14`, `D=4`, `temp=0`)** | **`279.70` off (`+40.5%`) / `513.91` on / `620.50 tok/s` MT (`6/6` bit-exact)** | `IQ3_S`: `238.26` off / `517.39` on / `611.63 tok/s` MT (`6/6` bit-exact) |
| **Hermes Cache (`T=1` & `v2.2 T=3` Mixed-Depth `A..E`)** | `T=1`: `A 55.3 ms` (`99.47%`), `B 72.2 ms` (`99.25%`), `D 59.6 ms` (`99.84%`) | `v2.2 T=3` mixed-depth: **`5/5` PASS (`98.94%` 11K, `0` leaks, `t1_json 288.0 tok/s`)** |
| **Live `2×64K` TTS (`LCB v6` Med+Hard `n=40`)** | **`28/40` (`70.0%` `rep_short`, Med `19/20 = 95%`, Hard `9/20 = 45%`, `96.53 s` mean wall)** | `n=90` single-shot `budget=12288`: `T=1` `62/90` (`43.7 s`) vs `v2.2 T=3` `61/90` (`68.8 s`, `p=1.00`) |
| **Structured Planning & Bug-Repair (`n=40`)** | `T=1`: `37/40` (`92.5%`, `97.2 s` tot) | **`v2.2 T=3+CD` (`ω=0.20`): `39/40` (`97.5%`, planner `+10 pp`, `-33.6%` med HEFix think, `p=0.0139`)** |
| **Gate 4 60-Minute Guarded Soak** | **`1,924 / 1,924` PASS (`197.92→198.27 tok/s`, `+0.18%`, `5,644.2 MiB` free VRAM, `93.1 MiB` GTT, `0.0 MiB` swap, `261.88 Wh`)** | — |

**Registered Phase 17 Profiles in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py`** (plus all retained Phases 10–16 profiles):
- `qwen4_opt17_t1_mtp1207` (`UD-Q4_K_XL mtp1207`, `2×64K`, `T=1`, `D=4`, current live default)
- `qwen4_opt17_v22_t3_2x64k` (`UD-Q4_K_XL mtp1207`, `2×64K`, `v2.2 T=3+CD ω=0.20`, `--loop-auto-thinking`, `D=4`)
- `qwen4_opt17_udq4_4x32k` (`UD-Q4_K_XL mtp1207`, `4×32K`, `T=1`, `D=2`)
- `qwen4_opt17_iq3s_4x64k` (`GSQ-RCO IQ3_S mtp1207`, `4×64K`, `T=1`, `D=2`)
- `qwen4_opt17_iq3s_2x128k` (`GSQ-RCO IQ3_S mtp1207`, `2×128K`, `T=1`, `D=4`, GPU-resident Vision)

---

## 2. Phase 18 Targets & Promotion Gates

| Metric | Phase 17 Baseline (`qwen4-opt17-rc1`) | **Phase 18 Target (`qwen4-opt18-rc1`)** |
|---|---|---|
| **Long-Context `32K` / `49K` Decode (`18A-1`)** | `109.25` (`32K`) / `118.84 tok/s` (`49K`) at fixed `D=4` | **`>= 125` (`32K`, `>= +14%`) / `>= 138 tok/s` (`49K`, `>= +16%`)** with `0.0%` (`±0.5%`) regression on `< 16K` (`q10`, `q12`, JSON) & `6/6` SHA-256 bit-exact `code_edit_spec` |
| **Hybrid Zero-Restart `T=1`/`v2.2 T=3` (`18A-2`)** | Separate restart to switch `t1_mtp1207` ↔ `v22_t3_2x64k` | Optional `default_depth=1` profile certified (`0.0%` `T=1` regression, `0` cross-depth leaks, Gate 1 D3cold PASS) |
| **Adaptive `1× → 2× Repair` TTS Latency (`18B-1`)** | Always-`Bo2+Repair`: `28/40` (`70.0%`) at `96.5 s` mean wall | **`>= 26/40` (`>= 65.0%`) at `<= 78 s` mean wall (`>= -19%` faster)** + working multi-file `--repo-dir` patch & clean git rollback |
| **4-Slot `Bo4 + Repair` Sprint Ceiling (`18B-2`)** | `28/40` (`70.0%`) via `Bo2+Repair` (`2×64K`) | **`>= 30/40` (`>= 75.0%`, Hard `>= 11/20 = 55%`)** on `UD-Q4 4×32K` / `IQ3_S 4×64K` (`k=4`, `budget=12288`) |
| **Upstream `llama.cpp` PR Patchsets (`18C`)** | 4 verified patchsets against `a9d9b7e28` | **6 standalone patchsets** (`01..06`) verified with `git apply --check` + clean build + targeted parity against latest upstream `master` + ready-to-open `PR_DESCRIPTIONS.md` |
| **Gate 1–4 Full Certification (`18D`)** | `5/5` Gate 1, `25,721/25,721` Gate 2, `22/22` Gate 3, `1,924/1,924` Gate 4 | `100%` Gate 1 (`0.0 MiB` active swap), `100%` Gate 2 (`rc=0`), `100%` Gate 3 (with recovered `32K/49K` decode), `100%` Gate 4 60-min soak (`< 1%` drift, `0.0 MiB` swap, `idle_recovered: true`) |

---

## 3. Ordered Track Specifications

### Track 1 (`18A`) — Surgical Engine Polish: Context-Adaptive Long-Context `D` & Zero-Restart Hybrid Profile (Run First)
**Goal**: Land the single clean engine improvement justified by Phase 17 data (`18A-1`) and evaluate a zero-restart hybrid `T=1`/`v2.2 T=3` profile (`18A-2`), keeping patches `0001..0061` strictly intact and reverting immediately if any gate regresses.

1. **18A-1 — Context-Adaptive MTP Draft Length (`Patch 0062`)**:
   - **Root Cause**: On `UD-Q4_K_XL` `mtp1207`, `D=4` (`n=5` verify) boosts `< 16K` tasks (`+6.1%` thinking, `+9.8%` sustained JSON, `213.6` `q10`, `23.7 s` `q12`), whereas at `32K–49K` context, FlashAttention over the `32K–49K` KV cache scales linearly with `n = D+1` while haystack acceptance plateaus around `2.1–2.2 tok/step`, costing `-15%..-17%` decode speed vs `D=2` (`109.3 / 118.8` vs `128.7 / 143.3 tok/s`).
   - **Implementation** (branch `qwen4-opt18` locally off `f7d35daee` on the build host):
     - Add two clean CLI flags in `common/common.h` & `common/arg.cpp`:
       - `--spec-draft-longctx-pos N` (default `24576`, `0 = disabled`)
       - `--spec-draft-longctx-n D` (default `2`, clamped to `1..draft.n_max`)
     - In `common/speculative.cpp` (`common_speculative_impl_draft_mtp::draft`), right before calling the MTP draft loop (leaving the strict `min >= 12` prompt-lookup fast-path untouched!), compute:
       ```cpp
       const int32_t eff_n_max = (params.longctx_pos > 0 && (int32_t) dp.prompt->size() >= params.longctx_pos)
           ? std::min(dp.n_max, params.longctx_n)
           : dp.n_max;
       ```
       and cap linear MTP drafting for that slot to `eff_n_max`!
     - Note: Verify `need_n_rs_seq()` still allocates for `max(draft.n_max, mtp_lookup_max)` = `14` (`0 MiB` VRAM change) and check `dp.prompt->size()` reflects the true current sequence length (including KV prefix + generated tokens).
   - **Ablation & Promotion Gate**:
     - Test `--spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2` vs `3` vs `0 (off)` on `phase6_suite` (`ctx_32k`, `ctx_49k`, `dual_32k`, Thinking, Sustained JSON), `qualify10`, `qualify12`, and `code_edit_spec --multiturn` (`D=4`).
     - Also test `ctx_108k` haystack on `GSQ-RCO IQ3_S 2×128K` (`D=4` with adaptive long-ctx `D=2`)!
     - **Promote ONLY if**: `ctx_32k >= 125 tok/s`, `ctx_49k >= 138 tok/s`, `0.0%` (`±0.5%`) regression on `qualify10` / `sustained_json` / `dual_32k`, `6/6` SHA-256 bit-exact `code_edit_spec`, and `100%` `test-backend-ops -b Vulkan1` parity. Export unified patch `patches/0062-qwen4-opt18a-context-adaptive-mtp-draft-n-max.patch`.
2. **18A-2 — Zero-Restart Hybrid `T=1` + Per-Request `v2.2 T=3` Profile Evaluation**:
   - Test launching `llama-server` with `--loop-adapter loop_qwen4_35b_v22_t3.gguf --loop-depth 1 --loop-cd-omega 0.20` (explicitly **omitting** `--loop-auto-thinking`)!
   - Verify:
     1. Default thinking AND non-thinking turns execute at `T=1` (`0.0%` throughput regression vs pure `T=1` without `--loop-adapter` on `qualify10` and `phase6_suite`).
     2. Explicit per-request `"loop_depth": 3, "loop_cd_omega": 0.20` triggers `v2.2 T=3+CD` seamlessly on the exact same server instance (`0` restart).
     3. `bench_hermes_cache.py --test-mixed-depth` passes `5/5` with **`0` cross-depth KV/GDN leaks**.
     4. Gate 1 D3cold passes (`~4.25 GiB` free VRAM, `0.0 MiB` active swap, `mmproj_unloaded=true`).
   - **Decision**: Keep pure `qwen4_opt18_t1_mtp1207` (`5.81 GiB` free VRAM) as the primary live default unless the hybrid profile matches `T=1` speed within `±0.5%` AND user/operational preference favors zero-restart per-request `T=3` (register `qwen4_opt18_hybrid_t1_v22` as an opt-in profile regardless if all 4 checks pass!).

---

### Track 2 (`18B`) — Agentic Verifier-Guided TTS, Multi-File Repo Workflows & `Bo4+Repair` Scaling (Run Second)
**Goal**: Turn our proven Phase 17 `T=1 + mtp1207` `Bo2+Repair` breakthrough (`28/40 = 70.0%` on LCB Med+Hard) into a daily-driver Hermes engineering workflow AND measure the local R9700 4-slot `Bo4+Repair` ceiling.

1. **18B-1 — Adaptive `1× → 2× Repair` Escalation & Multi-File Repo Mode in `scripts/hermes_tts_solve.py`**:
   - **Adaptive Escalation (`--escalate`)**: Fix/upgrade `--escalate` on `T=1` so `code-repair --escalate` executes:
     - **Stage 0**: Single fast `T=1` candidate (`reasoning_budget=12288`, `max_tokens=16384`). Run `--test-cmd`. If **PASS**, return immediately (`1.0×` wall time!).
     - **Stage 1 (only on Stage 0 FAIL)**: Feed Stage 0's failing code + stdout/stderr into `k=2` parallel `T=1` stderr-guided repair candidates (`repair_budget=8192`) — optionally mixing `1` fresh solve + `1` targeted repair (ablate `2× repair` vs `1× fresh + 1× repair`!).
     - **Stage 2 (optional `--escalate-t3`)**: When connected to `qwen4_opt18_hybrid_t1_v22` or `v22_t3_2x64k`, allow `--escalate-t3` to run a structured `v2.2 T=3+CD` bug-fix pass on persistent failures!
   - **Workspace-Aware Multi-File Repo Mode (`--repo-dir`)**:
     - Add `--repo-dir <path>` + `--patch-mode unified-diff|file-blocks` so `hermes_tts_solve.py` can evaluate candidate edits inside isolated temporary `git worktree` (or clean `cp -a` / `git diff` snapshot) sandboxes, execute real repo test commands (`pytest`, `ctest`, `cargo test`, `npm test`), clean up failed worktrees with **zero dirtying of the user's working tree**, and apply ONLY a verified-passing patch (or write `--out-patch`)!
   - **Benchmark (`runs/phase18_opt18/18b1/`)**: Run adaptive `1× → 2× Repair` (`scripts/bench_tts_repair.py --adaptive`) on `LCB v6` Med+Hard (`n=40`, `2×64K`, `T=1`, `reasoning_budget=12288`) and compare directly against Phase 17B always-`Bo2+Repair` (`28/40 = 70.0%`, `96.53 s` mean wall) on accuracy, mean wall-clock time, and GPU Wh/problem!
2. **18B-2 — 4-Slot `Bo4 + Repair` Sprint Benchmark (`UD-Q4 4×32K` & `IQ3_S 4×64K`)**:
   - Run `scripts/bench_tts_repair.py --k 4 --arm t1 --spec-draft-n-max 2` on **`LCB v6` Med+Hard (`n=40`, `reasoning_budget=12288`, `repair_budget=8192`)** on:
     - `UD-Q4_K_XL mtp1207` (`4×32K`, `ctx=131072`) — primary accuracy-max sprint tier
     - Optionally `GSQ-RCO IQ3_S mtp1207` (`4×64K`, `ctx=262144`) — if `UD-Q4` `4×32K` hits any context-pressure edge or to compare `IQ3_S` vs `UD-Q4` at `k=4`!
   - Record `single`, `s1_shortest`, `repair_shortest`, `repair_codet`, `oracle_all`, `mean_total_wall_s`, `min_free_vram_mib`, and GPU Wh (`runs/phase18_opt18/18b2/`).
3. **18B-3 — Hermes Skill `v3.0.0` Upgrade & Live Multi-File Repo Bug-Fix Verification**:
   - Update `$HOME/.hermes/skills/software-development/disiri-tts-solve/SKILL.md` to `v3.0.0` documenting the adaptive `--escalate` ladder, multi-file `--repo-dir` sandbox mode, `Bo4+Repair` sprint results, and `qwen4_opt18_*` profiles.
   - Run a live end-to-end multi-file repo bug-fix smoke test (a self-contained temporary multi-file Python/C++ git repo in `/tmp/` with an intentional multi-file bug and `pytest` suite) through `hermes_tts_solve.py --repo-dir` against live `http://127.0.0.1:8080/v1`, verifying failed-attempt rollback and clean verified patch application (`runs/phase18_opt18/18b3/live_multifile_repo_verify.json`).

---

### Track 3 (`18C`) — Upstream `llama.cpp` PR Patchset Refresh, Expansion & Submission Pack (Run Third)
**Goal**: Prepare a spotless, up-to-date, cleanly tested upstream PR package against latest `ggml-org/llama.cpp` `master` so our highest-impact, architecture-general contributions can be submitted upstream cleanly — reducing long-term fork maintenance while **strictly respecting Hard Invariant #2 (NEVER push to external upstream remotes!)**.

1. **18C-1 — Read-Only Fetch & Upstream Drift Audit**:
   - On the build host, fetch latest `upstream/master` (read-only!) into an isolated scratch worktree (`wt-upstream-pr-check`) without modifying `qwen4-opt16` or `qwen4-opt18`.
   - Record upstream `HEAD` SHA and check whether any of our 4 existing candidates (`01..04`) were merged or need a clean rebase.
2. **18C-2 — Refresh `01..04` + Extract New Standalone PR Patchsets `05` & `06`**:
   - Refresh & verify with `git apply --check` against latest `upstream/master`:
     - **`01-load-mode-none-posix-fadv-dontneed.patch`** (Linux `POSIX_FADV_DONTNEED` chunked page-cache eviction under `--load-mode none`)
     - **`02-server-reasoning-budget-alias-override.patch`** (`reasoning_budget` alias + explicit `-1` per-request override)
     - **`03-server-lazy-mmproj-idle-unload.patch`** (`--mmproj-idle-unload <sec>` lazy on-demand `mmproj` with pure-text bypass)
     - **`04-vulkan-iq3s-iq3xxs-load-vec-a8.patch`** (`LOAD_VEC_A=8` + branchless sign decode for Vulkan coopmat1 `IQ3_S`/`IQ3_XXS`)
   - Extract & verify **2 new standalone patchsets** (zero Qwen4-private coupling!):
     - **`05-vulkan-rdna4-zero-spill-midbatch-q8-1.patch`**: Standalone extraction of `matvec_midbatch_q8_1.comp` (`Q8_0`/`Q6_K`/`Q5_K`/`IQ4_XS`, `n ∈ [5..12]`, `c6`/`c8`/`c12`, zero-spill L1-streaming) + dispatch hook in `ggml-vulkan.cpp` (WITHOUT Qwen4-private `HC_DOWN`/`GATE_UP` fusions!).
     - **`06-spec-mtp-strict-prompt-lookup-and-adaptive-longctx.patch`**: Standalone extraction of strict long-span (`--spec-mtp-lookup-min`, `--spec-mtp-lookup-max`) incremental multi-turn prompt-lookup fast-path + `18A-1` context-adaptive long-context draft cap (`--spec-draft-longctx-pos`, `--spec-draft-longctx-n`).
3. **18C-3 — Isolated Build & Parity Verification + PR Descriptions**:
   - For each patchset `01..06`, verify clean `git apply --check`, compile on latest `upstream/master` (at minimum a combined sanity build of all 6 on `wt-upstream-pr-check` + `test-backend-ops -b Vulkan1 -o MUL_MAT` for `04` & `05`), and record results in `runs/phase18_opt18/18c/upstream_pr_verification.json`.
   - Write `patches/upstream_candidates/PR_DESCRIPTIONS.md` with ready-to-paste titles, motivation, design summary, exact reproducible R9700 benchmark tables, and test evidence for all 6 PRs (strictly free of private hostnames, local paths, or secrets). Clean up `wt-upstream-pr-check` when done.

---

### Track 4 (`18D`) — Clean Release `qwen4-opt18-rc1`, Full 4-Gate Certification, Publish, Push & Cutover (Run Last)
1. If `18A-1` (`Patch 0062`) was promoted:
   - Clean Release build `build-opt18-rc1` on the build host (`-DGGML_CCACHE=OFF`, portable AVX2, Vulkan SDK `1.4.363+`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`), export `patches/0062-*.patch`, stage `builds/qwen4-opt18-rc1/` (and mirror to `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt18-rc1/`) + `SHA256SUMS`, and update `.gitignore` to track `!builds/qwen4-opt18-rc1/SHA256SUMS`.
   - Write complete `runs/phase18_opt18/MANIFEST.json`.
2. **Full 4-Gate Certification**:
   - **Gate 1**: Uninterrupted `65s`/`25s` idle D3cold + Vision wakeup across all active Phase 18 profiles (`qwen4_opt18_t1_mtp1207`, `qwen4_opt18_hybrid_t1_v22` [if promoted], `qwen4_opt18_v22_t3_2x64k`, `qwen4_opt18_udq4_4x32k`, `qwen4_opt18_iq3s_4x64k`, `qwen4_opt18_iq3s_2x128k`).
   - **Gate 2**: Full `test-backend-ops -b Vulkan1` (`100%`, `rc=0`, if rebuilt) + `verify_loop_math.py` (`v2.2` `t2`/`t3`) + 4-slot concurrent `temp=0.6` stress (`UD-Q4 4×32K` + `IQ3_S 4×64K`, `0` errors).
   - **Gate 3**: `22/22` (`qualify10 + 3/3 smokes` + `qualify12`), `phase6_suite` (verifying recovered `32K/49K` decode AND `0%` short-context regression!), `5/5` consecutive `dual_32k`, `hermes_cache` (`T=1` + mixed-depth `A..E` `0` leaks), and `code_edit_spec --multiturn` (`6/6` SHA-256 bit-exact).
   - **Gate 4**: 60-minute guarded soak on the winning primary live default (`100%` pass, `0` errors/trips, `< 1%` drift, `0.0 MiB` swap, flat GTT, `idle_recovered: true`).
3. Register all certified `qwen4_opt18_*` profiles in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py` (retaining ALL Phases 10–17 profiles intact), update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, pass strict privacy/binary/`.log`/`.ckpt.json` audit (`0` hits), commit & push `main` + annotated tag `qwen4-opt18-rc1`, and cut over `disiri-llama-server.service` + Hermes with live `/health`, `/props`, `T=1`, `reasoning_budget`, `2`-slot `temp=0.6`, Vision, and live Hermes multi-file TTS verification.

---

## 4. Hard Invariants & Proven Dead Ends (Do NOT Retry)

### Hard Invariants
1. Zero OS/driver/kernel/firmware edits; **NEVER edit existing GGUFs in place** (`85a5118`, `mtp1207`, `gsq-rco-iq3-s`, `v1`, and `v2.2` files remain 100% untouched).
2. **NEVER push to external upstream `llama.cpp` remotes** (all upstream PR work in `18C` is read-only fetch + local `git apply --check` / local scratch worktree build + `.patch` files in `patches/upstream_candidates/`). Keep `patches/0001..0061` strictly intact.
3. Always configure CMake with Vulkan SDK `1.4.363+`, `-DGGML_CCACHE=OFF`, portable AVX2 (`GGML_NATIVE=OFF`, AVX2+FMA+F16C+BMI2, AVX512=OFF).
4. Always stop `disiri-llama-server.service` before guarded R9700 runs (`<= 512 MiB` VRAM idle), and **ALWAYS restore/cut over `disiri-llama-server.service` and verify `/health` OK when done**.
5. Preserve `--load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50` (`0.0 MiB` active swap, D3cold safe), and keep all committed repo files strictly free of hardcoded local user paths (`/home/<user>`), private hostnames/IPs, secrets, `.log` files, `.ckpt.json` files, or compiled binaries.

### Proven Dead Ends (Phases 5–17 — Do NOT Re-Attempt)
- **Track `17C-1` (`--spec-mtp-lookup-self`, same-turn self-copy)**: Failed bit-exact parity (`2/4` repetitive cases) and regressed `sustained_json` `-8.86%` (`233.3 → 212.6 tok/s`) & `qualify10` (`-0.6%`).
- **Track `17C-2` (`matvec_midbatch_q8_1` `n <= 20` + `use_small_cache <= 20`)**: Regressed winning 4-slot `D=2` (`UD-Q4` `339.9 → 310.0`, `IQ3_S` `340.1 → 322.9`); `D=2` (`n=12`) remains optimal for 4-slot tiers.
- **Forcing looping on open-ended Olympiad math / competition coding**: Replicated `p = 1.00` tie (`61/90` vs `62/90`) at `1.58×` wall-clock and `-1.62 GiB` VRAM; reserve `v2.2 T=3+CD` strictly for structured planning & bug repair.
- **1-loop self-speculative drafting (`inkling-selfspec`)**, **`LoopD` cross-depth pipelining/tree early-exit**, **VGPR-spilling `NUM_ROWS=2, NUM_COLS=12` mid-batch shaders**, **`mul_mat_vec_id_grouped_qk_q8_1` `C<=3` streaming**, **short-span `<12`-tok lookup**, **native `Q8_0` sparse FA (`14A`)**, **`UD-Q5_K_M` / larger hybrid GGUFs (`12C`, `14C`)**, **phase-split temperature `0.9/0.6` (`15A-3`)**, **per-WG LDS `iq3s_grid` copy (`15C`)**, **`--loop-cd-mode thinking`**, **EchoLock**, **unbudgeted reasoning evals**, and **micro-tuning `< 100 us/step` ops**.
