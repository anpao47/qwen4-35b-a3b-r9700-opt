# Phase 17 Handoff Package — `qwen4-opt17` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt16-rc1`** (`llama.cpp` commit `f7d35daee`, 61-patch series `0001..0061` on upstream `78ab1ed22`, repo commit `d650fe6` on `main`, tagged `qwen4-opt16-rc1`).  
**Target Host**: AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6 @ `640 GB/s`, Mesa RADV `Vulkan1`), Ryzen 9 9950X (`Vulkan0` RDNA 2 iGPU UMA), `59.2 GiB` DDR5 RAM, `8.0 GiB` swap.  
**Current Live Production Profile (`qwen4_opt16_dynamic_t2cd`)**: `Qwen4-35B-A3B` (`UD-Q4_K_XL` `85a5118` `23.02 GiB` VRAM + `engram-Q8_0` `20.27 GiB` CPU RAM + embedded `Q5_K` MTP `D=2` with `DVM3` + `--spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14` + `v1` `loop_qwen4_35b_t2.gguf` with `--loop-cd-omega 0.20 --loop-auto-thinking` + always-on zero-VRAM `60s` lazy CPU Vision `mmproj-BF16.gguf`), `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50 --spec-type draft-mtp --spec-draft-n-max 2 --spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14 --backend-sampling`).

**Mission**: Three major December 7, 2026 upstream/community developments directly unlock a step-change in both **lossless decode throughput** and **architecture-optimal default routing** on our certified `qwen4-opt16-rc1` stack — with **zero model retraining** and **zero extra VRAM** on the primary tier:
1. **Official Qwen4 `1207` MTP Weight Update** (`Qwen/Qwen4-35B-A3B` & `unsloth/Qwen4-35B-A3B-GGUF` commit `400b9113d4`, `MTP/graft_mtp.py` + standalone `MTP/mtp-Qwen4-35B-A3B-{Q4_K,Q5_K,Q6_K,Q8_0,BF16}.gguf`): Main backbone weights are 100% unchanged, while upgraded MTP weights lift draft-2 acceptance from **`49% → 68%`** and draft-3 acceptance from **`16% → 54%`** (mean accepted length `2.51 → 3.07` at `D=3`, `+14.9%` on Unsloth's B200 test). This **re-opens `--spec-draft-n-max 3` (and `4`)** on R9700 — landing squarely on our Phase 8A (`n==4`) and Phase 16B (`n ∈ [5..12]`) zero-spill Vulkan kernels!
2. **Controlled Reanalysis & `v2.2` Release of `Looped-Qwen4-35B-A3B`** (`blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/` & `sliderforthewin/Looped-Qwen4-35B-A3B` `ckpt_best_alesha_v3.safetensors`): Independently corroborated our own Phase 14/15 empirical findings — once fair budget forcing (`reasoning_budget`) is applied, looping ties stock `T=1` on open-ended Olympiad math and competition coding (`p = 0.71..1.0`, zero avg token savings, `1.4–1.8×` slower wall-clock), whereas the fixed zero-LoRA **`v2.2`** checkpoint (`24.7%` loop gate opening vs `< 2%–3.5%` on our Dec 5 `v1` adapter) cuts thinking tokens **`-46%..-49%`** and KV-cache growth in half on **structured agentic planning & bug repair** specifically at **`T=3`**.
3. **Self-Speculative Insights (`inkling-selfspec` & `LoopD` `arXiv:2612.03418v1`)**: Confirmed that 1-loop self-drafting (`40` layers `~8.8 ms/tok`) cannot beat Qwen4's 1-layer `1207` MTP (`~0.9 ms/tok`), and `LoopD` cross-depth pipelining/tree early-exit is blocked by Qwen4's non-looped `L0..11`/`L28..39` and `30/40` recurrent GDN SSM layers — while motivating one clean, low-risk ablation: **strict long-span (`min >= 12`) same-turn self-copy** inside `mtp_lookup_index`.

Phase 17 (`qwen4-opt17`, Tracks `17A → 17B → 17C → 17D`) executes this upgrade cleanly and non-destructively:
1. **Track 1 (`17A` — Non-Destructive `1207` MTP Upgrade & `D ∈ {2, 3, 4, 5}` Sweep)** on `UD-Q4_K_XL` and `GSQ-RCO IQ3_S`.
2. **Track 2 (`17B` — Controlled Default Re-Architecture: `T=1` Stock vs `Looped-Qwen4 v2.2` `T=3`)** under fair `reasoning_budget=12288` across open-ended math/coding (`n=90`, `quality24`, `T=1` `Bo2+Repair+CodeT`) AND structured agentic planning/bug repair.
3. **Track 3 (`17C` — Targeted Speculative & Mid-Batch Polish, Optional/Gated)**: Strict `min >= 12` same-turn self-copy ablation (`inkling-selfspec`-inspired) + `n = 16` mid-batch / `small_graph_cache` tuning if `D=3` wins on 4-slot concurrent.
4. **Track 4 (`17D` — Clean Release `qwen4-opt17-rc1`, Full 4-Gate Certification, Hermes Skill Routing Update, Publish, Push & Cutover)**.

---

## 1. Empirical Baseline (`qwen4-opt16-rc1`, Commit `f7d35daee`, 61 Patches)

| Metric (`qwen4-opt16-rc1`, Certified & Live) | Primary Default (`qwen4_opt16_dynamic_t2cd`, `UD-Q4_K_XL` `2×64K`) | Multi-Slot & High-Capacity Tiers (`udq4_4x32k`, `iq3s_4x64k`, `iq3s_2x128k`) |
|---|---|---|
| **Gate 1 Uninterrupted Idle D3cold (`4/4` PASS)** | `5,042.0 MiB` free VRAM, `123.4 MiB` GTT, `mmproj_unloaded=true`, `1.93 s` wake | `4,987.5` (`udq4_4x32k`) / `10,058.8` (`iq3s_4x64k`) / `8,777.6 MiB` (`iq3s_2x128k` + GPU Vision), `123.4 MiB` GTT |
| **Gate 2 Full Parity (`100%`)** | **`25,721 / 25,721` Vulkan1** (`rc=0`) + bit-exact `t2`/`t3` | Shared certified binary |
| **4-Slot Concurrent Aggregate Decode (`D=2` MTP, `n=12`)** | — | **`UD-Q4 4×32K`**: `T=1` **`298.33`** (`345.13` sum, `+20.7%`), `T=2+CD` **`227.55`** (`259.07` sum, `+21.8%`); **`IQ3_S 4×64K`**: `T=1` **`274.65`** (`322.78` sum), `T=2+CD` **`219.00`** (`249.18` sum) |
| **ABBA `llama-bench` `p2048` / `p8192` / `tg128` (`ub=1024`)** | `5,243.8` / `4,965.7` / `112.61 tok/s` (`±0.27%` vs `opt15`) | `IQ3_S`: `5,234.5` / `4,979.6` / `123.58 tok/s`; warm `pp12`: **`+21.8%` (`UD-Q4`) / `+20.4%` (`IQ3_S`)** |
| **`0K..49K` Scaling (`pp1024 / tg128`)** | `d=0` `5,260 / 113.2`, `32K` `4,345 / 105.9`, `49K` **`4,153 / 103.9 tok/s`** | `108.9K` haystack recall @ `3,903` pp / `118.1` tg (`iq3s_2x128k`) |
| **`22/22` Holdout + `5/5` `dual_32k` + `quality24`** | `22/22` (`q10` `137.9` mean, `q12` `38.93 s`), `5/5` `dual_32k` **`18.40–18.79 s`**, `q24` `t1=23/24` (`182.4`) / `t2=22/24` (`138.2`) | — |
| **Code-Edit & Multi-Turn Lookup (`N=14`, `temp=0`)** | **`501.70` edit mean / `604.87 tok/s` multi-turn (`6/6` SHA-256 bit-exact)** | Shared binary (`--spec-mtp-lookup-min 12 --spec-mtp-lookup-max 14`) |
| **Hermes Mixed-Depth Cache (`A..E`)** | **`5/5` PASS** (`98.92%` 11K retention, `0` cross-depth leaks, `t1_json` `201.7 tok/s`) | — |
| **Live `2×64K` Verifier-Guided TTS (`LCB v6` Med+Hard `n=40`)** | **`24/40` (`60.0%`, `+5.0 pp` vs Bo2, Med `18/20 = 90.0%`)** via `Bo2 + Repair + CodeT` (`1.538×` wall) | Native Hermes skill installed at `$HOME/.hermes/skills/software-development/disiri-tts-solve/SKILL.md` |
| **Gate 4 60-Minute Guarded Soak** | **`1,196 / 1,196` PASS (`125.00→124.68 tok/s`, `-0.26%`, `4,792.7 MiB` free VRAM, `126.2 MiB` GTT, `0.0 MiB` swap)** | — |

**Registered Phase 16 Profiles in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py`** (plus all retained Phases 10–15 profiles):
- `qwen4_opt16_dynamic_t2cd` (`UD-Q4_K_XL` `85a5118`, `2×64K`, current live default)
- `qwen4_opt16_engram_q8` (`UD-Q4_K_XL` `85a5118`, `2×64K`, pure `T=1`)
- `qwen4_opt16_loop_t3_2x64k` (`UD-Q4_K_XL` `85a5118`, `2×64K`, `v1` `T=3` `ω=0.20`)
- `qwen4_opt16_udq4_4x32k` (`UD-Q4_K_XL` `85a5118`, `4×32K`, lazy `60s` CPU Vision)
- `qwen4_opt16_iq3s_4x64k` (`GSQ-RCO IQ3_S`, `4×64K`, lazy `60s` CPU Vision)
- `qwen4_opt16_iq3s_2x128k` (`GSQ-RCO IQ3_S`, `2×128K`, GPU-resident Vision)

---

## 2. Phase 17 Targets & Promotion Gates

| Metric | Phase 16 Baseline (`qwen4-opt16-rc1`, `85a5118` MTP) | **Phase 17 Target (`qwen4-opt17-rc1`, `mtp1207` + `T=1` / `v2.2` `T=3`)** |
|---|---|---|
| **`UD-Q4_K_XL` `1207` MTP Bit-Exact Parity (`17A`)** | `85a5118` greedy outputs (`6/6` `code_edit_spec` SHA-256) | **100% SHA-256 bit-exact match vs `85a5118`** at `temp=0` (confirming identical target backbone) |
| **Single-Slot `T=1` `qualify10` Mean / Peak (`17A`)** | `~183.5` mean / `~200 tok/s` peak (`D=2`, `85a5118`) | **`>= 210 tok/s` mean (`>= +14%`) / `>= 230 tok/s` peak** at optimal `D ∈ {2, 3, 4}` (`0 MiB` extra VRAM) |
| **Single-Slot `T=2+CD` / `v2.2` `T=3` `qualify10` Mean (`17A`/`17B`)** | `137.9` (`T=2+CD`) / `111.9 tok/s` (`v1 T=3`) | **`>= 160 tok/s` (`T=2+CD`, `>= +16%`)** / **`>= 135 tok/s` (`v2.2 T=3`)** |
| **4-Slot Concurrent `UD-Q4` `4×32K` (`T=1`, `17A`)** | `298.33` agg wall / `345.13 tok/s` sum-slot (`D=2`) | **`>= 335 tok/s` agg wall / `>= 385 tok/s` sum-slot** (`0` errors) |
| **Controlled `T=1` vs `v2.2` `T=3` Default Decision (`17B`)** | `v1 T=2+CD` `68/90` (`budget=12288`, `81 s` wall, `5.0 GiB` free VRAM) | Empirically certified primary default (`T=1 + mtp1207` if `>= 67/90` at `>= +30%` speed & `~7.1 GiB` free VRAM) + opt-in `v2.2 T=3` if structured planning/bug-fix saves `>= 25%` thinking tokens |
| **Live `2×64K` Verifier-Guided TTS (`LCB v6` Med+Hard `n=40`, `17B`)** | `24/40` (`60.0%`, `141.3 s` mean wall on `v1 T=2+CD`) | **`>= 24/40` (`>= 60.0%`) at `<= 100 s` mean wall (`>= -29%` faster)** on `T=1 + mtp1207` `2×64K` |
| **Gate 1 Uninterrupted D3cold** | `4/4` profiles PASS | All active Phase 17 profiles PASS (`0.0 MiB` active swap, `mmproj_unloaded=true` for lazy profiles, clean wakeup) |
| **Gate 2 Full Parity** | `25,721 / 25,721` Vulkan1 + bit-exact `t2`/`t3` | **`100%` `test-backend-ops -b Vulkan1` (`rc=0`)** + bit-exact `v2.2` loop math + 4-slot concurrent `temp=0.6` (`0` errors) |
| **Gate 4 60-Min Guarded Soak** | `1,196/1,196` (`125.0→124.7 tok/s`, `-0.26%`, `0.0 MiB` swap) | `100%` pass, `0` errors/trips, `0.0 MiB` swap, flat GTT, `< 1%` drift, `idle_recovered: true` |

---

## 3. Ordered Track Specifications

### Track 1 (`17A`) — Official `1207` MTP Non-Destructive Upgrade & `D ∈ {2, 3, 4, 5}` Sweep (Run First)
**Goal**: Upgrade both `UD-Q4_K_XL` (and evaluate `GSQ-RCO IQ3_S`) to the December 7 official Qwen4 MTP weights without mutating any certified Phase 1–16 GGUF files, find the new optimal `--spec-draft-n-max` per concurrency tier, and verify `DVM3` + bit-exactness.

1. **17A-1 — Non-Destructive `UD-Q4_K_XL` `mtp1207` Graft**:
   - Create sibling directory `$HOME/Models/qwen4-35b-a3b/unsloth-ud-q4-k-xl-mtp1207/` (leaving `$HOME/Models/qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/` 100% untouched!).
   - Copy `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (`24,719,106,144 B`) into the new directory, download `MTP/graft_mtp.py` from `unsloth/Qwen4-35B-A3B-GGUF` (commit `400b9113d4`+), and run `graft_mtp.py` on the **copy** (confirming exact input & output SHA-256 verification and recording the new SHA-256 in `$HOME/Models/qwen4-35b-a3b/SHA256SUMS`).
   - Verify **100% SHA-256 bit-exact greedy parity** vs `85a5118` via `scripts/bench_code_edit_spec.py --lookup-min 12 --lookup-max 14 --multiturn` (compare all 6 output hashes against `runs/phase16_opt16/gate3_rc1/code_edit_spec.json`!).
2. **17A-2 — Counterbalanced `D ∈ {2, 3, 4, 5}` & `DVM3` Sweep on `UD-Q4_K_XL` (`mtp1207`)**:
   - First check `DVM3` (`draft_vocab_qwen4_dvm3_32k_64k_128k.bin`) ON vs OFF on `mtp1207` at `D=3` (to confirm the nested 32K/64K/128K draft-vocab map still preserves acceptance and speeds up MTP `lm_head`; re-calibrate with `scripts/build_qwen4_dvm2.py` only if acceptance drops `> 0.5 pp`).
   - Sweep `--spec-draft-n-max 2, 3, 4, 5` on `qwen4-opt16-rc1` across:
     - `qualify10` + `qualify12` (both `T=1` and `T=2+CD` `2×64K`), recording exact `draft_accept_pct`, `tok_per_step`, `step_wall_ms`, `mean_decode_tok_s`, and `min_free_vram_mib`.
     - `phase6_suite` (`ctx_32k`, `ctx_49k`, `dual_32k`, Official Thinking, Sustained JSON) at the top 2 `D` values.
     - `bench_concurrent_4slot.py` (`UD-Q4 4×32K`, `T=1` & `T=2+CD`) comparing `D=2` (`n=12`) vs `D=3` (`n=16`) vs `D=4` (`n=20`). Note: `n=16` is at the top of `use_small_cache <= 16` (`0054`) and just above `matvec_midbatch_q8_1` (`n ∈ [5..12]`, `0056`) — track `D=2` vs `D=3` carefully on 4-slot!
   - Verify `rs_replay` / `need_n_rs_seq` buffer adequacy for `D=3..5` (Patch `0054` already scales `need_n_rs_seq()` with `max(spec_draft_n_max, lookup_max)` = `14`, so `D <= 5` should work with **0 MiB extra VRAM** — verify explicitly!).
3. **17A-3 — `GSQ-RCO IQ3_S` `1207` MTP Upgrade Evaluation**:
   - Inspect whether `GSQ-RCO IQ3_S` (`$HOME/Models/qwen4-35b-a3b/gsq-rco-iq3-s/`) stores its embedded MTP tensors with matching `Q5_K`/`Q4_K`/`Q8_0` shapes so we can either:
     - **Path A (Zero Extra VRAM, Preferred)**: Non-destructively copy `GSQ-RCO IQ3_S` shard 1 to `gsq-rco-iq3-s-mtp1207/` and graft the updated `1207` MTP tensors from `unsloth/Qwen4-35B-A3B-GGUF` (`MTP/mtp-Qwen4-35B-A3B-*.gguf`) into the copy (verifying exact `temp=0` bit-exact backbone parity!), OR
     - **Path B (Standalone `-md`)**: Evaluate `-md MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf` (or `Q8_0.gguf`, `1.68–2.01 GB`) on `iq3s_4x64k` (`10 GiB` free VRAM) and `iq3s_2x128k` (`8.8 GiB` free VRAM) under strict Gate 1 zero-swap D3cold.
   - Sweep `D ∈ {2, 3, 4}` on `IQ3_S` (`qualify10` + `bench_concurrent_4slot.py` `4×64K`) and keep ONLY if net speedup + bit-exact backbone parity + Gate 1 PASS.

---

### Track 2 (`17B`) — Controlled Default Re-Architecture: `T=1` Stock vs `Looped-Qwen4 v2.2` (`T=3`) (Run Second)
**Goal**: Apply the controlled reanalysis lessons (`blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/`) empirically on our exact R9700 `UD-Q4_K_XL` `mtp1207` stack — testing whether **`T=1` + `mtp1207` + `Bo2/Repair/CodeT`** should replace `v1 T=2+CD` as the live default, and whether today's **`v2.2` (`ckpt_best_alesha_v3.safetensors`) `T=3`** earns a dedicated opt-in mode for structured agentic planning & bug repair.

1. **17B-1 — Download, Convert & Bit-Exact Verify `Looped-Qwen4 v2.2`**:
   - Download `ckpt_best_alesha_v3.safetensors` + `ckpt_best_alesha_v3.json` (or `mlx/default_t3/*`) from `sliderforthewin/Looped-Qwen4-35B-A3B` into `$HOME/Models/qwen4-35b-a3b/looped-qwen4-35b-a3b-v22/` (preserving our `v1` `looped-qwen4-35b-a3b/` directory untouched!).
   - Inspect tensor keys/schema against `scripts/convert_loop_adapter_gguf.py` (update converter cleanly if `v2.2` adds/renames any metadata key), convert to `loop_qwen4_35b_v22_t3.gguf`, and pass `scripts/verify_loop_math.py` (`PASS_BIT_EXACT` vs PyTorch/CPU reference).
   - Verify `v2.2` gate magnitudes (`~24.7%` peak vs `< 2%` on `v1`) and measure `mtp1207` acceptance at `T=3` (`ω=0.0` & `ω=0.20`).
2. **17B-2 — Fair Budget-Forced Paired Evaluation (`n=90` Math/Coding + `quality24` + `T=1` TTS)**:
   - Run `scripts/bench_lcb_aime_paired.py` (`max_tokens=16384`, **`reasoning_budget=12288`**, `UD-Q4_K_XL` `mtp1207`, optimal `D`) for:
     - **Arm 1**: `T=1` Stock + `reasoning_budget=12288` (never previously measured with `budget=12288` in Phase 15A!)
     - **Arm 2**: `v2.2` `T=3` (`ω=0.0`) + `reasoning_budget=12288`
     - **Arm 3**: `v2.2` `T=3` (`ω=0.20`) + `reasoning_budget=12288` (if time permits / if `ω=0.0` is competitive)
   - Compare apples-to-apples against our Phase 15A `v1 T=2+CD` reference (`68/90 = 75.56%`, AIME `26/30`, LCB `42/60`, `67.68 s` mean wall) on accuracy, McNemar `p`, mean/median thinking tokens, and wall-clock time.
   - Run `scripts/bench_tts_repair.py` (`LCB v6` Med+Hard `n=40`, `2×64K`, `budget=12288`) on **`T=1` + `mtp1207`** and compare directly against Phase 16A `v1 T=2+CD` (`24/40 = 60.0%`, Med `18/20 = 90.0%`, `141.29 s` mean wall).
3. **17B-3 — Structured Agentic Planning & Bug-Repair Benchmark (`v2.2` `T=3` vs `T=1`)**:
   - Evaluate **`T=1`** vs **`v2.2` `T=3` (`ω=0.0` & `ω=0.20`)** on structured multi-step constraint/planning & bug-fix workloads (`qualify10`, `qualify12`, `quality24`, plus a focused 20–40 problem structured planning / HumanEvalFix-style bug-repair slice — reusing `eval_v22` prompts from `sliderforthewin/Looped-Qwen4-35B-A3B` if cleanly available) measuring accuracy, **average & median thinking tokens**, **total wall-clock seconds**, and **KV-cache growth**.
4. **17B-4 — Evidence-Based Default & Routing Decision**:
   - **Primary Live Default**:
     - If `T=1 + mtp1207 + budget=12288` achieves `>= 67/90` (statistical tie or win vs `68/90`, `p > 0.25`) AND `T=1` `Bo2+Repair+CodeT` achieves `>= 24/40` at `>= 25%` faster wall time, **promote `qwen4_opt17_t1_mtp1207` (`T=1`, `~7.1 GiB` free VRAM, `2×64K`) as the new primary live default**!
     - Otherwise, if `v2.2` `T=3` (or `v1 T=2+CD`) shows a clear statistically significant win (`>= +3 pp`), retain dynamic depth routing with the winning adapter.
   - **Opt-In `v2.2` `T=3` Profile & Hermes Skill Routing**:
     - If `v2.2` `T=3` confirms real thinking-token compression (`>= -25%`) at parity/gain on structured planning & bug repair, register `qwen4_opt17_v22_t3_2x64k` (and/or a hybrid `default_depth=1` profile allowing per-request `loop_depth=3`) and update `$HOME/.hermes/skills/software-development/disiri-tts-solve/SKILL.md` so Hermes routes open-ended math/coding to `T=1` + `reasoning_budget=12288` + `Bo2+Repair+CodeT` and structured planning/bug-fix to `v2.2` `T=3` (if loaded).

---

### Track 3 (`17C`) — Targeted Speculative & Mid-Batch Polish (Optional / Strictly Gated — Run Third)
Execute ONLY if `17A`/`17B` reveal a concrete opportunity; revert immediately if any gate fails:

1. **17C-1 — Strict `min >= 12` Same-Turn Self-Copy Ablation (`inkling-selfspec`-Inspired)**:
   - Currently `mtp_lookup_index` (`0054`) indexes prompt + prior-turn tokens only.
   - Ablate an opt-in flag (`--spec-mtp-lookup-self` or indexing generated tokens with strict `min_match >= 12`, checking only `pos < cur - 12` to avoid trivial loops) on `code_edit_spec`, `sustained_json`, `qualify10`, `ctx_32k`, `ctx_49k`, and `long_1_needle_override`.
   - **Promotion Gate**: `100%` SHA-256 bit-exact parity, measurable speedup on long/repetitive generation, and **`0.0%` (`±0.5%`) regression** on `ctx_32k`, `ctx_49k`, and `long_1_needle_override` (if any haystack false-match regression appears as in Phase 9C-2, revert immediately).
2. **17C-2 — `n = 16` Mid-Batch / `small_graph_cache` Tuning (Only if `D=3` or `D=4` Wins on 4-Slot)**:
   - If Track `17A-2` selects `D=3` on `4×32K` (`n = 4 × 4 = 16`) or `D=4` (`n = 5` 1-slot, `n = 10` 2-slot, `n = 20` 4-slot):
     - Profile `n = 16` (`GGML_VK_PERF_LOGGER=1`) to check whether extending `matvec_midbatch_q8_1.comp` to `n ∈ [13..16]` (using `2×` `c8` column tiles or `c16` with zero VGPR spill) and/or raising `use_small_cache` to `<= 20` lifts 4-slot `D=3`/`D=4` aggregate throughput by `>= +5%` with `100%` Vulkan1 parity and `0.0%` single-slot regression.

---

### Track 4 (`17D`) — Clean Release `qwen4-opt17-rc1`, 4-Gate Certification, Publish, Push & Cutover (Run Last)
1. If any `llama.cpp` patches (`0062+`) were promoted in `17A`/`17C`:
   - Clean Release build `build-opt17-rc1` on the build host (`-DGGML_CCACHE=OFF`, portable AVX2, Vulkan SDK `1.4.363+`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`), export unified patches `0062+` into `patches/`, and stage `builds/qwen4-opt17-rc1/` + `SHA256SUMS` (updating `.gitignore`).
   - If zero C++/shader patches were needed (pure weight/config/profile/Hermes upgrade atop `qwen4-opt16-rc1`), certify directly on `builds/qwen4-opt16-rc1/` and record the exact `qwen4-opt16-rc1` + `mtp1207` + `v2.2` SHA-256 manifest in `runs/phase17_opt17/MANIFEST.json`.
2. **Full 4-Gate Certification** on the winning primary default profile + Gate 1/3 certification of the secondary profiles (`udq4_4x32k`, `iq3s_4x64k`, `iq3s_2x128k`, `v22_t3_2x64k`):
   - **Gate 1**: Uninterrupted 65s/25s idle D3cold + lazy/GPU Vision wakeup (`0.0 MiB` active swap, `mmproj_unloaded=true` for lazy profiles).
   - **Gate 2**: Full `test-backend-ops -b Vulkan1` (`100%`, `rc=0`, if rebuilt) + `verify_loop_math.py` (`v2.2` `t3` bit-exact) + 4-slot concurrent `temp=0.6` stress (`0` errors).
   - **Gate 3**: `22/22` (`qualify10` + `qualify12` + `3/3` smokes), `phase6_suite` (`ctx_32k`, `ctx_49k`, `dual_32k`, Thinking, Sustained JSON), `5/5` consecutive `dual_32k`, `5/5` `hermes_cache` (`0` leaks), `code_edit_spec --multiturn` (`6/6` SHA-256 bit-exact), `quality24`, and 4-slot concurrent aggregate throughput (`UD-Q4` `4×32K` + `IQ3_S` `4×64K`).
   - **Gate 4**: 60-minute guarded soak on the winning primary live default (`100%` pass, `0` errors/trips, `< 1%` drift, `0.0 MiB` swap, flat GTT, `idle_recovered: true`).
3. Register all certified `qwen4_opt17_*` profiles in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py` (retaining ALL Phases 10–16 profiles intact), update `$HOME/.hermes/skills/software-development/disiri-tts-solve/SKILL.md`, update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, pass strict privacy/binary/`.log`/`.ckpt.json` audit, commit & push `main` + annotated tag `qwen4-opt17-rc1`, and cut over `disiri-llama-server.service` + Hermes with live `/health`, `/props`, `T=1`, `reasoning_budget`, concurrent `temp=0.6`, Vision, and Hermes TTS skill verification.

---

## 4. Hard Invariants & Proven Dead Ends (Do NOT Retry)

### Hard Invariants
1. Zero OS/driver/kernel/firmware edits; **NEVER edit existing GGUFs in place** (always copy to a new versioned directory like `unsloth-ud-q4-k-xl-mtp1207/` or `gsq-rco-iq3-s-mtp1207/` before running `graft_mtp.py` or tensor grafting!).
2. Never push to external upstream `llama.cpp` remotes (branch `qwen4-opt17` locally off `f7d35daee` on the build host only if C++/shader edits are promoted; export unified `.patch` files `0062+` into `patches/`).
3. Always configure CMake with Vulkan SDK `1.4.363+`, `-DGGML_CCACHE=OFF`, portable AVX2.
4. Always stop `disiri-llama-server.service` before guarded R9700 runs (`<= 512 MiB` VRAM idle) and **ALWAYS restore/cut over `disiri-llama-server.service` and verify `/health` OK when done**.
5. Preserve `--load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50` (`0.0 MiB` active swap, D3cold safe), keep all committed repo files strictly free of hardcoded local user paths (`/home/<user>`), private hostnames/IPs, secrets, `.log` files, `.ckpt.json` files, or compiled binaries.

### Proven Dead Ends (Phases 5–16 & Dec 7 Literature — Do NOT Re-Attempt)
- **1-loop self-speculative drafting (`inkling-selfspec`) on Qwen4**: A `T=1` pass runs 40 layers (`~8.8 ms/tok`), ~`10×` slower than Qwen4's 1-layer `1207` MTP (`~0.9 ms/tok`).
- **`LoopD` cross-depth pipelining / early-exit token trees on Qwen4**: Blocked by Qwen4's non-looped `L0..11`/`L28..39` stacks and `30/40` sequential in-place GDN SSM layers (`rs_state` + `ssm_conv`), plus lack of pre-trained Qwen4 diffusion LoRA weights (same root cause as Phase 9C-1's 1-branch MTP tree).
- **16B VGPR-spilling mid-batch shaders**: Inline FP32→Q8_1 `NUM_ROWS=2, NUM_COLS=12` (`60+` VGPRs) spills to scratch (`2×` slower); keep cached `quantize_q8_1_x4` + `NUM_ROWS=1` L1-streaming (`~23–28` VGPRs). Also do NOT modify `mul_mat_vec_id_grouped_qk_q8_1.comp` with `C<=3` streaming (regressed `IQ3_S` `tg128` `-2.9%`).
- **Forcing looping on open-ended Olympiad math / competition coding**: Unchanged average tokens (`1.4–1.8×` wall-clock cost) for a statistical tie once `reasoning_budget` is used.
- **Unbudgeted / cutoff-confounded evaluations**: Never evaluate Qwen4 reasoning arms without fair `reasoning_budget` wrap-up forcing.
- **Short-span (`< 12`-token) prompt-lookup** (haystack regressions), **native `Q8_0` sparse FA (`14A`)**, **`UD-Q5_K_M` / larger hybrid GGUFs (`12C`, `14C`)**, **phase-split temperature `0.9/0.6` (`15A-3`)**, **per-WG LDS `iq3s_grid` copy (`15C`)**, **`--loop-cd-mode thinking`**, **EchoLock**, **truncating `t3` weights**, and **micro-tuning `< 100 us/step` ops** (`13B-2`, `10C-2`, `9A-3`, `12A-2`).
- *(Note: **`D=3` and `D=4` linear MTP ARE explicitly RE-OPENED in Track `17A`** solely because today's `1207` MTP weights raised draft-2 `49% → 68%` and draft-3 `16% → 54%`!)*
