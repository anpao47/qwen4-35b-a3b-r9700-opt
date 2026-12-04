# Phase 7 (`/goal`) Starting Prompt

Copy and paste the block below into a fresh conversation to launch **Phase 7 (`qwen4-opt7`)** autonomously:

```text
/goal Execute Phase 7 (`qwen4-opt7`) of the Qwen4-35B-A3B (`UD-Q4_K_XL` in VRAM + `engram-Q8_0` in CPU RAM) optimization campaign on the AMD Radeon AI PRO R9700 (`Vulkan1`, `gfx1201`) following `handoff/phase7-opt7-handoff/PHASE7_HANDOFF.md`.

**Baseline & Workspace**:
- Repo root: current workspace (`qwen4-35b-a3b-r9700-opt`, origin `git@github.com:anpao47/qwen4-35b-a3b-r9700-opt.git`)
- Certified Phase 6 anchor (`qwen4-opt6-rc1`, commit `60735ffd9`, patches `0001..0020` on `78ab1ed22`): `169.99 tok/s` mean `qualify10` decode (`168.35` agg, `183.45` peak, `185.12` MT, `15.67 s` wall, `1.287 Wh`), `3,184 tok/s` 12K prefill, `167.1 tok/s` 12K decode, `130.1 / 130.5 tok/s` server `32K / 49K` decode, `167.54 / 154.61 / 153.44 tok/s` Thinking / Non-Thinking / JSON smokes, `110.49 / 103.73 tok/s` ABBA `tg128` (`d=0`/`8K`), `101.05 / 100.45 tok/s` `tg128` (`32K`/`49K`), `25,721/25,721` full Vulkan1 parity, `22/22` holdout + `3/3` smokes, `1,550/1,550` 60-min soak (`143.4 tok/s`, `-0.27%` Q1->Q4, `0.0 MiB` VRAM/GTT/swap drift).
- Phase 7 specification: `handoff/phase7-opt7-handoff/PHASE7_HANDOFF.md`
- Guarded scripts: `harness/amdgpu_guard.py`, `harness/qwen4_eval.py`, `scripts/run_abba_qwen4.py`, `scripts/bench_phase6_suite.py`

**Hard Invariants**:
1. Zero OS/driver/kernel/firmware/GGUF edits. Never push to external upstream `llama.cpp` remotes (branch `qwen4-opt7` from `60735ffd9` locally on the build host and export unified `.patch` files `0021+` into `patches/`). Always configure CMake with Vulkan SDK `1.4.363+` (`glslc` & `include`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`).
2. Stop any running `disiri-llama-server.service` before guarded R9700 runs and restore it cleanly (`inkling_opt6_dspark`, `/health` OK) when done (do not cut over live unless explicitly instructed).
3. Enforce strict per-subphase ablation discipline: verify `100%` `test-backend-ops -b Vulkan1` parity + net gain vs `qwen4-opt6-rc1` (with matched production flags: `--batch-size 1024 --ubatch-size 1024 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`, `LLAMA_MTP_DRAFT_VOCAB_MAP`, `GGML_VK_MMVQ_W32_MIN_N=2`) after each subphase (7A..7D); revert any subphase that regresses or fails parity. Do not retry Phases 5–6 dead ends (`MUL_MAT_ID_GLU NR=4/1`, intra-WG/2-pass `split_k` `Q8_0`, `AVX-512` `ggml-cpu`, fixed `D=3/4`, history-based `LLAMA_MTP_ADAPTIVE=1`, or non-DP4A FP32 `Q8_0` at `n=3`).
4. Preserve `--load-mode none --lazy-mode off --cache-ram 0` (`>= 8 GiB` D3cold RAM headroom, `0.0 MiB` steady VRAM/swap drift) and keep all committed repo files free of hardcoded local paths, private hostnames/IPs, secrets, `.log` files, or compiled binaries before pushing to `origin main`.

**Execution Order**:
1. **Phase 7A**: Reword the `dual_32k` needle in `scripts/bench_phase6_suite.py` to avoid false RLHF credential refusals, capture a fresh warm `qwen4-opt6-rc1` live MTP perf baseline, and implement the highest-ROI dense/router fusions: (a) fused Wave32 DP4A shared-expert `Q8_0` `gate + up + SwiGLU` (`-80` dispatches), (b) fused MoE router `f32 (m=256, k=2048)` + `TOPK_MOE_EARLY_SOFTMAX_NORM` (`-40` dispatches), and (c) fold the `40× m=1` shared-expert sigmoid gate into `SIGMOID_MUL_ADD` (`-40` dispatches); ablate each cleanly with `100%` parity.
2. **Phase 7B**: Collapse `84× RMS_NORM_MUL(2048, 4, 3)` (`661 us`) + `30× RMS_NORM_MUL(128, 32, 3)` (`277 us`) via `vec4` Wave32 `rms_norm` and/or direct fusion into `Q8_0_HC_DOWN_SILU`, and benchmark 2-row DP4A `Q8_0` on the large projections (`m=12288/8192/2048, k=2048/4096`); keep only strict net winners.
3. **Phase 7C**: Tighten `mul_mat_vec_id_grouped_qk_q8_1.comp` (`batch=3` `q4_K`/`q5_K`/`q6_K`, keeping `NUM_ROWS=2`, `MIN_BATCH=1`) and profile the 2× embedded `Q5_K` MTP draft steps to extend `HC_PRE_GATED`/`HC_DOWN_SILU` (or fast Wave32 `Q5_K` paths) to the MTP layer if `>= 150 us/step` recoverable.
4. **Phase 7D**: Implement and sweep per-token confidence-gated `D=2↔3` MTP (draft token 3 only when draft-1 & draft-2 top-1 probabilities exceed `τ ∈ {0.75..0.92}`, verifying zero graph-realloc thrash); promote ONLY if strictly faster across `qualify10`, `qualify12`, Official Thinking (`temp=1.0`), and `32K/49K` with zero quality regression.
5. **Phase 7E**: Clean Release build `qwen4-opt7-rc1` (`-DGGML_CCACHE=OFF`, portable `AVX2`, Vulkan SDK `1.4.363+`), full 4-gate certification (Gate 1 guards + 18s idle D3cold RAM safety check, Gate 2 full `25,721/25,721` Vulkan1 `test-backend-ops` parity, Gate 3 dual counterbalanced ABBA `llama-bench` vs both `stock` and `qwen4-opt6-rc1` + `0K..49K` scaling + `22/22` holdout + `3/3` smokes + `bench_phase6_suite.py`, Gate 4 60-minute guarded soak), export `0021+` patches, register `qwen4_opt7_engram_q8` in `disiri_model_ctl.py`, restore live service (`inkling_opt6_dspark`), update report/README, run privacy audit, and push cleanly to `origin main`.
```
