# Phase 6 (`/goal`) Starting Prompt

Copy and paste the block below into a fresh conversation to launch **Phase 6 (`qwen4-opt6`)** autonomously:

```text
/goal Execute Phase 6 (`qwen4-opt6`) of the Qwen4-35B-A3B (`UD-Q4_K_XL` in VRAM + `engram-Q8_0` in CPU RAM) optimization campaign on the AMD Radeon AI PRO R9700 (`Vulkan1`, `gfx1201`) following `handoff/phase6-opt6-handoff/PHASE6_HANDOFF.md`.

**Baseline & Workspace**:
- Repo root: current workspace (`qwen4-35b-a3b-r9700-opt`, origin `git@github.com:anpao47/qwen4-35b-a3b-r9700-opt.git`)
- Certified Phase 5 anchor (`qwen4-opt5-rc1`, commit `34ae294e1`, patches `0001..0013` on `78ab1ed22`): `158.00 tok/s` mean `qualify10` decode (`153.11` agg, `170.75` peak, `175.12` MT, `15.81 s` wall), `3,151 tok/s` 12K prefill, `145.4 tok/s` 12K decode, `100.07` / `94.47 tok/s` ABBA `tg128` (`d=0`/`8K`), `90.08` / `87.64 tok/s` `tg128` (`32K`/`49K`), `4,200/4,200` Vulkan1 parity, `22/22` holdout + `3/3` smokes, `1,504/1,504` 60-min soak (`134.5 tok/s`, `+0.06%` Q1->Q4, `0.0 MiB` swap delta).
- Phase 6 specification: `handoff/phase6-opt6-handoff/PHASE6_HANDOFF.md`
- Guarded scripts: `harness/amdgpu_guard.py`, `harness/qwen4_eval.py`, `scripts/run_abba_qwen4.py`, `scripts/build_qwen4_dvm2.py`

**Hard Invariants**:
1. Zero OS/driver/kernel/firmware/GGUF edits. Never push to external upstream `llama.cpp` remotes (branch `qwen4-opt6` from `34ae294e1` locally on the build host and export unified `.patch` files `0014+` into `patches/`).
2. Stop any running `disiri-llama-server.service` before guarded R9700 runs and restore it cleanly (`inkling_opt6_dspark`, `/health` OK) when done (do not cut over live unless explicitly instructed).
3. Enforce strict per-subphase ablation discipline: verify `100%` `test-backend-ops -b Vulkan1` parity + net gain vs `qwen4-opt5-rc1` after each subphase (6A..6E); revert any subphase that regresses or fails parity. Do not retry Phase 5 dead ends (`MUL_MAT_ID_GLU NR=4/1`, intra-WG/2-pass `split_k` `Q8_0`, or `AVX-512` `ggml-cpu`).
4. Preserve `--load-mode none --lazy-mode off --cache-ram 0` (`>= 8 GiB` D3cold RAM headroom, `0.0 MiB` steady swap drift) and keep all committed repo files free of hardcoded local paths, private hostnames/IPs, secrets, `.log` files, or compiled binaries before pushing to `origin main`.

**Execution Order**:
1. **Phase 6A**: Modernize the benchmark suite (Bonsai 2.5 / URI methodology: re-anchor to `qwen4-opt5-rc1`, add `32K–49K` server long-context, full Official Thinking `temp=1.0/top_k=20`, JSON grammar throughput, and GPU-vs-CPU/MTP step attribution), check upstream `llama.cpp` for relevant Vulkan/Qwen4 updates, and re-ablate speculative depth `D=2` vs `D=3` vs Adaptive MTP (`D=2..3`) with our `DVM3` `32K` draft map.
2. **Phase 6B**: Fix the `464–527 us` `10× TOP_K K=64` / `496 us` `K=512` bottleneck with a fast Wave32 `TOP_K` shader and eliminate redundant `91× FILL` (`365 us`) and `92× CPY` (`357 us`) dispatches; verify parity + perf trace + evals.
3. **Phase 6C**: Micro-dispatch collapse Wave 2 (`1,959 -> ~1,300` dispatches/step): ablate `RMS_NORM_MUL + DSV4_HC_PRE` (`80×`), `QK_NORM + ROPE` (`40× ROPE` + `60× RMS_NORM`), and remaining `SCALE` / `MULTI_ADD` folds; keep only net winners with `100%` parity.
4. **Phase 6D**: Optimize skinny `Q8_0` MatVecs (`79× m=8192, k=256` at `34%` BW via multi-row Wave32 small-K path), fix the 2 missed MoE layer fusions (`1× q5_K`, `1× q6_K`), and tune `batch=2..4` `MUL_MAT_ID_GLU`; verify parity + perf trace + evals.
5. **Phase 6E**: Implement `32K–64K` long-context indexed QSA `FLASH_ATTN_EXT` to eliminate `20× GET_ROWS` (`1.21 ms` / `7.1%` at `49K` depth) and investigate CPU/GPU `engram-Q8_0` pipeline overlap if Phase 6A attribution shows host stalls `> 0.3 ms/step`.
6. **Phase 6F**: Clean Release build `qwen4-opt6-rc1` (`-DGGML_CCACHE=OFF`, portable `AVX2`), full 4-gate certification (Gate 1 guards + 18s idle D3cold RAM safety check, Gate 2 `100%` Vulkan1 `test-backend-ops`, Gate 3 dual counterbalanced ABBA `llama-bench` vs both `stock` and `qwen4-opt5-rc1` + `22/22` holdout + `32K–49K` & Thinking/JSON smokes, Gate 4 60-minute guarded soak), export `0014+` patches, register `qwen4_opt6_engram_q8` in `disiri_model_ctl.py`, restore live service, update report/README, run privacy audit, and push cleanly to `origin main`.
```
