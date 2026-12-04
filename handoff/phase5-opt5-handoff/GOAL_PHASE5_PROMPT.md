# Phase 5 (`/goal`) Starting Prompt

Copy and paste the block below into a fresh conversation to launch **Phase 5 (`qwen4-opt5`)** autonomously:

```text
/goal Execute Phase 5 (`qwen4-opt5`) of the Qwen4-35B-A3B (`UD-Q4_K_XL` in VRAM + `engram-Q8_0` in CPU RAM) optimization campaign on the AMD Radeon AI PRO R9700 (`Vulkan1`, `gfx1201`) following `handoff/phase5-opt5-handoff/PHASE5_HANDOFF.md`.

**Baseline & Workspace**:
- Repo root: current workspace (`qwen4-35b-a3b-r9700-opt`, origin `git@github.com:anpao47/qwen4-35b-a3b-r9700-opt.git`)
- Certified Phase 4 anchor (`qwen4-opt-rc1`, commit `231766e15`): `152.00 tok/s` mean `qualify10` decode (`170.64` peak, `160.76` official `temp=1.0/top_k=20`), `3,142 tok/s` 12K prefill, `140.3 tok/s` 12K decode, `2,937/2,937` Vulkan1 parity, `22/22` holdout, `1,422/1,422` 60-min soak (`0.0 MiB` drift, `-0.09%` Q1->Q4).
- Phase 5 specification: `handoff/phase5-opt5-handoff/PHASE5_HANDOFF.md`
- Guarded scripts: `harness/amdgpu_guard.py`, `harness/qwen4_eval.py`, `scripts/run_abba_qwen4.py`

**Hard Invariants**:
1. Zero OS/driver/kernel/firmware/GGUF edits. Never push to external upstream `llama.cpp` remotes (export unified `.patch` files into `patches/`).
2. Stop any running `disiri-llama-server.service` before guarded R9700 runs and restore it cleanly when done (do not cut over live unless explicitly instructed).
3. Enforce strict per-subphase ablation discipline: verify `100%` `test-backend-ops -b Vulkan1` parity + net `qualify10` / perf-trace gain after each subphase (5A..5E); revert any subphase that regresses or fails parity.
4. Keep all committed repo files free of hardcoded local paths, private hostnames, secrets, or compiled binaries before pushing updates to `origin main`.

**Execution Order**:
1. **Phase 5A**: Implement fused Wave32 grouped MoE `gate + up + SwiGLU` (`MUL_MAT_ID_GLU`) in `mul_mat_vec_id_grouped_qk_q8_1.comp` + `ggml-vulkan.cpp`, verify parity + perf trace + `qualify10`.
2. **Phase 5B**: Implement and tune small-`M` split-K Wave32 `Q8_0` MatVec (`m <= 512, k >= 2048` targeting `80x` HC `w_down_inject` `m=260,k=8192` and `100x` `m=512,k=2048`), verify parity + `qualify10`.
3. **Phase 5C**: Build and verify a Qwen4-calibrated nested `DVM2` (`32K/64K/128K`) draft vocab map with zero acceptance-rate loss.
4. **Phase 5D**: Implement Qwen4 `build_ple` 11-op Engram gate fusion (`qwen4_ple_gate.comp`) and shared-expert tail fusion to collapse `300-450` dispatches/step; verify parity + perf trace + `qualify10`.
5. **Phase 5E**: Benchmark Ryzen 9 9950X `AVX-512` `ggml-cpu` for CPU `engram-Q8_0` gather and capture `32K-64K` long-context QSA (`LIGHTNING_INDEXER` + `FLASH_ATTN_EXT`) scaling profiles.
6. **Phase 5F**: Clean Release build `qwen4-opt5-rc1` (`-DGGML_CCACHE=OFF`), full 4-gate certification (Gate 1 guards + 15s idle D3cold RAM safety check, Gate 2 `100%` Vulkan1 `test-backend-ops`, Gate 3 counterbalanced ABBA `llama-bench` vs both `stock` and `qwen4-opt-rc1` + `22/22` holdout + official sampling & JSON grammar smokes, Gate 4 60-minute guarded soak), export `0010+` patches, register profile in `disiri_model_ctl.py`, restore live service, update report/README, and push cleanly to `origin main`.
```
