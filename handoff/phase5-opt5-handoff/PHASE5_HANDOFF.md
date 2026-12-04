# Phase 5 Handoff Package — `qwen4-opt5` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified `qwen4-opt-rc1` (commit `231766e15`, patches `0001..0009` on upstream `llama.cpp` `78ab1ed22`)  
**Target Platform**: Linux `x86_64`, Ryzen 9 9950X (`59.2 GiB` DDR5 RAM, AVX-512 capable), AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, Mesa RADV `Vulkan1`)  
**Model Setup**: `Qwen4-35B-A3B` `UD-Q4_K_XL` (`23.02 GiB` VRAM, embedded `Q5_K` MTP) + `engram-Q8_0` (`20.27 GiB` CPU RAM via `--ple` + `-ot per_layer_token_embd=CPU` + `--load-mode none --lazy-mode off --cache-ram 0`)  
**Goal**: Push certified `2 × 64K` (`q8_0` KV) mean decode from **`152.0 tok/s` → `168–178+ tok/s`**, raise 12K prefill past `3,300+ tok/s`, verify `32K–64K` long-context scaling, and re-certify all 4 promotion gates (`qwen4-opt5-rc1`).

---

## 1. Certified `qwen4-opt-rc1` Baseline & Profile Breakdown

### Certified Baseline Metrics (Must Beat / Never Regress)
| Metric | Stock Best (`78ab1ed22`, `D=2`) | Certified `qwen4-opt-rc1` (`231766e15`) | Phase 5 Target |
|---|---:|---:|---:|
| `qualify10` Mean Decode | `133.20 tok/s` | **`152.00 tok/s`** (`+14.1%`) | `>= 168 tok/s` |
| `qualify10` Peak Decode | `149.26 tok/s` | **`170.64 tok/s`** | `>= 188 tok/s` |
| Official Thinking (`temp=1.0, top_k=20`) | — | **`160.76 tok/s`** | `>= 175 tok/s` |
| 12K Prefill / Decode (`long_1`) | `2,717` / `128.5` | **`3,142` / `140.3 tok/s`** | `>= 3,300` / `>= 152 tok/s` |
| `qualify10` Wall / Energy | `21.67 s` / `1.858 Wh` | **`17.34 s` / `1.345 Wh`** | `<= 15.8 s` / `<= 1.25 Wh` |
| `qualify12` Wall / Wave1 Dual-12K | `36.67 s` / `10.92 s` | **`31.67 s` / `9.09 s`** | `<= 28.5 s` / `<= 8.4 s` |
| ABBA `tg128` (`d=0` / `d=8192`) | `91.32` / `87.22` | **`96.90` / `92.05 tok/s`** | `>= 104` / `>= 99 tok/s` |
| ABBA `p3` / `p4` @ `d=8192` | `161.53` / `181.55` | **`171.87` / `203.52 tok/s`** | `>= 188` / `>= 220 tok/s` |
| ABBA `p8192` (`d=0` / `d=8192`) | `3,497.6` / `3,098.9` | **`3,821.5` / `3,373.4 tok/s`** | `>= 4,000` / `>= 3,550 tok/s` |
| 60-Min Guarded Soak | — | `1,422/1,422`, `0.0 MiB` drift, `-0.09%` Q1→Q4 | `100%` pass, `< 1%` drift |

### `qwen4-opt-rc1` Vulkan Perf Breakdown (`GGML_VK_PERF_LOGGER=1`)
- **Verify (`batch=3`)**: `2,182` dispatches (`18.84 ms` logged; `~15.6 ms` unlogged):
  - Dense `MUL_MAT_VEC`: `6,864.6 us` (`36.4%`, `555` dispatches)
    - `q8_0 m=12288 n=3 k=2048`: `30 × 52.0 us = 1,560 us` (`2,903 GFLOPS/s` — near GDDR6 roof)
    - `q8_0 m=2048 n=3 k=4096`: `40 × 24.5 us = 980 us` (`2,054 GFLOPS/s`)
    - `q8_0 m=8192 n=3 k=256`: `81 × 11.3 us = 915 us` (`1,112 GFLOPS/s` — HC `w_up`, launch/quant bound)
    - `q8_0 m=260 n=3 k=8192`: `80 × 10.9 us = 868 us` (`1,177 GFLOPS/s` — HC `w_down_inject`, small-`M` CU-starved!)
    - `q8_0 m=512 n=3 k=2048`: `100 × 6.8 us = 677 us` (`929 GFLOPS/s` — small-`M` CU-starved!)
  - Elementwise / Glue + `RMS_NORM` + HC: `6,054.3 us` (`32.1%`, **`1,343` dispatches**!)
  - MoE `MUL_MAT_ID`: `3,856.0 us` (`20.5%`, `120` dispatches: `48× q4_K` + `32× q5_K` gate/up + `40×` fused `MUL_MAT_ID_MUL` down)
  - LM Head (`q6_K m=248320 n=3 k=2048`): `784.2 us` (`4.2%`, `3,890 GFLOPS/s`)
  - GDN / SSM: `675.4 us` (`3.6%`, `120` dispatches) | QSA + FlashAttn: `602.0 us` (`3.2%`, `43` dispatches)
- **Draft (`batch=1`, `2×` per step)**: `76` dispatches (`865.6 us` logged):
  - LM Head (`128K` tier): `355.2 us` (`41.0%`) | Dense `MUL_MAT_VEC`: `172.8 us` | Glue: `145.4 us`
- **MTP KV-Only Catch-Up**: `27` dispatches (`243.2 us` logged).

---

## 2. Hard Invariants & Discipline

1. **Zero OS / driver / kernel / firmware / GGUF edits.** Never modify model weights or stock baseline directories.
2. **Service hygiene**: Stop any live `disiri-llama-server.service` before guarded R9700 runs and restore it cleanly when done (unless explicitly asked to cut over live).
3. **Never push to external upstream `llama.cpp` remotes.** Keep `llama.cpp` branches local on the build host and export unified `.patch` files (`0010+`) into `<repo-root>/patches/`.
4. **Strict ablation discipline**: Each sub-phase (5A–5E) must be committed cleanly, verified with `test-backend-ops -b Vulkan1` (`100%` pass), and benchmarked on `qualify10` + `GGML_VK_PERF_LOGGER=1` against `qwen4-opt-rc1`. **Revert any sub-phase that fails parity or regresses throughput/energy/memory.**
5. **Memory & D3cold invariant**: Preserve `--load-mode none --lazy-mode off --cache-ram 0` (`>= 512 MiB` free VRAM, `<= 512 MiB` added GTT, `>= 8 GiB` RAM headroom under D3cold, `0.0 MiB` steady swap growth).

---

## 3. Phased Execution Plan

### Phase 5A — Fused Grouped MoE `gate + up + SwiGLU` (`MUL_MAT_ID_GLU`)
- **Target**: `src/models/qwen4exp.cpp` (`build_layer_ffn`, lines 1315–1327), `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_id_grouped_qk_q8_1.comp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.
- **Motivation**: All 40 MoE layers currently run `ffn_gate_exps` (`MUL_MAT_ID`), `ffn_up_exps` (`MUL_MAT_ID`), and `SWIGLU` (`GGML_OP_GLU`) as 3 separate dispatches (`48× q4_K + 32× q5_K + 40× GLU = 2,635 us`), reading the identical `Q8_1` activation vector twice and materializing two `[512, 8, T]` intermediate tensors to VRAM.
- **Design**:
  - Match the 3-op pattern `{ MUL_MAT_ID (gate), MUL_MAT_ID (up), GLU(SWIGLU) }` (same `src1`, same `ids`, same `type_a` in `{q4_K, q5_K, q6_K}`, `num_additional_fused_ops == 2`) in `ggml_vk_build_graph` + protect adjacency in `ggml_vk_graph_optimize`.
  - Add a `FUSED_SWIGLU` compile variant of `mul_mat_vec_id_grouped_qk_q8_1.comp` taking `binding=0` (`A_gate`), `binding=4` (`A_up`), `binding=1` (`B_q8_1`), `binding=2` (`D`), `binding=3` (`RowMap`). Load `B_q8_1` **once** per K-block, accumulate `acc_gate[c][n]` and `acc_up[c][n]` in registers (use `NUM_ROWS = 2` if register pressure spills VGPRs on RDNA 4 — benchmark `NUM_ROWS=2` vs `4`!), reduce via `subgroupAdd`, and write `silu(acc_gate) * acc_up` directly to `D`.
  - Verify `test-backend-ops -b Vulkan1 -o MUL_MAT_ID,GLU` (`100%` pass) + `qualify10` + perf trace.
- **Expected Gain**: `-80` dispatches/step, `-0.5 to -0.7 ms/step` (`+4–6 tok/s`).

### Phase 5B — Small-`M` Split-K Wave32 `Q8_0` MatVec (`m <= 512, k >= 2048`)
- **Target**: `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp` (or dedicated `mul_mat_vec_q8_0_splitk.comp`), `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_vk_mul_mat_vec_q_f16`).
- **Motivation**: Hyper-Connections `w_down_inject` (`80× q8_0 m=260, n=3, k=8192` = `868 us`) and `m=512, n=3, k=2048` (`100×` = `677 us`) only run at `929–1,177 GFLOPS/s` (`~35%` of GDDR6 bandwidth) because `m=260` dispatches too few workgroups to saturate R9700's 64 CUs.
- **Design**:
  - For `Q8_0` (`src1=F32`, `n <= 4`, `m <= 512`, `k >= 2048`, `k % 256 == 0`), split `K` across `split_k = 4` (or `8` for `k=8192`) workgroups in `gl_WorkGroupID.z`, writing partial F32 sums into `ctx->prealloc_split_k` and reducing with the existing `pipeline_matmul_split_k_reduce` (or atomicAdd / two-stage reduce — remember to invalidate `ctx->prealloc_split_k_last_ids = nullptr` whenever `prealloc_split_k` is written!).
  - Benchmark `split_k = 2, 4, 8` on `m=260, k=8192` and `m=512, k=2048` via `test-backend-ops perf -b Vulkan1 -o MUL_MAT` before wiring into full inference.
  - Also test whether fusing `SCALE_SILU` on the `lo` output slice or keeping `SCALE_SILU` separate is faster.
- **Expected Gain**: `-0.5 to -0.9 ms/step` (`+4–7 tok/s`).

### Phase 5C — Qwen4-Calibrated `DVM2` (`32K / 64K / 128K`) Nested Draft Vocab Map
- **Target**: New script `scripts/build_qwen4_dvm2.py`, `src/llama-model.cpp` (`load_mtp_draft_vocab_head`), `src/models/qwen4exp.cpp` (`graph_mtp`), `common/speculative.cpp`.
- **Motivation**: `profiles/draft_vocab_qwen4_nested_128k.bin` currently reuses Qwen3.8 token frequencies (`64K/128K`), so Qwen4 draft hits the `128K` tier (`355 us` LM head = `41%` of draft time) frequently.
- **Design**:
  - Collect Qwen4-35B-A3B token frequency histograms across diverse coding, tool-calling, JSON, reasoning, and prose prompts (using Qwen4's tokenizer + generations — zero held-out eval leakage!).
  - Build a Qwen4-specific nested `DVM2` map (`64K/128K` first, and test a 3-tier `32K/64K/128K` `DVM3` or `32K/128K` `DVM2` where `32K` LM head takes only `~95 us`!).
  - Verify **zero acceptance-rate degradation** (`draft_accepted / draft_generated` within `+-0.2%`) across `qualify10` + `qualify12` + thinking/non-thinking smokes.
- **Expected Gain**: `-0.3 to -0.5 ms/step` (`+2–4 tok/s`).

### Phase 5D — Dispatch-Count Collapse: `build_ple` Engram Gate & Shared-Expert Fusions
- **Target**: `src/models/qwen4exp.cpp` (`build_ple`, lines 1518–1588; `build_layer_ffn`, lines 1330–1355), `ggml/src/ggml-vulkan/` (new `qwen4_ple_gate.comp` + `shared_expert_combine` fusion).
- **Motivation**:
  - `build_ple` currently executes **11 separate dispatches** per layer to compute `gated`:
    `mul(key, query) → sum_rows → scale(1/sqrt(n_embd)) → abs → clamp(1e-6, inf) → sqrt → sgn → mul → sigmoid → repeat_4d(value) → mul(v3, gate)`!
    All 11 ops collapse into **1 single Wave32 reduction-and-broadcast shader** (`qwen4_ple_gate.comp`: 1 workgroup per `(hc_stream, token)` computes `dot(key, query) / sqrt(n_embd)` via `subgroupAdd`, computes `sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))`, and multiplies `value` directly into `gated[n_embd, hc, T]`!).
  - In `build_layer_ffn`, the shared expert tail (`sigmoid(shared_gate) * ffn_shexp + moe_out`) executes `SIGMOID + MUL + ADD` across 40 layers (`120` dispatches) — check if `SIGMOID_MUL` already fuses and whether folding the final `+ moe_out` (a 3-input `sigmoid(g) * a + b` epilogue) eliminates `40–80` more dispatches.
- **Expected Gain**: `-300 to -450` Vulkan dispatches/step, `-0.7 to -1.2 ms/step` (`+5–9 tok/s`).

### Phase 5E — Ryzen 9 9950X `AVX-512` CPU Engram Build & `32K–64K` Long-Context Profile
- **Target**: Build flags (`-DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON` for `ggml-cpu`), plus `llama-bench` at `-d 16384,32768,49152 -p 2048,8192 -n 128`.
- **Motivation**:
  - `engram-Q8_0` (`per_layer_token_embd=CPU`) runs `ggml_compute_forward_get_rows_q` (`Q8_0` dequantize) on the Ryzen 9 9950X. Compare `AVX-512` vs portable `AVX2` on `pp8192`, `pp16384`, and `qualify10` — promote only if measurable win with zero stability regression (note: keep `AVX2` portability documented if distributing binaries).
  - Profile `LIGHTNING_INDEXER` and `FLASH_ATTN_EXT` at `32K–64K` depth to confirm flat latency across the `2 × 64K` envelope and catch any long-context QSA bottleneck early.

### Phase 5F — Clean Release Build (`qwen4-opt5-rc1`), Full 4-Gate Certification & Publish
1. Clean Ninja Release build (`-DGGML_CCACHE=OFF`) staged to `builds/qwen4-opt5-rc1/` (+ space-free mirror for systemd) with `SHA256SUMS`.
2. **Gate 1**: `harness/amdgpu_guard.py` + 15-second idle D3cold wakeup & RAM/swap safety check (`--cache-ram 0`, `>= 8 GiB` D3cold RAM headroom).
3. **Gate 2**: `100%` `test-backend-ops -b Vulkan1` parity across all touched ops (`MUL_MAT_ID`, `MUL_MAT`, `GLU`, `ARGMAX`, `TOP_K`, `GET_ROWS`, `GATED_DELTA_NET`, `DSV4_HC_PRE`, `DSV4_HC_POST`, `POOL_1D`, `FLASH_ATTN_EXT`, `SILU`, `SIGMOID`, `SCALE`, `RMS_NORM`, `CPY`, plus any new PLE fusion op).
4. **Gate 3**:
   - Counterbalanced ABBA `llama-bench` (`stock v1.1.1` vs `qwen4-opt5-rc1`, AND `qwen4-opt-rc1` vs `qwen4-opt5-rc1`) via `scripts/run_abba_qwen4.py`.
   - `22/22` held-out qualification (`qualify10 --run-sampling-smokes` + `qualify12`, `0` hallucinations, greedy + Qwen4 official `temp=1.0/0.7, top_k=20` + JSON grammar).
5. **Gate 4**: **60-minute guarded soak** (`harness/qwen4_eval.py soak --duration-seconds 3600`): `0` HTTP errors, `0` guard trips, `0.0 MiB` steady VRAM/GTT drift, `< 1%` Q1→Q4 drift, `idle_recovered: true`.
6. Export new patches (`0010+`) into `patches/`, register `qwen4_opt5_engram_q8` in `disiri_model_ctl.py` (keep live service restored to its pre-run state unless instructed otherwise), update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, audit for zero local paths/secrets, and commit + push to `origin main`.
