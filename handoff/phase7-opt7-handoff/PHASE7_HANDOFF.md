# Phase 7 Handoff Package — `qwen4-opt7` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt6-rc1`** (commit `60735ffd9`, patches `0001..0020` on upstream `llama.cpp` `78ab1ed22`, repo commit `f978cc3`)  
**Target Platform**: Linux `x86_64`, Ryzen 9 9950X (`59.2 GiB` DDR5 RAM, portable `AVX2` build), AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, `640 GB/s` theoretical BW, Mesa RADV `Vulkan1`)  
**Model Setup**: `Qwen4-35B-A3B` `UD-Q4_K_XL` (`23.02 GiB` VRAM, embedded `Q5_K` MTP) + `engram-Q8_0` (`20.27 GiB` CPU RAM via `--ple` + `-ot per_layer_token_embd=CPU` + `--load-mode none --lazy-mode off --cache-ram 0`) + `DVM3` (`32K/64K/128K`) draft vocab map (`profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin`) + `--backend-sampling` + `GGML_VK_MMVQ_W32_MIN_N=2`  
**Toolchain Requirement**: MUST configure CMake with **Vulkan SDK 1.4.363+** (`-DVulkan_GLSLC_EXECUTABLE` & `-DVulkan_INCLUDE_DIR`) so `int dot: 1`, `bf16: 1`, `KHR_coopmat`, `e2m1`, and `e4m3` stay enabled (never Ubuntu's default `/bin/glslc` 1.3.275).  
**Goal**: Eliminate the remaining dense shared-expert, router, `RMS_NORM_MUL`, routed MoE `batch=3`, and `Q5_K` MTP-draft bottlenecks, introduce per-token confidence-gated `D=2↔3` speculative depth, push certified `2 × 64K` (`q8_0` KV) decode from **`170.0 tok/s` → `182–192+ tok/s`** (`tg128 @ d=0 >= 116 tok/s`, `tg128 @ 49K >= 106 tok/s`, 60-min soak `>= 152 tok/s`), and re-certify all 4 promotion gates (`qwen4-opt7-rc1`).

---

## 1. Certified `qwen4-opt6-rc1` Baseline & Roofline Breakdown

### Certified Baseline Metrics (Must Beat / Never Regress)

| Metric | Best Stock (`78ab1ed22`, `D=2`) | Phase 5 `qwen4-opt5-rc1` (`34ae294e1`) | **Phase 6 `qwen4-opt6-rc1` (`60735ffd9`)** | Phase 7 Target |
|---|---:|---:|---:|---:|
| `qualify10` Mean Decode | `133.20 tok/s` | `158.00 tok/s` | **`169.99 tok/s`** | `>= 182 tok/s` |
| `qualify10` Aggregate Decode | `130.47 tok/s` | `153.11 tok/s` | **`168.35 tok/s`** | `>= 178 tok/s` |
| `qualify10` Peak / Multi-Turn Decode | `149.26 tok/s` | `170.75` / `175.12 tok/s` | **`183.45` / `185.12 tok/s`** | `>= 195 tok/s` |
| Official Thinking / Non-Thinking / JSON Smokes | — | `144.95 / 125.08 / 124.13` | **`167.54 / 154.61 / 153.44 tok/s`** | `>= 180 / >= 165 / >= 165` |
| 12K Prefill / Decode (`long_1`) | `2,717` / `128.5` | `3,151` / `145.4` | **`3,184` / `167.1 tok/s`** | `>= 3,200` / `>= 178 tok/s` |
| Server `32K` / `49K` Context Decode | — | `109.45` / `120.92` | **`130.13` / `130.52 tok/s`** | `>= 142` / `>= 142 tok/s` |
| `qualify10` Wall / GPU Energy | `21.67 s` / `1.858 Wh` | `15.81 s` / `1.373 Wh` | **`15.67 s` / `1.287 Wh`** | `<= 14.5 s` / `<= 1.22 Wh` |
| `qualify12` Wall / Wave1 Dual-12K / Wave2 16K | `36.67 s` / `10.92 s` / `7.80 s` | `29.73 s` / `9.06 s` / `6.80 s` | **`28.67 s` / `8.90 s` / `6.42 s`** | `<= 27.0 s` / `<= 8.5 s` / `<= 6.1 s` |
| ABBA `tg128` (`d=0` / `d=8192`) | `91.71` / `87.37` | `100.29` / `94.62` | **`110.49` / `103.73 tok/s`** | `>= 116` / `>= 109 tok/s` |
| ABBA `p3` (`d=0` / `d=8192`) | `158.93` / `158.25` | `173.56` / `178.74` | **`212.14` / `195.61 tok/s`** | `>= 230` / `>= 210 tok/s` |
| ABBA `p4` (`d=0` / `d=8192`) | `197.80` / `177.02` | `219.60` / `206.09` | **`249.42` / `224.70 tok/s`** | `>= 268` / `>= 240 tok/s` |
| ABBA `p8192` (`d=0` / `d=8192`) | `3,518.3` / `3,114.8` | `3,995.5` / `3,498.5` | **`4,055.8` / `3,550.6 tok/s`** | `>= 4,055` / `>= 3,550 tok/s` |
| Long-Context `tg128` (`d=32768` / `d=49152`) | — | `90.08` / `87.64` | **`101.05` / `100.45 tok/s`** | `>= 107` / `>= 106 tok/s` |
| Vulkan1 `test-backend-ops` Parity | — | `4,200 / 4,200` | **`25,721 / 25,721` (`100%`)** | **`25,721 / 25,721` (`100%`)** |
| 60-Min Guarded Soak | — | `1,504/1,504` (`134.5 tok/s`) | **`1,550/1,550` (`143.4 tok/s`, `-0.27%`)** | `>= 152 tok/s`, `0` errs, `< 1%` drift |

### `qwen4-opt6-rc1` Measured Live MTP `batch=3` Profile & Remaining Budget

Bare `tg128 @ d=0` (`110.49 tok/s` = `9.05 ms/tok`) now runs at **~76% of the R9700 `640 GB/s` GDDR6 roof** (~`4.4 GB` active weights/token → `~6.9 ms` theoretical physical floor). In live `llama-server` MTP (`~14.1 ms/step` total = `~12.6 ms` GPU verify + `~1.15 ms` 2× MTP draft + `< 0.25 ms` host/engram), the remaining time sits in these exact buckets:

- **Routed MoE (`3,479.6 us` = `~27.6%` of verify step)**:
  - `24× MUL_MAT_ID_GLU q4_K m=512 n=8 k=2048 batch=3`: `1,126.9 us` (`47.0 us` each)
  - `16× MUL_MAT_ID_GLU q5_K m=512 n=8 k=2048 batch=3`: `895.4 us` (`56.0 us` each)
  - `24× MUL_MAT_ID_MUL q6_K m=2048 n=8 k=512 batch=3`: `947.4 us` (`39.5 us` each)
  - `16× MUL_MAT_ID_MUL q5_K m=2048 n=8 k=512 batch=3`: `509.9 us` (`31.9 us` each)
- **Large Dense `Q8_0` Projections (`3,426.1 us` = `~27.2%` of verify step)**:
  - `30× q8_0 m=12288 n=3 k=2048`: `1,916.8 us` (`63.9 us` each)
  - `40× q8_0 m=2048 n=3 k=4096`: `1,058.9 us` (`26.5 us` each)
  - `10× q8_0 m=8192 n=3 k=2048`: `450.4 us` (`45.0 us` each)
- **Unfused Shared-Expert + Router + Gate Cluster (`~1,850 us` = `~14.7%` of verify step — HIGHEST FUSION ROI)**:
  - `100× q8_0 m=512 n=3 k=2048`: `721.4 us` (`80×` are the `40` shared-expert `gate + up` pairs!) + `40× GLU`: `222.6 us` = **`~800+ us`**
  - `40× MUL_MAT_VEC f32 m=256 n=3 k=2048` (MoE router): `431.8 us` + `40× TOPK_MOE_EARLY_SOFTMAX_NORM`: `242.6 us` = **`674.4 us`**
  - `40× MUL_MAT_VEC f32 m=1 n=3 k=2048` (shared-expert sigmoid gate, `8 KB` weights!): `231.2 us` + `40× SIGMOID_MUL_ADD`: `234.0 us` = **`465.2 us`**
- **Hyper-Connections & Norms (`~2,050 us` = `~16.3%` of verify step)**:
  - `84× RMS_NORM_MUL(2048, 4, 3, 1)`: **`660.8 us`** (`7.87 us` each, sitting directly before `Q8_0_HC_DOWN_SILU`!)
  - `30× RMS_NORM_MUL(128, 32, 3, 1)`: **`276.8 us`** (`9.23 us` each)
  - `80× Q8_0_HC_DOWN_SILU` (`~617 us`), `80× Q8_0_HC_PRE_GATED` (`~510 us`), `80× HC_POST_GATE` (`~343 us`)
- **Target LM-Head (`1× q6_K m=248320 n=3 k=2048`)**: `805.9 us` (`~81%` of 640 GB/s roof for `417.4 MB`; must stay lossless).
- **MTP Draft Steps (`2×` per cycle = `~1,150 us/step`)**: Embedded MTP layer HC weights are **`Q5_K`** (not `Q8_0`), so they currently miss Phase 6D's `Q8_0_HC_PRE_GATED` and `Q8_0_HC_DOWN_SILU` kernels (`2× q5_K m=260, k=8192` + `3× q5_K m=8192, k=256` per draft).
- **Long-Context `49K` Overhead (`< 0.85 ms` total above `d=0`)**: `10× FLASH_ATTN_EXT` (`445 us`), `10× TOP_K K=512` (`231 us`), `10× GET_ROWS_LIGHTNING_INDEXER` (`~148 us`), `10× TOP_K_MASK` (`37 us`) — already yielding `91.5%` decode retention at `49K`.

### Phases 5 & 6 Lessons Learned — Do NOT Retry / Never Repeat These Pitfalls
1. **Dead ends (do not retry)**:
   - `MUL_MAT_ID_GLU` `NUM_ROWS=4` (spills VGPRs) or `NUM_ROWS=1` (under-occupied). Keep `NUM_ROWS=2`, `MIN_BATCH=1`.
   - Intra-WG multi-wave `Q8_0` (`wg=128/256`) and 2-pass `split_k=4/8` (barrier overhead > occupancy gain on RDNA 4).
   - `AVX-512` `ggml-cpu` (CPU `engram-Q8_0` is 100% DDR5 random-read bound; keep portable `AVX2`).
   - Fixed MTP `D=3`/`D=4` or acceptance-history `LLAMA_MTP_ADAPTIVE=1` (all regressed to `135–150 tok/s` vs `D=2` `158–170 tok/s`).
   - FP32 scalar-unpacked `Q8_0` MatVecs at `n=3`: always use hardware INT8 DP4A (`packSnorm4x8` + `dotPacked4x8EXT`) + `vec4` `B` loads when replacing `mul_mat_vecq` under `GGML_VK_MMVQ_W32_MIN_N=2`.
   - CPU/GPU `engram-Q8_0` overlap: measured host+engram overhead is `< 0.25 ms/step`, below ROI threshold.
2. **Critical Vulkan / RDNA 4 engineering traps caught in Phase 6**:
   - **Always verify Vulkan SDK 1.4.363 `glslc`** at configure time (startup banner MUST show `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`).
   - **`block_q8_0_packed16.qs` is `int16_t` (signed!)**: when packing two `int16_t`s into `int32_t` for `dotPacked4x8EXT`, ALWAYS mask the low half with `& 0xFFFFu` to prevent sign-extension clobbering the upper 16 bits!
   - **`ggml_vk_create_pipeline` `wg_denoms` divides dispatch `elements`**: never pass both `wg_denoms={2,1,1}` and `{(m+1)/2, 1, 1}`! Keep `wg_denoms={1,1,1}` when computing explicit workgroup counts.
   - **Subgroup reuse & internal-use guards**: in multi-op graph fusions (like `SIGMOID_MUL_ADD`), verify tail ops don't reuse skipped intermediate nodes (`x == sig || b == sig || b == mul`), and always run the **entire `25,721`-test** `test-backend-ops -b Vulkan1` suite before certifying.
   - **Production flags for apples-to-apples `qualify10`/`qualify12`**: ALWAYS pass `--batch-size 1024 --ubatch-size 1024 --extra-arg=--spec-type --extra-arg=draft-mtp --extra-arg=--spec-draft-n-max --extra-arg=2 --extra-arg=--backend-sampling` plus `--env LLAMA_MTP_DRAFT_VOCAB_MAP=...` (exact spelling!) and `--env GGML_VK_MMVQ_W32_MIN_N=2`.

---

## 2. Hard Invariants & Discipline

1. **Zero OS / driver / kernel / firmware / GGUF edits.** Never modify model weights or certified `builds/qwen4-opt-rc1`, `builds/qwen4-opt5-rc1`, or `builds/qwen4-opt6-rc1` directories.
2. **Service hygiene**: Stop any live `disiri-llama-server.service` before guarded R9700 runs and restore it cleanly (`inkling_opt6_dspark` on `127.0.0.1:8080`, `/health` OK) when done (do NOT cut over live unless explicitly instructed).
3. **Never push to external upstream `llama.cpp` remotes.** Keep `llama.cpp` branches local on the build host (branch `qwen4-opt7` from `60735ffd9`) and export unified `.patch` files (`0021+`) into `<repo-root>/patches/`.
4. **Strict per-subphase ablation discipline**: Commit each subphase (7A–7D) cleanly on `qwen4-opt7`, verify `100%` `test-backend-ops -b Vulkan1` parity + net gain vs `qwen4-opt6-rc1` on both `llama-bench` (`GGML_VK_MMVQ_W32_MIN_N=2`) and `qualify10` (exact production flags). **Revert any subphase that regresses or fails parity.**
5. **Memory & D3cold invariant**: Preserve `--load-mode none --lazy-mode off --cache-ram 0` (`>= 512 MiB` free VRAM, `<= 512 MiB` active added GTT, `>= 8 GiB` host RAM headroom under D3cold, `0.0 MiB` steady swap/VRAM drift).
6. **Privacy & repo hygiene**: Keep all committed files strictly free of hardcoded `/home/<user>` paths, private hostnames/IPs, secrets, `.log` files, or compiled binaries (`model_filename` in `llama-bench` JSON must be sanitized to `$MODELS_DIR/...`).

---

## 3. Phased Execution Plan (`qwen4-opt7`)

### Phase 7A — Dense Shared-Expert & Router Fusions + Benchmark Hygiene (`~1,850 us/step` target pool)
- **Targets**: `ggml/src/ggml-vulkan/vulkan-shaders/`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `src/models/qwen4exp.cpp`, `scripts/bench_phase6_suite.py`.
- **Tasks**:
  1. **Benchmark hygiene**: Fix the `dual_32k` prompt wording in `scripts/bench_phase6_suite.py` (replace `"backup recovery token for vault 4"` with a non-credential audit string such as `"calibration checksum ID for sensor bay 4"`) and re-baseline `qwen4-opt6-rc1` on `bench_phase6_suite.py` (`2/2` `dual_32k` pass, `100%` clean baseline). Also capture a fresh live warm `qwen4-opt6-rc1` MTP `GGML_VK_PERF_LOGGER=1` trace (`runs/phase7/opt6_rc1_mtp_vkperf.log`, untracked) to lock exact pre-7A timings.
  2. **Fused Shared-Expert `Q8_0` `gate + up + SwiGLU` (`Q8_0_GATE_UP_SILU`)**: Fuse `40×` dense shared-expert `ffn_gate_shexp` + `ffn_up_shexp` (`m=512, k=2048`, `Q8_0`) + `SwiGLU` into a single Wave32 DP4A kernel (`vec4` B loaded & quantized once via `packSnorm4x8`, computing both `gate` and `up` rows with `dotPacked4x8EXT`, applying `silu(gate) * up`), eliminating **`80` dispatches/step** (`-300 to -400 us/step`). Ensure `qwen4exp.cpp` emits `gate`, `up`, `swiglu` adjacently and protect in `ggml_vk_graph_optimize`.
  3. **Fused MoE Router (`f32 m=256, k=2048`) + `TOPK_MOE_EARLY_SOFTMAX_NORM`**: Collapse `40×` `MUL_MAT_VEC(f32, m=256, k=2048)` (`432 us`) + `TOPK_MOE` (`243 us`) into 1 Wave32 shader (1 WG per token, 256 threads = 1 expert/thread or 8 Wave32s, `vec4` loads of `x` and router weights, in-WG top-8 selection + softmax + renorm), eliminating **`40` dispatches + `40` barriers** (`-250 to -300 us/step`).
  4. **Fold `m=1` Shared-Expert Sigmoid Gate (`40× f32 m=1, k=2048`, `231 us`)**: Fuse the `m=1` dot product directly into `SIGMOID_MUL_ADD` (or a dedicated Wave32 `DOT_SIGMOID_MUL_ADD` shader that computes `sigmoid(dot(w, x)) * shexp + moe_out` in one pass, reading `w` (`8 KB`) and `x` (`8 KB`) once per token via `subgroupAdd`), eliminating **`40` tiny dispatches** (`-180 to -220 us/step`).
- **Verification**: `test-backend-ops -b Vulkan1 -o MUL_MAT,GLU,SOFT_MAX,UNARY,ADD,MUL` (`100%` pass) + warm MTP perf trace + `llama-bench` (`W32_MIN_N=2`) + `qualify10`.
- **Expected Gain**: `-0.7 to -0.95 ms/step` (`+5–7%` decode).

### Phase 7B — `RMS_NORM_MUL` Vectorization/Fusion & Large `Q8_0` Projection Audit
- **Targets**: `ggml/src/ggml-vulkan/vulkan-shaders/rms_norm.comp`, `q8_0_hc_down_silu.comp`, `mul_mat_vecq.comp` / `mul_mat_vec.comp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.
- **Motivation**:
  - `84× RMS_NORM_MUL(2048, 4, 3, 1)` (`661 us`) + `30× RMS_NORM_MUL(128, 32, 3, 1)` (`277 us`) = **`938 us/step`**, and the 80 HC `RMS_NORM_MUL` calls immediately feed `Q8_0_HC_DOWN_SILU` (`m=260, k=8192`).
  - Large `Q8_0` projections (`30× m=12288, k=2048` = `1,917 us`, `40× m=2048, k=4096` = `1,059 us`, `10× m=8192, k=2048` = `450 us`) total **`3.43 ms/step`** (`27%` of verify).
- **Design** (ablate independently; revert any flat/regressing change):
  1. **Vectorized `vec4` Wave32 `RMS_NORM_MUL`** (or fused `RMS_NORM_MUL` directly inside `Q8_0_HC_DOWN_SILU` for the 80 HC chains where `x` is normalized in 4 × 2048 streams): eliminates `80` `96 KB` VRAM writes+reads and `80` dispatches (`-300 to -450 us/step`).
  2. **2-Row / 4-Row DP4A `Q8_0` MatVec Audit on `m=12288/8192/2048, k=2048/4096, n=1..4`**: Benchmark whether our `packSnorm4x8` + `dotPacked4x8EXT` 2-row-per-WG scheme (which beat `mul_mat_vecq` on `m=260, k=8192`) also beats `mul_mat_vecq` + `quantize_q8_1` on `30× m=12288, k=2048` and `40× m=2048, k=4096`. Keep ONLY if strictly faster with `100%` parity.
- **Verification**: `test-backend-ops -b Vulkan1 -o RMS_NORM,MUL,MUL_MAT` (`100%` pass) + perf trace + `llama-bench` + `qualify10`.
- **Expected Gain**: `-0.35 to -0.65 ms/step` (`+2.5–5%` decode).

### Phase 7C — MoE `batch=3` Inner-Loop Tightening & `Q5_K` MTP Draft Fusion
- **Targets**: `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_id_grouped_qk_q8_1.comp`, `q8_0_hc_pre_gated.comp` / `q5_k_hc_*`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.
- **Motivation**:
  - Routed MoE (`3,480 us` at `batch=3`) sustains ~55–68% of GDDR6 peak BW across `q4_K`, `q5_K`, and `q6_K`.
  - The 2× MTP draft steps (`~1,150 us/step` total) execute on the embedded `Q5_K` MTP layer, bypassing Phase 6D's `Q8_0` HC fusions (`2× q5_K m=260, k=8192` + `3× q5_K m=8192, k=256` per draft).
- **Design**:
  1. Profile `mul_mat_vec_id_grouped_qk_q8_1.comp` at `batch=3` for `q4_K`, `q5_K`, `q6_K`: test K-block prefetching / reduced VGPR pressure / `q5_K` bit-unpack streamlining while strictly keeping `NUM_ROWS=2`, `MIN_BATCH=1`.
  2. Profile the exact 2× MTP draft graph (`GGML_VK_PERF_LOGGER=1` on `llama-server`) and extend `HC_PRE_GATED` / `HC_DOWN_SILU` (or fast Wave32 `Q5_K` small-K/small-M paths) to the MTP layer if draft HC accounts for `>= 150 us/step`.
- **Verification**: `test-backend-ops -b Vulkan1 -o MUL_MAT_ID,MUL_MAT,DSV4_HC_PRE` (`100%` pass) + perf trace + `qualify10`.
- **Expected Gain**: `-0.25 to -0.55 ms/step` (`+2–4%` decode).

### Phase 7D — Per-Token Confidence-Gated Speculative Depth (`D=2↔3` MTP)
- **Targets**: `common/speculative.cpp`, `tools/server/server-context.cpp` (behind an opt-in flag or env var, e.g. `LLAMA_MTP_CONF_THRESHOLD=0.85` with `--spec-draft-n-max 3` and default behavior unchanged when unset).
- **Motivation**:
  - On `qwen4-opt6-rc1`, `D=2` averages `2.40 tok/step` (`~70%` acceptance) at `14.1 ms/step` (`170 tok/s`).
  - Phase 6A proved unconditional `D=3` and history-based `LLAMA_MTP_ADAPTIVE=1` regress because drafting a 3rd token on low-confidence tokens wastes both draft #3 (`~0.55 ms`) and `pp4` vs `pp3` verify latency (`~1.2 ms`).
  - However, on boilerplate code, JSON keys, and high-confidence reasoning tokens where draft-2's top-1 softmax probability `p_max >= 0.85–0.90`, draft-3 acceptance is `> 85%` — turning `2.40 tok/step` into **`2.65–2.75 tok/step`** with zero extra VRAM and zero quality change (exact lossless target verification!).
- **Design**:
  1. After sampling draft token 2 (using the existing GPU backend sampler / top-1 logit + log-sum-exp or `p_max` from the `32K` DVM3 draft head — zero extra host sync if piggybacked on the draft-2 token readback!), draft token 3 **only if** `p_max(draft_2) >= threshold` (and `p_max(draft_1) >= threshold`).
  2. Sweep `threshold ∈ {0.75, 0.82, 0.88, 0.92}` across `qualify10`, `qualify12`, `bench_phase6_suite.py` (`32K`, `49K`, Official Thinking `temp=1.0`, Sustained JSON).
  3. **Strict promotion bar**: Enable by default in `qwen4_opt7_engram_q8` ONLY if it strictly beats `D=2` on `qualify10`, `qualify12`, Official Thinking (`temp=1.0`), AND `32K/49K` long-context with zero quality/acceptance regressions and zero extra VRAM/graph-realloc churn! (Check `graph reallocs` in server logs when alternating `batch=3` and `batch=4` — if switching `n=3↔4` causes graph reallocs, ensure both graph sizes stay cached or revert!)
- **Expected Gain**: `+5% to +10%` end-to-end MTP decode (`+8 to +16 tok/s` orthogonal to kernel gains).

### Phase 7E — Clean Release Build (`qwen4-opt7-rc1`), Full 4-Gate Certification & Publish
1. Clean Ninja Release build (`build-opt7-rc1`, `-DGGML_CCACHE=OFF`, portable `AVX2`, **Vulkan SDK 1.4.363+**) staged to `builds/qwen4-opt7-rc1/` (+ space-free mirror in `/home/<user>/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt7-rc1/`) with tracked `SHA256SUMS`.
2. **Gate 1**: `harness/amdgpu_guard.py` + 18-second idle D3cold wakeup & RAM/swap safety check (`--cache-ram 0`, `>= 8 GiB` D3cold RAM headroom, `<= 512 MiB` active added GTT, `>= 512 MiB` free VRAM, `idle_recovered: true`), saved to `runs/phase7/gate1_d3cold_check.json`.
3. **Gate 2**: **Full `test-backend-ops test -b Vulkan1` parity (`25,721 / 25,721` = `100.000%`, `Backend Vulkan1: OK`)**, saved to `runs/phase7/gate2_parity_summary.json`.
4. **Gate 3**:
   - Dual counterbalanced ABBA `llama-bench` via `scripts/run_abba_qwen4.py`:
     (a) `stock v1.1.1` vs `qwen4-opt7-rc1` (`runs/phase7/gate3_abba_vs_stock.json`)
     (b) **`qwen4-opt6-rc1` vs `qwen4-opt7-rc1`** (`runs/phase7/gate3_abba_vs_opt6.json`)
     (sanitize `model_filename` to `$MODELS_DIR/...`).
   - `0K..49K` scaling JSON (`runs/phase7/opt7_longctx_scaling.json`).
   - `22/22` held-out qualification (`qualify10 --run-sampling-smokes` + `qualify12`, `0` hallucinations) + full `scripts/bench_phase6_suite.py` (`32K`, `49K`, `2/2` `dual_32k`, Thinking, Sustained JSON).
5. **Gate 4**: **60-minute guarded soak** (`harness/qwen4_eval.py soak --duration-seconds 3600`): `100%` pass, `0` HTTP errors, `0` guard trips, `0.0 MiB` VRAM/GTT/swap drift, `< 1%` Q1→Q4 drift, `idle_recovered: true`.
6. Export unified patches (`0021+`) into `patches/`, register `qwen4_opt7_engram_q8` in `disiri_model_ctl.py` (retaining `qwen4_opt6_engram_q8`, `qwen4_opt5_engram_q8`, and `qwen4_udq4_engram_q8`), restore live `disiri-llama-server.service` cleanly to `inkling_opt6_dspark` (`/health` OK), update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, run strict privacy/binary/log audit, and commit + push cleanly to `origin main`.
