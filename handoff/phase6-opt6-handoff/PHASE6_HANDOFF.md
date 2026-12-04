# Phase 6 Handoff Package — `qwen4-opt6` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt5-rc1`** (commit `34ae294e1`, patches `0001..0013` on upstream `llama.cpp` `78ab1ed22`, repo commit `cc5805e`)  
**Target Platform**: Linux `x86_64`, Ryzen 9 9950X (`59.2 GiB` DDR5 RAM, portable `AVX2` build), AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, `640 GB/s` theoretical BW, Mesa RADV `Vulkan1`)  
**Model Setup**: `Qwen4-35B-A3B` `UD-Q4_K_XL` (`23.02 GiB` VRAM, embedded `Q5_K` MTP) + `engram-Q8_0` (`20.27 GiB` CPU RAM via `--ple` + `-ot per_layer_token_embd=CPU` + `--load-mode none --lazy-mode off --cache-ram 0`) + `DVM3` (`32K/64K/128K`) draft vocab map (`profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin`) + `GGML_VK_MMVQ_W32_MIN_N=2`  
**Goal**: Modernize the benchmark harness (Bonsai 2.5 / URI methodology: re-anchor to `qwen4-opt5-rc1`, add `32K–49K` long-context + official Thinking + JSON grammar + step-attribution benchmarks), eliminate the remaining launch/copy/`TOP_K`/long-context QSA bottlenecks, push certified `2 × 64K` (`q8_0` KV) decode from **`158.0 tok/s` → `170–182+ tok/s`** (`32K–49K` decode `>= 93–95 tok/s` raw, `>= 150+ tok/s` MTP), and re-certify all 4 promotion gates (`qwen4-opt6-rc1`).

---

## 1. Certified `qwen4-opt5-rc1` Baseline & Roofline Breakdown

### Certified Baseline Metrics (Must Beat / Never Regress)

| Metric | Stock Best (`78ab1ed22`, `D=2`) | Phase 4 `qwen4-opt-rc1` (`231766e15`) | **Phase 5 `qwen4-opt5-rc1` (`34ae294e1`)** | Phase 6 Target |
|---|---:|---:|---:|---:|
| `qualify10` Mean Decode | `133.20 tok/s` | `152.00 tok/s` | **`158.00 tok/s`** | `>= 170 tok/s` |
| `qualify10` Aggregate Decode | `130.47 tok/s` | `145.47 tok/s` | **`153.11 tok/s`** | `>= 165 tok/s` |
| `qualify10` Peak / Multi-Turn Decode | `149.26 tok/s` | `170.64 tok/s` | **`170.75` / `175.12 tok/s`** | `>= 185 tok/s` |
| Official Thinking / Non-Thinking / JSON Smokes | — | `160.8` / `119.2` / `134.5` | **`144.95` / `125.08` / `124.13 tok/s`** | `>= 165` / `>= 140` / `>= 140` |
| 12K Prefill / Decode (`long_1`) | `2,717` / `128.5` | `3,142` / `140.3` | **`3,151` / `145.4 tok/s`** | `>= 3,250` / `>= 156 tok/s` |
| `qualify10` Wall / Energy | `21.67 s` / `1.858 Wh` | `17.34 s` / `1.345 Wh` | **`15.81 s` / `1.373 Wh`** | `<= 14.5 s` / `<= 1.30 Wh` |
| `qualify12` Wall / Wave1 Dual-12K / Wave2 16K | `36.67 s` / `10.92 s` / `7.80 s` | `31.67 s` / `9.09 s` / `7.16 s` | **`29.73 s` / `9.06 s` / `6.80 s`** | `<= 27.5 s` / `<= 8.5 s` / `<= 6.3 s` |
| ABBA `tg128` (`d=0` / `d=8192`) | `91.43` / `87.16` | `96.88` / `92.06` | **`100.07` / `94.47 tok/s`** | `>= 105` / `>= 100 tok/s` |
| ABBA `p3` (`d=0` / `d=8192`) | `157.40` / `159.41` | `170.26` / `169.52` | **`189.11` / `181.33 tok/s`** | `>= 205` / `>= 196 tok/s` |
| ABBA `p4` (`d=0` / `d=8192`) | `196.24` / `179.60` | `214.15` / `195.89` | **`228.35` / `206.65 tok/s`** | `>= 245` / `>= 225 tok/s` |
| ABBA `p8192` (`d=0` / `d=8192`) | `3,500.4` / `3,101.0` | `3,817.1` / `3,368.9` | **`3,990.0` / `3,493.0 tok/s`** | `>= 4,100` / `>= 3,600 tok/s` |
| Long-Context `tg128` (`d=32768` / `d=49152`) | — | — | **`90.08` / `87.64 tok/s`** | `>= 95` / `>= 93 tok/s` |
| Vulkan1 `test-backend-ops` Parity | — | `2,937 / 2,937` | **`4,200 / 4,200` (`100%`)** | `100%` pass (expanded) |
| 60-Min Guarded Soak | — | `1,422/1,422` (`126.8 tok/s`) | **`1,504/1,504` (`134.5 tok/s`, `+0.06%`)** | `>= 145 tok/s`, `0` errs, `< 1%` drift |

### `qwen4-opt5-rc1` Measured Vulkan Perf & Roofline Breakdown (`GGML_VK_PERF_LOGGER=1`)

Raw `tg128 @ d=0` (`9.99 ms/tok`) is already within **~5–10% of the R9700 `640 GB/s` GDDR6 memory-bandwidth floor** (~`5.5–5.8 GB` active weights/token). The remaining latency sits in **MTP verify (`batch=3/4`), micro-dispatches (`1,959`/step), `TOP_K`, housekeeping copies, skinny `Q8_0` MatVecs, and `32K–49K` QSA `GET_ROWS`**:

- **Verify (`pp3 @ d=0`)**: **`14,543.7 us`** logged, **`1,959` dispatches**:
  - Large `Q8_0` MatVecs (already ~`80–84%` of GDDR6 peak BW — low headroom):
    - `30× q8_0 m=12288 n=3 k=2048`: `1,501.2 us` (`50.04 us` each, **`~536 GB/s`**)
    - `40× q8_0 m=2048 n=3 k=4096`: `814.0 us` (`20.35 us` each)
    - `10× q8_0 m=8192 n=3 k=2048`: `353.7 us` (`35.37 us` each)
  - **Skinny `Q8_0` MatVecs (only `34–44%` of GDDR6 peak BW — HIGH headroom)**:
    - `79× q8_0 m=8192 n=3 k=256`: `801.4 us` (`10.14 us` each, **`~220 GB/s` / 34% BW**)
    - `79× q8_0 m=260 n=3 k=8192`: `639.2 us` (`8.09 us` each, **`~280 GB/s` / 44% BW**)
    - `98× q8_0 m=512 n=3 k=2048`: `478.6 us` (`4.88 us` each, **`~228 GB/s` / 36% BW**)
    - `39× q8_0 m=2048 n=3 k=512`: `243.2 us` (`6.24 us` each)
  - **MoE `MUL_MAT_ID_GLU` + `MUL_MAT_ID_MUL` (`3,297.1 us` = `22.7%` of `pp3`)**:
    - `24× q4_K GLU`: `1,107.4 us` (`46.14 us` at `batch=3` vs `23.38 us` at `batch=1`)
    - `15× q5_K GLU`: `864.6 us` (`57.64 us`) — *note: 1 of 16 `q5_K` layers and 1 of 24 `q6_K` layers missed fusion in Block 1; investigate why!*
    - `23× q6_K MUL`: `835.4 us` (`36.32 us`), `16× q5_K MUL`: `489.7 us` (`30.61 us`)
  - **Housekeeping & Micro-Dispatches (`> 2.7 ms`, `~900+` dispatches)**:
    - `91× FILL` (`365.0 us`), `92× CPY` (`357.2 us`), `84× GET_ROWS` (`313.2 us`) = **`1,035.4 us` (`7.1%`)**
    - `82× RMS_NORM_MUL (2048,4,3)` (`369.6 us`), `80× DSV4_HC_PRE` (`302.2 us`), `80× HC_POST_GATE` (`232.6–298.6 us`)
    - `10× TOP_K K=64 (64,1,1,1)` = **`464.3–526.5 us`** (`46–53 us` EACH for sorting 64 floats!)
  - Target LM-Head (`1× q6_K m=248320 n=1 k=2048`): `670.9–686.6 us` (`4.0–4.6%`, must stay lossless).
- **Long-Context Decode (`tg1 @ d=49,152`)**: **`17,033.3 us`** logged, **`1,774` dispatches**:
  - **`20× GET_ROWS`**: **`1,214.1 us` (`7.1%`, `60.70 us` each!)** — QSA sparse KV row gathering!
  - `10× FLASH_ATTN_EXT`: `782.3 us` (`4.6%`), `10× LIGHTNING_INDEXER`: `653.5 us` (`3.8%`), `10× TOP_K K=512 (12352,1)`: `495.9 us` (`2.9%`)
  - `40× ROPE`: `563.0 us` (`3.3%`), `52× MULTI_ADD`: `447.2 us` (`2.6%`), `71× SCALE`: `447.0 us` (`2.6%`).

### Phase 5 Lessons Learned — Do NOT Retry These Dead Ends
- **Phase 5A `MUL_MAT_ID_GLU` `NUM_ROWS=4` / `NUM_ROWS=1`**: `NUM_ROWS=4` spilled VGPRs (`pp3` dropped `218.7 → 199.0`), `NUM_ROWS=1` underutilized (`206.3`). Keep `NUM_ROWS=2`, `MIN_BATCH=1`.
- **Phase 5B intra-WG multi-wave `Q8_0` (`wg=128/256`) & 2-pass `split_k=4/8`**: Both regressed on RDNA 4 because LDS barriers and second-dispatch+global-barrier overhead (`~3.5 us`) exceeded CU-occupancy gains.
- **Phase 5E `AVX-512` `ggml-cpu`**: CPU `engram-Q8_0` gather is 100% DDR5 random-row-read bound (`158.20` vs `158.55 tok/s`). Keep portable `AVX2` for Release builds.
- **Null buffers in `ggml_vk_graph_optimize`**: Always guard `get_misalign_bytes()` behind `bool check_buffers = false` in fusion matchers, and set `need_alloc_dep=true` (or `in_inkling2_group`) so the graph optimizer never reorders fused chains.
- **`op_srcs_fused_elementwise`**: Always return `false` for broadcast/strided inputs in fused elementwise shaders to avoid aliasing bugs.

---

## 2. Hard Invariants & Discipline

1. **Zero OS / driver / kernel / firmware / GGUF edits.** Never modify model weights or certified `qwen4-opt-rc1` / `qwen4-opt5-rc1` baseline directories.
2. **Service hygiene**: Stop any live `disiri-llama-server.service` before guarded R9700 runs and restore it cleanly (`inkling_opt6_dspark` on `127.0.0.1:8080`, `/health` OK) when done (do NOT cut over live unless explicitly instructed).
3. **Never push to external upstream `llama.cpp` remotes.** Keep `llama.cpp` branches local on the build host (branch `qwen4-opt6` from `34ae294e1`) and export unified `.patch` files (`0014+`) into `<repo-root>/patches/`.
4. **Strict per-subphase ablation discipline**: Commit each subphase (6A–6E) cleanly, verify `100%` `test-backend-ops -b Vulkan1` parity + net gain on the updated benchmark suite vs `qwen4-opt5-rc1`. **Revert any subphase that regresses or fails parity.**
5. **Memory & D3cold invariant**: Preserve `--load-mode none --lazy-mode off --cache-ram 0` (`>= 512 MiB` free VRAM, `<= 512 MiB` added GTT, `>= 8 GiB` RAM headroom under D3cold, `0.0 MiB` steady swap growth).
6. **Privacy & repo hygiene**: Keep all committed files strictly free of hardcoded `/home/<user>` paths, private hostnames/IPs, secrets, `.log` files, or compiled binaries (`model_filename` in `llama-bench` JSON must be sanitized to `$MODELS_DIR/...`).

---

## 3. Phased Execution Plan (`qwen4-opt6`)

### Phase 6A — Benchmark Modernization (Bonsai 2.5 / URI Methodology) & Adaptive MTP `D=2/3` Re-Evaluation
- **Targets**: New `scripts/bench_phase6_suite.py` (or extended `harness/qwen4_eval.py`), plus CLI/env sweep on `builds/qwen4-opt5-rc1`.
- **Motivation**:
  - Shift the active comparison baseline to **`qwen4-opt5-rc1`** and add the workloads currently blind in `qualify10`: (1) **`32K` & `49K` server-level decode/TTFT/prefill** (including dual-slot `32K`), (2) **full-length Official Thinking** (`temp=1.0, top_p=0.95, top_k=20`, `500–1,500` tok traces), (3) **sustained JSON Schema grammar** throughput, and (4) **end-to-end step attribution** (GPU verify + draft + catch-up vs CPU `engram-Q8_0` / sampling / grammar wall time).
  - Also run a quick read-only upstream `llama.cpp` `git log` check (without destabilizing the branch) to note any upstream RDNA 4 / Qwen4 / `TOP_K` / `FLASH_ATTN_EXT` commits worth cherry-picking.
  - **Immediate zero-code win check**: Re-benchmark `--spec-draft-n-max 2` vs `3` vs `4` and **`LLAMA_MTP_ADAPTIVE=1`** (already present from patch `0005`, verify whether wired in `qwen4exp` / `server-context.cpp`) now that **`DVM3` `32K`** cut draft head ~7× and `p4` reached `206.7–228.4 tok/s`. Promote `D=3` or adaptive `D=2..3` ONLY if it strictly beats `D=2` across `qualify10`, `qualify12`, Thinking, and `32K` long-context with zero acceptance/quality regression.
- **Expected Gain**: Clean roofline + long-context + Thinking visibility, plus `+5% to +12%` decode if Adaptive MTP `D=2..3` wins cleanly.

### Phase 6B — Fast Wave32 `TOP_K` Shader & Redundant `FILL` / `CPY` Elimination
- **Targets**: `ggml/src/ggml-vulkan/vulkan-shaders/top_k.comp` (or `argsort.comp` / `topk_moe.comp`), `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.
- **Motivation**:
  - In `opt5d_perf3.log` and `opt5e_perf_d49152.log`, **`10× TOP_K K=64 (64,1,1,1)` takes `464–527 us`** (`46–53 us` EACH for 64 elements!) and **`10× TOP_K K=512 (12352,1)` takes `496 us`**.
  - **`91× FILL` (`365 us`) + `92× CPY` (`357 us`) = `722 us`** of pure housekeeping per step.
- **Design**:
  - Profile the exact `TOP_K` dispatch path (single-workgroup Wave32 bitonic/warp-select for `ncols <= 1024`, and multi-wave radix/block-select for QSA `K=512` over `12K–64K` blocks) to cut `10× TOP_K` from `~500 us → < 100 us`.
  - Trace all `91× FILL` and `92× CPY` nodes in the Qwen4 graph (`GGML_VK_PERF_LOGGER=1` with tensor names): eliminate redundant `count_experts` scratch `FILL`s (zero-init inside `count_experts` or single batched clear) and eliminate unnecessary `CPY` materializations before GDN/QSA/HC ops where strided views work directly.
- **Verification**: `test-backend-ops -b Vulkan1 -o TOP_K,ARGSORT,CPY,GATED_DELTA_NET` (`100%` pass) + perf trace + `qualify10` + `bench_phase6_suite`.
- **Expected Gain**: `-0.7 to -1.1 ms/step` (`+4–7%` raw decode).

### Phase 6C — Micro-Dispatch Collapse Wave 2 (`1,959 → ~1,300` Dispatches/Step)
- **Targets**: `ggml/src/ggml-vulkan/vulkan-shaders/`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `src/models/qwen4exp.cpp`.
- **Motivation**: Even after Phase 5D, `~600+` tiny elementwise/norm/RoPE dispatches still cost `~1.7–2.4 ms/step` in launch + barrier overhead.
- **Design** (ablate each fusion independently; keep only net winners):
  1. **Fuse `RMS_NORM_MUL + DSV4_HC_PRE`** (`80×` per step, `~672 us` combined) — eliminates 80 dispatches + 80 barriers.
  2. **Fuse `QK_NORM (RMS_NORM) + ROPE`** (`60× RMS_NORM(128,16)` + `40× ROPE` = `~838 us` at `49K`) — eliminates `40–60` dispatches + barriers.
  3. **Fold remaining `71× SCALE` (`447 us`) / `52× MULTI_ADD` (`447 us`)** into adjacent producers/consumers where safe and lossless.
- **Verification**: `test-backend-ops -b Vulkan1` (`100%` pass on `RMS_NORM,MUL,DSV4_HC_PRE,ROPE,SCALE,ADD`) + perf trace + `qualify10`.
- **Expected Gain**: `-0.5 to -0.9 ms/step` (`+3–6%` raw decode).

### Phase 6D — Skinny `Q8_0` MatVecs (`k=256`, `m=260`) & Batch-3 MoE `MUL_MAT_ID_GLU` Tuning
- **Targets**: `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp`, `mul_mat_vec_id_grouped_qk_q8_1.comp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.
- **Motivation**:
  - `79× q8_0 m=8192, k=256` (`801 us`) runs at only **`34%` of GDDR6 BW** because `k=256` is only 8 `Q8_0` blocks (1 block/lane per wave!). Processing **4–8 rows per Wave32** with `k=256` specialized unrolling (zero cross-wave LDS reduction) dramatically improves occupancy and instruction efficiency.
  - `MUL_MAT_ID_GLU` (`q4_K` + `q5_K`) + `MUL_MAT_ID_MUL` (`q6_K` + `q5_K`) still consumes **`3.30 ms` (`22.7%`)** at `batch=3`, AND `1` `q5_K` layer + `1` `q6_K` layer missed fusion in `opt5d_perf3.log` Block 1 (`15×` / `23×` instead of `16×` / `24×`).
- **Design**:
  - Investigate and fix the 2 missed MoE layer fusions (likely last/first layer shape or graph-order edge case).
  - Add a dedicated small-`K` (`k <= 512`, `m >= 2048`) multi-row Wave32 path for `Q8_0` MatVec (`m=8192, k=256`) and test `f16` B-staging / prefetch in `mul_mat_vec_id_grouped_qk_q8_1.comp` for `batch=2..4`.
- **Verification**: `test-backend-ops -b Vulkan1 -o MUL_MAT,MUL_MAT_ID,GLU` (`100%` pass) + perf trace + `qualify10`.
- **Expected Gain**: `-0.4 to -0.8 ms/step` (`+3–5%` decode).

### Phase 6E — Long-Context `32K–64K` Indexed QSA `FLASH_ATTN_EXT` & CPU `engram-Q8_0` Pipeline Overlap
- **Targets**: `src/models/qwen4exp.cpp` (QSA sparse attention graph), `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn*.comp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, CPU/Vulkan graph scheduling.
- **Motivation**:
  - At `d=49,152`, QSA gathers `top_k=512` sparse KV rows via **`20× GET_ROWS` (`1,214 us` = `7.1%` of step!)** before calling `FLASH_ATTN_EXT` (`782 us`).
  - Passing the `top_k` index tensor directly into an **indexed `FLASH_ATTN_EXT`** path avoids materializing gathered K/V tensors entirely (saving `1.21 ms/step` and cutting QSA KV bandwidth in half at `32K–64K`!).
  - Using Phase 6A's step-attribution profiler, check whether CPU `engram-Q8_0` `GET_ROWS` stalls Vulkan submission between steps; if CPU stall `> 0.3 ms/step`, prototype overlapping/prefetching CPU engram lookup with the `675 us` GPU LM-head + sampling phase.
- **Verification**: `test-backend-ops -b Vulkan1 -o FLASH_ATTN_EXT,GET_ROWS` (`100%` pass) + `32K/49K` `llama-bench` & server long-context correctness (needle-in-haystack at `32K` and `49K`).
- **Expected Gain**: `-1.0 to -1.3 ms/step` at `32K–49K` (`+6–8%` long-context decode), plus any host-stall reduction across all depths.

### Phase 6F — Clean Release Build (`qwen4-opt6-rc1`), Full 4-Gate Certification & Publish
1. Clean Ninja Release build (`-DGGML_CCACHE=OFF`, portable `AVX2`) staged to `builds/qwen4-opt6-rc1/` (+ space-free mirror for systemd) with tracked `SHA256SUMS`.
2. **Gate 1**: `harness/amdgpu_guard.py` + 18-second idle D3cold wakeup & RAM/swap safety check (`--cache-ram 0`, `>= 8 GiB` D3cold RAM headroom, `idle_recovered: true`).
3. **Gate 2**: `100%` `test-backend-ops -b Vulkan1` parity across all `4,200+` tests (core + Phase 5/6 fused ops, `MUL_MAT_ID`, `MUL_MAT`, `FLASH_ATTN_EXT`, `TOP_K`, `ROPE`).
4. **Gate 3**:
   - Dual counterbalanced ABBA `llama-bench` (`stock v1.1.1` vs `qwen4-opt6-rc1`, AND **`qwen4-opt5-rc1` vs `qwen4-opt6-rc1`**) via `scripts/run_abba_qwen4.py`, plus `0K..49K` scaling table.
   - `22/22` held-out qualification (`qualify10 --run-sampling-smokes` + `qualify12`, `0` hallucinations) + Phase 6A `32K–49K` & Thinking/JSON suite.
5. **Gate 4**: **60-minute guarded soak** (`harness/qwen4_eval.py soak --duration-seconds 3600`): `100%` pass, `0` HTTP errors, `0` guard trips, `0.0 MiB` steady swap/GTT/VRAM drift, `< 1%` Q1→Q4 drift, `idle_recovered: true`.
6. Export new unified patches (`0014+`) into `patches/`, register `qwen4_opt6_engram_q8` in `disiri_model_ctl.py` (restore live service cleanly to `inkling_opt6_dspark`), update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, run full privacy/binary audit, and commit + push cleanly to `origin main`.
