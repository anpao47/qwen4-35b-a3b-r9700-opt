# Phase 8 Handoff Package — `qwen4-opt8` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt7-rc1`** (commit `b40d6b331`, patches `0001..0025` on upstream `llama.cpp` `78ab1ed22`, repo commit `a9e7434`)  
**Target Platform**: Linux `x86_64`, Ryzen 9 9950X (`59.2 GiB` DDR5 RAM, portable `AVX2` build), AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, `640 GB/s` theoretical BW / `~560 GB/s` practical STREAM, Mesa RADV `Vulkan1`)  
**Model Setup**: `Qwen4-35B-A3B` `UD-Q4_K_XL` (`23.02 GiB` VRAM, embedded `Q5_K` MTP) + `engram-Q8_0` (`20.27 GiB` CPU RAM via `--ple` + `-ot per_layer_token_embd=CPU` + `--load-mode none --lazy-mode off --cache-ram 0`) + `DVM3` (`32K/64K/128K`) draft vocab map (`profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin`) + `--backend-sampling` + `GGML_VK_MMVQ_W32_MIN_N=2`  
**Toolchain Requirement**: MUST configure CMake with **Vulkan SDK 1.4.363+** (`-DVulkan_GLSLC_EXECUTABLE` & `-DVulkan_INCLUDE_DIR`) so `int dot: 1`, `bf16: 1`, `KHR_coopmat`, `e2m1`, and `e4m3` stay enabled (never Ubuntu's default `/bin/glslc` 1.3.275).  
**Goal**: Close the final `~0.8 ms/token` bandwidth gap on the `4.03 ms` dense `Q8_0` projections and `1.07 ms` `Q8_0_HC_DOWN_SILU`, collapse the remaining GDN epilogue dispatches (`~1.35 ms`), eliminate `llama_context` graph-reallocation thrash via multi-size `ggml_cgraph` caching to unlock lossless hybrid N-gram/MTP (or zero-realloc `D=2↔3`) speculation, push certified `2 × 64K` (`q8_0` KV) decode from **`173.2 tok/s` → `180–190+ tok/s`** (`tg128 @ d=0 >= 117 tok/s`, `tg128 @ 49K >= 106 tok/s`, 60-min soak `>= 150 tok/s`), and re-certify all 4 promotion gates (`qwen4-opt8-rc1`).

---

## 1. Certified `qwen4-opt7-rc1` Baseline & Roofline Breakdown

### Certified Baseline Metrics (Must Beat / Never Regress)

| Metric | Best Stock (`78ab1ed22`, `D=2`) | Phase 6 `qwen4-opt6-rc1` (`60735ffd9`) | **Phase 7 `qwen4-opt7-rc1` (`b40d6b331`)** | Phase 8 Target |
|---|---:|---:|---:|---:|
| `qualify10` Mean Decode | `133.20 tok/s` | `169.99 tok/s` | **`173.17 tok/s`** | `>= 180 tok/s` |
| `qualify10` Aggregate Decode | `130.47 tok/s` | `168.35 tok/s` | **`171.98 tok/s`** | `>= 178 tok/s` |
| `qualify10` Peak / Multi-Turn Decode | `149.26 tok/s` | `183.45` / `185.12 tok/s` | **`186.36` / `191.77 tok/s`** | `>= 192` / `>= 198 tok/s` |
| 12K Prefill / Decode (`long_1`) | `2,717` / `128.5` | `3,184` / `167.1 tok/s` | **`3,188` / `166.3 tok/s`** | `>= 3,190` / `>= 174 tok/s` |
| Server `32K` / `49K` Context Decode (`step_wall`) | — | `130.1` / `130.2` (`15.97`/`15.36 ms`) | **`126.5` / `134.4` (`15.82`/`15.03 ms`)** | `<= 15.0` / `<= 14.3 ms` |
| Official Thinking / Sustained JSON (`phase6_suite`) | — | `166.61` / `138.09 tok/s` | **`170.49` / `165.35 tok/s`** | `>= 176` / `>= 175 tok/s` |
| `qualify10` Wall / GPU Energy | `21.67 s` / `1.858 Wh` | `15.67 s` / `1.287 Wh` | **`14.54 s` / `1.256 Wh`** | `<= 14.0 s` / `<= 1.22 Wh` |
| `qualify12` Wall / Wave1 Dual-12K / Wave2 16K | `36.67 s` / `10.92 s` / `7.80 s` | `28.67 s` / `8.90 s` / `6.42 s` | **`28.16 s` / `8.83 s` / `6.39 s`** | `<= 27.0 s` / `<= 8.5 s` / `<= 6.1 s` |
| ABBA `tg128` (`d=0` / `d=8192`) | `91.65` / `87.34` | `108.81` / `103.77 tok/s` | **`113.47` / `106.93 tok/s`** (`113.40`/`107.07` vs opt6) | `>= 117` / `>= 110 tok/s` |
| ABBA `p3` / `p4` (`d=8192`) | `160.89` / `178.26` | `193.37` / `212.50 tok/s` | **`200.63` / `222.83 tok/s`** | `>= 210` / `>= 234 tok/s` |
| ABBA `p8192` (`d=0` / `d=8192`) | `3,509.3` / `3,106.8` | `4,044.2` / `3,539.6 tok/s` | **`4,058.5` / `3,544.8 tok/s`** | `>= 4,055` / `>= 3,545 tok/s` |
| Long-Context `tg128` (`d=32768` / `d=49152`) | — | `101.05` / `100.45 tok/s` | **`105.14` / `102.92 tok/s`** | `>= 108` / `>= 106 tok/s` |
| Vulkan1 `test-backend-ops` Parity | — | `25,721 / 25,721` (`100%`) | **`25,721 / 25,721` (`100%`)** | **`25,721 / 25,721` (`100%`)** |
| 60-Min Guarded Soak | — | `1,550/1,550` (`143.4 tok/s`, `-0.27%`) | **`1,585/1,585` (`145.4 tok/s`, `+0.06%`)** | `>= 150 tok/s`, `0` errs, `< 1%` drift |

### `qwen4-opt7-rc1` Measured Live MTP `batch=3` Profile & Physical Roofline

Warm bare decode (`tg64 @ d=4`: **`115.43 tok/s`** = **`8.66 ms/tok`**; ABBA `tg128 @ d=0`: **`113.47 tok/s`**) now runs at **~78–80% of R9700's `640 GB/s` theoretical GDDR6 peak** (within `~0.8 ms` of the `~7.86 ms` practical `560 GB/s` STREAM floor for `~4.40 GB` active weights/token). Dispatches/step are down to **`1,248`** (`tg1_d4`) / **`1,287`** (`p3_d4`).

In the live `llama-server` MTP trace (`runs/phase7/opt7c_mtp_vkperf.log`, `16.38 ms` perf-logged verify + `1.50 ms` `2×` MTP draft + catch-up), **the remaining recoverable latency sits in four clearly bounded buckets**:

1. **Large Dense `Q8_0` MatVecs (`4,025.8 us` = `24.6%` of verify — RUNNING AT ONLY ~60% STREAM)**:
   - `30× MUL_MAT_VEC q8_0 m=12288 n=3 k=2048` (`802.5 MB`): **`2,403.0 us`** (`334 GB/s` vs `1,433 us` @ `560 GB/s`!)
   - `40× MUL_MAT_VEC q8_0 m=2048 n=3 k=4096` (`357.0 MB`): **`1,058.3 us`** (`337 GB/s` vs `638 us` @ `560 GB/s`!)
   - `10× MUL_MAT_VEC q8_0 m=8192 n=3 k=2048` (`178.3 MB`): **`564.5 us`** (`316 GB/s` vs `318 us` @ `560 GB/s`!)
   - *(Plus `40× q8_0 m=2048 n=3 k=512`: `248.3 us` and `80× Q8_0_HC_DOWN_SILU m=260 n=3 k=8192` [`181 MB`]: **`1,066.0 us`**.)*
   - By contrast, `lm_head` `Q6_K m=248320 n=3 k=2048` (`416 MB` in `814.0 us`) already hits **`511 GB/s`** (`91%` of STREAM), and Phase 7A `Q8_0_GATE_UP_SILU` hit **`~440–480 GB/s`**. Closing `Q8_0` from `330 GB/s → 450–490 GB/s` is the #1 same-weights kernel prize.
2. **GDN Post-Recurrence & State-Update Tail (`~1,396 us` across `194` dispatches)**:
   - `30× GDN_DIRECT_STATE_STORE` (`312.3 us`), `44× SET_ROWS` (`261.9 us`), `60× RMS_NORM_SCALE` (`243.4 us`), `41× SIGMOID_MUL` (`235.0 us`), `30× GDN_REPLAY_GATHER3` (`176.4 us`), `30× SIGMOID` (`168.0 us`).
3. **MTP `2×` Draft + Catch-Up (`1,499 us` GPU + 3 host submit/sync round-trips)**:
   - Draft-1 (`605.8 us`, `68` dispatches) → host sync → Draft-2 (`607.2 us`, `68` dispatches) → host sync → Verify (`16.38 ms`) → Catch-up (`286.3 us`, `29` dispatches).
4. **Routed MoE `batch=3` (`2,966.9 us` = `18.1%` of verify — NEAR STREAM CEILING)**:
   - `24× q4_K GLU` (`928.5 us`), `24× q6_K MUL` (`795.4 us`), `16× q5_K GLU` (`733.1 us`), `16× q5_K MUL` (`509.9 us`). Already running near `450–500 GB/s` effective; do NOT disturb `NUM_ROWS=2, MIN_BATCH=1` unless a clean micro-win proves out on warm ABBA.

### Phases 5–7 Lessons Learned — Do NOT Retry / Never Repeat These Pitfalls
1. **Dead ends (do not retry)**:
   - `MUL_MAT_ID_GLU` `NUM_ROWS=4` or `1`, or overlapping gate+up 128-bit loads in `process_group_2..8` (inflates VGPRs across inlined `main()`, regressing `tg64` `115.43 → 113.61 tok/s`).
   - Fusing `RMS_NORM_MUL(2048, 4, 3)` into `Q8_0_HC_DOWN_SILU` (replicates `96 KB` RMSNorm across 130 WGs = `~29 MB/layer` redundant L2 traffic; regressed `tg128` `110.6 → 97.1 tok/s`). Keep standalone `rms_norm_vec4_2048.comp`.
   - Routing `ROUTER_TOPK_MOE` for `n > 1` (`GGML_VK_ROUTER_MAX_N=1` is optimal; `n=3,4` adds `+80 us`).
   - Intra-WG multi-wave `Q8_0` (`wg=128/256`) and 2-pass `split_k=4/8`, `AVX-512` `ggml-cpu`, fixed `D=3`/`D=4`, history-based `LLAMA_MTP_ADAPTIVE=1`, or non-DP4A FP32 `Q8_0` at `n=3`.
   - Variable-batch `D=2↔3` MTP **without** multi-size `ggml_cgraph` caching (alternating `batch=3↔4` tripled `graph reallocs` `15 → 42`, collapsed GPU power `287 W → 176 W`, and regressed all `τ ∈ {0.75..0.92}` to `127–147 tok/s`).
   - `Q5_K` MTP HC fusion (`< 65 us` remaining recoverable budget).
2. **Critical Vulkan / RDNA 4 engineering rules**:
   - **Always verify Vulkan SDK 1.4.363 `glslc`** at configure time (`int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`).
   - **Never trust `GGML_VK_PERF_LOGGER=1` alone**: GPU clock scaling under perf logging can invert small deltas; always validate with **warm steady-state `llama-bench`** (discarding first 2 cold-clock reps) + live `qualify10`.
   - **Use `pack32(i16vec2)` (or `& 0xFFFFu` masking)** on signed `int16_t` `block_q8_0_packed16.qs` before `dotPacked4x8EXT`.
   - **Coherent cross-wave barriers**: place `if (lane == 0u) memoryBarrierBuffer();` BEFORE `barrier()` when multiple Wave32s write coherent scratch buffers.
   - **Exact production flags** for apples-to-apples server benchmarks: `--batch-size 1024 --ubatch-size 1024 --load-mode none --lazy-mode off --cache-ram 0 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`, `LLAMA_MTP_DRAFT_VOCAB_MAP="$PWD/profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin"`, `GGML_VK_MMVQ_W32_MIN_N=2`.

---

## 2. Hard Invariants & Discipline

1. **Zero OS / driver / kernel / firmware / GGUF edits.** Never modify model weights or certified `builds/qwen4-opt-rc1`, `qwen4-opt5-rc1`, `qwen4-opt6-rc1`, or `qwen4-opt7-rc1`.
2. **Service hygiene**: Stop any live `disiri-llama-server.service` before guarded R9700 runs and restore it cleanly (`inkling_opt6_dspark` on `127.0.0.1:8080`, `/health` OK) when done (do NOT cut over live unless explicitly instructed).
3. **Never push to external upstream `llama.cpp` remotes.** Branch `qwen4-opt8` locally from `b40d6b331` on the build host and export unified `.patch` files (`0026+`) into `<repo-root>/patches/`.
4. **Strict per-subphase ablation discipline**: Commit each subphase (8A–8D) cleanly on `qwen4-opt8`, verify `100%` `test-backend-ops -b Vulkan1` parity + net gain vs `qwen4-opt7-rc1` on both warm `llama-bench` (`W32_MIN_N=2`) and `qualify10`. **Revert any subphase that regresses or fails parity.**
5. **Memory & D3cold invariant**: Preserve `--load-mode none --lazy-mode off --cache-ram 0` (`>= 512 MiB` free VRAM, `<= 512 MiB` active added GTT, `>= 8 GiB` host RAM headroom under D3cold, `0.0 MiB` steady swap/VRAM drift).
6. **Privacy & repo hygiene**: Keep all committed files strictly free of hardcoded `/home/<user>` paths, private hostnames/IPs, secrets, `.log` files, or compiled binaries (`model_filename` sanitized to `$MODELS_DIR/...`).

---

## 3. Phased Execution Plan (`qwen4-opt8`)

### Phase 8A — Coalesced 4-Lane Wave32 DP4A Dense `Q8_0` (`n=1..4`) & `Q8_0_HC_DOWN_SILU` Bandwidth Push (`~5.10 ms/step` target pool — HIGHEST ROI)
- **Targets**: `ggml/src/ggml-vulkan/vulkan-shaders/q8_0_matvec_dp4a.comp` (new), `q8_0_hc_down_silu.comp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml-vulkan-types.h`, `ggml-vulkan-push-constants.h`, `vulkan-shaders-gen.cpp`.
- **Motivation**: The 3 large dense `Q8_0` projections (`30× m=12288, k=2048` + `40× m=2048, k=4096` + `10× m=8192, k=2048` = `1.34 GB`) take **`4,026 us`** (`~330 GB/s`, only `~60%` of R9700 STREAM), and `80× Q8_0_HC_DOWN_SILU` (`181 MB`) takes **`1,066 us`**. Meanwhile, Phase 7A's coalesced 4-lane DP4A `Q8_0_GATE_UP_SILU` hit `~440–480 GB/s` and bypassed `quantize_q8_1` + barrier entirely.
- **Design** (ablate independently):
  1. **Coalesced 4-Lane Wave32 DP4A `Q8_0` MatVec (`q8_0_matvec_dp4a.comp`)**:
     - Covers contiguous `Q8_0` weights (`k % 256 == 0`, `m >= 1024`, `n ∈ {1..4}`), eliminating the separate `quantize_q8_1` dispatch + barrier and coalescing 4 lanes per 34-byte `Q8_0` block (8 blocks/Wave32/iter, `pack32(i16vec2)` + 2-op `subgroupShuffleXor` `amax` + `packSnorm4x8` + `dotPacked4x8EXT`, zero LDS/barriers).
     - Sweep `NUM_ROWS ∈ {2, 4}` (reusing quantized `B` across rows) and `WAVES_PER_WG ∈ {4, 8}` across `n=1, 2, 3, 4` on warm `llama-bench` (`d=4` and `d=8192`) to confirm strict wall-clock wins over stock `mul_mat_vecq` + `quantize_q8_1` (`NUM_ROWS=2` from Patch `0023`). Also check `40× m=2048, k=512` (`248 us`).
  2. **`Q8_0_HC_DOWN_SILU` Bandwidth Push (`80× m=260, k=8192`)**:
     - Test switching `q8_0_hc_down_silu.comp` from 1-lane-per-block (`256` threads = 1 iter of 256 blocks) to 4-lane-per-block coalesced loads (1 or 2 Wave32s per row, 4× unrolled K-loop, 4 rows/WG or 2 rows/WG) to see if coalesced cache-line reads beat the 1-iteration kernel on warm `p3`/`p4`/`tg64`. Keep ONLY if strictly faster.
- **Verification**: `test-backend-ops -b Vulkan1 -o MUL_MAT,UNARY,SCALE` (`100%` pass) + warm `llama-bench` (`p3`, `p4`, `tg64`, `d=4/8192`) + `qualify10`.
- **Expected Gain**: **`-500 to -850 us/step`** (`+3.5–6.0%`, bare `tg128` → `117–120 tok/s`).

### Phase 8B — GDN Post-Recurrence Epilogue & `SET_ROWS` Collapse (`~1.35 ms/step` target pool)
- **Targets**: `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net*.comp`, `set_rows.comp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `src/models/qwen4exp.cpp`.
- **Motivation**: Across the 30 GDN layers, `GDN_DIRECT_STATE_STORE` (`312 us`), `SIGMOID` (`168 us`), `SIGMOID_MUL` (`235 us`), `GDN_REPLAY_GATHER3` (`176 us`), `RMS_NORM_SCALE` (`243 us`), and `SET_ROWS` (`262 us`) still execute as `194` separate dispatches.
- **Design** (ablate independently):
  1. **Fused `GDN_DIRECT_STATE_STORE` + Output Gate (`SIGMOID_MUL` / `SILU_MUL`)**: Fold the trailing `SIGMOID` + `MUL` (or `SILU` gate) into the GDN output epilogue, eliminating **`60` dispatches/step** and `30` intermediate activation writes+reads.
  2. **Replay Gather / `SET_ROWS` Tightening**: Check whether `GDN_REPLAY_GATHER3` (`176 us`) can be folded cleanly into `GDN_DIRECT_STATE_STORE` without breaking `rs_replay` semantics, and benchmark a coalesced `vec4` Wave32 `SET_ROWS` path for `f16`/`q8_0` KV cache writes (`44× = 262 us`).
- **Verification**: `test-backend-ops -b Vulkan1 -o GATED_DELTA_NET,SET_ROWS,SIGMOID,MUL` (`100%` pass) + warm `llama-bench` + `qualify10`.
- **Expected Gain**: **`-250 to -400 us/step`** (`-60 to -90` dispatches/step, `+1.5–2.5%`).

### Phase 8C — Zero-Realloc Multi-Size `ggml_cgraph` Caching + Lossless Hybrid N-Gram / MTP Speculation
- **Targets**: `src/llama-context.cpp`, `src/llama-context.h`, `common/speculative.cpp`, `tools/server/server-context.cpp`.
- **Motivation**:
  - Phase 7D proved that alternating verify batch sizes (`batch=3↔4`) triggered **3× graph reallocations (`42` vs `15`)** because `llama_context` only holds a single cached compute graph (`gf_res_prev`), collapsing GPU power (`287 W → 176 W`) and destroying dynamic speculation.
  - Fixing multi-size graph caching is an architectural prerequisite for **any** adaptive or hybrid speculation (N-gram + MTP or confidence-gated `D=2↔3`).
- **Design**:
  1. **Zero-Realloc Multi-Size Graph Cache**: Cache up to `2–4` pre-allocated `ggml_cgraph` slots keyed by `(n_tokens, graph_signature)` (keeping memory overhead bounded — verify `min_free_vram_mib >= 5,000 MiB` and `0` changed-size `graph reallocs` in `slot print_timing` when alternating `n=3, 4, 5`).
  2. **Lossless Hybrid N-Gram / Prompt-Lookup + Embedded MTP**:
     - On repeated code identifiers, JSON keys, and tool schemas, a lightweight CPU suffix n-gram lookup (`n=4..6`, `< 10 us` host time, zero GPU draft cost) can propose `3–5` exact draft tokens when a match exists; otherwise fall back seamlessly to `D=2` embedded MTP.
     - Also re-sweep confidence-gated `D=2↔3` (`τ ∈ {0.88, 0.92, 0.95}`) now that `batch=3↔4` incurs **`0` graph reallocs**, and benchmark both against fixed `D=2`.
  3. **Strict Promotion Bar**: Enable by default in `qwen4_opt8_engram_q8` ONLY if `graph reallocs (changed size) == 0` AND it strictly beats fixed `D=2` across `qualify10`, `qualify12`, Official Thinking (`temp=1.0`), `32K/49K`, AND `sustained_json` with zero quality regression. Otherwise keep the zero-realloc cache (if net-neutral/positive) and keep `--spec-draft-n-max 2` as default.
- **Expected Gain**: **`+3–15%`** on code/JSON/multi-turn workloads (`+5–25 tok/s` on high-hit tasks), zero regression on prose/thinking.

### Phase 8D — GPU-Resident MTP Draft-1→Draft-2 Chaining & `dual_32k` Prefill Interleaving Audit (Conditional)
- **Targets**: `common/speculative.cpp`, `src/llama-context.cpp`, `tools/server/server-context.cpp`.
- **Design** (implement ONLY if profiling shows `>= 150 us/step` recoverable cleanly):
  1. **Single-Submit 2-Step MTP Draft**: Keep draft-1's GPU `ARGMAX` token device-resident so draft-1 (`606 us`) and draft-2 (`607 us`) execute back-to-back without a host sync round-trip between them (eliminating 1 PCIe sync/step).
  2. **Multi-Slot `dual_32k` Tail Latency Audit**: Check why `slot2` in `dual_32k` (`runs/phase7/gate3_rc1_phase6_suite.json`) waited behind `slot1`'s 32K prefill (`13.72` vs `103.26 tok/s`) and whether server-side chunked prefill scheduling improves concurrent `dual_32k` wall time without regressing `qualify12` or single-slot prefill.
- **Expected Gain**: **`-150 to -300 us/step`** (`+1–2%`) and improved concurrent long-context fairness.

### Phase 8E — Clean Release Build (`qwen4-opt8-rc1`), Full 4-Gate Certification & Publish
1. Clean Ninja Release build (`build-opt8-rc1`, `-DGGML_CCACHE=OFF`, portable `AVX2`, **Vulkan SDK 1.4.363+**) staged to `builds/qwen4-opt8-rc1/` (+ space-free mirror in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt8-rc1/`) with tracked `SHA256SUMS`.
2. **Gate 1**: `harness/amdgpu_guard.py` + 18-second idle D3cold wakeup & RAM/swap safety check (`--cache-ram 0`, `>= 8 GiB` D3cold RAM headroom, `<= 512 MiB` active added GTT, `>= 512 MiB` free VRAM, `idle_recovered: true`), saved to `runs/phase8/gate1_d3cold_check.json`.
3. **Gate 2**: **Full `test-backend-ops test -b Vulkan1` parity (`25,721 / 25,721` = `100.000%`, `Backend Vulkan1: OK`)**, saved to `runs/phase8/gate2_parity_summary.json`.
4. **Gate 3**:
   - Dual counterbalanced ABBA `llama-bench` via `scripts/run_abba_qwen4.py`:
     (a) `stock v1.1.1` vs `qwen4-opt8-rc1` (`runs/phase8/gate3_abba_vs_stock.json`)
     (b) **`qwen4-opt7-rc1` vs `qwen4-opt8-rc1`** (`runs/phase8/gate3_abba_vs_opt7.json`)
     (sanitize `model_filename` to `$MODELS_DIR/...`).
   - `0K..49K` scaling JSON (`runs/phase8/opt8_longctx_scaling.json`).
   - `22/22` held-out qualification (`qualify10 --run-sampling-smokes` + `qualify12`, `0` hallucinations) + full `scripts/bench_phase6_suite.py` (`32K`, `49K`, `2/2` `dual_32k`, Thinking, Sustained JSON).
5. **Gate 4**: **60-minute guarded soak** (`harness/qwen4_eval.py soak --duration-seconds 3600`): `100%` pass, `0` HTTP errors, `0` guard trips, `0.0 MiB` swap/GTT drift, `< 1%` Q1→Q4 drift, `idle_recovered: true`.
6. Export unified patches (`0026+`) into `patches/`, register `qwen4_opt8_engram_q8` in `disiri_model_ctl.py` (retaining `qwen4_opt7_engram_q8`, `qwen4_opt6_engram_q8`, `qwen4_opt5_engram_q8`, `qwen4_udq4_engram_q8`), restore live `disiri-llama-server.service` cleanly to `inkling_opt6_dspark` (`/health` OK), update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, run strict privacy/binary/log audit, and commit + push cleanly to `origin main`.
