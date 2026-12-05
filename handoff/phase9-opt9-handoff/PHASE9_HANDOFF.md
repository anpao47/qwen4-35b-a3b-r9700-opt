# Phase 9 Handoff Package — `qwen4-opt9` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt8-rc1`** (commit `027f293ac`, patches `0001..0029` on upstream `llama.cpp` `78ab1ed22`, repo commit `fb3bf83`)  
**Target Platform**: Linux `x86_64`, Ryzen 9 9950X (`59.2 GiB` DDR5 RAM, portable `AVX2` build), AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, `640 GB/s` theoretical BW / `~560 GB/s` practical STREAM, Mesa RADV `Vulkan1`)  
**Model Setup**: `Qwen4-35B-A3B` `UD-Q4_K_XL` (`23.02 GiB` VRAM, embedded `Q5_K` MTP) + `engram-Q8_0` (`20.27 GiB` CPU RAM via `--ple` + `-ot per_layer_token_embd=CPU` + `--load-mode none --lazy-mode off --cache-ram 0`) + `DVM3` (`32K/64K/128K`) draft vocab map (`profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin`) + `--backend-sampling` + `GGML_VK_MMVQ_W32_MIN_N=2`  
**Toolchain Requirement**: MUST configure CMake with **Vulkan SDK 1.4.363+** (`-DVulkan_GLSLC_EXECUTABLE` & `-DVulkan_INCLUDE_DIR`) so `int dot: 1`, `bf16: 1`, `KHR_coopmat`, `e2m1`, and `e4m3` stay enabled (never Ubuntu's default `/bin/glslc` 1.3.275).  
**Goal**: Execute Tracks 1–3 with strict per-subphase ablation and zero GGUF/OS edits — (1) eliminate the `+2.4 ms/step` JSON/tool-call grammar bottleneck, harden `--load-mode none` with built-in `POSIX_FADV_DONTNEED`, and audit async CPU engram prefetch; (2) accelerate `8K–49K` prefill/TTFT and concurrent `dual_32k` streaming fairness; (3) investigate lossless tree-verified (`batch=4`) or guarded high-precision (`L >= 6`) speculation on top of our Phase 8C zero-realloc graph cache — certify all 4 promotion gates (`qwen4-opt9-rc1`), publish cleanly to `origin main`, and **cut over the winning certified candidate as the default live model in `disiri-llama-server.service` and Hermes on this machine**.

---

## 1. Certified `qwen4-opt8-rc1` Baseline & Remaining Bottlenecks

### Certified Baseline Metrics (Must Beat / Never Regress)

| Metric | Best Stock (`78ab1ed22`, `D=2`) | Phase 7 `qwen4-opt7-rc1` (`b40d6b331`) | **Phase 8 `qwen4-opt8-rc1` (`027f293ac`)** | Phase 9 Target |
|---|---:|---:|---:|---:|
| `qualify10` Mean Decode | `133.20 tok/s` | `173.17 tok/s` | **`180.93 tok/s`** | `>= 182 tok/s` (`200+` if Track 3 wins) |
| `qualify10` Aggregate Decode | `130.47 tok/s` | `171.98 tok/s` | **`176.82 tok/s`** | `>= 178 tok/s` |
| `qualify10` Peak / Multi-Turn Decode | `149.26 tok/s` | `186.36` / `191.77 tok/s` | **`194.64` / `192.33 tok/s`** | `>= 195` / `>= 194 tok/s` |
| 12K Prefill / Decode (`long_1`) | `2,717` / `128.5` | `3,188` / `166.3 tok/s` | **`3,191` / `167.3 tok/s`** | `>= 3,450` / `>= 168 tok/s` |
| Server `32K` Prefill / TTFT / Decode | — | `2,846` / `11.46 s` / `126.5` (`15.82 ms`) | **`2,846` / `11.46 s` / `133.9 tok/s` (`15.33 ms`)** | `>= 3,150` / `<= 10.3 s` / `>= 135 tok/s` |
| Server `49K` Prefill / TTFT / Decode | — | `2,634` / `18.55 s` / `134.4` (`15.03 ms`) | **`2,638` / `18.55 s` / `137.7 tok/s` (`14.60 ms`)** | `>= 2,900` / `<= 16.8 s` / `>= 138 tok/s` |
| `dual_32k` Wall / `slot1` / `slot2` Decode | — | `25.22 s` / `103.3` / `13.7` | **`25.27 s` / `106.3` / `13.2 tok/s`** (`2/2` PASS) | `<= 25.5 s`, `slot2 >= 35–50 tok/s` (if fair) |
| Official Thinking (`phase6_suite`, `temp=1.0`) | — | `170.49 tok/s` (`13.92 ms/step`) | **`169.08 tok/s` (`13.94 ms/step`)** | `>= 170 tok/s` (`<= 13.9 ms/step`) |
| **Sustained JSON Grammar (`phase6_suite`)** | — | `165.35 tok/s` (`15.11 ms/step`) | **`140.93 tok/s` (`16.37 ms/step`)** (`8/8` PASS) | **`>= 168–178 tok/s` (`<= 14.3 ms/step`)** |
| **JSON Grammar Smoke (`qualify10`)** | — | `135.09 tok/s` | **`131.82 tok/s`** | **`>= 160 tok/s`** |
| `qualify10` Wall / `qualify12` Wall | `21.67 s` / `36.67 s` | `14.54 s` / `28.16 s` | **`14.01 s` / `29.43 s`** (`0.0 MiB` swap) | `<= 13.9 s` / `<= 27.5 s` |
| ABBA `tg128` (`d=0` / `d=8192`) | `91.80` / `87.49` | `114.35` / `107.03 tok/s` | **`115.83` / `108.80 tok/s`** | `>= 115.8` / `>= 108.8 tok/s` |
| ABBA `p8192` (`d=0` / `d=8192`) | `3,507.5` / `3,107.7` | `4,054.7` / `3,546.3 tok/s` | **`4,056.5` / `3,550.1 tok/s`** | **`>= 4,350` / `>= 3,850 tok/s`** |
| Long-Context `tg128` (`32K` / `49K` depth) | — | `105.14` / `102.92 tok/s` | **`106.49` / `104.61 tok/s`** (`93.1%` retention) | `>= 106.5` / `>= 104.6 tok/s` |
| Vulkan1 `test-backend-ops` Parity | — | `25,721 / 25,721` | **`25,721 / 25,721` (`100%`)** | **`25,721 / 25,721` (`100%`)** |
| 60-Min Guarded Soak | — | `1,585/1,585` (`145.4`, `+0.06%`) | **`1,550/1,550` (`145.73→146.59`, `+0.59%`, `0.0 MiB` swap)** | `100%` pass, `0` errs, `0.0 MiB` swap, `< 1%` drift |

### Physical Roofline Context After Phase 8
- Bare single-token decode (`115.83 tok/s` = `8.63 ms/tok` over `~4.40 GB` active weights) now sustains **`~510 GB/s` effective** (**`~91%` of R9700's `~560 GB/s` practical GDDR6 STREAM ceiling**), with dispatches/step down to `1,158` (`tg1_d4`) / `1,197` (`p3_d4`).
- Consequently, the largest remaining same-weights opportunities are **no longer micro-fusing `batch=1..3` decode MatVecs**; they are:
  1. **Serving & Grammar Bottlenecks (Track 2)**: `+2.43 ms/step` lost whenever strict JSON/tool-call grammar disables GPU `--backend-sampling`; startup swap risk (`3.8 GiB` swap spike observed in Gate 3 when stale GGUF page cache isn't dropped before `--load-mode none`); and un-overlapped CPU `engram-Q8_0` lookups.
  2. **Prefill / TTFT & Concurrent Multi-Slot Scheduling (Track 1)**: `32K` (`11.46 s`) and `49K` (`18.55 s`) prefill have not been systematically profiled or optimized since Phase 5/6, and `dual_32k` stalls `slot2` to `13.2 tok/s` behind `slot1`'s 32K prefill.
  3. **Next-Gen Lossless Speculation (Track 3)**: Leveraging our Phase 8A `n=4` DP4A kernel and Phase 8C zero-realloc graph cache (`0` changed-size reallocs) to increase accepted tokens/step beyond linear `D=2` without paying for a 3rd serial MTP draft step or regressing prose.

### Phases 5–8 Lessons Learned — Do NOT Retry
1. **Dead ends (do not retry)**:
   - `q8_0_matvec_dp4a` for `n = 1..3`, `mul_mat_vec_q8_0_f32_f32` `NUM_ROWS=2/4` or `Wave32`, or 4-lane coalesced `q8_0_hc_down_silu_v4` (all regressed vs hoisted-A F32 `NUM_ROWS=1, Wave64` at steady-state clocks).
   - `MUL_MAT_ID_GLU` `NUM_ROWS=4/1` or dual gate+up overlap, `RMS_Q8_0_HC_DOWN_SILU`, `ROUTER_MAX_N > 1`, intra-WG/2-pass `split_k` `Q8_0`, `AVX-512` `ggml-cpu`, `Q5_K` MTP HC fusion, GPU-resident MTP draft-1→draft-2 chaining (`~110–140 us/step < 150 us` gate).
   - Linear `D=3`/`D=4` or confidence-gated `D=2↔3` (`148.6–175.2 tok/s` even with `0` changed-size graph reallocs), history-based `LLAMA_MTP_ADAPTIVE=1`, or flat suffix N-gram replacing MTP (`130.9–134.1 tok/s`).
2. **Critical Vulkan / RDNA 4 & Host Memory Rules**:
   - **Always verify Vulkan SDK 1.4.363+ `glslc`** at configure time (`int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`).
   - **Never trust `GGML_VK_PERF_LOGGER=1` alone**: timestamp queries throttle R9700 clocks (~3.0 → ~2.2 GHz). Always validate with **warm steady-state `llama-bench`** (discarding cold reps) + live `qualify10` + `bench_phase6_suite.py`.
   - **Exact production flags** for server benchmarks: `--batch-size 1024 --ubatch-size 1024 --load-mode none --lazy-mode off --cache-ram 0 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`, `LLAMA_MTP_DRAFT_VOCAB_MAP="$PWD/profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin"`, `GGML_VK_MMVQ_W32_MIN_N=2`.
   - **Leaf-size realloc invariant**: Keep patch `0029` (`ggml_gallocr_needs_realloc` leaf loop) intact; any cached small-batch graph with unconsumed input leaves depends on it under dual-slot concurrent execution.
   - **Host page-cache hygiene**: Until Phase 9A-1 lands built-in `POSIX_FADV_DONTNEED`, call `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` on model/engram shards before guarded server runs following `llama-bench` so `max_swap_delta_mib == 0.0`.

---

## 2. Hard Invariants & Discipline

1. **Zero OS / driver / kernel / firmware / GGUF edits.** Never modify model weights or certified `builds/qwen4-opt*-rc1`.
2. **Service hygiene during benchmarking**: Stop `disiri-llama-server.service` before guarded R9700 runs so the GPU starts idle (`<= 512 MiB` VRAM used).
3. **Never push to external upstream `llama.cpp` remotes.** Branch `qwen4-opt9` locally from `027f293ac` on the build host and export unified `.patch` files (`0030+`) into `<repo-root>/patches/`.
4. **Strict per-subphase ablation discipline**: Commit each winning subphase (9A..9C) cleanly on `qwen4-opt9`, verify `100%` `test-backend-ops -b Vulkan1` parity + net gain vs `qwen4-opt8-rc1` on the relevant workload suite (`llama-bench`, `qualify10`, `qualify12`, `bench_phase6_suite.py`) with zero regression elsewhere. **Revert any subphase that regresses or fails parity.**
5. **Memory & D3cold invariant**: Preserve `--load-mode none --lazy-mode off --cache-ram 0` (`>= 512 MiB` free VRAM, `<= 512 MiB` active added GTT, `>= 8 GiB` host RAM headroom under D3cold, `0.0 MiB` steady swap/VRAM drift).
6. **Privacy & repo hygiene**: Keep all committed files strictly free of hardcoded local user-home paths, private hostnames/IPs, secrets, `.log` files, or compiled binaries (`model_filename` sanitized to `$MODELS_DIR/...`).
7. **Live Hermes Cutover (Final Step of Phase 9D)**: Explicitly authorized by the user — **only AFTER all 4 promotion gates pass and the repo is cleanly committed/pushed**, switch the winning certified candidate (`qwen4_opt9_engram_q8` if Phase 9 beats `qwen4-opt8-rc1` across gates; otherwise `qwen4_opt8_engram_q8`) as the default live model in `disiri-llama-server.service` and Hermes via `disiri_model_ctl.py switch <winning_profile>`, and verify `/health`, `/v1/models`, `~/.hermes/config.yaml`, and a live completion smoke.

---

## 3. Phased Execution Plan (`qwen4-opt9`)

### Phase 9A (Track 2) — Loader Hygiene, GPU-Assisted JSON Grammar Sampling & Async Engram Prefetch
- **Targets**: `src/llama-model-loader.cpp`, `src/llama-context.cpp`, `src/llama-sampling.cpp`, `common/sampling.cpp`, `tools/server/server-context.cpp`, `src/models/qwen4exp.cpp`.
- **Subtasks (ablate independently)**:
  1. **9A-1: Built-in `POSIX_FADV_DONTNEED` for `--load-mode none`** (Quick, High-Reliability Win):
     - In `llama-model-loader.cpp` (Linux `#ifdef __linux__`), after reading a GGUF/PLE file shard into VRAM or anonymous RAM under `--load-mode none` (`!use_mmap`), issue `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` so Linux does not retain a duplicate `20–44 GiB` page-cache copy that triggers `kswapd` anonymous swapping on 64 GiB hosts.
     - Verify: Run `llama-bench` (`0K..49K`) immediately followed by `qualify10 --no-prewarm` **without** any external Python `fadvise` helper, and confirm `max_swap_delta_mib == 0.0` and full `>= 180 tok/s` `qualify10` decode.
  2. **9A-2: Eliminate the `+2.4 ms/step` Strict JSON / Tool-Call Grammar Penalty**:
     - Profile `sustained_json` (`16.37 ms/step`) vs Thinking (`13.94 ms/step`) to split the `+2.43 ms/step` gap into: (i) `[248,320 × 3]` FP32 logit D2H transfer (`~3.0 MB/step`), (ii) CPU `llama_sampler_grammar_apply` full-vocab mask scan, and (iii) CPU `top_k`/greedy sorting.
     - Implement a **100% lossless fast path** for grammar-constrained sampling (especially `temp=0` greedy and `top_k/top_p` with backend sampling enabled):
       - **Approach A (Exact Top-K Speculative Grammar Fast Path — zero GPU shader risk)**: Run GPU backend `top_k` (e.g., `K=64` or `K=128` candidates + logits — only `512 B` D2H instead of `3.0 MB`!) first; apply the exact grammar filter to those top-K candidates on CPU; if at least one candidate passes grammar (which for greedy `temp=0` guarantees the exact argmax is in the top-K whenever any top-K token is valid — `> 99%` of steps!), sample identically on CPU; ONLY on the rare `< 1%` fallback where all top-K tokens are grammar-rejected, fetch full logits and run full-vocab grammar masking (zero approximation, mathematically 100% bit-identical to full-vocab greedy/top-k grammar!).
       - **Approach B (Parallel / Cached Grammar Masking)**: If full-vocab fallback or `temp > 0` `top_p` needs full logits, parallelize `grammar_apply` across verify rows or avoid redundant grammar-state copies across speculative verification steps.
     - Verify: `sustained_json` (`8/8` nodes PASS) jumps from `140.9 tok/s` (`16.37 ms/step`) → **`>= 165–175 tok/s` (`<= 14.5 ms/step`)**, `qualify10` `json_grammar` smoke jumps from `131.8` → **`>= 155–170 tok/s`**, and `qualify10` tool tasks (`tool_1..3`) + `22/22` holdout remain `100%` exact.
  3. **9A-3: Async CPU `engram-Q8_0` Gather / Upload Audit (Conditional)**:
     - Instrument wall time spent in CPU `per_layer_token_embd` `GET_ROWS` + H2D transfer during `p3` and `tg1`.
     - If `>= 150 us/step` is cleanly recoverable, overlap CPU engram gather/dequant for the ubatch with GPU execution (or hoist/pipeline H2D transfer); otherwise document the measured microsecond budget and skip.

### Phase 9B (Track 1) — `8K–49K` Prefill / TTFT Acceleration & `dual_32k` Fairness
- **Targets**: `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-vulkan/vulkan-shaders/{mul_mm.comp,mul_mm_id*,gated_delta_net*,flash_attn*,lightning_indexer*}`, `tools/server/server-context.cpp`.
- **Subtasks (ablate independently)**:
  1. **9B-1: `p2048` / `p8192` / `p32768` Prefill Kernel Profiling & Optimization**:
     - Capture warm Vulkan1 operator profiles for `p1024 @ d=0`, `p1024 @ d=32768`, and `p8192 @ d=0,8192` on R9700 (`ub=1024`).
     - Identify the top 3 prefill time buckets (typically: `MUL_MAT` / `MUL_MAT_ID` `KHR_coopmat` `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` tile configs, GDN chunked recurrence / `SSM_CONV`, and `32K/49K` QSA `LIGHTNING_INDEXER` + `FLASH_ATTN_EXT` `q8_0` KV prefill).
     - Optimize the highest-leverage prefill bottleneck(s) without regressing `tg128` / `p3` / `p4` decode:
       - Sweep RDNA 4 `KHR_coopmat` (`mul_mm` / `mul_mm_id`) tile/subgroup parameters or `q8_0` / `q4_K` / `q5_K` / `q6_K` prefill shader paths if under-utilizing R9700 WMMA (`16×16×16` FP16/BF16).
       - Audit `LIGHTNING_INDEXER` prefill (`n_tokens=1024` at `d=32768/49152`) and `GATED_DELTA_NET` chunked prefill (`30` layers) for coalescing / shared-memory / occupancy bottlenecks.
     - Verify: `100%` `test-backend-ops -b Vulkan1` parity on touched ops + warm `llama-bench` (`p512, p2048, p8192` at `d=0, 8192`, plus `p1024 @ d=32768`) + `ctx_32k` / `ctx_49k` TTFT in `bench_phase6_suite.py` + `0%` decode regression on `tg128`/`qualify10`.
  2. **9B-2: Concurrent `dual_32k` Prefill Interleaving & Tail Latency Audit**:
     - Inspect why `slot2` in `dual_32k` gets only `13.2 tok/s` (`154.7 ms/step`) while `slot1` prefills `31,831` tokens in `1021`-token chunks (`~31` batches × `~400 ms`).
     - Ablate a clean dynamic prefill-chunk cap when another slot is actively decoding (e.g., capping concurrent prefill chunk size to `256` or `512` tokens only when `n_decoding_slots > 0`, configurable via env/flag so single-slot prefill stays at full `ub=1024`).
     - Promotion bar: Keep ONLY if it cuts `slot2` worst-case decode step latency by `>= 2×` (`13.2 → >= 30–50+ tok/s`) while keeping total `dual_32k` wall time within `+2%` (`<= 25.8 s`), `qualify12` wall equal or faster, and single-slot `32K`/`49K` TTFT `0%` regressed. Otherwise document findings and keep `ub=1024` untouched.

### Phase 9C (Track 3) — Lossless Tree-Verified Speculation (`batch=4`) or Guarded Prompt-Lookup (`L >= 6`)
- **Targets**: `common/speculative.cpp`, `src/llama-context.cpp`, `src/models/qwen4exp.cpp`, `tools/server/server-context.cpp`.
- **Subtasks (strictly gated by feasibility & promotion bar)**:
  1. **9C-1: Feasibility Audit & Prototype — 1-Branch Top-2 MTP Tree Verification (`batch=4`)**:
     - Architecture: Keep the exact same `2` serial MTP draft steps as `D=2` (zero extra draft latency!). At draft step 1, emit the top-2 candidates `(d1_a, d1_b)` from `ctx_dft`; at draft step 2, extend `d1_a → d2_a`; verify `[t0, d1_a, d1_b, d2_a]` in a single `batch=4` target pass (hitting our Phase 8A `q8_0_matvec_dp4a` `n=4` kernel and Phase 8C zero-realloc graph cache!).
     - **Critical Qwen4 Feasibility Check FIRST**: Qwen4 has `30` GDN recurrent layers (`ssm_s` + `conv_s` via `rs_replay`) alongside `10` QSA attention layers. Before writing tree code, verify whether `llama_memory_recurrent` + `GDN_CONV_REPLAY_SILU` + `GDN_DIRECT_STATE_STORE` can cleanly execute a 2-branch causal tree (`t0 → d1_a → d2_a` and `t0 → d1_b`) with exact state rollback on `d1_b` acceptance and `< 0.5 ms` overhead.
     - If GDN tree-state branching is clean and `< 0.5 ms`, implement and ablate against `D=2` across `qualify10`, `qualify12`, `Official Thinking (temp=1.0)`, `32K/49K`, and `sustained_json`.
  2. **9C-2: Fallback — Strictly Guarded High-Precision Prompt-Lookup (`L >= 6`) Side-Path**:
     - If 9C-1 GDN tree-branching is infeasible or regresses, test a strictly gated exact prompt-lookup (only on long code/edit/RAG contexts with exact suffix match length `L >= 6`, proposing `3–4` tokens verified via our zero-realloc cache, and falling back to `D=2` MTP everywhere else).
  3. **Strict Promotion Bar**: Promote Track 3 ONLY if it is **100% mathematically lossless** (zero quality loss on deterministic `temp=0`, probabilistic `temp=1.0` Thinking, and `22/22` holdout), keeps `0` changed-size graph reallocs, keeps `min_free_vram_mib >= 5,000 MiB`, AND strictly improves or ties **every** suite (`qualify10`, `qualify12`, `Thinking`, `32K/49K`, `sustained_json`). If neither 9C-1 nor 9C-2 clears that bar, cleanly revert Track 3 and promote Tracks 1 + 2.

### Phase 9D — Clean Release Build (`qwen4-opt9-rc1`), Full 4-Gate Certification, Publish & Live Hermes Cutover
1. **Clean Release Build**: Fresh Ninja Release build (`build-opt9-rc1`, `-DGGML_CCACHE=OFF`, portable `AVX2`, **Vulkan SDK 1.4.363+**) staged to `builds/qwen4-opt9-rc1/` and `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt9-rc1/` with tracked `SHA256SUMS` (and update `.gitignore` to track `builds/qwen4-opt9-rc1/SHA256SUMS`). Verify `llama-bench --list-devices` shows `Vulkan1` with `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`.
2. **Gate 1**: `harness/amdgpu_guard.py` + 18-second idle D3cold wakeup & RAM/swap safety check (`WARM_OK` / `WAKE_OK`, `>= 512 MiB` free VRAM, `<= 512 MiB` active added GTT, `>= 8 GiB` D3cold RAM headroom, `0.0 MiB` swap delta, `idle_recovered: true`) → `runs/phase9/gate1_d3cold_check.json`.
3. **Gate 2**: Full `test-backend-ops test -b Vulkan1` (`GGML_VK_MMVQ_W32_MIN_N=2`): **`25,721 / 25,721` (`100.000%`, `Backend Vulkan1: OK`)** → `runs/phase9/gate2_parity_summary.json`.
4. **Gate 3**:
   - Dual counterbalanced ABBA `llama-bench` (`scripts/run_abba_qwen4.py`, `p=2,3,4,512,2048,8192`, `n=128`, `d=0,8192`, `reps=2`):
     (a) `stock v1.1.1` vs `qwen4-opt9-rc1` → `runs/phase9/gate3_abba_vs_stock.json`
     (b) **`qwen4-opt8-rc1` vs `qwen4-opt9-rc1`** → `runs/phase9/gate3_abba_vs_opt8.json`
     (sanitize all paths to `$MODELS_DIR/...`).
   - `0K..49K` scaling JSON (`p=3,4`, `n=128`, `d=0,8192,16384,32768,49152`, `reps=3`) → `runs/phase9/opt9_longctx_scaling.json`.
   - `22/22` held-out qualification (`qualify10 --run-sampling-smokes --no-prewarm` + `qualify12 --no-prewarm`, `0` hallucinations, `0.0 MiB` swap delta) + full `scripts/bench_phase6_suite.py` (`32K`, `49K`, `2/2` `dual_32k`, Official Thinking, Sustained JSON, attribution).
5. **Gate 4**: **60-minute guarded soak** (`harness/qwen4_eval.py soak --duration-seconds 3600`): `100%` pass, `0` HTTP errors, `0` guard trips, `0.0 MiB` swap/GTT drift, `< 1%` Q1→Q4 drift, `idle_recovered: true` → `runs/phase9/soak_opt9_rc1_60m/`.
6. **Publish**: Export unified patches (`0030+`) into `patches/`, register `qwen4_opt9_engram_q8` in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py` (retaining `qwen4_opt8_engram_q8`, `qwen4_opt7_engram_q8`, `qwen4_opt6_engram_q8`, `qwen4_opt5_engram_q8`, `qwen4_udq4_engram_q8`, `inkling_opt6_dspark`), update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, run strict privacy/binary/`.log` audit, and commit + push cleanly to `origin main`.
7. **Live Cutover to Winning Candidate in Hermes (Explicitly Requested)**:
   - Compare certified `qwen4-opt9-rc1` against `qwen4-opt8-rc1`. Choose `WINNING_PROFILE=qwen4_opt9_engram_q8` if `qwen4-opt9-rc1` passes all 4 gates and outperforms `qwen4-opt8-rc1` cleanly (otherwise fall back to `WINNING_PROFILE=qwen4_opt8_engram_q8`).
   - Run:
     ```bash
     python3 "$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py" switch "$WINNING_PROFILE"
     python3 "$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py" status
     ```
   - Verify:
     1. `disiri-llama-server.service` is `active (running)` on `127.0.0.1:8080`, `/health` returns `{"status":"ok"}`, and `/v1/models` reports `Qwen4-35B-A3B-UD-Q4_K_XL`.
     2. `$HOME/.hermes/config.yaml` is updated to `Qwen4-35B-A3B-UD-Q4_K_XL` (`base_url: http://127.0.0.1:8080/v1`, `context_length: 65536`) with lossless backup preserved in `$HOME/.hermes/backups/`, and Hermes dashboard service (if active) restarted cleanly.
     3. Run one live end-to-end completion smoke against `http://127.0.0.1:8080/v1/chat/completions` and confirm clean output, healthy VRAM/GTT headroom, and `0.0 MiB` swap growth.
