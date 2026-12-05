# Phase 10 Handoff Package — `qwen4-opt10` (Qwen4-35B-A3B on AMD Radeon AI PRO R9700)

**Baseline Anchor**: Certified **`qwen4-opt9-rc1`** (commit `401a13e02`, patches `0001..0035` on upstream `llama.cpp` `78ab1ed22`, repo commit `e82105c`, currently active in `disiri-llama-server.service` and Hermes as `qwen4_opt9_engram_q8`).  
**Target Host**: AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, Mesa RADV `Vulkan1`), Ryzen 9 9950X, `59.2 GiB` DDR5 RAM.  
**Model**: `Qwen4-35B-A3B` (`UD-Q4_K_XL` backbone + embedded `Q5_K` MTP in VRAM + `engram-Q8_0` in CPU RAM), `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`).  
**Mission**: Execute **Phase 10 (`qwen4-opt10`, Tracks 1–3)** targeting the three highest-ROI bottlenecks exposed by post-Phase 9 profiling and the live Hermes multi-turn prefix-cache audit:
1. **Track 1 (Prefill `MUL_MAT_ID` WMMA + HC Bandwidth — `35.6%` + `19.3%` of `d=0` Prefill)**: Unlock `KHR_coopmat` FP16→FP32 WMMA for AMD RDNA 4 grouped `MUL_MAT_ID` (`Q4_K`/`Q5_K`/`Q6_K`, currently blocked by an Intel-only `prefer_f16_b` guard and oversized `BN=128` tiles on real-text `avg_n ≈ 32`), plus ablate FP16/fused prefill HC intermediates.
2. **Track 2 (Live Hermes Multi-Turn Prefix Caching & GDN Checkpoint Latency)**: Eliminate the four concrete multi-turn serving issues measured during the live Hermes audit — slot hijacking by 41-token auxiliary requests (`--slot-prompt-similarity 0.1`), `~65 ms` synchronous checkpoint D2H splits on tiny warm turns, system-prompt mutation full-cache wipes (`cache_n = 0`), and optionally bounded `--cache-ram 1024` + `--cache-idle-slots` (only if Gate 1 D3cold RAM headroom stays `>= 25 GiB` with `0.0 MiB` swap).
3. **Track 3 (Decode Sampling & `LM_HEAD` Polish)**: Fuse the `temp=1.0, top_p=0.95, top_k <= 64` Official Thinking / Hermes default probabilistic sampler into a single Wave32 Vulkan shader (eliminating 5 passes over 248,320 floats), and ablate a fused greedy `ARGMAX` epilogue in `LM_HEAD` (`m=248320, k=2048` `Q6_K`).

Upon passing all **4 Promotion Gates**, register `qwen4_opt10_engram_q8` and cut over `disiri-llama-server.service` + Hermes if `qwen4-opt10-rc1` strictly beats `qwen4-opt9-rc1`.

---

## 1. Certified `qwen4-opt9-rc1` Baseline & Phase 10 Targets

| Metric | Best Stock (`78ab1ed22`, `D=2`) | Phase 8 `qwen4-opt8-rc1` | **Phase 9 `qwen4-opt9-rc1` (`401a13e02`)** | **Phase 10 Target** |
|---|---:|---:|---:|---:|
| `qualify10` Mean Decode | `133.20 tok/s` | `180.93 tok/s` | **`185.39 tok/s`** | `>= 187 tok/s` |
| `qualify10` Aggregate / Peak Decode | `130.47` / `149.26` | `176.82` / `194.64` | **`181.88` / `202.41 tok/s`** | `>= 184` / `>= 204 tok/s` |
| 12K Prefill / Decode (`long_1`) | `2,717` / `128.5` | `3,191` / `167.3` | **`3,375.4` / `175.27 tok/s`** | **`>= 3,850` / `>= 176 tok/s`** |
| **Server `32K` Prefill / TTFT / Decode** | — | `2,846` / `11.464 s` / `133.9` | **`3,194.1` / `10.217 s` / `139.93 tok/s`** | **`>= 3,750` / `<= 8.7 s` / `>= 140 tok/s`** |
| **Server `49K` Prefill / TTFT / Decode** | — | `2,638` / `18.550 s` / `137.7` | **`3,130.5` / `15.631 s` / `134.29 tok/s`** (`13.97 ms`) | **`>= 3,600` / `<= 13.6 s` / `<= 13.9 ms`** |
| `dual_32k` Wall / Slow-Slot Stream | — | `25.27 s` (`[106.3, 13.2]`) | **`22.93 s` (`[135.61, 63.31]`, `2/2`)** | **`<= 19.8 s`, slow slot `>= 60 tok/s`** |
| **Official Thinking (`temp=1.0`, `phase6_suite`)** | — | `169.08 tok/s` (`13.94 ms`) | **`174.29 tok/s` (`13.56 ms/step`)** | **`>= 180 tok/s` (`<= 13.1 ms/step`)** |
| Sustained JSON Grammar (`phase6_suite`) | — | `140.93 tok/s` (`16.37 ms`) | **`189.86 tok/s` (`12.91 ms/step`)** | `>= 190 tok/s` (`<= 12.9 ms/step`) |
| **Warm Multi-Turn 20-tok Append TTFT (`d=5.6K`)** | — | — | **`82.5–100.7 ms`** (`4.12 ms/tok`, ckpt split) | **`<= 25–35 ms`** (`>= 2.5×` faster) |
| **Aux-Request Slot Isolation (`41-tok` vs `11K` Hermes)** | — | Evicts slot (`f_sim=0.122 > 0.10`) | Evicts slot (`f_sim=0.122 > 0.10`) | **`100%` warm-slot retention (`cache_n >= 11K`)** |
| ABBA `p8192` (`d=0` / `d=8192`) | `3,827.2` / `3,341.7` | `3,792.1` / `3,318.6` | **`4,323.3` / `3,839.4 tok/s`** | **`>= 5,000` / `>= 4,350 tok/s`** |
| ABBA `tg128` (`d=0` / `d=8192`) | `91.70` / `87.50` | `110.16` / `105.67` | **`114.94` / `108.73 tok/s`** | `>= 115.0` / `>= 108.8 tok/s` |
| Vulkan1 `test-backend-ops` Parity | — | `25,721 / 25,721` | **`25,721 / 25,721` (`100%`)** | **`25,721 / 25,721` (`100%`)** |
| 60-Min Guarded Soak | — | `1,550/1,550` (`146.6`, `+0.59%`) | **`1,577/1,577` (`161.38→161.79`, `+0.25%`)** | `100%` pass, `0` errs, `0.0 MiB` swap, `< 1%` drift |

---

## 2. Empirical Evidence Driving Phase 10

### A. Live Hermes Multi-Turn Prefix-Cache Audit (Measured on Live `qwen4_opt9_engram_q8`)
Running controlled multi-turn, tool-call, Thinking, and system-prompt-mutation probes against live `disiri-llama-server.service` (`127.0.0.1:8080`) plus inspecting production `journalctl` slot logs exposed four concrete findings:

1. **Clean multi-turn & tool-call prefix caching ALREADY works (`39×` TTFT speedup)**:
   - Non-Thinking 5.6K prompt: Turn 1 cold `prompt_n=5,596` (`3,201.7 ms` incl. D3cold wake) → Turn 2 `cache_n=5,623, prompt_n=20` (`82.5 ms`) → Turn 3 post-tool `cache_n=5,668, prompt_n=25` (`96.8 ms`) → Turn 4 `cache_n=5,707, prompt_n=20` (`100.7 ms`).
   - Thinking (`enable_thinking=True`, stripping `<think>` reasoning from history): Turn 1 cold `5,601` (`1,710.1 ms`) → Turn 2 `cache_n=5,597, prompt_n=36` (`93.1 ms`) → Turn 3 `cache_n=5,629, prompt_n=34` (`90.4 ms`), because `llama-server` saves a GDN checkpoint right before generation.
2. **Slot Hijacking Bug in Live Production Traffic (`--slot-prompt-similarity 0.1` default)**:
   - Production logs show a real `11,361`-token Hermes session getting `99.8%` cache reuse (`29` tokens, `156 ms`), immediately followed by a `41`-token auxiliary request matching `f_sim = 0.122 (> 0.100 thold)` on shared `<|im_start|>system` header tokens, which **selected and wiped the 11.3K main slot (`f_keep = 0.000`)** instead of routing to the idle LRU slot!
   - Raising `--slot-prompt-similarity` to `0.50` (and keeping `--parallel 2`) immediately prevents auxiliary/title/curator calls from evicting warm Hermes sessions.
3. **`~60–70 ms` Synchronous Checkpoint Overhead on Short Warm Turns**:
   - Every 20-token warm append took `82.5–100.7 ms` (`4.12–5.03 ms/tok`) despite zero graph reallocs (`0 / 0`), because `tools/server/server-context.cpp` (`fast_ckpt` lines `4825–4850`) ALWAYS splits the final `4` tokens into a second `llama_decode` call and synchronously D2H-copies a `~70–88 MiB` GDN+KV checkpoint even when the previous checkpoint is only 20 tokens behind!
   - Gating the trailing `n_last = 4` checkpoint split on `n_tokens_new > last_ckpt + min_tail_step` (or deferring/asyncing checkpoint D2H when only appending non-thinking turns, while still checkpointing before Thinking generation) can drop warm 20-token turn TTFT from `82–100 ms → ~20–30 ms`!
4. **System-Prompt Mutation Full Wipe (`f_sim=0.993` → `cache_n=0`) & `--cache-ram` Headroom**:
   - Mutating a timestamp at token `5,605` of a `5,615`-token system prompt yielded `f_sim=0.993` yet `cache_n=0` (`1,570 ms` full re-prefill), because GDN checkpoints are only created at `spans.is_user_start(...)` (after the system prompt). Placing a checkpoint after the static prefix or keeping system prompts immutable preserves `99%+` reuse.
   - Because `qwen4-opt9-rc1` (`0030`) holds **`34.5–35.2 GiB` free host RAM** (`0.0 MiB` swap), a strictly bounded `--cache-ram 1024` (`1.0 GiB` cap, holding ~8–12 full 11K–32K Qwen4 checkpoints) re-enables `--cache-idle-slots` while keeping `> 33 GiB` RAM headroom (`> 25 GiB` above the `8 GiB` D3cold floor) — worth Gate 1 D3cold verification!

### B. Post-Phase 9 Prefill Profile (`p1024 @ d=0` = `231.3 ms/chunk`)
- **`MUL_MAT_ID` (`82.4 ms` / `35.6%`)**: `q4_K` `29.9 ms` (`27.6 TFLOPS`), `q6_K` `19.8 ms` (`19.9 TFLOPS`), `q5_K` `19.1 + 14.0 ms` (`19.6–26.9 TFLOPS`).
  - **Root cause found in `ggml/src/ggml-vulkan/ggml-vulkan.cpp:9506`**:
    ```cpp
    // Intel coopmat1 matrix cores prefer f16 activations for quantized weights
    const bool prefer_f16_b = ctx->device->coopmat_support && !ctx->device->coopmat2 &&
                              ctx->device->vendor_id == VK_VENDOR_ID_INTEL &&
                              ggml_is_quantized(src0->type) && src1->type == GGML_TYPE_F32;
    ```
    Dense `MUL_MAT` (`line 7782`) enables `prefer_f16_b` for **all** `KHR_coopmat` GPUs and hits **`63.7 TFLOPS`** on R9700, whereas `MUL_MAT_ID` restricts it to `VK_VENDOR_ID_INTEL`, forcing R9700 onto non-WMMA `Q8_1` `mul_mmq.comp`! Furthermore, `mul_mm_cm1` tile selection uses `nei1` (`1024`) instead of per-expert expected tokens (`avg_n ≈ 32`), leaving `BN=128` tiles ~75% masked on real text.
- **`MUL_MAT q8_0` HC projections (`27.6 ms`) + `HC_POST_GATE` / `DSV4_HC_PRE` (`~16.9 ms`)**: `8192 × 1024 × f32 = 33.5 MB` activation writes/reads across 80 HC layers.
- **Probabilistic Sampling (`temp=1.0`, Official Thinking `13.56 ms/step` vs Greedy JSON `12.91 ms/step`)**: `~0.65 ms/step` gap from multi-pass `top_k(20) → top_p(0.95) → temp(1.0) → dist` over 248,320 logits.

### C. Phases 5–9 Dead Ends — Do NOT Retry
- `q8_0_matvec_dp4a` for `n=1..3`, `mul_mat_vec_q8_0_f32_f32` `NR=2/4` or `Wave32`, 4-lane `q8_0_hc_down_silu_v4`, `MUL_MAT_ID_GLU` `NR=4/1` or dual gate+up overlap, `RMS_Q8_0_HC_DOWN_SILU`, `ROUTER_MAX_N > 1`, `AVX-512` `ggml-cpu`, CPU `engram-Q8_0` async overlap (`~25–45 us/step`), GPU-resident MTP draft-1→draft-2 chaining (`~110–140 us/step`).
- Linear `D=3/4`, confidence-gated `D=2↔3`, flat suffix N-gram, GDN 1-branch tree verification (`9C-1`), and naive prompt-lookup side-path (`9C-2`, `min_match ∈ {6, 8}` regressed long-context decode due to haystack boilerplate false matches).
- Keep patch `0029` (`ggml_gallocr_needs_realloc` leaf validation) and patch `0030` (`POSIX_FADV_DONTNEED`) strictly intact.

---

## 3. Execution Plan (Tracks 1–3 + 4-Gate Certification)

### Phase 10A — Track 1: `KHR_coopmat` WMMA `MUL_MAT_ID` & Prefill HC Optimization
1. **10A-1 (`prefer_f16_b` + `KHR_coopmat` `mul_mm_cm1` for `MUL_MAT_ID` on RDNA 4)**:
   - Audit `ggml_vk_mul_mat_id_q_f16` (`ggml/src/ggml-vulkan/ggml-vulkan.cpp:9506`), `ggml_vk_mul_mat_b_type`, and `mul_mm.comp` (`COOPMAT1` + `MUL_MAT_ID` + `Q4_K`/`Q5_K`/`Q6_K`).
   - Enable `prefer_f16_b` on AMD RDNA 4 (`KHR_coopmat`) for `MUL_MAT_ID` (testing both direct quantized-dequant-in-LDS `mul_mm_cm1` and `m`-tile `BN=64` / `BN=32` sizing tailored to real-text `avg_n = (nei0 * nei1) / n_as`!).
   - **CRITICAL VALIDATION RULE**: Always test BOTH `llama-bench` (`p2048/p8192 @ d=0,8192`, `p1024 @ d=32768,49152` — all-zero dummy tokens route to 8 experts!) AND **real-text server prefill (`ctx_32k`, `ctx_49k`, `qualify10` `long_1`)** (real text routes across 256 experts, `avg_n ≈ 32`!), plus full `MUL_MAT_ID` `test-backend-ops -b Vulkan1 -o MUL_MAT_ID` parity!
   - Target: `p8192 @ d=0 >= 4,900–5,100 tok/s`, `ctx_32k` TTFT `<= 8.8 s`, `ctx_49k` TTFT `<= 13.8 s`, `0%` decode regression.
2. **10A-2 (Conditional — Prefill HC Bandwidth Reduction)**:
   - Profile remaining `p1024 @ d=0` bottlenecks after 10A-1. If `MUL_MAT q8_0 m=8192×256` / `m=260×8192` + `HC_PRE`/`HC_POST` (`~44.5 ms/chunk`) remain top-2, ablate fusing `DSV4_HC_PRE` or `FP16` staging for `n >= 64` prefill HC intermediates; keep ONLY if `>= +3%` net prefill gain with `100%` parity and `0%` decode regression.

### Phase 10B — Track 2: Hermes Multi-Turn Prefix Caching & GDN Checkpoint Tuning
1. **10B-1 (Warm-Turn Checkpoint Overhead Reduction in `tools/server/server-context.cpp`)**:
   - Profile the exact `82.5 ms` breakdown on a 20-token warm append (`create_checkpoint` D2H time vs `16 + 4` split decode overhead).
   - Ablate skipping redundant trailing `n_last = 4` splits/checkpoints when `slot.prompt.n_tokens() - last_ckpt < min_tail_step` AND `enable_thinking == false` (or when `prompt_n` is tiny and a recent checkpoint already exists within `<= 256` tokens), while preserving exact checkpointing before Thinking generation (`reasoning_content` stripping) so Scenario B retains `99%+` cache hit!
   - Target: Warm 20-token multi-turn TTFT drops from `82–100 ms` to **`<= 25–35 ms`** with zero loss of Scenario A/B cache hit rate.
2. **10B-2 (Slot Isolation, System-Prompt Prefix Checkpointing & Bounded `--cache-ram` Gate 1 Ablation)**:
   - Benchmark `--slot-prompt-similarity 0.50` in a reproducible 2-slot mixed Hermes + 41-token auxiliary-task harness script (`scripts/bench_hermes_cache.py`), proving `100%` retention of the `11K` main session (`cache_n >= 11,000` vs baseline `0`).
   - Verify whether live Hermes sessions mutate any tokens inside the system prompt across turns (e.g., timestamps or ephemeral blocks), and ablate placing an automatic GDN checkpoint at the end of the static system+tools prefix (or at a fixed early token boundary inside `> 4K` system prompts) so late-system-prompt mutations retain `>= 90%` prefix reuse instead of wiping to `cache_n = 0`.
   - Ablate `--cache-ram 1024` (with `--cache-idle-slots`) vs `--cache-ram 0` under Gate 1's 18-second D3cold eviction test (`runs/phase10/gate1_cache_ram_ablation.json`). Promote `--cache-ram 1024` in the `disiri_model_ctl.py` profile **ONLY** if D3cold `MemAvailable >= 24 GiB`, `active_swap_delta_mib == 0.0`, and eviction/restore speeds up multi-session switching by `>= 10×`; otherwise keep `--cache-ram 0` and promote `--slot-prompt-similarity 0.50` alone.

### Phase 10C — Track 3: Fused Single-Pass Probabilistic Sampler & `LM_HEAD` Greedy Argmax
1. **10C-1 (Fused Wave32 `top_k + top_p + temp + dist` Shader for `top_k <= 64`)**:
   - Profile the exact GPU time of the 5-stage `temp=1.0, top_p=0.95, top_k=20` backend sampler chain (`top_k` → `softmax` → `top_p` → `temp` → `dist`) on `248,320` logits.
   - Fuse into a 2-pass (block-top-K reduction → single-WG final top-K + softmax + top-P + multinomial draw) Wave32 Vulkan shader so Official Thinking (`temp=1.0`) and Hermes default sampling cut `~0.35–0.55 ms/step` (`174.3 → >= 179–182 tok/s`), preserving statistical equivalence and `100%` `test-backend-ops` parity.
2. **10C-2 (Conditional — Fused Greedy `ARGMAX` Epilogue in `LM_HEAD`)**:
   - Measure `lm_head` (`248,320 × 2048` `Q6_K`) + `ARGMAX` overhead (`~150–250 us/step`). Implement ONLY if `>= 150 us/step` is cleanly recoverable without regressing `n=1..3` `Q6_K` MatVec bandwidth.

### Phase 10D — Clean Release Build, 4-Gate Certification, Publish & Live Cutover
1. Clean Release build `qwen4-opt10-rc1` (`-DGGML_CCACHE=OFF`, portable AVX2, Vulkan SDK `1.4.363+`, verifying `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`), staged to `builds/qwen4-opt10-rc1/` and `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt10-rc1/` with `SHA256SUMS`.
2. Pass all **4 Promotion Gates**:
   - **Gate 1**: 18s idle D3cold wakeup (`>= 8 GiB` RAM headroom, `0.0 MiB` swap, `idle_recovered: true`).
   - **Gate 2**: Full `25,721 / 25,721` (`100%`) `test-backend-ops -b Vulkan1`.
   - **Gate 3**: Dual counterbalanced ABBA (`stock v1.1.1` & `qwen4-opt9-rc1`), `0K..49K` scaling, `22/22` holdout + `3/3` smokes, full `bench_phase6_suite.py --measure-attribution`, and new `scripts/bench_hermes_cache.py` multi-turn/isolation suite.
   - **Gate 4**: 60-minute guarded soak (`100%` pass, `0` HTTP errs, `0` guard trips, `0.0 MiB` swap/GTT drift, `< 1%` Q1→Q4 drift).
3. Export `0036+` patches into `patches/`, update `QWEN4_R9700_OPTIMIZATION_REPORT.md` & `README.md`, pass strict privacy/binary/`.log` audit, commit & push to `origin main`, register `qwen4_opt10_engram_q8` in `disiri_model_ctl.py` (retaining `qwen4_opt9_engram_q8`..`qwen4_udq4_engram_q8` & `inkling_opt6_dspark`), and switch live Hermes if `qwen4-opt10-rc1` strictly wins across gates.
