# Qwen4-35B-A3B Optimization Campaign Plan — DISIRI Radeon AI PRO R9700 (Vulkan RADV)

**Created**: 2026-12-04  
**Workspace**: `<repo-root>`  
**Inference Host (`DISIRI`)**: AMD Ryzen 9 9950X (16c/32t) · `59.2 GiB` usable DDR5 RAM (`8.0 GiB` swap) · AMD Radeon AI PRO R9700 (`Navi 48 / RDNA 4 gfx1201`, `32,624 MiB = 31.86 GiB` GDDR6 @ `640 GB/s`, PCI `0000:03:00.0`, `Vulkan1`, Mesa `26.0.8` RADV)  
**Build & Unit-Test Host**: `<build-host>` (`Linux x86_64`, GCC `13.3.0`, Vulkan SDK `1.4.363` / `shaderc v2026.4`)  
**Prior R9700 Reference Campaign**: `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/` (certified `opt6-r9700-rc2` live on `127.0.0.1:8080`, `opt7-r9700-rc1` staged with 6-patch series `0001..0006` on upstream `ee4671584`)

---

## 1. Selected Model Configuration & Memory Architecture

### Artifacts (`unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187d937d87d799be9a10fa30732ee31432c`)
- **Backbone + Embedded MTP (`VRAM`)**:
  `$MODELS_DIR/qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
  - Size: **`24.72 GB` (`23.02 GiB`)**
  - Embedded MTP head: `Q5_K` (`0.59 GB`, 1 full-attention draft layer sharing token embeddings + output head; no separate `-md` file needed)
- **Standalone Engram / Per-Layer Token Embeddings (`System RAM`)**:
  `$MODELS_DIR/qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file`
  - Size: **`21.76 GB` (`20.27 GiB`)** — `per_layer_token_embd.weight` (`128 × 160,003,584 = 20.5B` values at layer 2)
  - Loaded via `--ple <path> -ot per_layer_token_embd=CPU` (bundled `11.52 GB` `IQ4_NL` split-2 is intentionally skipped)
  - Quality: `0.0053` relative RMSE vs BF16; reduces `UD-Q4_K_XL` Mean KLD from `0.0375 → 0.0352` (matching the `40.96 GB` BF16 engram) at zero VRAM cost
- **Vision Projector**: Skipped for initial text/agentic optimization (`mmproj-BF16.gguf`, `0.90 GB`, can be added later without changing weights)

### Qwen4-35B-A3B Architecture Summary (from `config.json` & `src/models/qwen4exp.cpp`)
- **40 layers** arranged as 10 repeating blocks of **`3× Gated DeltaNet (linear_attention)` + `1× Qwen Sparse Attention (full_attention)`**
  - Linear attention (`30` layers): `16` K heads × `128`, `32` V heads × `128`, `conv_kernel=4`, `float32` recurrent state (`~60 MiB/slot`)
  - Sparse full attention (`10` layers): `16` Q heads, **`2` KV heads**, **`head_dim=256`** (`GQA 8:1`), QSA indexer (`4` Q heads, `1` KV head, `dim=128`, `compress_ratio=4`, `top_k=2048`)
- **MoE (`40` layers)**: **`256` routed experts (`top_k=8` active) + `1` shared expert**, `d_model=2048`, `moe_intermediate_size=512` (~3B active params/token)
- **Hyper-Connections (`40` layers × 2 sub-blocks)**: `hc_count=4`, `hc_lowrank=256`
- **PLE / Engram (`layer 2`)**: `ngram_size=3`, `heads_per_ngram=8` (`16` hash heads × `128` dim = `2048`), `ple_conv_kernel_size=4`
- **Vocabulary**: **`248,320` tokens** (LM head `[2048, 248320]`)
- **MTP**: `1` full-attention layer (`--spec-type draft-mtp --spec-draft-n-max 2` baseline)

### Exact DISIRI Memory Budget (`--parallel 2 --ctx-size 131072 -ctk q8_0 -ctv q8_0`)
| Resource Pool | Component | Est. Footprint | Headroom / Notes |
|---|---|---:|---|
| **R9700 VRAM (`31.86 GiB`)** | `UD-Q4_K_XL` backbone + embedded `Q5_K` MTP | `23.02 GiB` | Leaves `8.84 GiB` before KV/scratch |
| | 10-layer QSA KV (`q8_0`) + QSA indexer KV @ `131K` | `~2.00 GiB` | Scales linearly (`~4.0 GiB` @ `2×128K`) |
| | 30-layer Gated DeltaNet recurrent + conv + `2` checkpoints + MTP KV | `~0.60 GiB` | Fixed per slot |
| | Vulkan compute graph / scratch (`-b 1024 -ub 512/1024`) | `~1.0–1.5 GiB` | Tuned in Phase 1/3 |
| | **Expected Free VRAM (`2×64K`)** | **~4.7–5.2 GiB** | Comfortable safety margin (`>= 512 MiB` guard) |
| **System RAM (`59.2 GiB`)** | `engram-Q8_0` (`--load-mode mmap`, pre-warmed page cache) | `20.27 GiB` | Clean file-backed pages; zero NVMe faults when warm |
| | OS + desktop + Antigravity + `llama-server` host RSS | `~8–10 GiB` | ~28–30 GiB free when Inkling service is stopped |
| | **D3cold Guard Consideration** | *Watch carefully!* | Idle `amdgpu` D3cold evicts `~27 GiB` VRAM → GTT/Shmem. Keeping engram as evictable `mmap` page cache (NOT `mlock`) + capping `--cache-ram` prevents swap thrashing during idle! |

---

## 2. Hard Invariants & Promotion Gates (Carried Over from DISIRI `opt4–opt7`)

1. **Zero OS / driver / kernel / firmware / GGUF modifications.** Never touch `$MODELS_DIR/DISIRI-stock-baseline.lXXJD6PQ/` or any model weights.
2. **Protect live service**: Always stop `disiri-llama-server.service` (`systemctl --user stop disiri-llama-server.service`) before running guarded R9700 benchmarks, and restore cleanly when done.
3. **Never push to external Git remotes** unless explicitly instructed; keep all branches local on `<build-host>` + export `.patch` series here.
4. **4 Mandatory Promotion Gates** (before any live cutover):
   - **Gate 1 — Hardware, Thermal, VRAM/GTT & RAM Guards**: Hotspot `< 100°C`, VRAM `< 95°C`, free VRAM `>= 512 MiB`, added GTT `<= 512 MiB`, zero swap growth during active inference, byte-exact idle VRAM/GTT recovery (`disiri_guard.py` + system RAM/swap monitor).
   - **Gate 2 — Op-Level Numerical Parity (`test-backend-ops -b Vulkan1`)**: `100%` pass across all touched ops (`MUL_MAT_ID`, `MUL_MAT`, `FLASH_ATTN_EXT`, `GATED_DELTA_NET`, `SSM_CONV`, `ARGMAX`, `TOP_K`, `GET_ROWS`, `POOL_1D`, `RMS_NORM`, `CPY`, `CONT`, plus any new fused Qwen4 ops).
   - **Gate 3 — Counterbalanced ABBA `llama-bench` + 22-Task Holdout Qualification**:
     - Counterbalanced `ABBA` (`stock v1.1.1+ → opt → opt → stock`) across `pp512/pp2048/pp8192/pp24576`, `pp2..pp5` (MTP verify), `tg128`.
     - Full 10-task (`qualify_disiri.py`) + 12-task extended multi-turn & concurrent 2-slot (`qualify_extended.py`) holdout (`22/22` pass, `0` hallucinated/unsupported claims).
     - Validate **both** greedy (`temp=0`) AND Qwen4's official probabilistic sampling (`temp=1.0, top_p=0.95, top_k=20` thinking; `temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5` non-thinking) + JSON grammar smoke!
   - **Gate 4 — 60-Minute Guarded Serving Soak (`soak_disiri.py`)**: `0` HTTP errors, `0` guard trips, `0.0 MiB` steady-state VRAM/GTT drift, flat Q1→Q4 throughput (`< 1%` drift), `idle_recovered=True`, plus an explicit **idle D3cold wakeup + engram re-residency check**.

---

## 3. Phased Optimization Campaign

### Phase 0 — Model Acquisition & Workspace Prep *(Complete)*
- [x] Select `UD-Q4_K_XL` (`24.72 GB`) + `engram-Q8_0` (`21.76 GB`), skipping split-2 `IQ4_NL` and redundant standalone MTP.
- [x] Complete downloads to `$MODELS_DIR/qwen4-35b-a3b/`, verify exact LFS SHA-256 checksums, write `SHA256SUMS`.
- [x] Verify `scripts/prewarm_engram.py` page-cache warming & `mincore` residency check.

### Phase 1 — Stock `llama.cpp v1.1.1+` Vulkan Baseline & Profiling (`qwen4-base`)
**Goal**: Establish an unpatched, reproducible `v1.1.1+` baseline on DISIRI and collect ground-truth `GGML_VK_PERF_LOGGER=1` kernel budgets before writing a single optimization line.

1. **Clean Upstream Build on `<build-host>`**:
   - Fetch latest `ggml-org/llama.cpp` (`>= v1.1.1`, commit `>= 1579b0254`, containing `#33626` Qwen4 + `#31185` `--ple` + `#33221` Vulkan `pool1d`).
   - Build clean stock Vulkan binaries (`-DGGML_VULKAN=ON -DGGML_CCACHE=OFF`, Vulkan SDK `1.4.363`), stage at `builds/qwen4-stock-v1.1.1/` with `SHA256SUMS`.
2. **Smoke, Memory & Engram Residency Verification**:
   - Launch with `scripts/launch_qwen4_baseline.sh` (`--ple`, `-ot per_layer_token_embd=CPU`, `-ctk q8_0 -ctv q8_0`, `--parallel 2 --ctx-size 131072`).
   - Record exact VRAM allocation (weights, KV, indexer KV, DeltaNet state, compute buffers, free VRAM), GTT delta, and engram RAM residency (`--lazy-mode off` vs `on`).
   - Verify thinking mode (`reasoning_effort`: `high`/`low`/`off`), `preserve_thinking`, and MTP (`--spec-type draft-mtp --spec-draft-n-max 1,2,3,4`).
3. **Baseline Benchmarks & Vulkan Kernel Profile**:
   - Guarded `llama-bench`: `pp512, pp2048, pp8192, pp24576`, `pp2..pp5` (MTP verify proxies), `tg128` (and `d=8192/24576` depth decode to measure QSA sparse attention scaling).
   - Capture `GGML_VK_PERF_LOGGER=1` traces for:
     - `M=1` decode (no MTP)
     - `M=3` (`D2`) and `M=4` (`D3`) MTP target verify + draft step
     - `pp8192` prefill (chunked at `-ub 512` and `-ub 1024`)
   - Adapt DISIRI's 10-task + 12-task qualification harness for Qwen4's chat template/reasoning format and record stock baseline scores, wall time, energy (Wh), and TTFT.

### Phase 2 — Forward-Port Proven DISIRI R9700 (`opt4–opt7`) Patches onto `v1.1.1+` (`qwen4-opt1`)
**Goal**: Immediately harvest all already-validated RDNA 4 Vulkan & server speedups that directly hit Qwen4-35B-A3B.

| Source Patch (`DISIRI_MODEL_OPTIMIZATION`) | Why It Applies Directly to Qwen4-35B-A3B | Check Upstream Status First |
|---|---|---|
| `0001` (`mul_mat_vecq` multi-col `B`-preload) | Cuts `Q4_K`/`Q5_K`/`Q8_0` redundant reads during MTP verify (`M=2..5`) | Verify against `v1.1.1` `mul_mat_vecq.comp` |
| `0002` (`URI RC5.1` `D>=256` FA `kvsep` + `W32_MIN_N=4` + `BAKI V4` fast checkpoint) | Qwen4 has 10 `head_dim=256` QSA layers (`GQA 8:1`) + 30 recurrent DeltaNet layers needing fast `--ctx-checkpoints` | Check if any piece landed upstream |
| `0003` (`VkEvent` timeline-semaphore GTT leak fix) | Prevents GTT BO leaks on event-synced speculative/hybrid paths | Check if landed upstream |
| `0004` (Grouped `MUL_MAT_ID`) | Foundation for Qwen4's 256-expert MoE at `M=2..8` verify | Port + extend to `Q4_K`/`Q5_K`/`Q6_K` in Phase 3 |
| `0005` (`GDN` replay fusion + K/V-only MTP catch-up + `DVM2`) | Qwen4 has 30 Gated DeltaNet layers + embedded MTP + `248,320` vocab! | Adapt from `qwen35.cpp` → `qwen4exp.cpp` |
| `0006` (2-pass Vulkan `ARGMAX` `106.5×` + `--backend-sampling` w/ `reasoning_budget` & bounded `top_k`) | **`248K` vocab!** Saves `~850 us`/draft step on `ARGMAX`; Qwen4's official `top_k=20` keeps GPU backend sampling active even in `temp=1.0`/`0.7` modes! | Port directly (`argmax_part/final.comp` + `sampling.cpp`) |

**Exit Gate**: `test-backend-ops` 100% pass + measurable ABBA speedup over `qwen4-stock-v1.1.1` + `22/22` qualification pass.

### Phase 3 — Qwen4-Specific RDNA 4 Vulkan & RAM-Engram Optimizations (`qwen4-opt2` / `opt3`)
Prioritized strictly by Phase 1/2 `GGML_VK_PERF_LOGGER=1` milliseconds (attack the largest measured buckets first):

1. **Tier A — 256-Expert MoE (`MUL_MAT_ID` `Q4_K` / `Q5_K` / `Q6_K` at `M=1` & `M=2..5`)**:
   - **Active-expert indirect dispatch compaction (`VkDispatchIndirectCommand`)**: With `256` experts and `top_k=8`, at `M=3` (`D2`) only `~18–24` experts (`<10%`) are active! Launching `gz=256` wastes `>90%` of workgroups across `40 × 3` (or `40 × 2` fused gate+up) MoE dispatches per step. Extending `count_experts.comp` to emit a compact `active_experts[]` list + `VkDispatchIndirectCommand` eliminates empty-expert launch overhead.
   - **Quantized grouped `mul_mat_vec_id` (`Q4_K`/`Q5_K`/`Q6_K`) + gate/up fusion**: Ensure `M=2..8` MTP verify uses grouped expert reads (avoiding `M×` redundant weight loads when two verify tokens hit the same expert) and verify `MUL + MULTI_ADD` expert reduction fusion.
2. **Tier B — MTP + `248,320`-Vocab Acceleration**:
   - Sweep `--spec-draft-n-max 1, 2, 3, 4` after `ARGMAX` + grouped `MUL_MAT_ID` land (optimal depth often shifts up, just as Inkling shifted `D4 → D6` once draft latency dropped).
   - **Nested Draft Vocab Mapping (`DVM2`) for Qwen4's `248,320` vocab**: Slice the MTP draft LM head (`output` `[2048, 248320]`) to a compact `64K/96K/128K` token subset (carefully preserving special tokens, byte tokens, space-prefixed English/code tokens, and top frequency tokens — avoiding the retired naive ID-prefix pitfall!) to cut MTP draft LM-head time `2–3×`.
   - **K/V-only single-layer MTP draft catch-up** in `src/models/qwen4exp.cpp` (mirroring `opt5` `qwen35.cpp`).
3. **Tier C — 40× Hyper-Connections (`hc_count=4, lowrank=256`), 30× Gated DeltaNet & 10× QSA**:
   - Inspect `GGML_VK_PERF_LOGGER=1` launch counts for Qwen4's 80 Hyper-Connection blocks/step (`hc_*` BF16/F32 small projections + weighted stream mix/expand). If HC + elementwise chains exceed `>3–4 ms/step`, design fused RDNA 4 Vulkan shaders (analogous to Inkling's `depth_mix`/`loop_ctrl` fusions).
   - Verify 30× Gated DeltaNet (`gated_delta_net`, `ssm_conv`, `softplus/sigmoid/scale`) uses `opt6` GDN replay fusion cleanly on Qwen4's shapes (`16` K / `32` V heads × `128`).
   - Profile 10× QSA indexer (`pool1d`, indexer QK, `top_k=2048` selection, sparse `FLASH_ATTN_EXT` `head_dim=256`) at `12K` and `32K` context — ensure zero unintended CPU fallbacks or pipeline bubbles.
4. **Tier D — CPU RAM Engram (`per_layer_token_embd`) & Serving Geometry**:
   - Measure exact Layer 2 CPU gather + PCIe H2D upload + `ple_conv1d` cost (microseconds/token during decode and prefill).
   - Compare `--lazy-mode off` (fully resident in RAM) vs `--lazy-mode on` (with `prewarm_engram.py`), CPU thread count (`-t` on 9950X 16 physical cores), and `-b`/`-ub` geometry (`512/256`, `1024/512`, `1024/1024`).
   - Tune `--cache-ram` + test **idle D3cold wakeup + RAM/swap behavior** so 24/7 serving never swaps under `20.3 GiB` engram + `~27 GiB` VRAM eviction.
   - Optional comparison (only if accuracy or headroom motivates it): A/B test `UD-Q5_K_M` (`25.16 GiB`) backbone reusing the exact same `engram-Q8_0` file.

### Phase 4 — Final Certification, Soak & Handoff Freeze
1. Clean release build (`qwen4-opt-rc1`), SHA-256 manifest, and unified `.patch` series on top of upstream `v1.1.1+`.
2. Pass all **4 Promotion Gates** (Hardware/RAM/D3cold Guard, `test-backend-ops` 100% parity, ABBA `llama-bench` + `22/22` holdout + probabilistic `temp=1.0/0.7` + JSON grammar, and 60-minute guarded soak).
3. Register a `qwen4_udq4_engram_q8` profile in `disiri_model_ctl.py` (keeping `inkling_opt6_dspark` intact for instant rollback/switching) and publish the final optimization report.

---

## 4. Retired Dead Ends to Avoid (From DISIRI R9700 History)
- Do **not** switch to ROCm 7.9 HIP on `gfx1201` (measured slower on every metric, `+7–8°C` hotter, and hits HIP Graph AQL packet aborts during decode).
- Do **not** use naive `0..N` ID-prefix DVM pruning (misses high-ID space-prefixed English/code tokens).
- Do **not** enable unbounded `top_k=0` GPU `--backend-sampling` on `temp > 0` (causes full-vocab `ARGSORT` + large D2H transfer; keep the `top_k <= 256` guard — Qwen4's native `top_k=20` is safely inside the fast path).
- Do **not** `mlock` the 20.3 GiB engram while `amdgpu` D3cold is active on 64 GB RAM (use pre-warmed `mmap` page cache instead so the kernel avoids swap pressure on idle eviction).
- Do **not** add `add_alloc_dep` on persistent KV/state tensors in `ggml_vk_graph_optimize`.
