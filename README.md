# Qwen4-35B-A3B Optimization on AMD Radeon AI PRO R9700 (Vulkan / RDNA 4)

Performance optimization, Vulkan RDNA 4 kernel fusion, and 4-gate certification repository for running **Qwen4-35B-A3B** (`UD-Q4_K_XL` backbone + embedded `Q5_K` MTP in VRAM + `engram-Q8_0` in CPU RAM) on an **AMD Radeon AI PRO R9700** (`Navi 48 / RDNA 4 gfx1201`, `32 GiB` GDDR6, Mesa RADV `Vulkan1`) with `llama.cpp`.

See [`QWEN4_R9700_OPTIMIZATION_REPORT.md`](QWEN4_R9700_OPTIMIZATION_REPORT.md) for the complete Phases 1–5 engineering report and [`CAMPAIGN_PLAN.md`](CAMPAIGN_PLAN.md) for the campaign methodology and promotion gates.

---

## Certified Headline Results (`qwen4-opt5-rc1` vs Phase 4 `qwen4-opt-rc1` vs Stock `llama.cpp` `78ab1ed22`)

Configuration: `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`), `LLAMA_MTP_DRAFT_VOCAB_MAP=profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin`, `GGML_VK_MMVQ_W32_MIN_N=2`.

| Metric | Stock Default (`mmap`) | Stock Best (`--load-mode none`, `D=2`) | Phase 4 `qwen4-opt-rc1` | **Phase 5 `qwen4-opt5-rc1`** | Gain vs Best Stock |
|---|---:|---:|---:|---:|---:|
| **`qualify10` Mean Decode** | `86.29 tok/s` | `133.20 tok/s` | `152.00 tok/s` | **`158.00 tok/s`** | **`+18.6%`** (`+83.1%` vs `mmap`) |
| **`qualify10` Aggregate Decode** | `82.19 tok/s` | `130.47 tok/s` | `145.47 tok/s` | **`153.11 tok/s`** | **`+17.4%`** (`+5.3%` vs RC1) |
| **`qualify10` Peak / Multi-Turn Decode** | `102.71 tok/s` | `149.26 tok/s` | `170.64 tok/s` | **`170.75` / `175.12 tok/s`** | **`+14.4%`** |
| **12K Context Prefill / Decode** | `2,337` / `102.7` | `2,717` / `128.5` | `3,142` / `140.3` | **`3,151` / `145.4 tok/s`** | **`+16.0%` / `+13.2%`** |
| **`qualify10` Wall Time / GPU Energy** | `34.31 s` / `1.75 Wh` | `21.67 s` / `1.858 Wh` | `17.34 s` / `1.345 Wh` | **`15.81 s` / `1.373 Wh`** | **`-27.0%` / `-26.1%`** |
| **`qualify12` Extended Wall / Wave2 16K** | — | `36.67 s` / `7.80 s` | `31.67 s` / `7.16 s` | **`29.73 s` / `6.80 s`** | **`-18.9%` / `-12.8%`** |
| **ABBA `llama-bench` `tg128` (`d=0` / `d=8192`)** | — | `91.43` / `87.16` | `96.88` / `92.06` | **`100.07` / `94.47 tok/s`** | **`+9.5%` / `+8.4%`** |
| **ABBA `llama-bench` `p8192` (`d=0` / `d=8192`)** | — | `3,500.4` / `3,101.0` | `3,817.1` / `3,368.9` | **`3,990.0` / `3,493.0 tok/s`** | **`+14.0%` / `+12.6%`** |
| **ABBA `llama-bench` `p3` (`d=0` / `d=8192`)** | — | `157.40` / `159.41` | `170.26` / `169.52` | **`189.11` / `181.33 tok/s`** | **`+10.8%` / `+13.2%`** |
| **Long-Context `tg128` (`32K` / `49K` depth)** | — | — | — | **`90.08` / `87.64 tok/s`** | `87.6%` of `d=0` at `49K` |
| **Vulkan1 `test-backend-ops` Parity** | — | — | `2,937 / 2,937` | **`4,200 / 4,200` (`100%`)** | Certified |
| **Held-Out Qualification + Smokes** | `10/10` | `22/22` | `22/22` + `3/3` | **`22/22` + `3/3` smokes (`0` hall.)** | Certified |
| **60-Minute Guarded Soak** | — | — | `1,422/1,422` (`126.8 tok/s`) | **`1,504/1,504` (`134.5 tok/s`, `+0.06%`)** | **`+6.0%` sustained** |

---

## Repository Layout

```text
├── LICENSE                             # MIT License
├── README.md
├── CAMPAIGN_PLAN.md                    # 4-phase optimization & 4-gate certification plan
├── QWEN4_R9700_OPTIMIZATION_REPORT.md  # Full Phases 1–5 engineering report, profiles, and results
├── GOAL_STARTING_PROMPT.md             # Campaign specification and invariants
├── model_manifest.json                 # Exact HF commit & SHA-256 checksums for weights
├── patches/                            # Unified git patch series (0001..0013) on llama.cpp 78ab1ed22
├── profiles/                           # Qwen4 DVM2 (64K/128K) and DVM3 (32K/64K/128K) draft vocab maps
├── harness/                            # Standalone Linux amdgpu hardware guard + qualification/soak harness
├── scripts/                            # ABBA llama-bench runner, DVM2/DVM3 builder, engram prewarm, verifier
├── builds/qwen4-opt-rc1/SHA256SUMS     # Certified Phase 4 release binary checksums
├── builds/qwen4-opt5-rc1/SHA256SUMS    # Certified Phase 5 release binary checksums
├── handoff/phase5-opt5-handoff/        # Phase 5 (qwen4-opt5) specification & handoff package
├── handoff/phase6-opt6-handoff/        # Phase 6 (qwen4-opt6) roadmap & /goal handoff package
└── runs/                               # Structured JSON/JSONL evidence across Phases 1–5
```

---

## Reproducing the Certified Release Build (`qwen4-opt5-rc1`)

Apply the unified patch series (`patches/0001..0013`) onto upstream `llama.cpp` commit `78ab1ed22`:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout -b qwen4-opt5 78ab1ed22
git am /path/to/qwen4-35b-a3b-r9700-opt/patches/*.patch

cmake -S . -B build-opt5-rc1 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_CCACHE=OFF \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON \
  -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-opt5-rc1 --target llama-server llama-bench test-backend-ops -j $(nproc)
```

### Patch Series Summary (`patches/`)
- `0001`–`0006`: Forward-ported RDNA 4 (`gfx1201`) R9700 optimizations (`opt4`–`opt7`): Q8_0 multi-column `B`-preload, FlashAttention `kvsep`/Wave32 tuning, `VkEvent` reclamation, grouped NVFP4/BF16 `MUL_MAT_ID`, Adaptive MTP + `DVM2` nested draft vocab + GDN replay fusion, 2-pass Vulkan `ARGMAX`, and `rbudget` GPU backend sampling.
- `0007`: Wave32 active-expert grouped `Q4_K`/`Q5_K`/`Q6_K` `MUL_MAT_ID` shader (`mul_mat_vec_id_grouped_qk_q8_1.comp`) + 2-op `HC_POST_GATE2` fusion.
- `0008`: Safe 3× `count_experts` caching (`ARGSORT`/`TOP_K`), Qwen4 `DVM2` nested 64K/128K draft head wiring, decode-guarded (`n_tokens <= 16`) K/V+QSA-`kpool`-only MTP catch-up, and `LLAMA_BENCH_PLE` split loader shim.
- `0009`: `SCALE_SILU` fusion in `unary.comp`, pre-sliced 4-op `HC_POST_GATE` in `qwen4exp.cpp`, and grouped `MUL_MAT_ID_MUL` routing-weight fusion across all 40 MoE down-projections.
- `0010`: **Phase 5A** — Fused Wave32 grouped MoE `gate + up + SwiGLU` (`MUL_MAT_ID_GLU`, `NUM_ROWS=2`, `MIN_BATCH=1`) across all 40/40 MoE layers (`-80` dispatches/step).
- `0011`: **Phase 5B** — Hoisted-A multi-column `Q8_0 × F32` MatVec on RDNA 4 bypassing `quantize_q8_1` + barrier (`-300` dispatches/step).
- `0012`: **Phase 5C** — Zero-extra-VRAM 3-tier nested `DVM3` (`32K/64K/128K`) draft vocab head (`ggml_view_2d` prefix slices) with Qwen4-calibrated vocab map (`scripts/build_qwen4_dvm2.py`).
- `0013`: **Phase 5D** — `QWEN4_PLE_GATE` (11-op Engram gate → 1 Wave32 shader), `SIGMOID_MUL_ADD` (40× shared-expert tails), `ADD_SOFTPLUS_MUL` (30× GDN alpha gates), and strided `UNARY_MUL` recovery (`41/41` `SIGMOID_MUL`).

---

## Operational Notes

- **Engram RAM residency**: Always launch with `--load-mode none --lazy-mode off` when placing `engram-Q8_0` (`20.27 GiB`) in CPU RAM (`--ple <engram> -ot per_layer_token_embd=CPU`). Default `mmap` causes backbone upload to evict ~91% of the engram from Linux page cache.
- **Idle D3cold safety**: Keep `--cache-ram 0` on 64 GiB-class hosts so `amdgpu` D3cold eviction of the `26.4 GiB` VRAM working set retains `> 8 GiB` free host RAM (`8,318.7 MiB` measured) alongside the `20.27 GiB` engram.
- **Portable AVX2**: CPU `engram-Q8_0` gather is DDR5 random-row-read bound; `AVX-512` yielded `0.0%` speedup in A/B testing (`158.20` vs `158.55 tok/s`), so `qwen4-opt5-rc1` builds with portable `AVX2`.
