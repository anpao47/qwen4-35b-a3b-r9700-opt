# Qwen4-35B-A3B Optimization on AMD Radeon AI PRO R9700 (Vulkan / RDNA 4)

Performance optimization, kernel fusion, and 4-gate certification repository for running **Qwen4-35B-A3B** (`UD-Q4_K_XL` backbone in VRAM + `engram-Q8_0` in CPU RAM) on an **AMD Radeon AI PRO R9700** (`Navi 48 / RDNA 4 gfx1201`, `32 GiB` GDDR6, Mesa RADV `Vulkan1`) with `llama.cpp`.

See [`QWEN4_R9700_OPTIMIZATION_REPORT.md`](QWEN4_R9700_OPTIMIZATION_REPORT.md) for the complete engineering report and [`CAMPAIGN_PLAN.md`](CAMPAIGN_PLAN.md) for the campaign methodology and promotion gates.

---

## Certified Headline Results (`qwen4-opt-rc1` vs Stock `llama.cpp` `78ab1ed22`)

Configuration: `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`), `LLAMA_MTP_DRAFT_VOCAB_MAP=profiles/draft_vocab_qwen4_nested_128k.bin`, `GGML_VK_MMVQ_W32_MIN_N=2`.

| Metric | Stock Default (`mmap`) | Stock Best (`--load-mode none`, `D=2`) | `qwen4-opt-rc1` | Gain vs Best Stock |
|---|---:|---:|---:|---:|
| **`qualify10` Mean Decode** | `86.29 tok/s` | `133.20 tok/s` | **`152.00 tok/s`** | **`+14.1%`** (`+76.2%` vs `mmap`) |
| **`qualify10` Peak Task Decode** | `102.71 tok/s` | `149.26 tok/s` | **`170.64 tok/s`** | **`+14.3%`** |
| **Official Thinking (`temp=1.0, top_k=20`)** | — | — | **`160.76 tok/s`** | GPU backend sampling active |
| **12K Context Prefill / Decode** | `2,337` / `102.7` | `2,717` / `128.5` | **`3,142` / `140.3 tok/s`** | **`+15.6%` / `+9.2%`** |
| **`qualify10` Wall Time / GPU Energy** | `34.31 s` / `1.75 Wh` | `21.67 s` / `1.858 Wh` | **`17.34 s` / `1.345 Wh`** | **`-20.0%` / `-27.6%`** |
| **`qualify12` Concurrent Wave1 (Dual-12K)** | — | `10.92 s` | **`9.09 s`** | **`-16.8%`** |
| **ABBA `llama-bench` `tg128` (`d=0` / `d=8192`)** | — | `91.32` / `87.22 tok/s` | **`96.90` / `92.05 tok/s`** | **`+6.1%` / `+5.5%`** |
| **ABBA `llama-bench` `p8192` (`d=0` / `d=8192`)** | — | `3,497.6` / `3,098.9` | **`3,821.5` / `3,373.4 tok/s`** | **`+9.3%` / `+8.9%`** |
| **Vulkan1 `test-backend-ops` Parity** | — | — | **`2,937 / 2,937` (`100%`)** | Certified |
| **Held-Out Qualification + Smokes** | `10/10` | `22/22` | **`22/22` + `3/3` smokes (`0` hall.)** | Certified |
| **60-Minute Guarded Soak** | — | — | **`1,422 / 1,422` (`0.0 MiB` drift, `-0.09%` Q1→Q4)** | Certified |

---

## Repository Layout

```text
├── LICENSE                             # MIT License
├── README.md
├── CAMPAIGN_PLAN.md                    # 4-phase optimization & 4-gate certification plan
├── QWEN4_R9700_OPTIMIZATION_REPORT.md  # Full engineering report, profiles, and results
├── GOAL_STARTING_PROMPT.md             # Campaign specification and invariants
├── model_manifest.json                 # Exact HF commit & SHA-256 checksums for weights
├── patches/                            # Unified git patch series (0001..0009) on llama.cpp 78ab1ed22
├── profiles/                           # Qwen4 248K DVM2 nested 64K/128K draft vocab map
├── harness/                            # Standalone Linux amdgpu hardware guard + qualification/soak harness
├── scripts/                            # Standalone ABBA llama-bench runner, engram prewarm, verifier, launcher
├── builds/qwen4-opt-rc1/SHA256SUMS     # Certified release binary checksums
├── handoff/phase5-opt5-handoff/        # Phase 5 (qwen4-opt5) roadmap & /goal handoff package
└── runs/                               # Structured JSON/JSONL evidence across Phases 1–4
```

---

## Reproducing the Release Build (`qwen4-opt-rc1`)

Apply the unified patch series (`patches/0001..0009`) onto upstream `llama.cpp` commit `78ab1ed22`:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout -b qwen4-opt-r9700 78ab1ed22
git am /path/to/qwen4-35b-a3b-r9700-opt/patches/*.patch

cmake -S . -B build-rc1 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_CCACHE=OFF \
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-rc1 --target llama-server llama-bench test-backend-ops -j $(nproc)
```

### Patch Series Summary (`patches/`)
- `0001`–`0006`: Forward-ported RDNA 4 (`gfx1201`) R9700 optimizations (`opt4`–`opt7`): Q8_0 multi-column `B`-preload, FlashAttention `kvsep`/Wave32 tuning, `VkEvent` reclamation, grouped NVFP4/BF16 `MUL_MAT_ID`, Adaptive MTP + `DVM2` nested draft vocab + GDN replay fusion, 2-pass Vulkan `ARGMAX`, and `rbudget` GPU backend sampling.
- `0007`: Wave32 active-expert grouped `Q4_K`/`Q5_K`/`Q6_K` `MUL_MAT_ID` shader (`mul_mat_vec_id_grouped_qk_q8_1.comp`) + 2-op `HC_POST_GATE2` fusion.
- `0008`: Safe 3× `count_experts` caching (`ARGSORT`/`TOP_K`), Qwen4 `DVM2` nested 64K/128K draft head wiring, decode-guarded (`n_tokens <= 16`) K/V+QSA-`kpool`-only MTP catch-up, and `LLAMA_BENCH_PLE` split loader shim.
- `0009`: `SCALE_SILU` fusion in `unary.comp`, pre-sliced 4-op `HC_POST_GATE` in `qwen4exp.cpp`, and grouped `MUL_MAT_ID_MUL` routing-weight fusion across all 40 MoE down-projections.

---

## Operational Notes

- **Engram RAM residency**: Always launch with `--load-mode none --lazy-mode off` when placing `engram-Q8_0` (`20.27 GiB`) in CPU RAM (`--ple <engram> -ot per_layer_token_embd=CPU`). Default `mmap` causes backbone upload to evict ~91% of the engram from Linux page cache.
- **Idle D3cold safety**: Keep `--cache-ram 0` on 64 GiB-class hosts so `amdgpu` D3cold eviction of the `26.4 GiB` VRAM working set retains `> 8 GiB` free host RAM alongside the `20.27 GiB` engram.
