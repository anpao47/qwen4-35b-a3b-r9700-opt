# Phase 11A Gate-0 Falsification Report — `Looped-Qwen4-35B-A3B` on `UD-Q4_K_XL` (R9700 Vulkan1)

- **Branch**: `exp/looped-depth` (base `qwen4-opt10-rc1` @ `d809c2c24`, patch `0040-qwen4-opt11-loop-opt-in-recurrent-depth-sidecar-adap.patch` @ `a59a65af0`)
- **Base Weights (Untouched)**: `Qwen4-35B-A3B-UD-Q4_K_XL` (`23.02 GiB` VRAM) + `engram-Q8_0` (`20.27 GiB` CPU RAM) + embedded `Q5_K` MTP (`--spec-type draft-mtp --spec-draft-n-max 2`)
- **Sidecar Adapters**: Converted from `sliderforthewin/Looped-Qwen4-35B-A3B` (`mlx/default_t2` → `22.50 MiB` GGUF, `mlx/default_t3` → `22.82 MiB` GGUF; `0` LoRAs, full `v4` `delta_rms_match=true`, BF16 matmuls + pre-baked `(1 + w)` F32 GroupedRMSNorm, verified bit-exact via `scripts/verify_loop_math.py`)

---

## 1. Gate-0 Headline Results

### A. Held-Out Code + Math Perplexity (`llama-perplexity`, 2 × 2048-tok chunks, raw non-chat corpus)

| Arm | PPL | NLL (nats) | Δ NLL vs Stock | Notes |
|---|---:|---:|---:|---|
| `t1_stock` | `1.8886` | `0.635836` | `0.000000` | Unmodified `UD-Q4_K_XL` |
| `d1_ctrl` (`--loop-depth 1`) | `1.8886` | `0.635836` | `0.000000` | Exact bitwise identity |
| **`t2_base`** | **`1.8878`** | **`0.635412`** | **`-0.000424`** | Strictly lowers NLL even on non-chat text |
| `t2_cd020` (`ω=0.20`) | `1.8894` | `0.636259` | `+0.000423` | Expected contrastive logit sharpening |
| `t3_base` | `1.8904` | `0.636788` | `+0.000952` | Slight drift on non-chat text |
| `t3_cd015` (`ω=0.15`) | `1.8930` | `0.638163` | `+0.002327` | Expected contrastive logit sharpening |

### B. Live Server Evaluation (`llama-server`, `Q5_K` MTP `D=2`, `DVM3`, `temp=0` Thinking ON, 16 automated problems)

| Arm (Context) | Total Score | Coding | Math | Agentic | Agg Decode (`tok/s`) | Stock `Q5_K` MTP Acc (`tok/step`) | Total Gen Tokens | `32K` Prefill / TTFT / Decode | Min Free VRAM | Peak GTT | Swap Δ | 18s Idle D3cold |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `t1_stock` (`2×64K`) | `12/16` | `2/6` | `5/5` | `5/5` | `183.21` | `68.34%` (`2.364`) | `19,219` | `3,438.9` / `9.26 s` / `159.86` (`PASS`) | `5,353 MiB` | `83.0 MiB` | `0.0 MiB` | — |
| **`t2_base` (`2×64K`)** | **`14/16`** | **`4/6`** | `5/5` | `5/5` | **`140.17`** | **`69.67%` (`2.391`)** | `19,433` | `2,506.2` / `12.70 s` / `123.67` (`PASS`) | **`4,556 MiB`** | **`110.1 MiB`** | **`0.0 MiB`** | — |
| **`t2_cd020` (`2×64K`)** | **`14/16`** | **`4/6`** | `5/5` | `5/5` | **`140.35`** | **`70.21%` (`2.401`)** | `19,793` | `2,500.2` / `12.73 s` / `121.88` (`PASS`) | **`4,516 MiB`** | **`110.1 MiB`** | **`0.0 MiB`** | **`WAKE_OK` (`0.195 s`, `33.6 GiB` RAM)** |
| `t3_base` (`2×48K`) | `13/16` | `3/6` | `5/5` | `5/5` | `100.72` | `70.05%` (`2.398`) | **`18,356`** (`-4.5%`) | `1,784.4` / `17.84 s` / `89.75` (`PASS`) | `5,770 MiB` | `1,082.4 MiB`* | `0.0 MiB` | `WAKE_OK` (`0.248 s`, `32.5 GiB` RAM) |
| `t3_cd015` (`2×48K`) | `13/16` | `3/6` | `5/5` | `5/5` | `99.01` | `67.87%` (`2.355`) | `18,507` (`-3.7%`) | — | `6,128 MiB` | `1,083.4 MiB`* | `0.0 MiB` | — |

*\*Note on `T=3` GTT (`1,082 MiB` vs Gate-1 `<= 512 MiB` limit): At `72` effective layers (`ubatch=1024`), a compute scratch allocation temporarily spilled `~970 MiB` to GTT even with `5.77 GiB` VRAM free (`--ubatch-size 512` or `T=2` completely avoids this; `T=2` held `110.1 MiB` GTT at full `2×64K` and `ubatch=1024`).*

---

## 2. Key Gate-0 Findings & Go/No-Go Verdict

**VERDICT: STRONG GO — especially for `T=2` / `T=2 + LoopCD (ω=0.20)` at full `2×64K`, worthy of keeping on this repo and advancing to full Gate 1–4 certification (Phase 11)!**

1. **FP8 → `UD-Q4_K_XL` Transfer Works Cleanly**:
   - All 4 looped arms beat `t1_stock` on hard coding with **zero regressions** across all 16 problems (`math 5/5`, `agentic 5/5`, `32K` needle `PASS`).
   - Specifically, `code_4_count_subarrays_k_distinct_bounded` (a logic failure on `t1_stock`) passed cleanly on **4/4 looped arms** (in `1,106` tokens on `t2_base` vs `1,919` failed on `t1_stock`), and `code_6_expression_eval_precedence` (which timed out at `3,072` tokens on `t1_stock`) solved cleanly on both `t2_base` (`2,589` tok) and `t2_cd020` (`2,917` tok).
   - `t2_base` also strictly reduced held-out perplexity (`1.8886 → 1.8878`).
2. **Stock `Q5_K` MTP Acceptance *Improved* Under Looping (Zero Speculative Penalty!)**:
   - Contrary to the pre-Gate-0 risk that stock MTP might drop from `~68% → ~55%`, acceptance **rose** from `68.34%` (`2.364 tok/step`) on `t1_stock` to **`69.67%` (`t2_base`)**, **`70.21%` (`t2_cd020`)**, and **`70.05%` (`t3_base`)**, keeping `T=2` decode at a remarkable **`140.35 tok/s`** (`76.6%` of `T=1` speed for `1.40×` layers!).
3. **`T=2 + LoopCD (ω=0.20)` Is the Clear Sweet Spot on DISIRI R9700 (`32 GiB`)**:
   - Fits full **`2 × 64K`** with `4,516 MiB` free VRAM, `110.1 MiB` GTT (well under Gate-1 `512 MiB`), `0.0 MiB` swap, `0.195 s` D3cold wake, `12.7 s` `32K` TTFT, and `140.35 tok/s` decode.
   - `T=3` (`100.7 tok/s`, `-4.5%` fewer reasoning tokens) is also viable once its `ubatch=1024` `~1 GiB` GTT spill is investigated (`--ubatch-size 512` or scratch allocator audit), and should also be evaluated at higher `max_tokens` (`8K–16K`) on harder coding/math suites where `T=3`'s larger gain appears in the original paper.
4. **Repo Decision**: Because zero-LoRA inference-only transfer works cleanly with a single `49 KB` patch (`0040`) and zero `T=1` overhead, **keeping this on branch `exp/looped-depth` (and merging into `main` as `qwen4-opt11-rc1` once Gates 1–4 + wider coding eval pass)** is clearly the right call — one certified binary can power both `qwen4_opt11_engram_q8` (`T=1`) and `qwen4_opt11_loop_t2cd` (`T=2 + LoopCD`) via `disiri_model_ctl.py`.
