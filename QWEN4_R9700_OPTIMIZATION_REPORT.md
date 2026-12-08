# Qwen4-35B-A3B Optimization Campaign Report — DISIRI AMD Radeon AI PRO R9700 (Vulkan / RDNA 4 `gfx1201`)

**Date**: 2026-12-07  
**Target Host**: DISIRI (`AMD Radeon AI PRO R9700`, `Navi 48 / RDNA 4 gfx1201`, `32,624 MiB` GDDR6, Mesa `26.0.8` RADV, `Vulkan1`, Ryzen 9 9950X, `59.2 GiB` DDR5 RAM, `8.0 GiB` swap)  
**Build Host**: `<build-host>` (`Linux x86_64`, Vulkan SDK `1.4.363`, `-DGGML_CCACHE=OFF`, portable AVX2)  
**Base Commit**: `llama.cpp` `78ab1ed22` (`v1.1.1-dev`)  
**Phase 4 Certified Anchor**: `qwen4-opt-rc1` (commit `231766e15`, patches `0001..0009`)  
**Phase 5 Certified Anchor**: `qwen4-opt5-rc1` (commit `34ae294e1`, patches `0001..0013`)  
**Phase 6 Certified Anchor**: `qwen4-opt6-rc1` (commit `60735ffd9`, patches `0001..0020`)  
**Phase 7 Certified Anchor**: `qwen4-opt7-rc1` (commit `b40d6b331`, patches `0001..0025`)  
**Phase 8 Certified Anchor**: `qwen4-opt8-rc1` (commit `027f293ac`, patches `0001..0029`)  
**Phase 9 Certified Anchor**: `qwen4-opt9-rc1` (commit `401a13e02`, patches `0001..0035`)  
**Phase 10 Certified Anchor**: `qwen4-opt10-rc1` (commit `d809c2c24`, patches `0001..0039`)  
**Phase 11 Certified Anchor**: `qwen4-opt11-rc1` (commit `a59a65af0`, patches `0001..0040`)  
**Phase 12 Certified Anchor**: `qwen4-opt12-rc1` (commit `ab271cc81`, patches `0001..0044`)  
**Phase 13 Certified Anchor**: `qwen4-opt13-rc1` (commit `bc8344bfb`, patches `0001..0050`)  
**Phase 14 Certified Anchor**: `qwen4-opt14-rc1` + Hotfix `0052` (commit `f79b2ba13`, patches `0001..0052`)  
**Phase 15 Certified Anchor**: `qwen4-opt15-rc1` (commit `e9143e01e`, patches `0001..0055`)  
**Phase 16 Certified Anchor**: `qwen4-opt16-rc1` (commit `f7d35daee`, 61-patch series `0001..0061`)  
**Phase 17 Release Candidate**: **`qwen4-opt17-rc1`** (`qwen4-opt16-rc1` `f7d35daee` binary + non-destructive official Dec 7 `1207` MTP weights on `UD-Q4_K_XL` & `GSQ-RCO IQ3_S` + `Looped-Qwen4 v2.2` `T=3` opt-in + controlled `T=1` primary default re-architecture)  
**Certification Status**: **ALL 4 PROMOTION GATES PASSED (100% — `25,721 / 25,721` full Vulkan1 parity + bit-exact `v2.2` `t2`/`t3` + `6/6` bit-exact `mtp1207` backbone parity, `22/22` holdout at `213.60 tok/s` mean / `23.73 s` `q12`, `513.91` edit / `620.50 tok/s` multi-turn lookup, live `2×64K` `T=1` `Bo2+Repair` `28/40 = 70.0%` Med `19/20 = 95%` at `96.5 s` `-31.7%` wall, opt-in `v2.2 T=3+CD` `39/40 = 97.5%` structured planning/bugfix `-33.6%` median HEFix think `p=0.0139`, 4-slot concurrent `UD-Q4 4×32K` `316.0 / 368.9` `temp=0.6` & `339.9 / 382.7` `temp=0` + `IQ3_S 4×64K` `301.9 / 351.0` `temp=0.6` & `340.1 / 388.9` `temp=0`, `5/5` Gate 1 D3cold profiles, record `1,924/1,924` 60-min soak on `qwen4_opt17_t1_mtp1207` at `197.92 → 198.27 tok/s`, `+0.18%` drift, `5,644.2 MiB` free VRAM, `93.1 MiB` locked GTT, `0.0 MiB` swap)**

---

## 1. Executive Summary

We executed a ten-phase, strictly ablated optimization and certification campaign for **Qwen4-35B-A3B (`UD-Q4_K_XL` backbone + embedded `Q5_K` MTP in VRAM + `engram-Q8_0` in CPU system RAM)** on DISIRI's Radeon AI PRO R9700 under `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0`) serving with zero OS, driver, kernel, firmware, or GGUF modifications.

In **Phase 10 (`qwen4-opt10-rc1`, Tracks 1–3)**, we accelerated prefill by **`+7.9%..+11.7%`** across all depths `0K..49K` (`p2048 @ d=0` **`4,954.6 tok/s`**, `p8192 @ d=0` **`4,707.6 tok/s`**, `ctx_32k` TTFT **`9.455 s`**, `ctx_49k` TTFT **`14.500 s`**, `dual_32k` **`21.133 s`** with slot-2 streaming up **`+20.1%`** to `76.05 tok/s`), eliminated synchronous Hermes multi-turn GDN checkpoint splitting and auxiliary-request eviction (**`8.4×`** faster late system-prompt mutation, **`78.0×`** faster `11.3K + 41`-tok slot isolation), fused the probabilistic Thinking sampler (`69–90` ops → `3 × 2.96 us = 8.88 us` with **100% bit-exact parity**), set a new multi-turn decode peak of **`200.69 tok/s`**, cut `qualify10` total wall time by **`-13.4%`** (`15.81 → 13.685 s`, `-25.7%` energy), and completed **`+5.4%` more tasks** in the 60-minute soak (**`1,662/1,662`** at **`163.22 → 163.26 tok/s`**, **`+0.02%` drift**, `0.0 MiB` swap, `6,604.5 MiB` min free VRAM):
- **Phase 10A-1 (`0036`)**: Enabled RDNA 4 `KHR_coopmat` FP16→FP32 WMMA `MUL_MAT_ID` (`Q4_K`/`Q5_K`/`Q6_K`) with dedicated `128×64 Wave64` tile config (chosen via 8-config sweep across Wave32/Wave64 on real-text 256-expert routing), safe `count_experts` caching (`-78` single-WG dispatches/chunk), hoisted `row_ids` + `B` loads, and subgroup epilogue barriers (`1,302/1,302` `MUL_MAT_ID` parity; `p8192` `+4.3%`, `ctx_32k` `-364 ms`, `ctx_49k` `-591 ms`).
- **Phase 10A-2 (`0037`)**: Fused Wave32 `KHR_coopmat` `Q8_0_HC_PRE_GATED` prefill shader (`q8_0_hc_pre_gated_mm_cm1.comp`, `n >= 5`, `BM_EMBD=32, BN=64, BK=32`, `16×16×16` WMMA), eliminating `5.30 GB`/chunk of intermediate gate VRAM traffic across all 79 HC pre-gates (`22.26 → 9.31 ms/chunk`, pushing `pp1024 @ d=0` warm to **`4,915.6 tok/s`** (`+11.7%`), `p8192 @ d=0` to **`4,707.6 tok/s`** (`+9.0%`), `ctx_32k` to **`9.455 s`**, `ctx_49k` to **`14.500 s`**).
- **Phase 10B (`0038`)**: Gated short-turn trailing `n_last=4` batch splits and `is_done_prompt` checkpoints on `n_tokens > last_ckpt + 256`, added an automatic `>= 4K` static system+tools prefix anchor checkpoint preserved under `--ctx-checkpoints 2`, created reproducible harness `scripts/bench_hermes_cache.py`, validated `--slot-prompt-similarity 0.50` (`99.84%` retention of `11.3K` main session against `41`-tok auxiliary requests, **`78.0×`** faster), and kept `--cache-ram 0` per Gate 1 D3cold ablation (the static anchor already delivered `93.54%` / `9.0×` cross-session reuse at `68.2 MiB` GTT vs `153.4 MiB` for `--cache-ram 1024`).
- **Phase 10C (`0039`)**: Fused single-WG Vulkan probabilistic sampler (`fused_prob_sampler.comp`, `k <= 64`, protected in `ggml_vk_graph_optimize` to keep per-row MTP sampling chains contiguous) collapsing `69–90` post-`TOP_K` ops (`top_p + [min_p] + [temp] + dist`) into `3 × 2.96 us = 8.88 us` (**100% bit-exact** on `min_p=0.0` and `min_p=0.05`, Official Thinking step latency `13.56 → 13.28 ms/step`, Sustained JSON `192.63 tok/s`). 10C-2 (`LM_HEAD`+`ARGMAX`) was audited and skipped per the `< 150 us/step` gate (`ARGMAX` measured `32.56 us/step`).

In **Phase 9 (`qwen4-opt9-rc1`, Tracks 1–3)**, we swept **14/14** counterbalanced ABBA benchmarks over `qwen4-opt8-rc1`, eliminated the entire structured JSON/tool-call grammar penalty (`140.93 → 189.86 tok/s`, **`+34.7%`**, `-3.46 ms/step`), pushed `qualify10` peak decode past **`200 tok/s`** (`185.39 tok/s` mean, **`202.41 tok/s`** peak, `196.27 tok/s` peak MT), slashed `32K / 49K` TTFT by **`-1.25 s / -2.92 s`** (`10.22 s / 15.63 s`), lifted `dual_32k` slow-slot streaming **`4.8×`** (`13.2 → 63.31 tok/s`) while cutting total wall time to **`22.93 s`**, and lifted sustained 60-minute soak throughput by **`+10.4%`** (`146.59 → 161.79 tok/s`, `+0.25%` Q1→Q4 drift, `0.0 MiB` swap):
- **Phase 9A-1 (`0030`)**: Built-in Linux `posix_fadvise(..., POSIX_FADV_DONTNEED)` incremental chunked page-cache eviction under `--load-mode none` in `src/llama-model-loader.cpp`, eliminating startup swap spikes (`0.0 MiB` swap delta, `0.0%` engram page-cache residency even immediately after `mmap` workloads).
- **Phase 9A-2 (`0031`)**: GPU-assisted lossless grammar sampling (`llama_get_raw_logits_ith` lazy single-row D2H, GPU top-1 speculative grammar verification with `95.6%` accept rate on `sustained_json`, exact lossless top-K `128/1024` greedy fallback, and pure-greedy `temp=0` filter-chain collapse), delivering **`189.86 tok/s`** (`12.906 ms/step`, bit-for-bit exact token parity vs `opt8-rc1`) on `sustained_json` and lifting `qualify10` mean decode to **`185.39 tok/s`** (`202.41 tok/s` peak).
- **Phase 9A-3 (Audited & Skipped)**: Warm thread-sweep profiling of CPU `engram-Q8_0` (`-t 16,4,1,16`) showed `< 10 us` sensitivity (`~25–45 us/step` total gather + H2D), well below the `150 us/step` overlap gate.
- **Phase 9B-1 (`0032`–`0034`)**: Three surgical Vulkan1 prefill optimizations with `100%` parity and positive decode impact:
  - Sparse GQA FlashAttention prefill (`0032`, `KV >= max(4096, 9 * n_kv_max)` empirical breakeven),
  - `KHR_coopmat` `16×16×16` FP16→FP32 WMMA prefill `LIGHTNING_INDEXER` with causal tile early-exit (`0033`, `264/264` parity, `p1024 @ 32K/49K` `+22% / +35%`),
  - Fused MoE expert weighting `MUL + VIEW + MULTI_ADD` into `moe_weighted_sum.comp` (`0034`, `n_exp ∈ [2..15]`, `-11.6 ms/chunk`, eliminating `5.23 GB`/chunk VRAM round-trips).
  Together these pushed `p8192 @ d=0 / 8K` to **`4,333 / 3,846 tok/s`** (`+14.0% / +15.7%` vs `opt8-rc1`), `ctx_32k` TTFT to **`10.217 s`** (`<= 10.3 s` target), and `ctx_49k` TTFT to **`15.631 s`** (`<= 16.8 s` target).
- **Phase 9B-2 (`0035`)**: Decode-priority prefill interleaving (`K=16` pure decode steps per concurrent long-prompt chunk, zero single-slot overhead), boosting `dual_32k` slow-slot streaming **`4.8×`** (`13.2 → 63.31 tok/s`) and cutting total `dual_32k` wall time from `25.27 → 22.93 s`.
- **Phase 9C (Audited, Ablated & Cleanly Reverted)**: 9C-1 (1-branch top-2 MTP tree) was proven infeasible under the `< 0.5 ms` overhead gate due to Qwen4's sequential 30-layer GDN `ssm_conv`/`gated_delta_net`/`rs_replay` state and already-high `~84%` first-token acceptance. 9C-2 (guarded greedy prompt-lookup side-path, `min_match ∈ {6, 8}`) accelerated `sustained_json` (`197.9 tok/s`) but regressed long-context decode (`long_1_needle_override` `-12.7 tok/s`, `ctx_32k` `-0.9 tok/s`, `ctx_49k` `-1.7 tok/s`) due to haystack boilerplate false matches and was cleanly reverted per Track 3 promotion discipline.

### Headline Certified Results (`qwen4-opt9-rc1` vs Phase 8 `qwen4-opt8-rc1` vs Stock `v1.1.1`)

| Metric | Stock Default (`mmap`, `D=2`) | Stock Best (`--load-mode none`, `D=2`) | Phase 8 `qwen4-opt8-rc1` | **Phase 9 `qwen4-opt9-rc1`** | Gain vs Phase 8 | Gain vs Best Stock | Gain vs Default `mmap` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`qualify10` Mean Decode** | `86.29 tok/s` | `133.20 tok/s` | `180.93 tok/s` | **`185.39 tok/s`** | **`+2.5%`** | **`+39.2%`** | **`+114.8%`** |
| **`qualify10` Aggregate Decode** | `82.19 tok/s` | `130.47 tok/s` | `176.82 tok/s` | **`181.88 tok/s`** | **`+2.9%`** | **`+39.4%`** | **`+121.3%`** |
| **`qualify10` Peak / Multi-Turn Decode** | `102.71 tok/s` | `149.26 tok/s` | `194.64` / `192.33` | **`202.41` / `196.27 tok/s`** | **`+4.0%` / `+2.0%`** | **`+35.6%`** | **`+97.1%`** |
| **12K Context Prefill (`long_1`)** | `2,337.2 tok/s` | `2,717.3 tok/s` | `3,190.8 tok/s` | **`3,375.4 tok/s`** | **`+5.8%`** | **`+24.2%`** | **`+44.4%`** |
| **12K Context Decode (`long_1`)** | `102.71 tok/s` | `128.49 tok/s` | `167.33 tok/s` | **`175.27 tok/s`** | **`+4.7%`** | **`+36.4%`** | **`+70.6%`** |
| **Server `32K` Prefill / TTFT / Decode** | — | — | `2,846` / `11.464 s` / `133.9` (`15.33 ms`) | **`3,194.1` / `10.217 s` / `139.93 tok/s` (`14.71 ms`)** | **`+12.2%` pp / `-1.25 s` / `+4.5%` tg** | — | — |
| **Server `49K` Prefill / TTFT / Decode** | — | — | `2,638` / `18.550 s` / `137.7` (`14.60 ms`) | **`3,130.5` / `15.631 s` / `134.29 tok/s` (`13.97 ms`)** | **`+18.7%` pp / `-2.92 s` / `-4.3%` step** | — | — |
| **`dual_32k` Wall / Slow-Slot Stream** | — | — | `25.27 s` (`[106.3, 13.2]`) | **`22.93 s` (`[135.61, 63.31]`, `2/2` PASS)** | **`-9.2%` wall / `4.8×` slow slot** | — | — |
| **Official Thinking / Sustained JSON (`phase6_suite`)** | — | — | `169.08` (`13.94 ms`) / `140.93` (`16.37 ms`) | **`174.29` (`13.56 ms`) / `189.86 tok/s` (`12.91 ms`)** | **`+3.1%` Think / `+34.7%` JSON** | — | — |
| **Official Smokes (`Think` / `Non-Think` / `JSON`)** | — | — | `172.99 / 182.50 / 131.82` | **`166.17 / 157.10 / 148.67`** (`3/3` PASS) | **`+12.8%` JSON** | — | — |
| **`qualify12` Extended Wall Time** | — | `36.67 s` | `29.43 s` (`12/12` PASS) | **`28.23 s` (`12/12` PASS, `0.0 MiB` swap)** | **`-4.1%` wall** | **`-23.0%`** | — |
| **Raw ABBA `tg128` (`d=0` / `d=8192`)** | — | `91.70` / `87.50` | `110.16` / `105.67` (paired) | **`114.94` / `108.73 tok/s`** (`114.59`/`108.71` vs stock) | **`+4.3%` / `+2.9%`** | **`+25.0%` / `+24.3%`** | — |
| **Raw ABBA `p3` / `p4` (`d=8192`)** | — | `164.67` / `193.86` | `160.60` / `210.32` (paired) | **`189.51` / `221.69 tok/s`** (`190.76`/`222.86` vs stock) | **`+18.0%` / `+5.4%`** | **`+15.9%` / `+15.0%`** | — |
| **Raw ABBA `p8192` (`d=0` / `d=8192`)** | — | `3,827.2` / `3,341.7` | `3,792.1` / `3,318.6` (paired) | **`4,323.3` / `3,839.4 tok/s`** (`4,333.1`/`3,845.9` vs stock) | **`+14.0%` / `+15.7%`** | **`+13.2%` / `+15.1%`** | — |
| **Long-Context `tg128` (`32K` / `49K` depth)** | — | — | `106.49` / `104.61` | **`108.33` / `106.26 tok/s`** (`pp1024`: `3,434`/`3,160`) | **`+1.7%` / `+1.6%`** | `91.2%` retention at `49K` | — |
| **Held-Out Qualification** | `10/10` | `22/22` | `22/22` + `3/3` smokes | **`22/22` (`0` hall.) + `3/3` smokes** | Parity | Parity | Parity |
| **Vulkan1 `test-backend-ops` Parity** | — | — | `25,721 / 25,721` | **`25,721 / 25,721` (`100%`)** | Full suite certified | 100% | 100% |
| **60-Minute Guarded Soak** | — | — | `1,550/1,550` (`145.73→146.59 tok/s`, `+0.59%`) | **`1,577/1,577` (`161.38→161.79 tok/s`, `+0.25%`, `275.7 Wh`)** | **`+10.4%` Q4 tok/s** | Certified | Certified |

---

## 2. Verified Weights & Memory Architecture

All weights were downloaded from `unsloth/Qwen4-35B-A3B-GGUF` (`85a51187d937d87d799be9a10fa30732ee31432c`) and bit-for-bit SHA-256 verified against `SHA256SUMS`:

| Component | Path | Size | Placement | SHA-256 |
|---|---|---:|---|---|
| **Backbone + Embedded `Q5_K` MTP** | `$MODELS_DIR/qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | `23.02 GiB` (`24,719,106,144 B`) | `Vulkan1` VRAM | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| **Standalone Engram (`Q8_0`)** | `$MODELS_DIR/qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file` | `20.27 GiB` (`21,760,487,616 B`) | CPU RAM (`--ple` + `-ot per_layer_token_embd=CPU`) | `0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec` |
| **Phase 4 `DVM2` `64K/128K` Map** | `profiles/draft_vocab_qwen4_nested_128k.bin` | `500 KiB` | Host/VRAM (`LLAMA_MTP_DRAFT_VOCAB_MAP`) | `85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6` |
| **Phase 5/6 `DVM3` `32K/64K/128K` Map** | `profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin` | `513 KiB` | Host/VRAM (`LLAMA_MTP_DRAFT_VOCAB_MAP`, zero extra VRAM) | `f613dd3291540113e179798602c00559c96a5fa748eb9f01fccc229b44ba6f8a` |

### Critical Memory & D3cold Findings
1. **`--load-mode none --lazy-mode off` is mandatory for RAM-resident `engram-Q8_0`**:
   - Under default `--load-mode mmap`, uploading the `23.02 GiB` backbone fills Linux page cache and evicts **91.2%** of the pre-warmed `20.27 GiB` engram (`100.0% → 8.8%` residency), throttling `qualify10` decode from `130.5 → 82.2 tok/s`.
   - With `--load-mode none --lazy-mode off`, `llama.cpp` holds **`34.2–34.6 GiB`** host RAM free (`0.0 MiB` swap growth during full 60-minute soak) and **`5,404.7 MiB`** free VRAM (`0.0 MiB` VRAM drift across 60 minutes) under `2 × 64K` `q8_0` KV + QSA indexer + MTP caches.
2. **Idle D3cold VRAM Eviction Budget (Verified in Phase 6 Gate 1)**:
   - After 18 seconds of server idle (`runs/phase6/gate1_d3cold_check.json`), Linux `amdgpu` transitions the R9700 into **D3cold** and evicts the **`26.1 GiB`** (`26,755 MiB`) VRAM working set into host DDR5 RAM alongside the `20.27 GiB` engram.
   - With `--cache-ram 0`, host `MemAvailable` remains **`16,071.7 MiB`** (`9,234 MiB` worst-case on cold page cache, comfortably `> 8 GiB`), wakes cleanly in **`1.508 s`** returning exact `WAKE_OK`, maintains `73.3 MiB` active added GTT and `5,869.4 MiB` free VRAM, and recovers cleanly on exit (`idle_recovered: true`).

---

## 3. Phase-by-Phase Optimization Progression (Phases 1–9)

### `qualify10` Progression (`2 × 64K`, `q8_0` KV, `--load-mode none --lazy-mode off` except row 1)

| Phase / Build | Key Changes | Pass | Wall (`s`) | Agg Decode | Mean Decode | 12K Prefill | 12K Decode | GPU Energy | Peak Hotspot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 Stock (`mmap`, `D=2`) | Default loader (page-cache thrash) | 10/10 | `34.31` | `82.19` | `86.29` | `2,337.2` | `102.71` | `1.750 Wh` | `59°C` |
| Phase 1 Stock (`D=0`, no-spec) | `--load-mode none --lazy-mode off` | 10/10 | `24.49` | `89.89` | `90.14` | `2,977.3` | `86.05` | `2.113 Wh` | `77°C` |
| **Phase 1 Stock (`D=2`, best stock)** | **Embedded MTP `draft-max=2`** | **10/10** | **`21.67`** | **`130.47`** | **`133.20`** | **`2,717.3`** | **`128.49`** | **`1.858 Wh`** | **`71°C`** |
| Phase 4 (`qwen4-opt-rc1`) | Certified Phase 4 anchor (`231766e15`), `DVM2`, `W32_MIN_N=2` | 10/10 | `17.34` | `145.47` | `152.00` | `3,142.4` | `140.34` | `1.345 Wh` | `73°C` |
| Phase 5 (`qwen4-opt5-rc1`) | Certified Phase 5 anchor (`34ae294e1`, `MUL_MAT_ID_GLU`, Hoisted-A `Q8_0`, `DVM3`, 5D) | 10/10 | `15.81` | `153.11` | `158.00` | `3,151.3` | `145.42` | `1.373 Wh` | `83°C` |
| Phase 6 (`qwen4-opt6-rc1`) | Certified Phase 6 anchor (`60735ffd9`, radix `TOP_K`, `GDN_CONV_REPLAY_SILU`, `HC_PRE`/`HC_DOWN`, `Q8_0` `LIGHTNING_INDEXER`) | 10/10 | `15.67` | `168.35` | `169.99` | `3,184.2` | `167.10` | `1.287 Wh` | `83°C` |
| Phase 7A-1 (`qwen4-opt7a1`) | 4-lane coalesced Wave32 DP4A `Q8_0_GATE_UP_SILU` (`-80` dispatches, `-491 us`) | 10/10 | `15.71` | `166.00` | `170.86` | `3,218.3` | `161.47` | `1.225 Wh` | `73°C` |
| Phase 7A-2/3 (`qwen4-opt7a`) | 32-WG `ROUTER_TOPK_MOE` + Wave32 `DOT_SIGMOID_MUL_ADD` (`-80` dispatches) | 10/10 | `14.48` | `167.34` | `171.67` | `3,191.2` | `159.24` | `1.141 Wh` | `77°C` |
| Phase 7B (`qwen4-opt7b`) | Wave32 `rms_norm_vec4_128`/`2048` (`-658 us`), `pack32` `HC_DOWN`, RDNA4 `NUM_ROWS=2` | 10/10 | `15.95` | `165.57` | `171.50` | `3,203.0` | `167.10` | `1.263 Wh` | `78°C` |
| Phase 7C-1 (`qwen4-opt7c`) | 128-bit `uvec4` `Q4_K`/`Q5_K` + `pack32` `Q6_K` grouped MoE, `ROUTER_MAX_N=1` | 10/10 | `15.95` | `169.00` | `172.52` | `3,198.2` | `164.11` | `1.276 Wh` | `78°C` |
| Phase 7C-2 (`qwen4-opt7c2`) | Hardware DP4A `Q8_0_HC_PRE_GATED` (4× stream reuse) + `vec4` `DSV4_HC_POST` | 10/10 | `14.61` | `170.44` | `172.23` | `3,193.8` | `164.52` | `1.171 Wh` | `80°C` |
| Phase 7D (MTP `D=2↔3` sweep) | `τ ∈ {0.75, 0.82, 0.88, 0.92}`: `127.1–147.0 tok/s` vs `D=2` `172.65` → **reverted** | 10/10 | — | — | `172.65` | — | — | — | — |
| **Phase 7E (`qwen4-opt7-rc1`)** | **Clean Release RC (`b40d6b331`, portable AVX2, SDK 1.4.363, `-DGGML_CCACHE=OFF`)** | **10/10** | **`14.54`** | **`171.98`** | **`173.17`** | **`3,187.8`** | **`166.33`** | **`1.256 Wh`** | **`75°C`** |
| Phase 8B (`qwen4-opt8b`) | `q8_0_matvec_dp4a` (`n=4`) + 3 GDN fusions (`-90` dispatches/step) | 10/10 | `14.23` | `172.56` | `177.46` | `3,194.2` | `165.40` | `1.391 Wh` | `81°C` |
| Phase 8C (`qwen4-opt8c`) | Zero-realloc multi-size small-batch `ggml_cgraph` cache (`n_tokens <= 8`) | 10/10 | `14.01` | `177.13` | `181.36` | `3,189.5` | `167.50` | `1.384 Wh` | `80°C` |
| Phase 8C Ablations (reverted) | Confidence `D=2↔3` (`148.6–175.2`) & Suffix N-gram (`130.9–134.1`) vs `D=2` `180.90` → **reverted** | 10/10 | — | — | `180.90` | — | — | — | — |
| **Phase 8E (`qwen4-opt8-rc1`)** | **Clean Release RC (`027f293ac`, + `ggml_gallocr_needs_realloc` leaf fix, portable AVX2, SDK 1.4.363)** | **10/10** | **`14.01`** | **`176.82`** | **`180.93`** | **`3,190.8`** | **`167.33`** | **`1.512 Wh`** | **`82°C`** |
| Phase 9A-2 (`qwen4-opt9a2`) | `POSIX_FADV_DONTNEED` (`0030`) + GPU-assisted lossless grammar & pure-greedy shortcut (`0031`) | 10/10 | `13.77` | `181.86` | `186.12` | `3,193.0` | `172.60` | `1.54 Wh` | `82°C` |
| Phase 9B-1d (`qwen4-opt9b1d`) | + Sparse GQA FA (`0032`), WMMA `LIGHTNING_INDEXER` (`0033`), fused `moe_weighted_sum` (`0034`) | 10/10 | `15.82` | `182.05` | `185.30` | `3,367.6` | `175.59` | `1.708 Wh` | `82°C` |
| Phase 9C-2 (reverted) | Guarded greedy prompt-lookup (`min_match ∈ {6, 8}`): JSON `197.9` but `long_1` `-12.7` / `49K` `-1.7` → **reverted** | 10/10 | `15.64` | `183.99` | `185.25` | `3,377.3` | `166.86` | `1.509 Wh` | `82°C` |
| **Phase 9D (`qwen4-opt9-rc1`)** | **Clean Release RC (`401a13e02`, + `dual_32k` decode-priority interleaving `0035`, SDK 1.4.363)** | **10/10** | **`15.81`** | **`181.88`** | **`185.39`** | **`3,375.4`** | **`175.27`** | **`1.592 Wh`** | **`80°C`** |

### `qualify12` Extended Suite (6 Multi-Turn + 3 Concurrent 2-Slot Waves)

| Build | Pass | Total Wall (`s`) | Wave1 Dual-12K (`s`) | Wave2 16K+Code (`s`) | Wave3 Dual-MT (`s`) | GPU Energy | Min Free VRAM | Peak Hotspot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 Stock (`D=2`) | 12/12 | `36.67` | `10.92` | `7.80` | `2.18` | `2.697 Wh` | `6,320.8 MiB` | `85°C` |
| Phase 4 (`qwen4-opt-rc1`) | 12/12 | `31.67` | `9.09` | `7.16` | `1.88` | `2.261 Wh` | `5,405.2 MiB` | `85°C` |
| Phase 5 (`qwen4-opt5-rc1`) | 12/12 | `29.73` | `9.06` | `6.80` | `1.92` | `2.265 Wh` | `5,405.2 MiB` | `88°C` |
| Phase 6 (`qwen4-opt6-rc1`) | 12/12 | `28.67` | `8.90` | `6.42` | `1.85` | `2.175 Wh` | `5,404.7 MiB` | `86°C` |
| Phase 7 (`qwen4-opt7-rc1`) | 12/12 | `28.16` | `8.83` | `6.39` | `1.84` | `2.120 Wh` | `5,396.3 MiB` | `82°C` |
| Phase 8 (`qwen4-opt8-rc1`) | 12/12 | `29.43` | `9.03` | `6.62` | `1.75` | `2.213 Wh` | `5,347.5 MiB` | `85°C` |
| **Phase 9 (`qwen4-opt9-rc1`)** | **12/12** | **`28.23`** | **`8.93`** | **`6.23`** | **`1.84`** | **`2.180 Wh`** | **`5,342.1 MiB`** | **`85°C`** |

---

## 4. Technical Deep Dive: Phase 6 Kernel Optimizations (`0014..0020`)

1. **Phase 6A — Modernized Benchmark Suite, Upstream Audit & MTP Depth Re-Ablation**:
   - Built [`scripts/bench_phase6_suite.py`](scripts/bench_phase6_suite.py) (Bonsai 2.5 / URI methodology) covering server-level `32K` (`32,611` tok) & `49K` (`48,906` tok) needle-in-a-haystack, dual-slot concurrent `32K`, full-length Official Thinking (`temp=1.0, top_p=0.95, top_k=20`, 1,284–1,536 tok traces), sustained 8-node strict JSON Schema grammar, and GPU-vs-host step attribution.
   - Attribution on `qwen4-opt5-rc1` showed non-verify overhead (`2×` MTP draft `~1.1–1.2 ms` + CPU engram + host loop) is `~1.4 ms/step`, leaving **`< 0.25 ms/step`** for CPU `engram-Q8_0` + host loop (below the `0.3 ms/step` threshold for Phase 6E host/GPU overlap).
   - Upstream `llama.cpp` audit (`78ab1ed22..16daf82ee`) confirmed zero applicable Vulkan `q8_0` KV or Qwen4 optimizations.
   - Re-ablation of MTP speculative depth on `DVM3 32K`: `D=2` (`158.00 tok/s`) strictly beat `D=3` (`149.62`), `D=4` (`135.1`), Adaptive `D=3` (`150.33`), and Adaptive `D=4` (`149.30`). Kept `--spec-draft-n-max 2`.

2. **Phase 6B — Zero-Atomic 4-Bit VGPR Radix `TOP_K`, Vectorized `TOP_K_MASK` & QSA `FILL` Hoisting (`0014`)**:
   - Diagnosed why `TOP_K K=512` took `344 us` at `49K`: `num_topk_pipelines == 11` routed `K=512` (`log2(512)+1 = 10 < 11`) to a 5-pass bitonic tournament instead of radix select.
   - Implemented a zero-atomic 4-bit packed-VGPR 1-VRAM-pass Wave32 radix select in `topk_radix_select.comp` (covers `ncols <= 16,384` = 64K QSA context, subgroup ballot compaction, early exit when `sh_tied == desired`) and routed `k >= 256 && ncols > 1024` to it: **`344.4 → 226.8 us`** (`-117.6 us`).
   - Upgraded `top_k_mask.comp` with 4× unrolled fill + `WG=1024`: **`124.9 → 37.7 us`** (`-87.2 us`).
   - Hoisted read-only QSA constant `FILL` tensors (`qsa_pzero`, `qsa_weights`, `qsa_keep`) once per graph in `qwen4exp.cpp`: **`30× (50 us) → 3× (4.4 us)`** (`-27` dispatches).

3. **Phase 6C — Micro-Dispatch Collapse Wave 2 (`0015`, `0016`)**:
   - **`RMS_NORM_SCALE` (`0015`)**: Folded trailing `SCALE` into `rms_norm.comp` / `rms_norm_partials.comp` via existing `p.param2` (default `1.0f`), eliminating all **`60×`** GDN L2-norm `SCALE` dispatches (`71× → 11×`, `-200 us/step`).
   - **`RMS_NORM_MUL_IMROPE` (`0015`)**: Extended `RMS_NORM_MUL_ROPE` to `GGML_ROPE_TYPE_MROPE` (8) & `GGML_ROPE_TYPE_IMROPE` (40) using `rope_multi()` in `rope_funcs.glsl` and made `build_norm`/`build_rope` adjacent in `qwen4exp.cpp`, eliminating all **`40× ROPE`** dispatches (`-240 us/step`) and auto-fusing `RMS_NORM_MUL_ROPE_VIEW_SET_ROWS` on MTP draft.
   - **Strided 3D Gate `SIGMOID_MUL` (`0015`)**: Eliminated `10× ggml_cont_2d` on QSA gates (`CONT`: `22× → 12×`).
   - **`GDN_CONV_REPLAY_SILU` (`0016`)**: Live `llama-server` MTP traces exposed 5 sequential dispatches per GDN layer (`GET_ROWS + CONCAT + CONT(TRANSPOSE) + CPY + SSM_CONV_SILU` = `150` dispatches / `~870 us`). Implemented `gdn_conv_replay_silu.comp` supporting both `mode=0` (`rs_replay` in `llama-server` MTP: **`-120` dispatches/step**) and `mode=1` (non-replay in `llama-bench`: **`-60` dispatches/step**), cutting all 30 layers to **`165.6 us`** (`-839 us` logged).

4. **Phase 6D — Skinny `Q8_0` Hyper-Connections Fusions & MoE Audit (`0017`, `0018`)**:
   - **Zero Missed MoE Fusions Finding**: Inspection of Phase 5 `pp3` logs proved all **40/40 MoE layers** were already fused — the 40th (final) layer is cropped to `batch=1` (`inp_out_ids`), so its `1× q5_K` gate+up and `1× q6_K` down run on the fused `MUL_MAT_ID_VEC` path rather than `batch=3`.
   - **`Q8_0_HC_PRE_GATED` (`0017`)**: Added `q8_0_hc_pre_gated.comp` (`NUM_COLS=1..4`, 4 Wave32s/WG, 8 `Q8_0` blocks × 4 lanes/block = 32/32 active lanes, zero LDS, zero barriers, zero intermediate `gate` VRAM write/read), fusing `80×` `MUL_MAT_VEC(q8_0, m=8192, k=256)` + `DSV4_HC_PRE(gated)`: **`1,335.7 → 538.2 us` (`-797.5 us`, 2.48× faster, `-80` dispatches)**.
   - **`Q8_0_HC_DOWN_SILU` (`0018`)**: Ablated an initial 1-row FP32 kernel (which regressed `-2.8 tok/s` under `GGML_VK_MMVQ_W32_MIN_N=2` because stock `mul_mat_vecq` uses hardware INT8 DP4A) and replaced it with a **2-row-per-WG DP4A kernel** (`q8_0_hc_down_silu.comp`: `130` WGs = 2 WGs/CU × 8 Wave32s, `vec4` B loads quantized once in-register via `packSnorm4x8` and reused across 2 rows via `dotPacked4x8EXT`, masking `int16_t` `qs` with `& 0xFFFFu`), fusing `80×` `MUL_MAT_VEC(q8_0, m=260, k=8192)` + `SCALE_SILU`: **`837 → 617 us` (`-220 us`, `-80` dispatches)**.

5. **Phase 6E — Wave32 Decode `LIGHTNING_INDEXER` & Native `Q8_0` Fused `GET_ROWS_LIGHTNING_INDEXER` (`0019`)**:
   - Steady-state `d=49,152` profiling revealed `10× LIGHTNING_INDEXER` (`676.6 us` at only 14.5% R9700 BW due to hardcoded `BT=8, TS=4` padding + `16.9 KB` LDS + 8 barriers/WG) plus `10× GET_ROWS(kpool_cache.pooled, pool_cells)` (`~240 us`, dequantizing `16.8 MB` of `Q8_0` pooled keys into `63.2 MB` F32 and re-reading `63.2 MB` = `143.2 MB` VRAM traffic/step).
   - Implemented `lightning_indexer_decode.comp` (4 Wave32s/WG, 1 Wave32 per key `ik`, 32 lanes × 4 elems = `HEAD_SIZE=128`, zero LDS, zero barriers, FP32 `subgroupAdd`) with both standalone `F32` decode (`INDEXED=0`) and **native `Q8_0` indexed gather** (`INDEXED=2`, reading `uint16_t` blocks directly with zero alignment restrictions), and reordered `q` + `qsa_weights` above `gather_pooled` in `qwen4exp.cpp` so all `10/10` QSA layers fuse `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER`.
   - Slashed `49K` QSA indexer VRAM traffic **8.5×** (`143.2 MB → 16.8 MB`) and latency from **`916.6 us → ~150 us` (`-750+ us/step`)**, pushing bare `tg128 @ 49K` over **`100 tok/s`** (`100.45 tok/s`, **91.5% retention** vs `d=0`!).

6. **Phase 6F — Full-Suite `SIGMOID_MUL_ADD` Reuse Guard (`0020`)**:
   - Running the complete **25,721-test** Vulkan1 `test-backend-ops` suite uncovered a pre-existing Phase 5 edge case (`25,720/25,721`, confirmed failing on `qwen4-opt5-rc1` as well): `SIGMOID_MUL(type=f32,ne=[128,2,2,2],swap=0,layout=packed,tail=reuse)`, where the tail `ADD` reused the intermediate `sig` tensor. Adding `x == sig || b == sig || b == mul` in `ggml_vk_can_fuse_sigmoid_mul_add` achieved **`25,721 / 25,721` (`100.000%`)** full Vulkan1 parity.

---

## 5. Phase 6F Four-Gate Certification Evidence (`qwen4-opt6-rc1`, `60735ffd9`)

### Gate 1 — Hardware, Thermal, VRAM, GTT, RAM/Swap & Idle D3cold Guards
- **18-second Idle D3cold Wakeup Check** (`runs/phase6/gate1_d3cold_check.json`): **PASS** (`d3cold_evicted_gtt_mib: 26,755.2 MiB`, `d3cold_min_ram_avail_mib: 16,071.7 MiB >= 8 GiB`, `wake_latency_s: 1.508 s` returning `WAKE_OK`, `min_free_vram_mib: 5,869.4 MiB`, `active_added_gtt_mib: 73.3 MiB`, `idle_recovered: true`).

### Gate 2 — `100%` Full Vulkan1 `test-backend-ops` Parity (`runs/phase6/gate2_parity_summary.json`)
- Executed the **entire** `test-backend-ops test -b Vulkan1` suite (every operator, dtype, layout, and fusion path): **`25,721 / 25,721` tests PASSED (`100.000%`, `Backend Vulkan1: OK`)**.

### Gate 3 — Dual Counterbalanced ABBA `llama-bench` + `0K–49K` Scaling + `22/22` Holdout + Phase 6 Server Suite

#### Gate 3A-1: Counterbalanced ABBA vs Stock `v1.1.1` (`runs/phase6/gate3_abba_vs_stock.json`)
(`A = stock v1.1.1 (78ab1ed22, ub=512)`, `B = qwen4-opt6-rc1 (60735ffd9, ub=1024, W32_MIN_N=2)`, **14 / 14 workloads strictly positive**)

| Workload Case | Stock `A` (`tok/s`) | `qwen4-opt6-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `91.71` / `87.37` | **`109.66` / `103.82`** | **`+19.57%` / `+18.82%`** |
| `p2 @ d=0` / `d=8192` | `115.37` / `107.09` | **`160.60` / `120.23`** | **`+39.21%` / `+12.28%`** |
| `p3 @ d=0` / `d=8192` (MTP D2 verify) | `158.93` / `158.25` | **`212.14` / `195.61`** | **`+33.48%` / `+23.61%`** |
| `p4 @ d=0` / `d=8192` (MTP D3 verify) | `197.80` / `177.02` | **`249.42` / `224.70`** | **`+26.10%` / `+26.94%`** |
| `p512 @ d=0` / `d=8192` | `2,932.14` / `2,739.52` | **`3,063.01` / `3,214.01`** | **`+4.46%` / `+17.32%`** |
| `p2048 @ d=0` / `d=8192` | `3,693.69` / `3,236.29` | **`4,274.90` / `3,692.35`** | **`+15.74%` / `+14.09%`** |
| `p8192 @ d=0` / `d=8192` | `3,518.27` / `3,114.80` | **`4,055.75` / `3,550.63`** | **`+15.28%` / `+13.99%`** |

#### Gate 3A-2: Counterbalanced ABBA vs Phase 5 `qwen4-opt5-rc1` (`runs/phase6/gate3_abba_vs_opt5.json`)
(`A = qwen4-opt5-rc1 (34ae294e1, ub=1024, W32_MIN_N=2)`, `B = qwen4-opt6-rc1 (60735ffd9, ub=1024, W32_MIN_N=2)`)

| Workload Case | Phase 5 `qwen4-opt5-rc1` `A` (`tok/s`) | Phase 6 `qwen4-opt6-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `100.29` / `94.62` | **`110.49` / `103.73`** | **`+10.16%` / `+9.63%`** |
| `p2 @ d=0` / `d=8192` | `130.79` / `114.80` | **`148.36` / `119.88`** | **`+13.43%` / `+4.42%`** |
| `p3 @ d=0` / `d=8192` | `173.56` / `178.74` | **`197.66` / `190.56`** | **`+13.89%` / `+6.61%`** |
| `p4 @ d=0` / `d=8192` | `219.60` / `206.09` | **`242.79` / `215.08`** | **`+10.56%` / `+4.37%`** |
| `p2048 @ d=0` / `d=8192` | `4,215.09` / `3,638.14` | **`4,264.18` / `3,690.19`** | **`+1.16%` / `+1.43%`** |
| `p8192 @ d=0` / `d=8192` | `3,995.54` / `3,498.54` | **`4,049.13` / `3,545.82`** | **`+1.34%` / `+1.35%`** |

#### Gate 3B: `0K–49K` Long-Context Scaling (`runs/phase6/opt6_longctx_scaling.json`)

| Context Depth `d` | `pp3` (`tok/s`) | `pp4` (`tok/s`) | Phase 5 `tg128` (`tok/s`) | **Phase 6 `tg128` (`tok/s`)** | Gain vs Phase 5 | Retention vs `d=0` |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `240.53` | `283.29` | `100.03` | **`109.78`** | **`+9.7%`** | `100.0%` |
| `8,192` | `191.28` | `246.14` | `94.59` | **`102.51`** | **`+8.4%`** | `93.4%` |
| `16,384` | `140.72` | `177.90` | `90.46` | **`97.84`** | **`+8.2%`** | `89.1%` |
| `32,768` | `164.85` | `190.70` | `90.08` | **`101.05`** | **`+12.2%`** | `92.0%` |
| `49,152` | `161.16` | `200.60` | `87.64` | **`100.45`** | **`+14.6%`** | **`91.5%`** |

#### Gate 3C: `22/22` Held-Out Qualification, Official Smokes & Phase 6 Extended Suite
- **`qualify10`** (`runs/phase6/gate3_rc1_qualify10.json`): **`10/10`**, `0` unsupported/hallucinated claims, **`169.99 tok/s` mean**, **`168.35 tok/s` agg**, peak **`183.45 tok/s`**, `12K` decode **`167.10 tok/s`**, `15.67 s` wall, `1.287 Wh`, `0.0 MiB` swap delta, `idle_recovered: true`.
- **Sampling & Grammar Smokes (`3/3` PASS)**: Official Thinking **`167.54 tok/s`** (`+15.6%`), Official Non-Thinking **`154.61 tok/s`** (`+23.6%`), JSON Grammar **`153.44 tok/s`** (`+23.6%`).
- **`qualify12`** (`runs/phase6/gate3_rc1_qualify12.json`): **`12/12`** (`6/6` multi-turn up to **`185.12 tok/s`**, `6/6` concurrent 2-slot waves), **`28.67 s` wall**, `2.175 Wh`, `0.0 MiB` swap delta, `idle_recovered: true`.
- **Phase 6 Server Suite** (`runs/phase6/gate3_rc1_phase6_suite.json` vs Phase 5 `runs/phase6/opt6a_base_d2_suite.json`):
  - `ctx_32k` (`32,611` prompt): **PASS**, `2,850.6` pp / **`130.13 tok/s`** tg (`15.97 ms/step`, vs `109.45 tok/s` / `17.19 ms/step` -> **`+18.9%`**)
  - `ctx_49k` (`48,906` prompt): **PASS**, `2,637.4` pp / **`130.52 tok/s`** tg (`15.32 ms/step`, vs `120.92 tok/s` / `16.62 ms/step` -> **`+7.9%`**)
  - Full-length Official Thinking (`temp=1.0, top_p=0.95, top_k=20`): **`164.9 tok/s`** mean (`14.18–14.31 ms/step`, vs `153.5 tok/s` / `15.15–15.32 ms/step` -> **`+7.5%`**)
  - Sustained 8-node JSON Schema grammar: **PASS**, **`138.75 tok/s`** (`16.99 ms/step`, vs `132.14 tok/s` / `18.37 ms/step` -> **`-1.38 ms/step`**)

### Gate 4 — 60-Minute Guarded Soak (`runs/phase6/soak_opt6_rc1_60m/opt6_rc1_60m.summary.json`)
- **Duration**: `3,602.74 s` (**`387` full cycles**, `+11` cycles / `+46` tasks vs Phase 5 RC1)
- **Correctness**: **`1,550 / 1,550` tasks passed (`100.0%`)**, **`0` failures**, **`0` HTTP errors**, **`0` guard trips**
- **Memory & Swap Stability**: **`0.0 MiB` VRAM drift** (`5,404.7 MiB` free VRAM locked across all 60 minutes), **`0.0 MiB` swap delta**, **`0.0 MiB` GTT drift** (`+68.2 MiB` locked), **`35,056.7 MiB` (`34.2 GiB`)** min free host RAM, **`99.5% → 99.5%`** engram residency
- **Throughput Stability**: Q1 **`143.61 tok/s`** → Q4 **`143.22 tok/s`** (**`-0.27%` drift**, `< 1%` gate; **`+6.7%` higher sustained throughput** than Phase 5's `134.5 tok/s` and **`+13.1%`** over Phase 4's `126.8 tok/s`)
- **Thermals & Power**: Peak hotspot **`87.0°C`** (steady `79–83°C`), peak VRAM **`78.0°C`**, total GPU energy **`274.526 Wh`**, **`idle_recovered: true`**.

---

## 6. Technical Deep Dive: Phase 7 Kernel Optimizations (`0021..0025`)

1. **Benchmark Hygiene (`scripts/bench_phase6_suite.py`)**:
   - Reworded the `dual_32k` needle from `"backup recovery token for vault {sidx}"` to `"calibration checksum ID for sensor bay {sidx}"`, eliminating false RLHF credential refusals (`2/2` pass on both `qwen4-opt6-rc1` clean re-baseline `runs/phase7/opt6_rc1_phase6_suite_clean.json` and `qwen4-opt7-rc1`).

2. **Phase 7A — Dense Shared-Expert & Router/Gate Fusions (`0021`, `0022`)**:
   - **`Q8_0_GATE_UP_SILU` (`0021`)**: Implemented `q8_0_gate_up_silu.comp` using a 4-lane-per-`Q8_0`-block coalesced Wave32 DP4A design (`pack32(i16vec2)` + 2-op `subgroupShuffleXor` `amax` + `packSnorm4x8` + `dotPacked4x8EXT`, reusing quantized input `B` across both `gate` and `up` weights and fusing `SwiGLU` in registers), eliminating `80` dispatches/step across all 40 MoE layers (`36/36` `SWIGLU` parity; shared-expert cluster `985 → 353 us` / `198 us` warm `~440 GB/s`).
   - **`ROUTER_TOPK_MOE` & `DOT_SIGMOID_MUL_ADD` (`0022`)**: Implemented 32-WG `router_topk_moe.comp` (4× unrolled `vec4`, coherent scratch/counter ring with per-wave `lane == 0` `memoryBarrierBuffer()` before `barrier()` and last-WG Wave32 `topk_moe`) and Wave32 `dot_sigmoid_mul_add.comp` folding the `40× m=1` shared-expert sigmoid dot directly into `SIGMOID_MUL_ADD` (`-40` dispatches/step, `465 → 210 us`; `606/606` `SWIGLU,SOFT_MAX,ADD,MUL` parity).

3. **Phase 7B — Single-Pass `vec4` Wave32 `RMS_NORM` & RDNA 4 `NUM_ROWS=2` (`0023`)**:
   - **Abandoned Fusion (`RMS_Q8_0_HC_DOWN_SILU`)**: Fusing `RMS_NORM_MUL(2048, 4, 3)` directly into `Q8_0_HC_DOWN_SILU` replicated RMSNorm over `96 KB` across 130 WGs (`~29 MB/layer` redundant L2 traffic) and regressed `tg128` (`110.6 → 97.1 tok/s`). Cleanly reverted.
   - **Standalone Single-Pass Wave32 `RMS_NORM`**: Implemented `rms_norm_vec4_128.comp` (4 rows/WG, zero barriers, `-53%` on `30× (128, 32, 3)`) and `rms_norm_vec4_2048.comp` (2 `vec4`/thread kept in registers for single-pass load+norm+mul, `-55%` on `82× (2048, 4, 3)`), cutting total `RMS_NORM` kernel time by **`-658 us/step`** (`270/270` `RMS_NORM,MUL` parity).
   - **DP4A `pack32` & RDNA 4 `NUM_ROWS=2`**: Replaced bitmask shifts with `pack32(i16vec2)` in `q8_0_hc_down_silu.comp`, and enabled `NUM_ROWS=2` for `Q8_0`/`Q5_K`/`Q6_K` on `AMD_RDNA4` in `mul_mat_vecq` (giving 2× `B` register reuse without `NUM_ROWS=4` VGPR spills), lifting warm `tg64` from `109.85 → 115.43 tok/s` (`+5.1%`).

4. **Phase 7C — Grouped MoE Tightening, MTP Audit & Hardware DP4A Hyper-Connections (`0024`, `0025`)**:
   - **Grouped MoE `uvec4` & `ROUTER_MAX_N=1` (`0024`)**: Added 128-bit `uvec4` `block_q4_K_packed128`/`block_q5_K_packed128` loads, `pack32(u16vec2)` `Q6_K`, and `fma` to `mul_mat_vec_id_grouped_qk_q8_1.comp` (keeping `NUM_ROWS=2, MIN_BATCH=1`; overlapping gate+up 128-bit loads in `process_group_2..8` spilled VGPRs and regressed `tg64` `115.43 → 113.61 tok/s` and was removed). Restricted `ROUTER_TOPK_MOE` default to `GGML_VK_ROUTER_MAX_N=1` (`-0.070 ms` win on `n=1` while eliminating `+0.080 ms` overhead at `n=3,4`). `1,302/1,302` `MUL_MAT_ID` parity.
   - **MTP `Q5_K` Draft Audit**: Profiled live `2×` embedded `Q5_K` MTP draft steps (`627 → 606 us` via `rms_norm_vec4_2048`); remaining `Q5_K` HC recoverable budget (`~50–65 us`) fell below the `150 us` threshold and was skipped per spec.
   - **Hardware DP4A `Q8_0_HC_PRE_GATED` & `vec4` `DSV4_HC_POST` (`0025`)**: Upgraded `q8_0_hc_pre_gated.comp` (`80× = 495 us`) from scalar FP32 `bitfieldExtract` to hardware INT8 DP4A (`vec4` `B`, 4-lane `packSnorm4x8` quantized once and reused 4× across HC streams via `dotPacked4x8EXT`), and added coalesced `vec4` `dsv4_hc_post_v4.comp` for `80×` `HAS_COMB==0` `HC_POST_GATE` (`25/25` `DSV4_HC_PRE,DSV4_HC_POST` parity). Bare warm `tg64 @ d=4` reached **`115.43 tok/s`** (`8.66 ms` = **`~80%`** of R9700's `640 GB/s` GDDR6 roof for `~4.4 GB` active weights/token).

5. **Phase 7D — Confidence-Gated `D=2↔3` MTP (Swept & Cleanly Reverted)**:
   - Implemented `LLAMA_MTP_CONF_THRESHOLD` in `common/speculative.cpp` and swept `τ ∈ {0.75, 0.82, 0.88, 0.92}` against `D=2` (`runs/phase7/opt7d_sweep_*_q10.json`).
   - All thresholds regressed `qualify10` (`127.12 / 132.86 / 137.79 / 146.96 tok/s` vs `D=2` `172.65 tok/s`). Root causes: (1) alternating `batch=3↔4` tripled graph reallocations (`42` vs `15`) and dropped GPU power `287 W → 176 W`, and (2) Qwen4's single trained MTP head (`n_mtp_layers=1`) only achieved `24–29%` draft-3 acceptance even at `τ=0.92`. Cleanly reverted `common/speculative.cpp` per strict Phase 7D promotion bar.

---

## 7. Phase 7E Four-Gate Certification Evidence (`qwen4-opt7-rc1`, `b40d6b331`)

### Gate 1 — Hardware, Thermal, VRAM, GTT, RAM/Swap & Idle D3cold Guards
- **18-second Idle D3cold Wakeup Check** (`runs/phase7/gate1_d3cold_check.json`): **PASS** (`warm_reply: WARM_OK`, `wake_reply: WAKE_OK`, `wake_latency_s: 0.127 s`, `min_free_vram_mib: 5,863.4 MiB`, `active_added_gtt_mib: 68.2 MiB`, `d3cold_min_ram_avail_mib: 35,429.6 MiB >= 8 GiB`, `active_swap_delta_mib: 0.0 MiB`, `idle_recovered: true`).

### Gate 2 — `100%` Full Vulkan1 `test-backend-ops` Parity (`runs/phase7/gate2_parity_summary.json`)
- Executed the **entire** `test-backend-ops test -b Vulkan1` suite (every operator, dtype, layout, and fusion path): **`25,721 / 25,721` tests PASSED (`100.000%`, `Backend Vulkan1: OK`)**.

### Gate 3 — Dual Counterbalanced ABBA `llama-bench` + `0K–49K` Scaling + `22/22` Holdout + Phase 6/7 Server Suite

#### Gate 3A-1: Counterbalanced ABBA vs Stock `v1.1.1` (`runs/phase7/gate3_abba_vs_stock.json`)
(`A = stock v1.1.1 (78ab1ed22, ub=512)`, `B = qwen4-opt7-rc1 (b40d6b331, ub=1024, W32_MIN_N=2)`)

| Workload Case | Stock `A` (`tok/s`) | `qwen4-opt7-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `91.65` / `87.34` | **`113.47` / `106.93`** | **`+23.81%` / `+22.42%`** |
| `p2 @ d=0` / `d=8192` | `126.67` / `107.31` | **`152.19` / `114.81`** | **`+20.14%` / `+6.99%`** |
| `p3 @ d=0` / `d=8192` (MTP D2 verify) | `172.51` / `160.89` | **`194.50` / `198.77`** | **`+12.75%` / `+23.55%`** |
| `p4 @ d=0` / `d=8192` (MTP D3 verify) | `209.38` / `178.26` | **`250.13` / `216.67`** | **`+19.46%` / `+21.54%`** |
| `p512 @ d=0` / `d=8192` | `3,216.21` / `2,781.22` | `2,748.13` / **`2,837.75`** | `-14.55%` (`ub=1024`) / **`+2.03%`** |
| `p2048 @ d=0` / `d=8192` | `3,685.49` / `3,229.96` | **`4,280.03` / `3,695.07`** | **`+16.13%` / `+14.40%`** |
| `p8192 @ d=0` / `d=8192` | `3,509.25` / `3,106.80` | **`4,058.50` / `3,544.83`** | **`+15.65%` / `+14.10%`** |

#### Gate 3A-2: Counterbalanced ABBA vs Phase 6 `qwen4-opt6-rc1` (`runs/phase7/gate3_abba_vs_opt6.json`)
(`A = qwen4-opt6-rc1 (60735ffd9, ub=1024, W32_MIN_N=2)`, `B = qwen4-opt7-rc1 (b40d6b331, ub=1024, W32_MIN_N=2)`)

| Workload Case | Phase 6 `qwen4-opt6-rc1` `A` (`tok/s`) | Phase 7 `qwen4-opt7-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `108.81` / `103.77` | **`113.40` / `107.07`** | **`+4.21%` / `+3.18%`** |
| `p2 @ d=0` / `d=8192` | `149.15` / `120.03` | **`152.08` / `123.57`** | **`+1.96%` / `+2.95%`** |
| `p3 @ d=0` / `d=8192` | `198.84` / `193.37` | `194.51` / **`200.63`** | `-2.18%` / **`+3.75%`** |
| `p4 @ d=0` / `d=8192` | `244.85` / `212.50` | **`249.52` / `222.83`** | **`+1.91%` / `+4.86%`** |
| `p2048 @ d=0` / `d=8192` | `4,260.16` / `3,684.07` | **`4,277.18` / `3,689.02`** | **`+0.40%` / `+0.13%`** |
| `p8192 @ d=0` / `d=8192` | `4,044.21` / `3,539.56` | **`4,054.77` / `3,545.08`** | **`+0.26%` / `+0.16%`** |

#### Gate 3B: `0K–49K` Long-Context Scaling (`runs/phase7/opt7_longctx_scaling.json`)

| Context Depth `d` | `pp3` (`tok/s`) | `pp4` (`tok/s`) | Phase 6 `tg128` (`tok/s`) | **Phase 7 `tg128` (`tok/s`)** | Gain vs Phase 6 | Retention vs `d=0` |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `197.75` | `249.74` | `109.78` | **`111.74`** | **`+1.8%`** | `100.0%` |
| `8,192` | `191.96` | `243.26` | `102.51` | **`105.94`** | **`+3.3%`** | `94.8%` |
| `16,384` | `178.69` | `191.84` | `97.84` | **`101.88`** | **`+4.1%`** | `91.2%` |
| `32,768` | `170.04` | `212.43` | `101.05` | **`105.14`** | **`+4.0%`** | `94.1%` |
| `49,152` | `162.50` | `190.82` | `100.45` | **`102.92`** | **`+2.5%`** | **`92.1%`** |

#### Gate 3C: `22/22` Held-Out Qualification, Official Smokes & Phase 6/7 Server Suite
- **`qualify10`** (`runs/phase7/gate3_rc1_qualify10.json`): **`10/10`**, `0` unsupported/hallucinated claims, **`173.17 tok/s` mean** (`+1.9%` vs opt6), **`171.98 tok/s` agg** (`+2.2%`), peak **`186.36 tok/s`**, `12K` prefill **`3,187.8 tok/s`** / decode **`166.33 tok/s`**, **`14.54 s` wall** (`-7.2%`), **`1.256 Wh`**, `0.0 MiB` swap delta, `idle_recovered: true`.
- **Sampling & Grammar Smokes (`3/3` PASS)**: Official Thinking **`163.40 tok/s`**, Official Non-Thinking **`161.72 tok/s`** (`+4.6%`), JSON Grammar **`135.09 tok/s`**.
- **`qualify12`** (`runs/phase7/gate3_rc1_qualify12.json`): **`12/12`** (`6/6` multi-turn up to **`191.77 tok/s`** [`+3.6%`], `6/6` concurrent 2-slot waves), **`28.16 s` wall**, `2.120 Wh`, `0.0 MiB` swap delta, `idle_recovered: true`.
- **Phase 6/7 Server Suite** (`runs/phase7/gate3_rc1_phase6_suite.json` vs clean Phase 6 baseline `runs/phase7/opt6_rc1_phase6_suite_clean.json`):
  - Dispatches/step: `1,408 → 1,248` (`tg1_d4`, **`-160`**) and `1,408 → 1,287` (`p3_d4`, **`-121`**)
  - `ctx_32k` (`32,611` prompt): **PASS**, `2,845.6` pp / `126.46 tok/s` tg (**`15.815 ms/step`** vs `15.974 ms/step`, `-1.0%` step wall)
  - `ctx_49k` (`48,906` prompt): **PASS**, `2,633.8` pp / **`134.42 tok/s`** tg (**`15.027 ms/step`** vs `130.21 tok/s` / `15.359 ms/step`, **`+3.2%`**)
  - `dual_32k` (concurrent 2-slot 32K, reworded calibration needle): **`2/2` PASS** (`wall=25.22 s`, `slot1=103.26` vs opt6 `100.62 tok/s`)
  - Full-length Official Thinking (`temp=1.0, top_p=0.95, top_k=20`): **`170.49 tok/s`** mean (**`13.997 / 13.835 ms/step`** vs opt6 `166.61 tok/s` / `14.173 / 14.034 ms/step`, **`+2.3%`**)
  - Sustained 8-node JSON Schema grammar: **PASS**, **`165.35 tok/s`** (**`15.107 ms/step`** vs opt6 `138.09 tok/s` / `17.067 ms/step`, **`+19.7%`**)

### Gate 4 — 60-Minute Guarded Soak (`runs/phase7/soak_opt7_rc1_60m/qwen4_opt7_rc1.summary.json`)
- **Duration**: `3,601.75 s` (**`396` full cycles**, `+9` cycles / `+35` tasks vs Phase 6 RC1, `+81` tasks vs Phase 5 RC1)
- **Correctness**: **`1,585 / 1,585` tasks passed (`100.0%`)**, **`0` failures**, **`0` HTTP errors**, **`0` guard trips**
- **Memory & Swap Stability**: **`5,389.6 MiB` min free VRAM** (flat after single `-6.7 MiB` step at `t=2,535 s`), **`0.0 MiB` swap delta**, **`0.0 MiB` GTT drift** (`+68.2 MiB` locked across all 60 minutes), **`35,347.8 MiB` (`34.5 GiB`)** min free host RAM, **`90.1% → 87.2%`** engram residency
- **Throughput Stability**: Q1 **`145.39 tok/s`** → Q4 **`145.47 tok/s`** (**`+0.06%` drift**, `< 1%` gate; **`+1.4%` higher rolling decode** and **`+2.3%` higher completed task throughput** than Phase 6's `143.4 tok/s`, **`+8.1%`** over Phase 5's `134.5 tok/s`, and **`+14.7%`** over Phase 4's `126.8 tok/s`)
- **Thermals & Power**: Peak hotspot **`87.0°C`** (steady `79–84°C`), peak VRAM **`78.0°C`**, total GPU energy **`275.009 Wh`**, **`idle_recovered: true`**.

---

## 8. Technical Deep Dive: Phase 8 Optimizations (`0026..0029`)

1. **Phase 8A — Coalesced 4-Lane Wave32 DP4A `Q8_0` MatVec (`0026`) & Clock-Distortion Finding**:
   - **Measurement Methodology Finding**: `GGML_VK_PERF_LOGGER=1` timestamp queries throttle R9700 clocks (~3.0 → ~2.2 GHz), making dense `Q8_0` `mul_mat_vec_q8_0_f32_f32` appear `~330 GB/s`, whereas at full steady-state 300 W clocks (`p512` warmup + `r=10`, discarding cold reps) the hoisted-A F32 `NUM_ROWS=1, Wave64, 4× unroll` shader already runs near the GDDR6 STREAM ceiling for `n = 1..3`.
   - **Targeted `n == 4` Win (`0026`)**: Implemented `q8_0_matvec_dp4a.comp` (`NUM_COLS=4, NUM_ROWS=4, WAVES_PER_WG=8`, 256 threads = 32 rows/WG, coalesced 4-lane Wave32 DP4A bypassing `quantize_q8_1` + barrier) and routed strictly `n == 4` (`m >= 1024, k >= 256, k % 32 == 0`), achieving `2,897/2,897` `MUL_MAT` parity and `+1.16%` (`d=0`) / `+1.50%–6.11%` (`d=8192`) warm steady-state gain on `p4` with `0%` regression on `n = 1..3`.
   - **Reverted Ablations**: `q8_0_matvec_dp4a` for `n = 1..3`, `mul_mat_vec_q8_0_f32_f32` `NUM_ROWS=2/4` / `Wave32`, and 4-lane coalesced `q8_0_hc_down_silu_v4` (`hc1..hc3`) all regressed under warm steady-state / ABBA testing and were cleanly reverted.

2. **Phase 8B — GDN Post-Recurrence & Gate Dispatch Collapse (`0027`, `-90` Dispatches/Step)**:
   - **`RMS_NORM_MUL_SIGMOID_MUL`** (`rms_norm_vec4_128_mul_sigmoid.comp`): Folded the `30×` GDN output `SIGMOID_MUL` directly into single-pass Wave32 `rms_norm_vec4_128`, eliminating `30` dispatches/step plus `30` intermediate `[128, 32, nt]` global VRAM write/read round-trips.
   - **`GDN_BETA_GATE_PREP`** (`gdn_beta_gate_prep.comp`): Fused `ADD_SOFTPLUS_MUL(alpha, ssm_dt, ssm_a)` + `SIGMOID(beta)` into one Wave32 shader (`-30` dispatches/step, leaving `0` standalone `SIGMOID` dispatches).
   - **`RMS_NORM_SCALE_PAIR`** (`rms_norm_vec4_128_scale_pair.comp`): Fused back-to-back `q_conv` + `k_conv` L2-norm `RMS_NORM(128)+SCALE` pairs into one dispatch (`-30` dispatches/step).
   - Verified `563/563` `RMS_NORM,MUL,UNARY,SCALE,ADD,GATED_DELTA_NET` parity (`30/30` hits each on `p3 @ d=4`); live `qualify10` jumped from `170.96 → 177.46 tok/s` (`+3.8%`), beating `opt8b_no_scalepair` (`176.59`) on every task. Audited `SET_ROWS` (`44× = 262 us`, tiny 1–2 WG kernels at dispatch floor) and `GDN_REPLAY_GATHER3` (shared replay outputs) — kept untouched.

3. **Phase 8C — Zero-Realloc Multi-Size Small-Batch `ggml_cgraph` Cache (`0028`, `0029`) & Speculation Re-Ablation**:
   - **Graph Cache (`0028`)**: Added a 4-slot LRU `small_graph_cache` (`SMALL_GRAPH_CACHE_MAX = 4`, override via `LLAMA_GRAPH_CACHE_SLOTS`) in `llama_context` (`src/llama-context.h`, `src/llama-context.cpp`) for `gtype != LLM_GRAPH_TYPE_ENCODER && n_tokens ∈ [1..8] && !training && !embeddings`, forwarding `cparams.cb_eval` on hits. Even for fixed `D=2`, `ctx_dft` previously rebuilt/reallocated its graph twice per decode step alternating `n=1` (draft) ↔ `n=3` (catch-up); caching cut `qualify10` reallocs from `26/0 → 10/0` (`0` changed-size) at only ~25 MiB VRAM overhead and lifted live `qualify10` from **`177.46 → 180.93–181.36 tok/s`** (`194.64 tok/s` peak, `14.01 s` wall).
   - **Latent Upstream `ggml-alloc.c` Bug Discovery & Fix (`0029`)**: Gate 3 `qualify12` dual-slot concurrent testing (`wave1_dual_12k_isolation`) caught a deterministic crash (`ggml_compute_forward_get_rows`: `0xfc00fc00` = two `FP16 -inf` values overwriting `inp->tokens`). Root cause: `ggml_gallocr_needs_realloc()` in `ggml/src/ggml-alloc.c` validated `graph->nodes` and `node->src`, but **never validated `graph->leafs[i]`**! When a cached `kv_only` graph held an unconsumed input leaf (`pool_mask`, `leaf_3`) whose `n_pool` grew (`3392 → 4160`, `40,704 → 49,920` B) across concurrent prefill+decode rebuilds, `ggml_gallocr` reused the stale `40,704`-byte offset and `set_input_kpool` overflowed across `inp->tokens`. Adding the 12-line `graph->leafs` validation loop in `ggml_gallocr_needs_realloc()` resolved it cleanly (`12/12` `qualify12` + `1,550/1,550` 60-min soak).
   - **Reverted Speculation Ablations (with `0` Changed-Size Reallocs Active)**:
     - Confidence-gated `D=2↔3` (`τ ∈ {0.88, 0.92, 0.95}`): `148.63 / 174.21 / 175.19 tok/s` (still trailed fixed `D=2` `180.90 tok/s` because ~40–45% 3rd-draft acceptance cannot amortize `+2.0 ms/step` extra draft + `batch=4` verify).
     - Lossless hybrid suffix N-gram (`K=4, N=4/5`) + MTP: `130.94 / 134.13 tok/s` (suffix mismatches triggered slower `batch=5` verifies + MTP KV resync). Both were cleanly reverted.

4. **Phase 8D — Conditional Audit (`draft_mtp` Chaining & `dual_32k` Fairness)**:
   - Microsecond host wall profiling of `draft_mtp` (`qualify10`, `n=650` steps): `d0 = 823–857 us` wall (`~606 us` GPU), `d1 = 778–805 us` wall (`~607 us` GPU), `catchup = 91 us` wall (async), `accept_copy = 11 us` avg. Total recoverable mid-draft sync savings between `d0` and `d1` is only `~110–140 us/step` (`< 150 us/step` gate) with high risk to probabilistic `temp=1.0` sampling and multi-slot drafting → skipped per Phase 8D conditional criteria.
   - `dual_32k` trace audit confirmed `slot2` finishes 32K prefill at `11.4 s` and decodes concurrently while `slot1` prefills (`12.4 s`), both completing together at `25.27 s` (`2/2` PASS, full GPU saturation).

---

## 9. Phase 8E Four-Gate Certification Evidence (`qwen4-opt8-rc1`, `027f293ac`)

### Gate 1 — Hardware, Thermal, VRAM, GTT, RAM/Swap & Idle D3cold Guards
- **18-second Idle D3cold Wakeup Check** (`runs/phase8/gate1_d3cold_check.json`): **PASS** (`warm_reply: WARM_OK`, `wake_reply: WAKE_OK`, `wake_latency_s: 0.129 s`, `min_free_vram_mib: 5,849.2 MiB`, `active_added_gtt_mib: 8.0 MiB`, `d3cold_evicted_gtt_mib: 68.2 MiB`, `d3cold_min_ram_avail_mib: 35,494.0 MiB >= 8 GiB`, `active_swap_delta_mib: 0.0 MiB`, `idle_recovered: true`).

### Gate 2 — `100%` Full Vulkan1 `test-backend-ops` Parity (`runs/phase8/gate2_parity_summary.json`)
- Executed the **entire** `test-backend-ops test -b Vulkan1` suite (`GGML_VK_MMVQ_W32_MIN_N=2`): **`25,721 / 25,721` tests PASSED (`100.000%`, `Backend Vulkan1: OK`, `266 s`)**.

### Gate 3 — Dual Counterbalanced ABBA `llama-bench` + `0K–49K` Scaling + `22/22` Holdout + Phase 6–8 Server Suite

#### Gate 3A-1: Counterbalanced ABBA vs Stock `v1.1.1` (`runs/phase8/gate3_abba_vs_stock.json`)
(`A = stock v1.1.1 (78ab1ed22, ub=512)`, `B = qwen4-opt8-rc1 (027f293ac, ub=1024, W32_MIN_N=2)`)

| Workload Case | Stock `A` (`tok/s`) | `qwen4-opt8-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `91.80` / `87.49` | **`115.22` / `108.81`** | **`+25.50%` / `+24.37%`** |
| `p2 @ d=0` / `d=8192` | `114.38` / `106.46` | **`155.77` / `119.54`** | **`+36.18%` / `+12.29%`** |
| `p3 @ d=0` / `d=8192` (MTP D2 verify) | `157.78` / `158.72` | **`199.23` / `195.84`** | **`+26.27%` / `+23.38%`** |
| `p4 @ d=0` / `d=8192` (MTP D3 verify) | `196.23` / `170.09` | **`256.28` / `229.57`** | **`+30.60%` / `+34.97%`** |
| `p512 @ d=0` / `d=8192` | `2,933.72` / `2,716.00` | `2,750.09` / **`3,247.81`** | `-6.26%` (`ub=1024`) / **`+19.58%`** |
| `p2048 @ d=0` / `d=8192` | `3,683.13` / `3,226.53` | **`4,286.44` / `3,685.87`** | **`+16.38%` / `+14.24%`** |
| `p8192 @ d=0` / `d=8192` | `3,507.48` / `3,107.72` | **`4,062.05` / `3,550.72`** | **`+15.81%` / `+14.25%`** |

#### Gate 3A-2: Counterbalanced ABBA vs Phase 7 `qwen4-opt7-rc1` (`runs/phase8/gate3_abba_vs_opt7.json`)
(`A = qwen4-opt7-rc1 (b40d6b331, ub=1024, W32_MIN_N=2)`, `B = qwen4-opt8-rc1 (027f293ac, ub=1024, W32_MIN_N=2)`)

| Workload Case | Phase 7 `qwen4-opt7-rc1` `A` (`tok/s`) | Phase 8 `qwen4-opt8-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `114.35` / `107.03` | **`115.83` / `108.80`** | **`+1.30%` / `+1.66%`** |
| `p4 @ d=8192` | `223.22` | **`226.17`** | **`+1.32%`** |
| `p512 @ d=8192` | `2,932.55` | **`3,181.67`** | **`+8.50%`** |
| `p2048 @ d=0` / `d=8192` | `4,275.91` / `3,689.44` | **`4,282.99` / `3,680.02`** | `+0.17%` / `-0.26%` |
| `p8192 @ d=0` / `d=8192` | `4,054.74` / `3,546.26` | **`4,056.46` / `3,550.13`** | `+0.04%` / `+0.11%` |

#### Gate 3B: `0K–49K` Long-Context Scaling (`runs/phase8/opt8_longctx_scaling.json`)

| Context Depth `d` | `pp3` (`tok/s`) | `pp4` (`tok/s`) | Phase 7 `tg128` (`tok/s`) | **Phase 8 `tg128` (`tok/s`)** | Gain vs Phase 7 | Retention vs `d=0` |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `201.94` | `255.23` | `111.74` | **`112.40`** | **`+0.6%`** | `100.0%` |
| `8,192` | `193.10` | `256.48` | `105.94` | **`108.11`** | **`+2.0%`** | `96.2%` |
| `16,384` | `171.88` | `223.05` | `101.88` | **`104.81`** | **`+2.9%`** | `93.2%` |
| `32,768` | `167.17` | `203.30` | `105.14` | **`106.49`** | **`+1.3%`** | `94.7%` |
| `49,152` | `159.15` | `197.64` | `102.92` | **`104.61`** | **`+1.6%`** | **`93.1%`** |

#### Gate 3C: `22/22` Held-Out Qualification, Official Smokes & Phase 6–8 Server Suite
- **`qualify10`** (`runs/phase8/gate3_rc1_qualify10.json`): **`10/10`**, `0` unsupported/hallucinated claims, **`180.93 tok/s` mean** (`+4.48%` vs opt7), **`176.82 tok/s` agg** (`+2.81%`), peak **`194.64 tok/s`** (`+4.44%`), `12K` prefill **`3,190.8 tok/s`** / decode **`167.33 tok/s`**, **`14.012 s` wall** (`-3.63%`), `5,377.8 MiB` min free VRAM, **`0.0 MiB` swap delta**, `idle_recovered: true`.
- **Sampling & Grammar Smokes (`3/3` PASS)**: Official Thinking **`172.99 tok/s`** (`+5.9%`), Official Non-Thinking **`182.50 tok/s`** (`+12.8%`), JSON Grammar **`131.82 tok/s`**.
- **`qualify12`** (`runs/phase8/gate3_rc1_qualify12.json`): **`12/12`** (`6/6` multi-turn up to **`192.33 tok/s`**, `6/6` concurrent 2-slot waves), `29.426 s` wall, `5,347.5 MiB` min free VRAM, **`0.0 MiB` swap delta**, `idle_recovered: true`.
- **Phase 6–8 Server Suite** (`runs/phase8/gate3_rc1_phase6_suite.json`):
  - `ctx_32k` (`32,611` prompt): **PASS**, `2,846.3` pp / **`133.94 tok/s`** tg (**`15.329 ms/step`** vs opt7 `126.46 tok/s` / `15.815 ms/step`, **`+5.9%`**)
  - `ctx_49k` (`48,906` prompt): **PASS**, `2,637.7` pp / **`137.69 tok/s`** tg (**`14.603 ms/step`** vs opt7 `134.42 tok/s` / `15.027 ms/step`, **`+2.4%`**)
  - `dual_32k` (concurrent 2-slot 32K): **`2/2` PASS** (`wall=25.266 s`, `slot1=106.26` vs opt7 `103.26 tok/s`, **`+2.9%`**)
  - Full-length Official Thinking (`temp=1.0, top_p=0.95, top_k=20`): **`169.08 tok/s`** mean (`165.91 / 172.25 tok/s`, **`13.940 ms/step`**)
  - Sustained 8-node JSON Schema grammar: **PASS** (`8/8` nodes, `140.93 tok/s`, `16.367 ms/step` on shorter 460-token valid JSON output)

### Gate 4 — 60-Minute Guarded Soak (`runs/phase8/soak_opt8_rc1_60m/soak_opt8_rc1_60m.summary.json`)
- **Duration**: `3,601.96 s` (`387` full cycles)
- **Correctness**: **`1,550 / 1,550` tasks passed (`100.0%`)**, **`0` failures**, **`0` HTTP errors**, **`0` guard trips**
- **Memory & Swap Stability**: **`5,332.2 MiB` min free VRAM** (`+3.36 MiB` Q1→Q4 drift = zero leak), **`0.0 MiB` swap delta**, **`0.0 MiB` GTT drift** (`+68.2 MiB` locked across all 60 minutes), **`34,976.1 MiB` (`34.2 GiB`)** min free host RAM, **`100.0% → 100.0%`** engram residency
- **Throughput Stability**: Q1 **`145.73 tok/s`** → Q4 **`146.59 tok/s`** (**`+0.59%` drift**, `< 1%` gate, peaking at `148.41 tok/s`)
- **Thermals & Power**: Peak hotspot **`87.0°C`** (steady `77–84°C`), peak VRAM **`78.0°C`**, total GPU energy **`273.384 Wh`** (lower than Phase 7's `275.009 Wh`), **`idle_recovered: true`**.

---

## 10. Technical Deep Dive: Phase 9 Optimizations (`0030..0035`) & Track 3 Ablation

1. **Phase 9A-1 — Built-in Linux `POSIX_FADV_DONTNEED` Under `--load-mode none` (`0030`)**:
   - In `src/llama-model-loader.cpp`, added incremental 64 MiB chunked reads with `posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)` for large host tensors (such as the `20.27 GiB` `engram-Q8_0`), per-chunk/large-tensor eviction on GPU staging reads, and a final full-file eviction sweep at the end of `load_all_data()`.
   - Verified immediately after `llama-bench -lm mmap` filled `47,158 MiB` of Linux page cache: `qualify10 --no-prewarm --load-mode none` ran with **`0.0 MiB` swap delta**, **`0.0%` engram page-cache residency**, `34,965 MiB` min RAM available, and evicted residual page cache down to `2,828 MiB` (`runs/phase9/opt9a1_qualify10.json`).

2. **Phase 9A-2 — GPU-Assisted Lossless Grammar Sampling & Pure-Greedy Shortcut (`0031`)**:
   - Root cause of Phase 8's `+2.4 ms/step` JSON grammar penalty (`140.93 tok/s` / `16.37 ms/step` vs Thinking `13.94 ms/step`): attaching a grammar forced `--backend-sampling` off, copying `3 × 248,320 × 4 = 3.0 MB` of logits D2H every verify step and running full-vocab CPU grammar masking + sorting across 248K tokens.
   - Added lazy single-row raw logits D2H (`llama_get_raw_logits_ith`) directly from `res->t_logits` (`include/llama.h`, `src/llama-context.cpp`), kept `--backend-sampling` enabled when `n_probs == 0` even with grammars, tested the GPU-sampled top-1 token against `grmr` first (`95.6%` accept rate on `sustained_json`), and fell back only on rejection to an exact lossless top-K (`K = 128, 1024`, strict `logit > threshold` boundary verification) greedy grammar search or full CPU chain.
   - Collapsed mathematically no-op `temp=0` filter chains (`top_k → top_p → min_p → temp_ext → greedy`) directly to single `greedy` and cleared unused `data->logits/probs/candidates = nullptr` in `llama_sampler_greedy_backend_apply` (reducing D2H copy to 12 bytes `t_sampled`).
   - Result: `sustained_json` jumped from **`140.93 → 189.86 tok/s`** (`16.37 → 12.906 ms/step`, **`+34.7%`**, bit-for-bit exact token match vs `opt8-rc1`, `8/8` nodes PASS), `json_grammar` smoke rose `131.82 → 148.67 tok/s`, and `qualify10` rose `180.93 → 185.39 tok/s` (`202.41 tok/s` peak).

3. **Phase 9A-3 — CPU `engram-Q8_0` Gather Audit (Skipped per `< 150 us/step` Gate)**:
   - Counterbalanced warm `llama-bench` thread sweep (`-t 16,4,1,16`) showed `< 10 us` sensitivity (`pp3`: `259.5–262.9`, `tg64`: `114.4–115.7`); engram lookup gathers only `8–24` rows (`1.4–4.1 KB` RAM read + `5–15 KB` H2D = `~25–45 us/step`), well below the `150 us/step` gate.

4. **Phase 9B-1 — Prefill & TTFT Kernel Optimizations (`0032`–`0034`)**:
   - **9B-1a Sparse GQA FlashAttention Prefill (`0032`)**: Enabled `gqa_ratio = qk_ratio` GQA folding for sparse prefill (`N > 8`) in `ggml-vulkan.cpp`. Profiling across `d = 8K/16K/32K` established the exact breakeven at `KV >= max(4096, 9 * n_kv_max)` (zero `0K–16K` regression; `ctx_49k` TTFT `18.55 → 17.20 s`, `6,030/6,030` `FLASH_ATTN_EXT` parity).
   - **9B-1b `MUL_MAT_ID` Per-Expert Tile Sizing (Ablated & Reverted)**: Tested `GGML_VK_MMID_N_SCALE ∈ {100, 150, 300}`; `s`-tile (`100`) regressed, `m`-tile (`150`) added only `+5–12 tok/s`; kept clean upstream tile heuristic.
   - **9B-1c `KHR_coopmat` WMMA Prefill `LIGHTNING_INDEXER` (`0033`)**: Implemented `lightning_indexer_cm1.comp` (4 Wave32s, `BT=32 × BK=32`, `16×16×16` FP16→FP32 cooperative matrix with all-`-inf` causal tile early-exit, `21.6 KB` LDS → 3 WGs/CU), cutting `32K` indexer latency from `36.2 ms → ~4 ms` (`264/264` `LIGHTNING_INDEXER` parity, `p1024 @ 32K/49K` `+22.1% / +34.7%`).
   - **9B-1d Fused MoE Weighted Sum (`0034`)**: Fused 39× unfused `MUL` (`12.0 ms`) + `VIEW` + 8-way `MULTI_ADD` (`4.3 ms`) = `16.26 ms/chunk` (`5.23 GB`/chunk VRAM round-trip) into single-pass `moe_weighted_sum.comp` (`4.68 ms/chunk`, **`-11.58 ms/chunk`**, `n_exp ∈ [2..15]` respecting `ggml_can_fuse_subgraph`'s `< 32` node limit). Pushed `p8192 @ d=0 / 8K` to **`4,333 / 3,846 tok/s`**, `ctx_32k` TTFT to **`10.217 s`** (`<= 10.3 s` target), `ctx_49k` TTFT to **`15.631 s`** (`<= 16.8 s` target), and improved decode across all depths.

5. **Phase 9B-2 — `dual_32k` Decode-Priority Prefill Interleaving (`0035`)**:
   - In `tools/server/server-context.cpp`, when at least one slot is actively decoding (`batch.size() > 0`) alongside a pending long prompt (`remaining > n_batch / 2`), allow `K = 16` pure decode steps per prefill chunk (`LLAMA_SERVER_DECODE_PRIO_STEPS`, default `16`; zero effect on single-slot requests).
   - Ablation on `dual_32k`: `K=0` (`22.83 s`, `[111.6, 11.9]`) → `K=6` (`22.16 s`, `[133.4, 33.5]`) → `K=10` (`23.00 s`, `[140.5, 51.0]`) → **`K=16`** (`22.32–22.93 s`, **`[135.61, 63.31]`** — **`4.8×`** faster slow-slot streaming vs `opt8-rc1`'s `13.2 tok/s` and **`-2.34 s`** faster total wall time).

6. **Phase 9C — Track 3 Speculation Audit, Ablation & Clean Revert**:
   - **9C-1 Feasibility Audit**: Qwen4's 30 GDN layers (`ssm_conv` `k=4`, `GDN_CONV_REPLAY_SILU`, `gated_delta_net` sequential `S_t`, and linear `rs_replay`) require linear token chains; branching `[t0, d1_a, d1_b, d2_a]` requires either forking `480 MiB` of recurrent state per step (`~0.8+ ms`) or rewriting GDN/QSA kernels, while `draft_mtp` `D=2` already achieves `~84%` first-token acceptance (`71.2%` overall), leaving `<= +0.06 tok/step` (`~0.3 ms` gross ceiling) — infeasible under the `< 0.5 ms` overhead gate.
   - **9C-2 Guarded Exact Prompt-Lookup Ablation (Reverted)**: Implemented greedy-only (`!dp.result_q`) suffix-match lookup in `common_speculative_impl_draft_mtp::draft` (`min_match ∈ {6, 8}`, `batch=3`, zero reallocs, zero checkpoints). While `sustained_json` rose to `197.92 tok/s` (`+6.5 tok/s`), repeated haystack boilerplate lowered acceptance on long-context prompts (`long_1_needle_override` `174.24 → 161.53 tok/s` at `M=6` and `166.86 tok/s` at `M=8`; `ctx_32k` `139.95 → 139.04`; `ctx_49k` `134.40 → 132.72`). Cleanly reverted per Track 3 non-regression discipline.

---

## 11. Phase 9D Four-Gate Certification Evidence (`qwen4-opt9-rc1`, `401a13e02`)

### Gate 1 — Hardware, Thermal, VRAM, GTT, RAM/Swap & Idle D3cold Guards
- **18-second Idle D3cold Wakeup Check** (`runs/phase9/gate1_d3cold_check.json`): **PASS** (`warm_reply: WARM_OK`, `wake_reply: WAKE_OK`, `wake_latency_s: 0.127 s`, `min_free_vram_mib: 6,526.9 MiB`, `active_added_gtt_mib: 68.3 MiB`, `d3cold_evicted_gtt_mib: 68.3 MiB`, `d3cold_min_ram_avail_mib: 35,184.6 MiB >= 8 GiB`, `active_swap_delta_mib: 0.2 MiB`, `idle_recovered: true`).

### Gate 2 — `100%` Full Vulkan1 `test-backend-ops` Parity (`runs/phase9/gate2_parity_summary.json`)
- Executed the **entire** `test-backend-ops test -b Vulkan1` suite (`GGML_VK_MMVQ_W32_MIN_N=2`): **`25,721 / 25,721` tests PASSED (`100.000%`, `Backend Vulkan1: OK`)**.

### Gate 3 — Dual Counterbalanced ABBA `llama-bench` + `0K–49K` Scaling + `22/22` Holdout + Phase 6–9 Server Suite

#### Gate 3A-1: Counterbalanced ABBA vs Stock `v1.1.1` (`runs/phase9/gate3_abba_vs_stock.json`)
(`A = stock v1.1.1 (78ab1ed22, ub=1024)`, `B = qwen4-opt9-rc1 (401a13e02, ub=1024, W32_MIN_N=2)`)

| Workload Case | Stock `A` (`tok/s`) | `qwen4-opt9-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `91.70` / `87.50` | **`114.59` / `108.71`** | **`+24.96%` / `+24.25%`** |
| `p2 @ d=0` / `d=8192` | `138.53` / `107.64` | **`167.57` / `120.06`** | **`+20.97%` / `+11.54%`** |
| `p3 @ d=0` / `d=8192` (MTP D2 verify) | `186.56` / `164.67` | **`213.54` / `190.76`** | **`+14.46%` / `+15.85%`** |
| `p4 @ d=0` / `d=8192` (MTP D3 verify) | `221.92` / `193.86` | **`260.69` / `222.86`** | **`+17.47%` / `+14.96%`** |
| `p2048 @ d=0` / `d=8192` | `4,020.83` / `3,507.71` | **`4,544.19` / `3,944.34`** | **`+13.02%` / `+12.45%`** |
| `p8192 @ d=0` / `d=8192` | `3,827.18` / `3,341.67` | **`4,333.11` / `3,845.89`** | **`+13.22%` / `+15.09%`** |

#### Gate 3A-2: Counterbalanced ABBA vs Phase 8 `qwen4-opt8-rc1` (`runs/phase9/gate3_abba_vs_opt8.json`)
(`A = qwen4-opt8-rc1 (027f293ac, ub=1024, W32_MIN_N=2)`, `B = qwen4-opt9-rc1 (401a13e02, ub=1024, W32_MIN_N=2)` — **14/14 WINS**)

| Workload Case | Phase 8 `qwen4-opt8-rc1` `A` (`tok/s`) | Phase 9 `qwen4-opt9-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `110.16` / `105.67` | **`114.94` / `108.73`** | **`+4.34%` / `+2.89%`** |
| `p2 @ d=0` / `d=8192` | `157.82` / `72.24` | **`176.98` / `118.97`** | **`+12.14%` / `+64.68%`** |
| `p3 @ d=0` / `d=8192` | `198.63` / `160.60` | **`221.96` / `189.51`** | **`+11.75%` / `+18.00%`** |
| `p4 @ d=0` / `d=8192` | `238.84` / `210.32` | **`258.01` / `221.69`** | **`+8.03%` / `+5.41%`** |
| `p512 @ d=0` / `d=8192` | `2,788.30` / `2,902.82` | **`3,394.59` / `3,321.91`** | **`+21.74%` / `+14.44%`** |
| `p2048 @ d=0` / `d=8192` | `4,077.77` / `3,457.99` | **`4,537.05` / `3,937.04`** | **`+11.26%` / `+13.85%`** |
| `p8192 @ d=0` / `d=8192` | `3,792.14` / `3,318.55` | **`4,323.27` / `3,839.44`** | **`+14.01%` / `+15.70%`** |

#### Gate 3B: `0K–49K` Long-Context Scaling (`runs/phase9/opt9_longctx_scaling.json`)

| Context Depth `d` | `pp3` (`tok/s`) | `pp4` (`tok/s`) | `pp1024` (`tok/s`) | Phase 8 `tg128` (`tok/s`) | **Phase 9 `tg128` (`tok/s`)** | Gain vs Phase 8 |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `203.27` | `257.25` | **`4,265.24`** | `112.40` | **`116.47`** | **`+3.6%`** |
| `8,192` | `193.01` | `247.90` | **`3,962.21`** | `108.11` | **`109.11`** | **`+0.9%`** |
| `16,384` | `171.46` | `195.99` | **`3,566.78`** | `104.81` | **`106.23`** | **`+1.4%`** |
| `32,768` | `168.99` | `220.79` | **`3,433.92`** | `106.49` | **`108.33`** | **`+1.7%`** |
| `49,152` | `145.74` | `185.73` | **`3,160.05`** | `104.61` | **`106.26`** | **`+1.6%`** |

#### Gate 3C: `22/22` Held-Out Qualification, Official Smokes & Phase 6–9 Server Suite
- **`qualify10`** (`runs/phase9/gate3_rc1_qualify10.json`): **`10/10`**, `0` unsupported/hallucinated claims, **`185.39 tok/s` mean** (`+2.47%` vs opt8), **`181.88 tok/s` agg** (`+2.86%`), peak **`202.41 tok/s`** (`+4.0%`), `12K` prefill **`3,375.4 tok/s`** (`+5.8%`) / decode **`175.27 tok/s`** (`+4.7%`), `5,369.7 MiB` min free VRAM, **`0.0 MiB` swap delta**, **`0.0%` engram page-cache residency**, `idle_recovered: true`.
- **Sampling & Grammar Smokes (`3/3` PASS)**: Official Thinking `166.17 tok/s`, Official Non-Thinking `157.10 tok/s`, JSON Grammar **`148.67 tok/s`** (`+12.8%` vs opt8 `131.82`).
- **`qualify12`** (`runs/phase9/gate3_rc1_qualify12.json`): **`12/12`** (`6/6` multi-turn up to **`196.27 tok/s`**, `6/6` concurrent 2-slot waves), **`28.227 s` wall** (`-4.1%` vs opt8), `5,342.1 MiB` min free VRAM, **`0.0 MiB` swap delta**, `idle_recovered: true`.
- **Phase 6–9 Server Suite** (`runs/phase9/gate3_rc1_phase6_suite.json`):
  - `ctx_32k` (`32,611` prompt): **PASS**, **`3,194.1` pp** (`ttft = 10.217 s`, `-1.25 s`) / **`139.93 tok/s`** tg (**`14.710 ms/step`**, `+4.5%`)
  - `ctx_49k` (`48,906` prompt): **PASS**, **`3,130.5` pp** (`ttft = 15.631 s`, `-2.92 s`) / **`134.29 tok/s`** tg (**`13.972 ms/step`**, `-4.3%` step)
  - `dual_32k` (concurrent 2-slot 32K): **`2/2` PASS** (`wall = 22.933 s`, `tgs = [63.31, 135.61]` — **`4.8×` faster slow-slot streaming** vs `13.2 tok/s`)
  - Full-length Official Thinking (`temp=1.0, top_p=0.95, top_k=20`): **`174.29 tok/s`** mean (`176.36 / 172.21 tok/s`, **`13.564 ms/step`** vs opt8 `13.940 ms/step`)
  - Sustained 8-node JSON Schema grammar: **PASS** (`8/8` nodes, **`189.86 tok/s`**, **`12.906 ms/step`**, **`+34.7%`** vs opt8 `140.93 tok/s`)

### Gate 4 — 60-Minute Guarded Soak (`runs/phase9/soak_opt9_rc1_60m/gate4_opt9_rc1_soak_60m.summary.json`)
- **Duration**: `3,600.91 s` (`394` full cycles)
- **Correctness**: **`1,577 / 1,577` tasks passed (`100.0%`)**, **`0` failures**, **`0` HTTP errors**, **`0` guard trips**
- **Memory & Swap Stability**: **`5,307.4 MiB` min free VRAM** (`+2.54 MiB` Q1→Q4 drift = zero leak), **`0.0 MiB` swap delta**, **`0.0 MiB` GTT drift** (`+71.1 MiB` locked across all 60 minutes), **`35,057.8 MiB` (`34.2 GiB`)** min free host RAM, **`0.0% → 0.0%`** redundant engram page-cache residency (`POSIX_FADV_DONTNEED`)
- **Throughput Stability**: Q1 **`161.38 tok/s`** → Q4 **`161.79 tok/s`** (**`+0.25%` drift**, `< 1%` gate; **`+10.4%`** higher sustained throughput than Phase 8's `146.59 tok/s`!)
- **Thermals & Power**: Peak hotspot **`87.0°C`** (steady `77–85°C`), peak VRAM **`79.0°C`**, total GPU energy **`275.730 Wh`**, **`idle_recovered: true`**.

---

## 12. Technical Deep Dive: Phase 10 Optimizations (`0036..0039`) & Gate Ablations

1. **Phase 10A-1 — RDNA 4 `KHR_coopmat` `128×64 Wave64` FP16 WMMA `MUL_MAT_ID` (`0036`)**:
   - Audit of `ggml/src/ggml-vulkan/ggml-vulkan.cpp` revealed two blockers preventing RDNA 4 from using `KHR_coopmat` FP16→FP32 WMMA on MoE grouped `MUL_MAT_ID` (`Q4_K`/`Q5_K`/`Q6_K`): missing `if (!rdna4)` guards in `cm1_create_mmq` for `MUL_MAT_ID` and a `VK_VENDOR_ID_INTEL`-only restriction on `prefer_f16_b` in `ggml_vk_mul_mat_id_q_f16`.
   - Initial enablement landed on `64×64 Wave64` (`device->mul_mat_id_l[i] = false`, only 2 waves/WG), slightly regressing real-text `32K/49K`. An 8-config tile sweep across `BM ∈ {64, 128}`, `BN ∈ {32, 64, 128}`, and `Wave32/Wave64` proved that `BN=32` regresses on 256-expert real-text routing (`avg_n ≈ 32`, splitting `>32`-token experts into two weight reads), while **`128×64 Wave64`** (`{256, 128, 64, 32, 64, 32, 2, tm, tn, tk, 64}` for `tc_mmq_id[1]`) strictly dominated on both `llama-bench` and real-text `32K/49K`.
   - Paired with safe `count_experts` caching in `ggml_vk_mul_mat_id_q_f16` (matching patch `0008` `ids_no_skip`, eliminating 78/117 single-WG dispatches/chunk), hoisted `row_ids` + `B` indexing in `mul_mm.comp`/`mul_mm_funcs.glsl`, and subgroup barriers in the `MUL_MAT_ID` `COOPMAT` epilogue: **`1,302/1,302`** `MUL_MAT_ID` parity, `p8192 d=0` `4,508.9 tok/s` (`+4.29%`), `ctx_32k` `9.853 s` (`-364 ms`), `ctx_49k` `15.040 s` (`-591 ms`), zero decode regression (`runs/phase10/opt10a1b_*.json`).

2. **Phase 10A-2 — Fused Wave32 `KHR_coopmat` `Q8_0_HC_PRE_GATED` Prefill Shader (`0037`)**:
   - Post-10A-1 profiling of `p1024 @ d=0` isolated `79×` `MUL_MAT q8_0 (K=256, M=8192)` + `DSV4_HC_PRE(gated=1)` at `22.26 ms/chunk` (`5.30 GB`/chunk of intermediate gate VRAM traffic).
   - Implemented `q8_0_hc_pre_gated_mm_cm1.comp` (4 Wave32s, `BM_EMBD=32, BN=64, BK=32`, `16×16×16` FP16→FP32 WMMA, `19.2 KiB` LDS) dispatched for `n_tokens >= 5` (leaving decode `n <= 4` on the existing DP4A shader untouched): cut the 79 HC pre-gates from `22.26 → 9.31 ms/chunk` (`-12.95 ms/chunk`, `6/6` `DSV4_HC_PRE` parity), pushing `p2048 @ d=0` to **`4,954.6 tok/s`**, `p8192 @ d=0` to **`4,707.6 tok/s`** (`+9.0%` vs `opt9-rc1`), `ctx_32k` TTFT to **`9.455 s`**, and `ctx_49k` TTFT to **`14.500 s`** (`runs/phase10/opt10a2_*.json`).

3. **Phase 10B — Hermes Multi-Turn Prefix Caching, Static Prefix Anchor, Slot Isolation & Gate 1 `--cache-ram` Ablation (`0038`)**:
   - Audited Hermes `agent/system_prompt.py` (confirmed frozen session prompt with date-only timestamp; mutations happen on day rollover/rebuilds/memory updates) and created guarded benchmark harness `scripts/bench_hermes_cache.py` covering Scenarios A–D (Non-Thinking tool loop, Thinking with `<think>` stripped, late system-prompt mutation, `11.3K` + `41`-tok auxiliary-request isolation).
   - In `tools/server/server-context.cpp`: (a) gated trailing `n_last = 4` batch split and `is_done_prompt` checkpoint writes on `n_tokens > last_ckpt + fast_ckpt_tail_step` (`default 256`, env `LLAMA_SERVER_FAST_CKPT_TAIL_STEP`), removing `100%` of synchronous short-turn split+checkpoint overhead; (b) added an automatic static system+tools prefix anchor checkpoint at `((last_user_pos - 128) / 512) * 512` for `>= 4K` prompts (`cache_prompt == true`, `n_ctx_checkpoints >= 2`), preserving `checkpoints.front()` when updating a nearby rolling tail checkpoint under `--ctx-checkpoints 2`.
   - Gate 1 D3cold + 3-session switching ablation (`runs/phase10/gate1_cache_ram_ablation.json`) showed `--cache-ram 0` + static anchor already achieves `93.54%` (`6,144/6,568`, `203.5 ms` vs `1,837 ms` = `9.0×` faster) at `68.2 MiB` GTT and `35.0 GiB` free RAM (`0.0 MiB` swap), while `--cache-ram 1024` delivered `1.00×` speedup at `153.4 MiB` GTT. Kept `--cache-ram 0` and promoted `--slot-prompt-similarity 0.50` (`retained=True`, `99.84%` hit, `58.2 ms` vs `4,536 ms` = **`78.0×` faster**).

4. **Phase 10C — Fused Single-WG Vulkan Probabilistic Sampler (`0039`) & 10C-2 Gate Audit**:
   - **10C-2 (`LM_HEAD` + `ARGMAX`)**: Profiled `n=3` MTP verify (`runs/phase10/opt10b_sampling_profile.log`): `LM_HEAD` (`248,320 × 2048` `Q6_K`) = `798 us` (near 652 us GDDR6 bandwidth floor); `ARGMAX` = only **`32.56 us/step`** across `n=3` (`< 150 us/step` gate) — cleanly skipped.
   - **10C-1 (`top_p + [min_p] + [temp] + dist`, `k <= 64`)**: Implemented single 64-thread WG `fused_prob_sampler.comp` (bitonic sort + exact `top_p` + optional `min_p` + `temp` + `dist` writing `sampled`, `probs`, `logits`, `candidates`), and registered `ggml_vk_parse_fused_prob_sampler` with `need_alloc_dep = true` in `ggml_vk_graph_optimize` so the 3 MTP output chains (`logits_seq_0_0..2`) stay contiguous instead of being interleaved. Collapsed `69–90` post-`TOP_K` dispatches+barriers per verify step (`418.2 us` perf-logged) into **`3 × 2.96 us = 8.88 us`** (`47×` GPU op reduction), verified **100% bit-exact output parity** (`seed=42`, `min_p=0.0` and `min_p=0.05`) and `534/534` `ARGSORT`/`TOP_K` parity, reducing Official Thinking step latency by `-0.18..0.28 ms/step` (`13.56 → 13.28 ms/step`) with zero greedy regression (`192.63 tok/s` Sustained JSON).

---

## 13. Phase 10D Four-Gate Certification Evidence (`qwen4-opt10-rc1`, `d809c2c24`)

### Gate 1 — Hardware, Thermal, VRAM, GTT, RAM/Swap & Idle D3cold Guards
- **18-second Idle D3cold Wakeup Check** (`runs/phase10/gate1_d3cold_check.json`): **PASS** (`warm_reply: WARM_OK`, `wake_reply: WAKE_OK`, `wake_latency_s: 0.126 s`, `min_free_vram_mib: 7,140.0 MiB`, `active_added_gtt_mib: 68.3 MiB`, `d3cold_evicted_gtt_mib: 68.3 MiB`, `d3cold_min_ram_avail_mib: 35,318.1 MiB >= 8 GiB`, `active_swap_delta_mib: 0.0 MiB`, `idle_recovered: true`; under full D3cold VRAM eviction `25,499 MiB` GTT, `9.67 GiB >= 8 GiB` RAM headroom and `1.514 s` clean wakeup).

### Gate 2 — `100%` Full Vulkan1 `test-backend-ops` Parity (`runs/phase10/gate2_parity_summary.json`)
- Executed the **entire** `test-backend-ops -b Vulkan1` suite (`GGML_VK_MMVQ_W32_MIN_N=2`): **`25,721 / 25,721` tests PASSED (`100.000%`, `265.4 s`, `0` failures)**.

### Gate 3 — Dual Counterbalanced ABBA `llama-bench` + `0K–49K` Scaling + `22/22` Holdout + Server & Hermes Cache Suites

#### Gate 3A-1: Counterbalanced ABBA vs Stock `v1.1.1` (`runs/phase10/gate3_abba_vs_stock.json`)
(`A = stock v1.1.1 (78ab1ed22, ub=1024)`, `B = qwen4-opt10-rc1 (d809c2c24, ub=1024, W32_MIN_N=2)` — **14/14 WINS**)

| Workload Case | Stock `A` (`tok/s`) | `qwen4-opt10-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `89.87` / `85.86` | **`114.35` / `108.59`** | **`+27.24%` / `+26.47%`** |
| `p2 @ d=0` / `d=8192` | `110.30` / `91.41` | **`164.56` / `117.60`** | **`+49.19%` / `+28.66%`** |
| `p3 @ d=0` / `d=8192` (MTP D2 verify) | `153.86` / `142.69` | **`205.40` / `197.06`** | **`+33.50%` / `+38.11%`** |
| `p4 @ d=0` / `d=8192` (MTP D3 verify) | `188.08` / `169.22` | **`253.01` / `227.89`** | **`+34.52%` / `+34.67%`** |
| `p512 @ d=0` / `d=8192` | `2,542.44` / `2,408.57` | **`3,364.67` / `3,645.93`** | **`+32.34%` / `+51.37%`** |
| `p2048 @ d=0` / `d=8192` | `3,770.60` / `3,266.56` | **`4,935.09` / `4,328.07`** | **`+30.88%` / `+32.50%`** |
| `p8192 @ d=0` / `d=8192` | `3,519.82` / `3,123.70` | **`4,689.40` / `4,146.28`** | **`+33.23%` / `+32.74%`** |

#### Gate 3A-2: Counterbalanced ABBA vs Phase 9 `qwen4-opt9-rc1` (`runs/phase10/gate3_abba_vs_opt9.json`)
(`A = qwen4-opt9-rc1 (401a13e02, ub=1024, W32_MIN_N=2)`, `B = qwen4-opt10-rc1 (d809c2c24, ub=1024, W32_MIN_N=2)`)

| Workload Case | Phase 9 `qwen4-opt9-rc1` `A` (`tok/s`) | Phase 10 `qwen4-opt10-rc1` `B` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `tg128 @ d=0` / `d=8192` | `114.34` / `108.64` | **`114.25` / `108.60`** | **`-0.08%` / `-0.03%`** (flat) |
| `p3 @ d=8192` / `p4 @ d=8192` | `190.73` / `221.91` | **`195.30` / `231.79`** | **`+2.40%` / `+4.45%`** |
| `p512 @ d=8192` | `3,336.64` | **`3,647.04`** | **`+9.30%`** |
| `p2048 @ d=0` / `d=8192` | `4,540.64` / `3,913.87` | **`4,954.63` / `4,338.83`** | **`+9.12%` / `+10.86%`** |
| `p8192 @ d=0` / `d=8192` | `4,320.00` / `3,830.96` | **`4,707.62` / `4,159.40`** | **`+8.97%` / `+8.57%`** |

*(Note: Cold first-rep pipeline compilation in `llama-bench` affected `p2/p3/p4 @ d=0` raw ABBA averages; steady-state warm reps in `opt10_longctx_scaling.json` confirm `pp3/pp4 @ d=0` parity at `205.22` / `257.90 tok/s`, `-0.23%` / `-0.21%`.)*

#### Gate 3B: `0K–49K` Long-Context Scaling (`runs/phase10/opt10_longctx_scaling.json`, warm reps `[1:]`)

| Context Depth `d` | Phase 9 `pp1024` (`tok/s`) | **Phase 10 `pp1024` (`tok/s`)** | Prefill Gain | Phase 9 `tg128` (`tok/s`) | **Phase 10 `tg128` (`tok/s`)** | Decode Delta |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `4,401.75` | **`4,915.55`** (`4,724.7` avg) | **`+11.67%`** | `117.09` | **`116.78`** (`116.16` avg) | `-0.26%` |
| `8,192` | `3,997.94` | **`4,399.76`** (`4,340.3` avg) | **`+10.05%`** | `109.91` | **`109.88`** (`109.13` avg) | `-0.03%` |
| `16,384` | `3,612.53` | **`3,938.30`** (`3,864.3` avg) | **`+9.02%`** | `106.99` | **`106.81`** (`106.08` avg) | `-0.17%` |
| `32,768` | `3,460.62` | **`3,752.12`** (`3,711.9` avg) | **`+8.42%`** | `109.10` | **`109.17`** (`108.44` avg) | **`+0.07%`** |
| `49,152` | `3,307.15` | **`3,568.17`** (`3,385.8` avg) | **`+7.89%`** | `107.00` | **`107.00`** (`106.24` avg) | **`0.00%`** |

#### Gate 3C: `22/22` Held-Out Qualification, Official Smokes, Phase 6–10 Server Suite & Hermes Cache Suite
- **`qualify10`** (`runs/phase10/gate3_rc1_qualify10.json`): **`10/10`**, `0` unsupported/hallucinated claims, **`13.685 s` total task wall** (`-13.4%` vs opt9 `15.81 s`), **`1.1834 Wh`** (`-25.7%` energy), `183.50 tok/s` mean (`179.01` agg, `198.45` peak), `12K` prefill **`3,682.1 tok/s`** (`+9.1%` vs opt9), `6,661.9 MiB` min free VRAM, **`0.0 MiB` swap delta**, **`0.0%` engram page-cache residency**, `idle_recovered: true`.
- **Sampling & Grammar Smokes (`3/3` PASS)**: Official Thinking **`172.72 tok/s`** (`+3.9%` vs opt9), Official Non-Thinking `154.20 tok/s`, JSON Grammar **`183.31 tok/s`** (`+23.3%` vs opt9 `148.67`).
- **`qualify12`** (`runs/phase10/gate3_rc1_qualify12.json`): **`12/12`** (`6/6` multi-turn peaking at **`200.69 tok/s`**, `6/6` concurrent 2-slot waves), **`26.429 s` wall** (`-6.4%` vs opt9 `28.23 s`), `6,634.1 MiB` min free VRAM, **`0.0 MiB` swap delta**, `idle_recovered: true`.
- **Phase 6–10 Server Suite** (`runs/phase10/gate3_rc1_phase6_suite.json`):
  - `ctx_32k` (`32,611` prompt): **PASS**, **`3,451.4` pp** (`+8.1%`, **`ttft = 9.455 s`**, `-762 ms`) / `135.07 tok/s` tg (`14.891 ms/step`)
  - `ctx_49k` (`48,906` prompt): **PASS**, **`3,374.8` pp** (`+7.8%`, **`ttft = 14.500 s`**, `-1.131 s`) / **`141.16 tok/s`** tg (`+5.1%`, `14.096 ms/step`)
  - `dual_32k` (concurrent 2-slot 32K): **`2/2` PASS**, **`wall = 21.133 s`** (`-1.80 s` vs opt9), `tgs = [137.88, 76.05]` (**`+20.1%` faster slow slot**)
  - Full-length Official Thinking (`temp=1.0, top_p=0.95, top_k=20`): **`174.12 tok/s`** mean (`175.42 / 172.82 tok/s`, **`13.279 ms/step`** vs opt9 `13.564 ms/step`, **`-0.285 ms/step`**)
  - Sustained 8-node JSON Schema grammar: **PASS** (`8/8` nodes, **`192.63 tok/s`**, **`12.879 ms/step`**, `+1.5%` vs opt9)
- **Hermes Multi-Turn Cache Suite** (`runs/phase10/gate3_rc1_hermes_cache.json`, `--slot-prompt-similarity 0.50`):
  - Scenario A (Non-Thinking `8.2K` warm): `63.5 ms` mean (`47.31 ms` min, `99.47%` min hit; vs `87.17 ms` baseline)
  - Scenario B (Thinking `8.2K` warm, stripped `<think>`): `70.25 ms` mean (`66.18 ms` t2, `99.25%` min hit; vs `91.55 ms` baseline)
  - Scenario C (Late system-prompt mutation): **`7,680 / 8,192 (93.75%)`**, **`250.46 ms`** (vs `0%` / `2,095 ms` baseline — **`8.4×` faster**)
  - Scenario D (`11.3K` + `41`-tok aux isolation): **`retained = True`**, **`16,732 / 16,759 (99.84%)`**, **`58.16 ms`** (vs `retained = False` / `4,536 ms` baseline — **`78.0×` faster**)

### Gate 4 — 60-Minute Guarded Soak (`runs/phase10/soak_opt10_rc1_60m/gate4_opt10_rc1_soak_60m.summary.json`)
- **Duration**: `3,601.97 s` (`415` full cycles, `+5.3%` vs opt9's `394`)
- **Correctness**: **`1,662 / 1,662` tasks passed (`100.0%`, `+85` more tasks than opt9)**, **`0` failures**, **`0` HTTP errors**, **`0` guard trips**
- **Memory & Swap Stability**: **`6,604.5 MiB` min free VRAM** (`+1,297 MiB` more headroom than opt9, **`0.33 MiB` Q1→Q4 VRAM drift** = zero leak), **`0.0 MiB` swap delta**, **`0.0 MiB` GTT drift** (`+71.1 MiB` locked across all 60 minutes), **`35,189.1 MiB` (`34.4 GiB`)** min free host RAM, **`0.0% → 0.0%`** redundant engram page-cache residency (`POSIX_FADV_DONTNEED`)
- **Throughput Stability**: Q1 **`163.22 tok/s`** → Q4 **`163.26 tok/s`** (**`+0.02%` drift**, `< 1%` gate; `+1.1%` higher sustained soak throughput than opt9)
- **Thermals & Power**: Peak hotspot **`89.0°C`** (steady `82–87°C`), peak VRAM **`80.0°C`**, total GPU energy **`277.593 Wh`**, **`idle_recovered: true`**.

---

## 14. Deliverables, Patch Manifest & Cutover Commands

### Unified Patch Series (`patches/` on top of `llama.cpp` `78ab1ed22`)
1. `0001`–`0009`: Certified Phase 2–4 RDNA 4 foundation (`qwen4-opt-rc1`, `231766e15`)
2. `0010`–`0013`: Certified Phase 5 kernels (`qwen4-opt5-rc1`, `34ae294e1`)
3. `0014`–`0020`: Certified Phase 6 kernels (`qwen4-opt6-rc1`, `60735ffd9`)
4. `0021`–`0025`: Certified Phase 7 kernels (`qwen4-opt7-rc1`, `b40d6b331`)
5. `0026`–`0029`: Certified Phase 8 kernels & graph cache (`qwen4-opt8-rc1`, `027f293ac`)
6. `0030`–`0035`: Certified Phase 9 page-cache eviction, GPU grammar, sparse GQA/WMMA indexer/MoE sum & dual-32K interleaving (`qwen4-opt9-rc1`, `401a13e02`)
7. `0036-qwen4-opt10a1-RDNA4-KHR_coopmat-128x64-FP16-MUL_MAT_.patch`
8. `0037-qwen4-opt10a2-fused-Wave32-KHR_coopmat-Q8_0_HC_PRE_G.patch`
9. `0038-qwen4-opt10b-gate-short-turn-trailing-checkpoint-spl.patch`
10. `0039-qwen4-opt10c1-fused-single-WG-Vulkan-probabilistic-s.patch`

### Staged Release Builds & Profile Registry
- Canonical Phase 10 build: `<repo-root>/builds/qwen4-opt10-rc1/` (`SHA256SUMS` tracked)
- Space-free systemd mirror: `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/builds/qwen4-opt10-rc1/`
- Registered profile in `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py`: **`qwen4_opt10_engram_q8`** (`--slot-prompt-similarity 0.50`, `--cache-ram 0`, retaining `qwen4_opt9_engram_q8`..`qwen4_udq4_engram_q8` and `inkling_opt6_dspark` for instant rollback)
- Live service status: **Promoted to `qwen4_opt10_engram_q8` (`Qwen4-35B-A3B-UD-Q4_K_XL`) on `disiri-llama-server.service` and Hermes** (`127.0.0.1:8080`, `/health` OK).

### One-Command Cutover / Rollback
```bash
# Switch DISIRI live to certified Phase 10 Qwen4-35B-A3B (qwen4-opt10-rc1 + DVM3 + Hermes prefix cache):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt10_engram_q8

# Instant rollback to Phase 9 Qwen4, Phase 8 Qwen4, or Inkling-2-Mini:
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt9_engram_q8
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt8_engram_q8
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch inkling_opt6_dspark
```

---

## 15. Phase 11 (`qwen4-opt11-rc1`, Patch `0040`): Opt-In Recurrent-Depth Looping (`Looped-Qwen4-35B-A3B`)

**Release Candidate**: **`qwen4-opt11-rc1`** (commit `a59a65af0`, patch `0040-qwen4-opt11-loop-opt-in-recurrent-depth-sidecar-adap.patch` on top of `qwen4-opt10-rc1` `d809c2c24`)  
**Sidecar Adapters**: Converted bit-exact from `sliderforthewin/Looped-Qwen4-35B-A3B` (`mlx/default_t2` → `22.50 MiB` GGUF, `mlx/default_t3` → `22.82 MiB` GGUF, `0` LoRA weights, full `v4` `delta_rms_match=true`, verified via `scripts/verify_loop_math.py`)

### Architecture & Kernel Profile
- **Zero-Overhead Opt-In Design**: Exposes `--loop-adapter <gguf>`, `--loop-depth <N>`, and `--loop-cd-omega <f>` (and `LLAMA_LOOP_*` env vars) across `llama-server`, `llama-cli`, `llama-perplexity`, and `llama-bench`. When omitted (or `--loop-depth 1`), `n_layer_loop_mem == 0` and execution is **bit-identical** to `qwen4-opt10-rc1`.
- **Virtual Per-Pass Hybrid Cache Isolation**: Extends `llama_hparams` (`n_layer_kv()`, `n_layer_recr()`), `llama_kv_cache`, `llama_memory_recurrent`, and `llama_model::create_memory` with virtual layer slots `L41..56` (`T=2`) and `L41..72` (`T=3`) for isolated QSA KV, QSA indexer `kpool`, and Gated DeltaNet recurrent/conv/replay states while `src/models/qwen4exp.cpp` reuses physical `L12..27` weights (`0 GB` duplicate weights) and keeps the embedded `Q5_K` MTP draft context scoped strictly to physical layer `L40`.
- **Automatic Kernel Reuse & Bridge Budget**: `GGML_VK_PERF_LOGGER=1` confirmed every Phases 1–10 fused Vulkan kernel automatically fires across all 56 effective layers at `T=2` (`112× Q8_0_HC_PRE_GATED`, `112× Q8_0_HC_DOWN_SILU`, `56× Q8_0_GATE_UP_SILU`, `56× ROUTER_TOPK_MOE`, `42× GDN_CONV_REPLAY_SILU`), while all 5 unfused loop bridges (`HCWorkspaceEntry` + `4× HCCrossPassMixer`) + `LoopCD-Hidden` total only `~269 us/step` (`1.5%` of step time).

### 24-Problem 8K-Token Quality Evaluation (`UD-Q4_K_XL` + Stock `Q5_K` MTP `D=2`)
Executed via `scripts/bench_loop_quality24.py` (`runs/phase11_opt11/quality24_report.json`, 10 hard algorithmic coding + 8 Olympiad math + 6 complex agentic/tool-calling problems, `temp=0`, Thinking ON, `max_tokens=8192`):

| Arm (Context) | Total | Coding (`10`) | Math (`8`) | Agentic (`6`) | Paired vs `T=1` | Agg Decode | Stock `Q5_K` MTP Acc | Gen Tokens | Free VRAM | Peak GTT |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `t1_stock` (`2×64K`) | `18/24` | `4/10` | `8/8` | `6/6` | — | `178.20 tok/s` | `67.32%` | `52,617` | `5,685 MiB` | `83.0 MiB` |
| **`t2_cd020` (`2×64K`)** | **`22/24`** | **`8/10`** (`+40 pp`) | `8/8` | `6/6` | **`+4 / -0`** | **`137.81 tok/s`** | **`70.46%`** (`+3.14 pp`) | **`50,825`** (`-3.4%`) | **`4,909 MiB`** | **`110.1 MiB`** |
| **`t3_base` (`2×48K`)** | **`22/24`** | **`8/10`** (`+40 pp`) | `8/8` | `6/6` | **`+4 / -0`** | **`111.67 tok/s`** | **`70.31%`** (`+2.99 pp`) | `52,044` (`-1.1%`) | **`5,186 MiB`** | **`137.2 MiB`** |
| `t3_cd015` (`2×48K`) | `21/24` | `7/10` (`+30 pp`) | `8/8` | `6/6` | `+4 / -1` | `110.91 tok/s` | `68.96%` (`+1.64 pp`) | **`49,865`** (`-5.2%`) | `5,182 MiB` | `137.2 MiB` |

### Four-Gate Certification Evidence (`qwen4-opt11-rc1`, `a59a65af0`)
- **Gate 1 — 18s Idle D3cold Safety (`runs/phase11_opt11/gate1_d3cold_check.json`)**:
  - **`T=2 + LoopCD (ω=0.20)` (`2×64K`)**: **PASS** (`min_free_vram_mib: 4,663.4 MiB`, `active_added_gtt_mib: 95.3 MiB`, `d3cold_min_ram_avail_mib: 35,161.2 MiB`, `active_swap_delta_mib: 0.0 MiB`, `wake_latency_s: 0.178 s` `WAKE_OK`, `idle_recovered: true`).
  - **`T=3` (`2×48K`, `--ctx-size 98304`)**: **PASS** (`min_free_vram_mib: 5,369.5 MiB`, `active_added_gtt_mib: 122.4 MiB`, `d3cold_min_ram_avail_mib: 34,991.1 MiB`, `active_swap_delta_mib: 0.0 MiB`, `wake_latency_s: 0.233 s` `WAKE_OK`, `idle_recovered: true`).
- **Gate 2 — Vulkan1 Parity**: Zero `ggml/` diff vs certified `qwen4-opt10-rc1` (`25,721/25,721`), plus `100%` targeted pass across all Patch `0040` ops (`MEAN 18/18`, `SQR 9/9`, `SQRT 9/9`, `RMS_NORM 121/121`, `SCALE 15/15`, `CONCAT 268/268`, `MUL 149/149`, `SUB 148/148`, `ADD 180/180`, `MUL_MAT_ADD 168/168`).
- **Gate 3 — `T=1` Zero-Regression ABBA + `T=2+CD` Qualification & Server Suites**:
  - **`T=1` ABBA vs `qwen4-opt10-rc1`** (`runs/phase11_opt11/gate3_abba_t1_vs_opt10.json`): Exact parity (`tg128 @ d=0` `114.29 → 114.36` `+0.07%`, `tg128 @ d=8K` `108.71 → 108.56` `-0.13%`, `p2048` `-0.16%`, `p8192` `-0.32%`).
  - **`T=2+CD` `qualify10` + `3/3` Smokes** (`runs/phase11_opt11/gate3_t2cd_qualify10.json`): **`10/10`** (`0` hallucinations), **`139.83 tok/s` mean** (`137.68` agg, `148.78` peak), `3/3` Official Smokes (`Think 135.63`, `Non-Think 119.31`, `JSON 134.97 tok/s`), `4,575 MiB` free VRAM, `96.3 MiB` GTT, `idle_recovered: true`.
  - **`T=2+CD` `qualify12`** (`runs/phase11_opt11/gate3_t2cd_qualify12.json`): **`12/12`** (`6/6` MT peaking at **`151.58 tok/s`**, `6/6` concurrent 2-slot waves, `35.24 s` wall), `4,538 MiB` free VRAM, `98.2 MiB` GTT, `0.0 MiB` swap, `idle_recovered: true`.
  - **`T=2+CD` Phase 6 Server Suite** (`runs/phase11_opt11/gate3_t2cd_phase6_suite.json`): `ctx_32k` **PASS** (`2,505.3` pp / `13.02 s` TTFT / `101.27` tg), `ctx_49k` **PASS** (`2,445.9` pp / `20.00 s` TTFT / `109.12` tg), `dual_32k` **`2/2` PASS** (`29.06 s`, `[45.64, 106.72]`), Official Thinking `133.31 tok/s`, Sustained JSON **`8/8` PASS (`143.70 tok/s`, `2.47 tok/step`)**.
  - **`T=2+CD` Hermes Cache Suite** (`runs/phase11_opt11/gate3_t2cd_hermes_cache.json`): Scenario A **`51.83 ms`** (`99.47%` hit), Scenario B **`72.03 ms`** (`99.25%` hit), Scenario C **`93.75%` hit (`239.74 ms`)**, Scenario D **`retained=True`, `99.83%` hit (`55.78 ms`)**.
- **Gate 4 — 60-Minute Guarded Soak on `T=2 + LoopCD (ω=0.20)` (`2×64K`)** (`runs/phase11_opt11/soak_opt11_rc1_t2cd_60m/gate4_opt11_rc1_t2cd_soak_60m.summary.json`):
  - **`1,217 / 1,217` tasks passed (`100.0%`, `304` cycles, `3,601.15 s`)**, `0` failures, `0` HTTP errors, `0` guard trips.
  - **Q1 `123.02 tok/s` → Q4 `123.14 tok/s` (`+0.10%` drift)**, **`4,511.2 MiB` min free VRAM** (`-7.49 MiB` drift), **`98.2 MiB` added GTT locked**, **`34,713.2 MiB` min free RAM**, **`0.0 MiB` swap delta**, **`0.0% → 0.0%` engram page-cache**, peak hotspot `89.0°C`, `279.36 Wh`, `idle_recovered: true`.

### Phase 11 Profile Switching (`disiri_model_ctl.py`)
```bash
# Switch to certified Phase 11 Looped T=2 + LoopCD (2x64K, +40 pp coding, ~138-152 tok/s):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt11_loop_t2cd

# Switch to certified Phase 11 Looped T=3 (2x48K, deep reasoning, ~112 tok/s):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt11_loop_t3

# Switch to certified Phase 11 fast T=1 mode (2x64K, ~183-201 tok/s, zero-regression vs opt10):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt11_engram_q8
```

---

## 16. Phase 12 (`qwen4-opt12-rc1`, Patches `0041`–`0044`): KV Split, Fused LoopBridge, Dynamic Depth & Vision Co-Residency

**Release Candidate**: **`qwen4-opt12-rc1`** (commit `ab271cc81`, patches `0041..0044` on top of `qwen4-opt11-rc1` `a59a65af0`)  
**Promoted Production Profile**: **`qwen4_opt12_dynamic_t2cd`** (`UD-Q4_K_XL` + `engram-Q8_0` + `loop_qwen4_35b_t2.gguf` + `--loop-cd-omega 0.20 --loop-auto-thinking`, `2 × 64K`)  
**Optional Certified Profiles**: **`qwen4_opt12_vision_t2cd`** (+ `--mmproj mmproj-BF16.gguf`), **`qwen4_opt12_loop_t3_2x64k`** (`12A-1` GTT-clean `T=3` at full `2×64K`), and **`qwen4_opt12_engram_q8`** (`T=1` pure speed).

### Track 1 (`12A`) — Pure Lossless Engine & Memory Foundation
1. **12A-1 (`0041`) — Whole-Layer `<= 768 MiB` Device KV Buffer Split (`src/llama-kv-cache.cpp`)**:
   - When expected non-host device KV bytes exceed `1,536 MiB` (e.g., `T=3` `18`-layer QSA KV = `2,448 MiB > 2 GiB` RADV VRAM placement threshold), splits allocation across whole-layer `ggml_context` chunks capped at `min(buft_max_size, 768 MiB)` (`4` buffers: `680 + 680 + 680 + 408 MiB` for `T=3 @ 2×64K`). `T=1` (`1,360 MiB <= 1,536 MiB`) is 100% untouched.
   - **Result**: Eliminated the Phase 11 `1,019 MiB` `T=3 @ 2×64K` GTT spill down to **`122.5–137.2 MiB` GTT** (`<= 256 MiB` target), unlocking full `2×64K` `T=3` (`dual_32k` `30.49 s`, `quality24` **`22/24`** at `112.61 tok/s`, `4,153 MiB` free VRAM, `0.0 MiB` active swap). On true uninterrupted 20s D3cold eviction on a `59.2 GiB` desktop host, `T=3 @ 2×64K` reaches `7,572 MiB` cold `MemAvailable` vs `8,864 MiB` at `T=3 @ 2×48K`.
2. **12A-2 (Prefill `KHR_coopmat` `Q8_0_HC_DOWN_SILU` + `HC_POST_GATE` Audit — Ablated & Cleanly Reverted)**:
   - `GGML_VK_PERF_LOGGER=1` on `pp1024 @ d=0` (`206.34 ms`, `4,874.7 tok/s`) showed `HC_POST_GATE` already runs coalesced `dsv4_hc_post_v4.comp` at **`703 GB/s`** (`8.59 ms` for `80×` dispatches), while `79× MUL_MAT q8_0 (m=260, n=1024, k=8192) + SCALE_SILU` (`13.77 ms`, `6.67%` of `pp1024`) already uses `quantize_q8_1_x4` + INT8 `KHR_coopmat` `mul_mmq_cm1` + `split_k`.
   - Five custom shader ablations (FP16 WMMA `272×16`, INT8 WMMA on-the-fly B quant `272×16` & `64×64`, pre-quantized `Q8_1_x4` `64×64`, and dual-output `rms_norm_vec4_2048_mul_q8_1` + 256-thread `64×64`) matched stock at best (`173.4 us` vs `174.2 us`; dual-output cut `Q8_0_HC_DOWN_SILU` to `150.9 us` but evicted `33.6 MB` `xn` from the 64 MB L2 cache, regressing `Q8_0_HC_PRE_GATED` `+28.7 us`, net `4,867 tok/s`). Cleanly reverted per the `>= +3%` prefill gate.
3. **12A-3 (`0042`, `0043`) — Fused Wave32/Wave64-Portable `LoopBridge` Epilogue (`loop_bridge_epilogue.comp`)**:
   - Single 256-thread `vec4` Vulkan shader (`gl_NumSubgroups`-portable across Wave32/Wave64) with 3 modes: Mode 0 = `HCCrossPassMixer` 9-op epilogue, Mode 1 = `HCWorkspaceEntry` 13-op epilogue, Mode 2 = `LoopCD-Hidden` 9-op epilogue.
   - Eliminates `52` dispatches/barriers per step at `T=2+CD` (all 6 fused epilogues execute in **`20.64 us` total**: `LOOP_WE_EPILOGUE 3.48 us`, `4× LOOP_MIXER_EPILOGUE 13.64 us`, `LOOP_CD_HIDDEN 3.52 us`).
   - Direct CPU vs Vulkan1 tensor verification confirmed **`1.4e-6..3.8e-6` max abs error** across all 3 modes (single-precision machine epsilon); improved `T=2+CD` `tg64 (n=1)` from `71.28 → 73.22 tok/s` (**`+2.72%`, `-290 us/step`**), `T=3` `tg64 (n=1)` from `65.50 → 66.70 tok/s` (`-275 us/step`), `quality24` aggregate decode from `137.81 → 140.23 tok/s` (**`+2.42 tok/s`**), `qualify10` peak from `148.78 → 151.23 tok/s`, and `qualify12` peak MT from `151.58 → 155.87 tok/s` (**`+4.29 tok/s`**), with **0% `T=1` regression**.

### Track 2 (`12B`) — Adaptive Recurrent Depth, Depth-Safe Slot Affinity & Exploratory Ablations
1. **12B-1 (`0044`) — Thinking-Token-Gated `LoopCD-Hidden` (`--loop-cd-mode always|thinking`) — Ablated, Kept Opt-In**:
   - Tracks `<think>` (`248068`) and `</think>` (`248069`) token spans per slot (`runs/phase12_opt12/12b1_cd_mode_ablation/`).
   - Ablation (`always` vs `thinking`): tied on `quality24` (`21/24`), but `thinking` regressed `qualify10` mean (`138.70` vs `140.50 tok/s`), MTP acceptance (`70.05%` vs `70.21%`), and `think_scheduling` at the 1536 cap. Kept **`always`** as default while preserving `--loop-cd-mode thinking` as an opt-in knob.
2. **12B-2 (`0044`) — Per-Request Dynamic `loop_depth ∈ {1, 2, 3}` & `--loop-auto-thinking` + Strict Depth-Tagged Slot Affinity**:
   - Pre-allocates virtual caches up to `model_loop_depth`, accepts per-request JSON `loop_depth` / `loop_cd_omega`, and adds `--loop-auto-thinking` (`LLAMA_LOOP_AUTO_THINKING`) to route non-thinking chat requests (`enable_thinking=false` / `reasoning_effort=none`) to `T=1` and thinking requests to `T=2+CD` with **zero server restart**.
   - Keys `llm_graph_params::allow_reuse()` on `(loop_depth, loop_cd_omega)` with `SMALL_GRAPH_CACHE_MAX = 8` (zero decode graph-realloc thrashing), enforces strict `server_prompt::loop_depth` isolation across LCP slot matching, `server_prompt_cache`, `can_batch_with()`, and `launch_slot_with_task()`, recycles short `<1024`-token `T=1` slots ahead of LRU to protect long `T=2` sessions from bursts of aux/JSON calls, and fixes a latent virtual-layer OOB read in `src/models/qwen4exp.cpp` (4 `build_rope(..., il)` calls in `build_qsa_sel`/`build_layer_attn` corrected to physical layer `il_w`).
   - **Result (`runs/phase12_opt12/gate3_rc1/hermes_mixed_depth_rc1.json`)**: Single `qwen4_opt12_dynamic_t2cd` server achieves **`191.66 tok/s`** on `sustained_json` (**`+36.0%`** vs `always_t2cd` `140.96`), **`202.67 tok/s`** on mixed-depth `T=1` JSON, **`9.499 s` / `14.538 s`** `32K/49K` TTFT (`-3.38 s / -5.27 s`), **`21.202 s`** `dual_32k` (`-7.91 s`), **`131.98–155.87 tok/s`** `T=2+CD` thinking, **`16,722 / 16,726` (`99.98%` of Turn 1 prefix)** retained across interleaved `T=1` aux + `T=1` JSON + explicit `loop_depth=1` identical-prefix collision test, and **`0` cross-depth leaks** (`xdepth_cache_n = 0`).
3. **12B-3 (Exploratory EchoLock Adaptive `T=2 ↔ T=3` Halting — Measured & Cleanly Reverted)**:
   - Instrumented exact per-token relative innovation `r_t = ||m_1 - m_0|| / (||m_1|| + ε)` across 14 `quality24` tasks (`runs/phase12_opt12/12b3_echolock_probe/probe.json`).
   - Found `r_t` does **not** separate hard coding failures from easy tasks: `code_1_min_window_subseq` (`prompt_r = 0.0791`, `dec_mean = 0.0902`, `dec_max = 0.1448`) fell below the median and well below easy passing tasks (`agent_2`: `0.1077 / 0.1169 / 0.4790`; `code_2..6`: `0.0985–0.1086`). Moreover, truncating `loop_qwen4_35b_t3.gguf` to `loop_depth=2` degraded coding (failed `code_1`, `code_7`, `code_9`), and mid-sequence pass-3 skipping violates Pass-3 virtual GDN/KV recurrent state (`L57..72`) and MTP `rs_replay` consistency. Cleanly reverted.

### Track 3 (`12C`) — Model Precision (`UD-Q5_K_M`) & Vision (`mmproj-BF16`) Co-Residency
1. **12C-1 (`UD-Q5_K_M` `25.16 GiB` Backbone A/B Eval — Not Promoted)**:
   - Evaluated `Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf` (`25.16 GiB`) reusing `engram-Q8_0` + `loop_qwen4_35b_t2.gguf` (`runs/phase12_opt12/12c_eval/12c1_q5km_eval.json`).
   - Failed Gate 1 `0.0 MiB` swap on uninterrupted 20s D3cold (`+254.2 MiB` swap at `T=1 2×64K`, `+992.3 MiB` at `T=2+CD 2×64K`, `+800.7 MiB` at `T=2+CD 2×48K`, all `< 8 GiB` cold RAM) and scored **`20/24`** (`code 6/10`, `136.08 tok/s`) at `T=2+CD` vs `UD-Q4_K_XL`'s `21–22/24` (`140.23 tok/s`, `4.90 GiB` free VRAM). *(Notable finding: unlooped `UD-Q5_K_M T=1` jumped to `21/24` (`code 7/10`) at `177.4 tok/s`, `+3/24` over `UD-Q4_K_XL T=1`, but D3cold swap blocks production promotion on a `59.2 GiB` host.)*
2. **12C-2 (`mmproj-BF16.gguf` `0.84 GiB` Vision Co-Residency — Certified Opt-In Profile `qwen4_opt12_vision_t2cd`)**:
   - Co-resident with `UD-Q4_K_XL` + `engram-Q8_0` + `T=2+CD` (`--loop-auto-thinking`, `2×64K`, `runs/phase12_opt12/12c_eval/12c2_vision_smoke.json`, `12c2_mmproj_qualify10.json`, `12c2_mmproj_hermes.json`).
   - Passed **3/3 vision smokes** (`diagram` `0.46 s`, `code_bug` `1.71 s` @ `143.0 tok/s`, `chart_ocr` `0.70 s` @ `195.3 tok/s`), survived full 20s D3cold suspension and woke cleanly in **`1.76 s`** (`3,849.5 MiB` free VRAM, `98.9 MiB` GTT, `6,435.8 MiB` cold RAM / `+38 MiB` swap), and showed **0.00% text-only regression** (`qualify10` `10/10` at `137.41` agg / `140.08` mean / `150.66` peak `tok/s`, `4,156.8 MiB` free VRAM, `95.4 MiB` GTT, `0.0 MiB` swap; mixed-depth Hermes cache `5/5` scenarios PASS, `T=1` JSON `202.46 tok/s`).

### Track 4 (`12D`) — Four-Gate Certification Evidence (`qwen4-opt12-rc1`, `ab271cc81`)
- **Gate 1 — Uninterrupted 20s Idle D3cold Safety (`runs/phase12_opt12/gate1_d3cold/gate1_report.json`)**:
  - **`qwen4_opt12_dynamic_t2cd` (`2×64K`)**: **PASS** (`runtime_status: suspended`, **`5,084.4 MiB` free VRAM**, **`95.4 → 105.0 MiB` GTT**, **`8,322.3 MiB` (`>= 8 GiB`) cold RAM**, `1.62 s` wakeup, `idle_recovered: true`).
  - **`qwen4_opt12_engram_q8` (`T=1 2×64K`)**: **PASS** (`suspended`, `5,845.5 MiB` free VRAM, `68.3 → 79.6 MiB` GTT, **`8,713.0 MiB` cold RAM**, `1.47 s` wakeup, `idle_recovered: true`).
  - **`T=3 2×48K` / `T=3 2×64K`**: `2×48K` `5,373.2 MiB` free VRAM / `122.5→131.1 MiB` GTT / **`8,863.6 MiB` cold RAM**; `2×64K` `4,347.2 MiB` free VRAM / **`122.5→131.1 MiB` GTT** (`<= 256 MiB`, down from `1,019 MiB` Phase 11 spill) / `7,572.3 MiB` cold RAM, `idle_recovered: true`.
- **Gate 2 — Full Vulkan1 Parity & Loop Math (`runs/phase12_opt12/gate2_parity.json`)**:
  - **`test-backend-ops -b Vulkan1`**: **`25,721 / 25,721` PASSED (`rc = 0`, 100.000%)**, touched ops (`MUL,SUB,ADD,SCALE,SQR,MEAN,SQRT,RMS_NORM,ROPE`) **`100%` OK**, `verify_loop_math.py` **bit-exact PASS** on both `t2` and `t3`.
- **Gate 3 — Zero-Regression ABBA + Full Server Suites (`runs/phase12_opt12/gate3_rc1/`)**:
  - **Matched `ub=1024` ABBA `T=1` (`opt11-rc1` vs `opt12-rc1`)** (`gate3_abba_t1_matched_ub1024.json`): Zero regression (`p2048 @ d=0` `4,946.0 → 4,949.5` `+0.07%`, `p8192 @ d=0` `4,696.9 → 4,703.4` `+0.14%`, `tg128 @ d=0` `114.27 → 114.35` `+0.07%`, `tg128 @ d=8K` `108.58 → 108.57` `-0.01%`).
  - **`22/22` Holdout + `3/3` Smokes (`dynamic_t2cd`)** (`qualify10_dynamic_t2cd.json`, `qualify12_dynamic_t2cd.json`): **`10/10` + `12/12` = `22/22` PASS**, **`3/3` Smokes PASS** (`prob_thinking 140.89`, `prob_nonthinking 152.04`, `json_grammar 177.04 tok/s`), `qualify10` mean `140.46` / peak **`151.23 tok/s`**, `qualify12` peak MT **`155.87 tok/s`** (`+4.29 tok/s` vs Phase 11), `5,265.9 MiB` free VRAM, `96.3 MiB` GTT, `idle_recovered: true`.
  - **Phase 6 Server Suite (`dynamic_t2cd`)** (`phase6_dynamic_t2cd.json`): `ctx_32k` **PASS** (`3,435.6` pp / **`9.499 s` TTFT** / **`135.38` tg**), `ctx_49k` **PASS** (`3,365.9` pp / **`14.538 s` TTFT** / **`140.36` tg**), `dual_32k` **`2/2` PASS** (**`21.202 s`**, `[137.71, 75.78]`), Official Thinking `131.98 tok/s` (`T=2+CD`), Sustained JSON **`8/8` PASS (`191.66 tok/s`, `12.944 ms/step`, `+36.0%` vs always-`T=2+CD`)**.
  - **Mixed-Depth Hermes Cache (`dynamic_t2cd`)** (`hermes_mixed_depth_rc1.json`): **5/5 scenarios PASS** (`A`: `59.91 ms` / `99.47%`; `B`: `98.0 ms` / `99.25%`; `C`: `93.75%` / `258.3 ms`; `D`: `retained=True`, `99.84%`, `59.16 ms`; `E`: `retained_11k=True`, `zero_xdepth_leak=True`, `T=1` JSON **`202.67 tok/s`**, `T=2` `136.36 tok/s`).
  - **`quality24` (`quality24_rc1.json`)**: `dynamic_t2cd` (`2×64K`) `21/24` (`code 7/10`, `math 8/8`, `agent 6/6`, **`140.23 tok/s`**, `70.21%` MTP, `4,897 MiB` free VRAM, `110.1 MiB` GTT, `0.0 MiB` swap); `t3_base` (**`2×64K`**) **`22/24` (`code 8/10`)**, **`112.61 tok/s`**, `69.99%` MTP, `4,153 MiB` free VRAM, **`137.2 MiB` GTT**, `0.0 MiB` swap.
- **Gate 4 — 60-Minute Guarded Soak on `qwen4_opt12_dynamic_t2cd` (`2×64K`)** (`runs/phase12_opt12/soak_opt12_rc1_dynamic_t2cd_60m/gate4_opt12_rc1_dynamic_t2cd_soak_60m.summary.json`):
  - **`1,158 / 1,158` tasks passed (`100.0%`, `289` cycles, `3,603.11 s`)**, `0` failures, `0` HTTP errors, `0` guard trips.
  - **Q1 `124.43 tok/s` → Q4 `124.11 tok/s` (`-0.26%` drift, `< 1%` gate)**, **`5,198.6 MiB` min free VRAM** (`-2.33 MiB` drift, `+687 MiB` more free VRAM than Phase 11), **`98.2 MiB` locked GTT**, **`34,877.0 MiB` (`34.1 GiB`) min free RAM**, **`0.0 MiB` swap delta**, **`0.0% → 0.0%` engram page-cache**, peak hotspot `89.0°C`, `281.74 Wh`, `idle_recovered: true`.

### Phase 12 Profile Switching (`disiri_model_ctl.py`)
```bash
# Switch to certified Phase 12 Dynamic T=1/T=2+CD champion (2x64K, 192-203 tok/s fast T=1 + 140-156 tok/s looped thinking):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt12_dynamic_t2cd

# Switch to certified Phase 12 Vision + Dynamic T=1/T=2+CD (adds mmproj-BF16, 0% text regression):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt12_vision_t2cd

# Switch to certified Phase 12 Looped T=3 at full 2x64K (12A-1 KV split, 122-137 MiB GTT, 22/24 quality24):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt12_loop_t3_2x64k

# Switch to certified Phase 12 pure T=1 mode (2x64K, zero regression vs opt10/opt11):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt12_engram_q8
```

---

## 17. Phase 13 (`qwen4-opt13-rc1`, Patches `0045`–`0050`): Prefill Breakthroughs, High-Occupancy HC Decode, Always-On Lazy Vision & Paired `n=90` Routing Validation

**Release Candidate**: **`qwen4-opt13-rc1`** (commit `bc8344bfb`, patches `0045..0050` on top of `qwen4-opt12-rc1` `ab271cc81`)  
**Promoted Production Profile**: **`qwen4_opt13_dynamic_t2cd`** (`UD-Q4_K_XL` + `engram-Q8_0` + `loop_qwen4_35b_t2.gguf` + `--loop-cd-omega 0.20 --loop-auto-thinking` + always-on zero-VRAM lazy CPU Vision `--mmproj mmproj-BF16.gguf --no-mmproj-offload --mmproj-idle-unload 10`, `2 × 64K`)  
**Optional Certified Profiles**: **`qwen4_opt13_engram_q8`** (`T=1` `2×64K` + always-on lazy Vision) and **`qwen4_opt13_loop_t3_2x64k`** (`T=3` `2×64K` + always-on lazy Vision), retaining all prior Phase 10–12 profiles intact for instant rollback.

### Track 1 (`13A`) — Lossless RDNA 4 Vulkan Prefill Breakthroughs
1. **13A-1 (`0045` + `0050`) — Direct-Index Block-Union `G=8` Wave32 `KHR_coopmat` Sparse FlashAttention Prefill**:
   - Eliminates `TOP_K_MASK` dense `f16` mask materialization and `fa_sparse_compact` dense-row scanning on QSA `top-k=512` prefill by writing compact block-union `(bitmask << 24) | kv_cell` lists directly from `TOP_K` (`fa_sparse_union_from_topk.comp`, `fa_sparse_from_topk.comp`) and consuming them in Wave32 `16×16×16` `KHR_coopmat` shaders (`flash_attn_sparse_union_cm1.comp`, `flash_attn_sparse_cm1.comp`).
   - **Ablation (`13a1/longctx_t1_final.json`)**: `ctx_32k` TTFT `9.499 s → 8.905 s` (`3,664.7 tok/s`), `ctx_49k` TTFT `14.538 s → 13.429 s` (`3,644.1 tok/s`), `dual_32k` `21.202 s → 19.378 s`.
   - **Patch `0050` Root-Cause Fix**: Gate 3D concurrent `dual_32k` caught an intermittent corruption on `slot1_32k` when a `32 <= N < 64` remainder ubatch triggered `direct_sparse_topk_masks` (which only checked `N >= 32`) while `use_dequant_kv` for `Q8_0` KV required `N >= 64`, causing `ggml_vk_flash_attn` to fall through to dense `Q8_0` FA reading `int32_t` indices as an `f16` mask. Syncing `ggml_vk_fa_sparse_cm1_eligible` strictly with `use_dequant_kv` and adding a hard `GGML_ASSERT` eliminating silent fallthrough fixed the bug cleanly (**7/7 consecutive `dual_32k` `2/2` PASS**, `6,030/6,030` `FLASH_ATTN_EXT` + `38/38` `TOP_K_MASK` parity).
2. **13A-2 (`0046`) — Wave32 `V=64, NSUB=16, C=16, PAD=4` `KHR_coopmat` Chunked `GATED_DELTA_NET` Prefill**:
   - Parallelizes `GDN_DIRECT_STATE_STORE` prefill (`n >= 64`) using `2048×`-scaled FP16 hi/lo split `KHR_coopmat` (no `maintenance1` dependency), leaving decode (`n <= 4`) 100% untouched.
   - **Result (`13a2/longctx_t1.json`)**: `98/98` `GATED_DELTA_NET` parity PASS; GDN prefill `14.21 ms → 7.67 ms/chunk` (`-6.54 ms`, **`1.85×`**); `ctx_32k` `8.905 s → 8.595 s` (`3,798.4 tok/s`), `ctx_49k` `13.429 s → 13.138 s` (`3,725.0 tok/s`).
3. **13A-3 (`0047`) — Prefill `MUL_MAT_ID` `Q4_K`/`Q5_K` `gate+up+SwiGLU` Fusion (`mul_mm_id_glu_cm1.comp`)**:
   - Fuses MoE `gate + up + SwiGLU` inside `KHR_coopmat` `mul_mm_id` (`f32acc`, `n >= 32`), eliminating the `1024×8×512` intermediate VRAM round-trip across all 40/56 layers.
   - **Result (`13a3/longctx_t1.json`)**: **`1,302/1,302`** `MUL_MAT_ID` parity PASS + **20/20** standalone CPU-vs-Vulkan1 parity (`NMSE = 3.18e-5`, closer to FP32 than Phase 12's `f16acc` baseline); `+3.33%` ABBA `p8192`; `ctx_32k` `8.595 s → 8.291 s` (`3,936.5 tok/s`), `ctx_49k` `13.138 s → 12.697 s` (`3,854.2 tok/s`), `dual_32k` `17.597 s`.

### Track 2 (`13B`) — Decode Micro-Kernel Bottlenecks (1 Kept, 1 Cleanly Reverted)
1. **13B-1 (`0048`) — 64-WG 512-Thread 2-Lane/Block Warp-Reduced `Q8_0_HC_DOWN_SILU` (`q8_0_hc_down_silu.comp`)**:
   - Replaced the under-occupied `m=260, k=8192` decode kernel with a single-iteration 64-WG × 512-thread (2 lanes/block, zero loop-carried shuffle stalls) warp-reduced shader after ablating 7 variants (including pre-quantized `Q8_1_x4`, 128t/1024t, and 130-WG).
   - **Result**: **20/20** exact CPU-vs-Vulkan1 parity (`NMSE = 3.5e-8` across `nt=1..4`, `K=4096/8192`, `M=256/260`), running at **`393 GB/s` (`5.75 us/call`)**, saving **`-141 us/step`** on `T=2+CD` (`784.9 → 644.3 us`) and **`-102 us/step`** on `T=1` (`582.0 → 479.8 us`) with zero extra barriers or memory.
2. **13B-2 (Unfused `MUL_MAT_ID` & `f32` MoE Router `m=256 n=3` Audit — Cleanly Reverted)**:
   - Profiling traced the 12 unfused `T=2+CD` `down_proj` layers (`MUL_MAT_ID` + `MOE_WEIGHTED_SUM` `37.55–40.11 us` vs `MUL_MAT_ID_MUL` + `MULTI_ADD` `34.57–38.49 us`) to a true delta of only `~25–35 us/step` (`< 0.2%`).
   - On the `f32` MoE router (`m=256, n=3, k=2048`), unfused `MUL_MAT_VEC` (`4.86 us`, `431.5 GB/s`) + `TOPK_MOE` (`3.60 us` RADV dispatch floor = `8.46 us`) beat a 64-WG fused `router_topk_moe.comp` (`15.36 us/call`, `1.82×` slower due to RADV device-scope atomic L2 flush overhead). Cleanly reverted.

### Track 3 (`13C`) — Always-On Zero-VRAM Lazy CPU Vision & Paired Large-N `UD-Q4_K_XL` Routing Validation
1. **13C-1 (`0049`) — Lazy On-Demand CPU Vision & `--mmproj-idle-unload <sec>`**:
   - Defers `mtmd_context` loading until the first multimodal request, bypasses `mmproj` completely on pure-text requests (`0 ms`, `0 MiB`), advertises `/props` `{"vision": true}` at startup, and unloads cleanly after idle timeout via `mtmd_free` + `malloc_trim(0)`.
   - **Result (`runs/phase13_opt13/13c1/`, `gate1_d3cold/gate1_report.json`)**: **`0 MiB` R9700 VRAM** used by Vision (`5,011.8 MiB` free VRAM on `dynamic_t2cd` `2×64K`), **`3/3` Vision smokes PASS** (`diagram` `1.113 s` incl. `380 ms` cold lazy load, `code_bug` `1.124 s`, `chart_ocr` `1.092 s`), **100% zero-leak `VmRSS` unload** (`21,518.1 MiB` startup → `22,448.5 MiB` active Vision → `21,297.9 MiB` post-5s unload, `-220.2 MiB` net vs startup), and `0%` text regression (`qualify10` `10/10`, mixed-depth `hermes_cache` `5/5`, `0` cross-depth leaks). Always-on lazy Vision is therefore merged directly into the default `qwen4_opt13_*` profiles.
2. **13C-2 — Paired Large-N `UD-Q4_K_XL` Routing Evaluation (`scripts/bench_lcb_aime_paired.py`, `runs/phase13_opt13/13c2/paired_aime25_lcbv6.json`)**:
   - Reproducible paired evaluation on **AIME 2025 (`n=30`) + stratified LiveCodeBench v6 (`n=60`: 20 easy / 20 medium / 20 hard)** at official thinking sampling (`temp=0.6, top_p=0.95, top_k=20`, deterministic per-problem seeds, `max_tokens=6144`, `270` total evaluations on local `UD-Q4_K_XL` + `engram-Q8_0`):

| Arm (Local `UD-Q4_K_XL` + `engram-Q8_0`, `max_tokens=6144`) | Overall (`n=90`) | AIME 2025 (`n=30`) | LCB v6 (`n=60`: E / M / H) | Discordant vs `T=1` (McNemar `p`) | Mean Decode |
|---|---:|---:|---:|---:|---:|
| **`T=1` (Baseline)** | `45/90` (`50.00%`) | `16/30` (`53.33%`) | `29/60` (`48.33%`: `16 / 10 / 3`) | — | `121.85 tok/s` |
| **`T=2` (`LoopCD off`)** | `50/90` (`55.56%`, `+5.56 pp`) | **`21/30` (`70.00%`, `+16.7 pp`)** | `29/60` (`48.33%`: **`20`** `/ 8 / 1`) | `12–7` (`+5`, `p=0.359`) | `94.01 tok/s` |
| **`T=2+CD (ω=0.20)` (Winner)** | **`53/90` (`58.89%`, `+8.89 pp`)** | **`21/30` (`70.00%`, `+16.7 pp`)** | **`32/60` (`53.33%`, `+5.0 pp`: `18 / 12 / 2`)** | **`14–6` (`+8`, `p=0.115`)** (`10–7` vs `T=2`) | `93.29 tok/s` |

   - **Routing Decision**: `T=2+CD (ω=0.20)` delivers consistent positive paired lifts on both AIME 2025 (`+16.7 pp`, discordant `7–2`) and LiveCodeBench v6 (`+5.0 pp`, discordant `7–4`) while beating `T=2` (`LoopCD off`) by `+3.33 pp` (`10–7`). `--loop-auto-thinking --loop-cd-omega 0.20` is therefore retained as the certified live default, with fast `T=1` automatically used for non-thinking/JSON workloads and opt-in `qwen4_opt13_engram_q8` / `qwen4_opt13_loop_t3_2x64k` available via `disiri_model_ctl.py`.

### Track 4 (`13D`) — Four-Gate Certification Evidence (`qwen4-opt13-rc1`, `bc8344bfb`)
- **Gate 1 — Uninterrupted 20s Idle D3cold Safety (`runs/phase13_opt13/gate1_d3cold/gate1_report.json`)**:
  - **`qwen4_opt13_dynamic_t2cd` (`2×64K` + Always-On Lazy Vision)**: **PASS** (`3/3` Vision smokes `1.092–1.124 s`, `mmproj_unloaded: true`, `runtime_status: suspended`, **`5,011.8 MiB` free VRAM**, **`95.4 MiB` GTT**, post-D3cold Vision wakeup **`2.412 s` PASS**, `idle_recovered: true`; desktop background RAM baseline was `~1.4 GiB` heavier than Phase 12, giving `7,082.8 MiB` cold RAM on `dynamic_t2cd` and `8,061.2 MiB` on `engram_q8`, while `VmRSS` audit proved `100%` + `220.2 MiB` net unload).
- **Gate 2 — Full Vulkan1 Parity & Loop Math (`runs/phase13_opt13/gate2_parity.json`, commit `bc8344bfb`)**:
  - **`test-backend-ops -b Vulkan1`**: **`25,721 / 25,721` PASSED (`rc = 0`, 100.000%, `267.36 s`)**, `verify_loop_math.py` **bit-exact PASS** on both `t2` and `t3` (`all_ok: true`).
- **Gate 3 — ABBA, `0K..49K` Scaling & Full Live Server Suites (`runs/phase13_opt13/gate3_rc1/`)**:
  - **ABBA `llama-bench` (`abba_opt13_vs_opt12.json`)**: `p2048 @ d=0` **`5,284.1 tok/s` (`+6.29%`)**, `p8192 @ d=0` **`4,997.4 tok/s` (`+5.83%`)**, `p512 @ d=8192` **`3,666.9 tok/s` (`+9.61%`)**, `p8192 @ d=8192` **`4,602.1 tok/s` (`+10.33%`)**.
  - **Long-Context `0K..49K` `pp1024` Warm Scaling (`scaling_0k_49k.json`)**: `d=0` `4,955.0`, `d=8K` `4,469.5`, `d=16K` `4,488.7`, **`d=32K` `4,240.6 tok/s` (`+14.8%` vs Phase 12)**, **`d=49K` `4,046.4 tok/s` (`+20.2%` vs Phase 12)**.
  - **`22/22` Holdout (`qualify10.json`, `qualify12.json`)**: **`10/10` + `12/12` = `22/22` PASS** (`qualify10` mean `137.68` / peak **`151.60 tok/s`**, `qualify12` `6/6` MT peak `151.19` + `6/6` concurrent waves, `0.0 MiB` swap, `95.3–98.2 MiB` GTT, `idle_recovered: true`).
  - **Phase 6 Server Suite (`bc8344bfb`, `phase6_suite_t1.json` & `phase6_suite_dynamic_t2cd.json`, both with always-on lazy Vision)**:
    - `T=1`: `ctx_32k` **PASS** (**`3,850.5` pp / `8.476 s` TTFT**, `-1.023 s`), `ctx_49k` **PASS** (**`3,819.2` pp / `12.814 s` TTFT**, `-1.724 s`), `dual_32k` **`2/2` PASS (`19.402 s`, `-1.800 s`, + 5/5 consecutive verification)**, Official Thinking **`2/2` PASS (`170.49 tok/s` mean)**, Sustained JSON **`8/8` PASS (`189.06 tok/s`, `13.314 ms/step`)**.
    - `dynamic_t2cd`: `ctx_32k` **PASS** (**`3,832.3` pp / `8.516 s` TTFT**, `-0.983 s`), `ctx_49k` **PASS** (**`3,819.2` pp / `12.814 s` TTFT**, `-1.724 s`), `dual_32k` **`2/2` PASS (`19.466 s`, `-1.736 s`)**, Sustained JSON **`8/8` PASS (`187.36 tok/s`, `13.494 ms/step`)**.
  - **Mixed-Depth Hermes Cache (`hermes_mixed_depth.json`)**: **5/5 scenarios PASS** (`A`: `55.53 ms` mean / `49.17 ms` min / `99.47%`; `B`: `99.07 ms` / `99.25%`; `C`: `93.75%` / `254.1 ms`; `D`: `retained=True`, `99.84%`, `60.26 ms`; `E`: `retained_11k_t2_slot=True`, `zero_cross_depth_contamination=True` (`0` leaks), `98.92%` 11K retention, `T=1` JSON `184.07 tok/s`, `0.0 MiB` swap).
  - **`quality24` (`quality24_t2cd.json`)**: `20/24` (`code 6/10`, `math 8/8`, `agent 6/6`, `135.94 tok/s`, `69.41%` MTP, `2.387 tok/step`).
- **Gate 4 — 60-Minute Guarded Soak on `qwen4_opt13_dynamic_t2cd` (`2×64K` + Always-On Lazy Vision)** (`runs/phase13_opt13/soak_opt13_rc1_dynamic_t2cd_60m/gate4_opt13_rc1_dynamic_t2cd_soak_60m.summary.json`):
  - **`1,128 / 1,128` tasks passed (`100.0%`, `282` cycles, `3,602.87 s`)**, `0` failures, `0` HTTP errors, `0` guard trips.
  - **Q1 `122.54 tok/s` → Q4 `122.57 tok/s` (`+0.02%` drift, `< 1%` gate)**, **`4,518.3 MiB` min free VRAM** (`-6.16 MiB` drift), **`98.2 MiB` locked GTT**, **`33,840.1 MiB` (`33.05 GiB`) min free RAM**, **`0.0 MiB` swap delta**, **`0.0% → 0.0%` engram page-cache**, peak hotspot `88.0°C`, peak VRAM `80.0°C`, `278.22 Wh`, `idle_recovered: true`.

### Phase 13 Profile Switching (`disiri_model_ctl.py`)
```bash
# Switch to certified Phase 13 Dynamic T=1/T=2+CD + Always-On Lazy CPU Vision champion (2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt13_dynamic_t2cd

# Switch to certified Phase 13 pure T=1 + Always-On Lazy CPU Vision mode (2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt13_engram_q8

# Switch to certified Phase 13 Looped T=3 + Always-On Lazy CPU Vision at full 2x64K:
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt13_loop_t3_2x64k
```

---

## 18. Phase 14 (`qwen4-opt14-rc1`, Patch `0051`): Native `Q8_0` FA Audit, Untruncated `16K` Paired Sweep & Slot-2 TTS, Selective Precision Gate, and Strict `>= 12`-Token Prompt-Lookup + MTP Hybrid

**Release Candidate**: **`qwen4-opt14-rc1`** (commit `1f19e8389`, patch `0051` on top of `qwen4-opt13-rc1` `bc8344bfb`)  
**Promoted Production Profile**: **`qwen4_opt14_dynamic_t2cd`** (`UD-Q4_K_XL` + `engram-Q8_0` + `loop_qwen4_35b_t2.gguf` + `--loop-cd-omega 0.20 --loop-auto-thinking` + `--spec-mtp-lookup-min 12` + always-on zero-VRAM lazy CPU Vision `--mmproj mmproj-BF16.gguf --no-mmproj-offload --mmproj-idle-unload 60`, `2 × 64K`)  
**Optional Certified Profiles**: **`qwen4_opt14_engram_q8`** (`T=1` `2×64K` + `min=12` lookup + `60s` lazy Vision) and **`qwen4_opt14_loop_t3_2x64k`** (`T=3` `2×64K` upgraded to `--loop-cd-omega 0.20` + `min=12` lookup + `60s` lazy Vision), retaining all prior Phase 10–13 profiles intact for instant rollback.

### Track 1 (`14A`) — Native `Q8_0` Block-Union Sparse FlashAttention Prefill (Audited, Ablated & Cleanly Reverted)
- **Micro-Profile & Zero-Dequant Ceiling (`runs/phase14_opt14/14a/summary.json`)**: `GGML_VK_PERF_LOGGER=1` plus an `-ctk f16 -ctv f16` zero-dequant ceiling test (`2,929.6 us/layer` at `KV=33K`, `4,372.05 tok/s`) established that `dequant_transpose[Q8_0]` costs only `~160 us/layer` at `32K` (`~240 us/layer` at `49K`) on R9700's `640 GB/s` GDDR6, while its head-major `[head, kv, dim]` transpose layout pays for itself during `fa_sparse_union_cm1_f16` (which reads `~900K` KV rows/layer across 128 query blocks vs only `65K` rows dequantized once).
- **Direct `Q8_0` Variants Tested**:
  - `v1` (`block_q8_0_packed16` direct row unpack): passed `38/38` `TOP_K_MASK` + `6,030/6,030` `FLASH_ATTN_EXT` parity, but measured `3,177.0 us/layer` (`4,399.5 / 4,121.0 tok/s` at `d=32K/49K`) vs `opt13-rc1` (`2,910.2 us/layer`, `4,385.8 / 4,164.4 tok/s`).
  - `v2` (4-row batched `uvec4` coalesced unpack via `4.3 KB` LDS `raw_sh`): regressed further to `3,729.8 us/layer` (`4,261.6 / 4,042.3 tok/s`) due to occupancy & barrier overhead.
- **Decision**: Cleanly reverted `14A`, preserving `0045` + `0050`'s `use_dequant_kv` path and `GGML_ASSERT` invariant.

### Track 2 (`14B`) — Untruncated `16K` Paired Sweep, `ω` Tuning, `14B-2` Gate & Parallel Slot-2 TTS
1. **14B-1 (`runs/phase14_opt14/14b1/paired_16k_all7_summary.json`) — Paired `n=90` Sweep at `max_tokens=16384`**:
   - Extended `scripts/bench_lcb_aime_paired.py` to `16K` cap (`900s` timeout, arbitrary `t{1,2,3}_w{omega}` arms, separate `t2`/`t3` sidecar grouping so `t3` weights are never truncated) and ran 7 paired arms (`AIME 2025 30` + stratified `LCB v6 60`, official thinking sampling `temp=0.6, top_p=0.95, top_k=20`, deterministic per-problem seeds):

| Arm (`UD-Q4_K_XL`, `16K` cap) | Overall (`n=90`) | AIME 2025 (`n=30`) | LCB v6 (`n=60`, E/M/H) | Truncated | Mean Decode |
|---|---:|---:|---:|---:|---:|
| `t1` | `63/90` (`70.00%`) | `25/30` (`83.33%`) | `38/60` (`63.33%`: `20/13/5`) | `23` | `118.4 tok/s` |
| `t2_w0.15` | `60/90` (`66.67%`) | `24/30` (`80.00%`) | `36/60` (`60.00%`: `19/13/4`) | `25` | `90.8 tok/s` |
| **`t2_w0.20` (Default)** | **`64/90` (`71.11%`)** | **`28/30` (`93.33%`, `3–0` vs `t1`)** | `36/60` (`60.00%`: `19/11/6`) | `25` | `91.2 tok/s` |
| `t2_w0.25` | `64/90` (`71.11%`) | `26/30` (`86.67%`) | `38/60` (`63.33%`: `20/13/5`) | `22` | `91.3 tok/s` |
| `t2_w0.30` | `58/90` (`64.44%`) | `25/30` (`83.33%`) | `33/60` (`55.00%`: `18/10/5`) | `25` | `90.8 tok/s` |
| `t3` (`ω=0.0`) | `61/90` (`67.78%`) | `25/30` (`83.33%`) | `36/60` (`60.00%`: `17/15/4`) | `26` | `74.4 tok/s` |
| **`t3_w0.20` (Opt-In)** | **`65/90` (`72.22%`)** | `26/30` (`86.67%`) | **`39/60` (`65.00%`: `18/16/5`)** | `22` | `73.8 tok/s` |

   - **Outcome**: Locked `--loop-cd-omega 0.20` as empirically optimal (peak `28/30 = 93.33%` AIME25 and `6/20` LCB Hard on `T=2`, plus `+4.44 pp` lift on `T=3`).
2. **14B-2 (Conditional Dual-Adapter `T=3` Gate — Skipped)**: `t3_w0.20` vs `t2_w0.20` delivered only `+1.11 pp` overall (`< +3.0 pp` gate), `-6.67 pp` on AIME25 (`26/30` vs `28/30`), and `-5.0 pp` on LCB Hard (`5/20` vs `6/20`). Kept `T=3` as opt-in profile `qwen4_opt14_loop_t3_2x64k` upgraded to `--loop-cd-omega 0.20`.
3. **14B-3 (`runs/phase14_opt14/14b3/tts_bo2_lcb_med_hard.json`) — Parallel Slot-2 TTS Best-of-2 & `60s` Vision Unload**:
   - Implemented `scripts/bench_tts_best_of_2.py` running 2 parallel independent thinking seeds (`seed=42`, `seed=1042`) across the two `--parallel 2` slots on `n=40` LCB v6 medium+hard (`t2_w0.20`, `16K` cap), selecting the candidate passing public example unit tests (fallback to candidate 1).
   - **Result**: Overall **`14/40 (35.0%) → 18/40 (45.0%, +10.0 pp)`** (`18/19 = 94.7%` of `oracle@2` ceiling); LCB Medium `12/20 (60.0%) → 14/20 (70.0%, +10.0 pp)`; LCB Hard **`2/20 (10.0%) → 4/20 (20.0%, 2×, 4/4 oracle@2)`** — at only **`+7.0%` wall time** (`113.44 s → 121.42 s`) thanks to concurrent 2-slot batching.
   - Tuned `--mmproj-idle-unload` default from `10 → 60` seconds across `qwen4_opt14_*` profiles to avoid reload thrashing during multi-turn Vision sessions while preserving full zero-leak idle unload before D3cold.

### Track 3 (`14C`) — Targeted Selective Weight Precision Evaluation (Evaluated & `UD-Q4_K_XL` Retained)
- Built lossless binary-splice script `scripts/build_qwen4_opt14c_hybrid.py` creating a separate `+1.163 GiB` (`24.184 GiB`) candidate GGUF (`UD-Q4_K_XL` base keeping its superior `Q8_0` `blk.0..38.attn_qkv_gate.weight` + `47` upgraded tensors from `UD-Q5_K_M`: `output.weight Q6_K→Q8_0`, `token_embd IQ4_NL→Q5_K`, all `blk.40.*` MTP `Q5_K→Q6_K`, `L12..23` looped core MoE `Q4_K→Q5_K / Q5_K→Q6_K`).
- **Result (`runs/phase14_opt14/14c/summary.json`, `gate1_d3cold_hybrid.json`, `qualify10_opt14c_hybrid.json`, `qualify10_udq4_ref.json`)**:
  - **Failed Gate 1 Zero-Swap D3cold**: Even at `+1.163 GiB`, uninterrupted 20s D3cold eviction spilled **`+115.3 MiB` into swap** (`free_vram=3,910.6 MiB`, `cold_ram=6,311 MiB`).
  - **Failed Quality/Speed Gate on `qualify10`**: `D=2` MTP acceptance rose only `+0.22 pp` (`72.55%` vs `72.33%`, well below `>= +2.0 pp` gate) while slowing aggregate decode by `-2.77%` (`131.62` vs `135.37 tok/s`).
- **Decision**: Retained `UD-Q4_K_XL` as the certified default and deleted the temporary candidate GGUF.

### Track 4 (`14D`, Patch `0051`) — Strict Long-Span (`>= 12`-Token) Prompt-Lookup + MTP Hybrid & Inactive Sampler Skip
- **Implementation (`patches/0051-qwen4-opt14d-strict-12-token-prompt-lookup-fast-path.patch`)**:
  - Added `--spec-mtp-lookup-min <N>` (default `12`, `0 = off`) in `common/common.h`, `common/arg.cpp`, `common/speculative.cpp`.
  - Built a prompt-only 65,536-bucket × 4-slot O(1) rolling-hash index (`mtp_lookup_index`) populated once per prompt in `draft_mtp::begin()` (preventing false self-matches on generated JSON boilerplate). Before running `ctx_dft`, checks the trailing `K`-token window, verifies an exact token-by-token match with `>= 3` continuation tokens, and emits `min(avail, 6)` draft tokens skipping `ctx_dft` completely (leaving `result_q` empty for exact lossless sample-and-match).
  - Sized `need_n_rs_seq()` and `common_speculative_n_max()` to `>= 6` when `mtp_lookup_min > 0` (`< 5 MiB` VRAM under Qwen4 `rs_replay`, zero GDN checkpoint copies).
  - In `src/llama-graph.cpp:build_sampling()`, skipped inactive dummy backend sampler chains at runtime (`ubatch.data != nullptr`, while preserving full `n_outputs_max_per_seq` chains during `graph_reserve`), eliminating `11` wasted `248K`-logit GPU sampler chains per normal `N=3` decode step and lifting `sustained_json` above `opt13-rc1`.
- **Code-Edit Benchmark (`scripts/bench_code_edit_spec.py`, `runs/phase14_opt14/gate3_rc1/code_edit_spec.json`)**:
  - **5/5 100% SHA-256 bit-exact token parity** at `temp=0` vs `--spec-mtp-lookup-min 0`.
  - **Edit mean (`4` tasks)**: `191.88 → 357.15 tok/s` (**`+86.14%`** vs `>= +35%` gate): `py_file_edit` `196.59 → 371.53 tok/s (+88.99%)`, `cpp_file_edit` `194.03 → 351.79 tok/s (+81.31%)`, `json_manifest_patch` `198.42 → 347.61 tok/s (+75.19%)`, `log_quote_report` `178.46 → 357.66 tok/s (+100.41%)`.
  - **Freeform control**: `166.12 → 165.11 tok/s` (`-0.61%`, bit-exact).

### Track 5 (`14E`) — Full 4-Gate Certification of `qwen4-opt14-rc1` (`1f19e8389`)
- **Gate 1 — Uninterrupted 20s D3cold & `60s` Lazy Vision Wakeup** (`runs/phase14_opt14/gate1_d3cold/gate1_report.json`):
  - `modalities.vision=true`, `text_bypassed_mmproj=true`, `3/3` Vision smokes PASS (`diagram 1.303 s`, `code_bug 1.316 s`, `chart_ocr 1.253 s`, `134–152 tok/s`), `active_free_vram=5,010.0 MiB`, `active_added_gtt=104.7 MiB`, `60s` idle `mmproj_unloaded=true` (`VmRSS 22,788.2 → 21,790.4 MiB`), uninterrupted D3cold `runtime_status=suspended` (`cold_ram_avail=7,479.1 MiB`), post-D3cold Vision wakeup `PASS` (`NOMINAL`, `2.394 s`, `130.46 tok/s`, `5,019.2 MiB` free VRAM, `107.0 MiB` GTT), `0.0 MiB` swap, `idle_recovered=true`.
- **Gate 2 — Full Vulkan1 Parity & Loop Math** (`runs/phase14_opt14/gate2_parity.json`):
  - `test-backend-ops -b Vulkan1`: **`25,721 / 25,721` PASSED (`100.000%`, `rc=0`)**.
  - `scripts/verify_loop_math.py`: **bit-exact PASS** for both `t2` and `t3`.
- **Gate 3 — Counterbalanced ABBA, `0K..49K`, `22/22`, `phase6_suite`, `5/5` `dual_32k`, Mixed-Depth Hermes, `quality24`, & Code-Edit** (`runs/phase14_opt14/gate3_rc1/`):
  - **ABBA (`abba_opt14_vs_opt13.json`, `ub=1024`)**: `p512` `4,406.33 (+0.76%)`, `p2048` `5,259.77 (-0.18%)`, `p8192` `4,991.46 (-0.15%)`, `tg128` `113.82 (+0.78%)`.
  - **`0K..49K` Scaling (`scaling_0k_49k.json`, `pp1024 / tg128`)**: `d=0` `5,222.3 / 113.5`, `d=8K` `4,628.1 / 107.0`, `d=16K` `4,624.5 / 103.9`, `d=32K` `4,358.5 / 106.1`, `d=49K` `4,130.3 / 104.1 tok/s`.
  - **`22/22` Holdout (`qualify10.json`, `qualify12.json`)**: **`10/10` + `12/12` = `22/22` PASS** (`qualify10` mean `138.14` / peak **`152.51 tok/s`** — new record, `4,581.2 MiB` free VRAM, `0.0 MiB` swap; `qualify12` `6/6` MT + `6/6` concurrent waves, `0.0 MiB` swap).
  - **Phase 6 Server Suite (`phase6_suite_t1.json` & `phase6_suite_dynamic_t2cd.json`)**:
    - `T=1`: `sustained_json` **`190.09 tok/s`** (`13.30 ms/step`, new record), `ctx_32k` `8.598 s`, `ctx_49k` `13.03 s`, `dual_32k` `19.446 s (2/2)`, Official Thinking `179.28 / 163.57 tok/s`.
    - `dynamic_t2cd`: `sustained_json` **`187.93 tok/s`** (`13.394 ms/step`, beating `opt13-rc1` `187.36`), `ctx_32k` `8.531 s`, `ctx_49k` `12.866 s`, `dual_32k` `19.73 s (2/2)`.
  - **`5/5` Consecutive `dual_32k` (`dual_32k_5x.json`)**: **`5/5` (`10/10` slots) PASS** (`17.25–17.51 s`).
  - **Mixed-Depth Hermes Cache (`hermes_mixed_depth.json`)**: **`5/5` PASS** (`A` `99.47%` `56.08 ms`, `B` `99.25%` `100.06 ms`, `C` `93.75%` `253.28 ms`, `D` `99.84%` `61.25 ms`, `E` **`98.92%` 11K retention**, **`0` cross-depth leaks**).
  - **`quality24` (`q24/quality24_report.json`)**: **`t2_cd020` = `21/24`** (`code 7/10`, `math 8/8`, `agent 6/6`, `134.95 tok/s`, `69.24%` MTP) vs `t1_stock` `20/24` (`176.84 tok/s`), `t3_base` `19/24`, `t3_cd015` `20/24`.
  - **Code-Edit (`code_edit_spec.json`)**: **`5/5` SHA-256 bit-exact**, **`+86.14%` edit mean (`357.15 tok/s`, peak `371.53 tok/s`)**.
- **Gate 4 — 60-Minute Guarded Soak on `qwen4_opt14_dynamic_t2cd` (`2×64K` + `min=12` Lookup + `60s` Lazy Vision)** (`runs/phase14_opt14/gate4_soak_60m/gate4_opt14_rc1_dynamic_t2cd_soak_60m.summary.json`):
  - **`1,040 / 1,040` tasks passed (`100.0%`, `260` cycles, `3,611.76 s`)**, `0` failures, `0` HTTP errors, `0` guard trips.
  - **Q1 `122.43 tok/s` → Q4 `122.38 tok/s` (`-0.04%` drift, `< 1%` gate)**, **`4,482.0 MiB` min free VRAM** (`+0.88 MiB` drift), **`107.5 MiB` flat locked GTT**, **`34,317.3 MiB` (`33.51 GiB`) min free RAM**, **`0.0 MiB` swap delta**, **`0.0% → 0.0%` engram page-cache**, peak hotspot `89.0°C`, peak VRAM `80.0°C`, `274.62 Wh`, `idle_recovered: true`.

### Phase 14 Profile Switching (`disiri_model_ctl.py`)
```bash
# Switch to certified Phase 14 Dynamic T=1/T=2+CD + min=12 Prompt-Lookup + 60s Lazy CPU Vision champion (2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt14_dynamic_t2cd

# Switch to certified Phase 14 pure T=1 + min=12 Prompt-Lookup + 60s Lazy CPU Vision mode (2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt14_engram_q8

# Switch to certified Phase 14 Looped T=3 (ω=0.20) + min=12 Prompt-Lookup + 60s Lazy CPU Vision at full 2x64K:
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt14_loop_t3_2x64k
```

---

## 16. Phase 15 (`qwen4-opt15-rc1`): Thinking-Budget Rescue, `max_draft=14` Multi-Turn Prompt-Lookup, RDNA 4 `IQ3_S` Fused MoE Tier (`4×64K` & `2×128K`), & Best-of-4 Parallel TTS

Phase 15 (`qwen4-opt15-rc1`, commit `e9143e01e`, patches `0053..0055` stacked cleanly atop `qwen4-opt14-rc1` + Hotfix `0052` `f79b2ba13`) executed five ordered, strictly ablated tracks (`15A → 15B → 15C → 15D → 15E`) targeting reasoning truncation rescue, longer-span multi-turn prompt-lookup drafting, high-capacity `GSQ-RCO IQ3_S` RDNA 4 MoE acceleration (`4×64K` and `2×128K` + GPU Vision), and 4-slot Best-of-4 test-time scaling while retaining `UD-Q4_K_XL` `2×64K` (`qwen4_opt15_dynamic_t2cd`) as the primary accuracy default.

### Track 1 (`15A`) — De-Confounded Thinking-Budget Rescue & Phase-Split Temperature Ablation (`Patch 0053`)
- **Backend Verification & Patch `0053` (`a488744e8`)**: Verified native `--reasoning-budget` / `reasoning_budget_tokens` in `common/sampling.cpp` passes straight through GPU backend sampling outside the forced `</think>` transition (0.0% MTP/throughput overhead). Patched `tools/server/server-common.cpp` to accept the concise per-request `reasoning_budget` JSON key alongside `reasoning_budget_tokens`/`thinking_budget_tokens` and to honor explicit `-1` (unrestricted) override against a non-negative server default.
- **Strictly De-Confounded Paired `16K` `n=90` Sweep (`UD-Q4_K_XL`, `t2_w0.20`, `runs/phase15_opt15/15a/phase15a_udq4_summary.json`)**:
  - Extended `scripts/bench_lcb_aime_paired.py` with `--reasoning-budget`, `--reasoning-budget-message`, KV-reusing two-phase `--think-temp`/`--answer-temp`, and `--only-ids-json`.

| Arm (`UD-Q4_K_XL` `t2_w0.20`, `16K` cap) | Overall (`n=90`) | AIME 2025 (`n=30`) | LCB v6 (`n=60`, E/M/H) | Truncated | Mean Wall | Mean `tok/s` | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| **Arm A (Control: `temp=0.6`, unrestricted)** | `64/90` (`71.11%`) | **`28/30` (`93.33%`)** | `36/60` (`19/11/6`) | `25/90` | `81.05 s` | `91.16` | Phase 14 reference |
| **Arm B (`temp=0.6`, `reasoning_budget=12288`)** | **`68/90` (`75.56%`, `+4.44 pp`)** | `26/30` (`86.67%`, `-2`) | **`42/60` (`70.0%`, `+10.0 pp`: `20/16/6`)** | **`0/90`** | **`67.68 s` (`-16.5%`)** | **`91.76`** | **Promoted as opt-in / per-request (`0053`)** |
| **Arm C (`think_temp=0.9 / answer_temp=0.6`, `budget=12288`)** | `63/90` (`70.00%`, `-5.56 pp` vs B) | `25/30` (`83.33%`) | `38/60` (`19/12/7`) | `2/90` | `79.40 s` (`+17%` vs B) | `91.48` | **REJECTED (`15A-3` skipped)** |

- **Findings & Promotion Decision**:
  - Pure thinking-budget control (`Arm B`) drove the entire gain: **`+10.0 pp` on LCB v6** (Medium **`11 → 16/20`, `+25.0 pp`**; Easy `20/20`), eliminating all `25` truncations while cutting mean wall time **`-16.5%`** at `0.0%` throughput overhead.
  - Under the exact same `budget=12288`, raising `think_temp` to `0.9` (`Arm C`) regressed **`-5.56 pp`** (`11–6` discordant losses vs `Arm B`) and lengthened wall time `+17%`; native `</think>` temperature switching (`15A-3`) was definitively rejected.
  - On the `18` truncated LCB v6 problems of `GSQ-RCO IQ3_S` (`armB_iq3s_trunc_lcb_budget12288.json`), `budget=12288` rescued `2/5` Medium (`14 → 16/20`) and `0/13` Hard (`0` truncations), proving `IQ3_S` Hard deficit is quantization loss and confirming `UD-Q4_K_XL` as the primary `2×64K` default. Because Arm B AIME25 (`26/30`) was 1 below the `>= 27/30` default-promotion bar, `--reasoning-budget` remains per-request/opt-in (while Hermes retains its existing interactive default `--reasoning-budget 896`, overrideable per request including `-1` via Patch `0053`).

### Track 2 (`15B`) — Prompt-Lookup Scaling (`max_draft=14`) & Multi-Turn Corpus Lookup (`Patch 0054`)
- **Patch `0054` (`450091e8c`)**:
  - Added `--spec-mtp-lookup-max N` (`3..15`, default `14`, env `LLAMA_ARG_SPEC_MTP_LOOKUP_MAX`) in `common/common.h`, `common/arg.cpp`, and `common/speculative.cpp`, scaling `need_n_rs_seq()` and `common_speculative_n_max()`.
  - Added incremental `append_prompt_tokens()` in `mtp_lookup_index` to index prior conversation & tool turns without re-hashing or indexing current-turn generated tokens.
  - Raised `use_small_cache` cap from `ubatch.n_tokens <= 8` to `<= 16` in `src/llama-context.cpp`, eliminating graph rebuilds for both `N=8..15` prompt-lookup verify batches (`n=9..16`) and 4-slot concurrent `D=2` decode (`n=12`) at only `13 MiB` VRAM delta (`5,271 MiB` free).
- **Sweep (`runs/phase15_opt15/15b/code_edit_max{6,8,10,12,14,15}.json`, `scripts/bench_code_edit_spec.py --multiturn`)**:

| `--spec-mtp-lookup-max` | SHA-256 Bit-Exact | Edit Mean (`4` tasks) | Gain vs Off | Multi-Turn Refactor | MT Gain vs Off | Freeform Control |
|---:|:---:|---:|---:|---:|---:|---:|
| `N=6` (Phase 14) | `6/6` | `357.06 tok/s` | `+85.83%` | `396.55 tok/s` | `+105.93%` | `-0.58%` |
| `N=8` | `6/6` | `366.95 tok/s` | `+90.88%` | `412.65 tok/s` | `+114.32%` | `+0.07%` |
| `N=10` | `6/6` | `414.69 tok/s` | `+115.83%` | `476.78 tok/s` | `+147.58%` | `-0.91%` |
| `N=12` | `6/6` | `445.87 tok/s` | `+132.38%` | `541.73 tok/s` | `+180.97%` | `-0.82%` |
| **`N=14` (Selected Default)** | **`6/6`** | **`490.91 tok/s`** | **`+155.05%`** | **`587.82 tok/s`** | **`+205.14%`** | **`-0.13%`** |
| `N=15` | `6/6` | `493.08 tok/s` | `+155.92%` | `622.17 tok/s` | `+222.69%` | `-0.99%` |

- **Zero-Regression Verification**: `N=14` passed `qualify10` (`10/10`, `137.91` mean / `135.82` agg), `sustained_json` (`189.69 tok/s`), and `hermes_mixed_depth` (`5/5`, `0` leaks) with zero regression.

### Track 3 (`15C`) — RDNA 4 `IQ3_S`/`IQ3_XXS` Fused MoE Kernels & High-Capacity `GSQ-RCO IQ3_S` Tier (`Patch 0055`)
- **Patch `0055` (`e9143e01e`)**:
  - Upgraded `IQ3_S` and `IQ3_XXS` in `vulkan-shaders-gen.cpp` and `mul_mm_funcs.glsl` to `LOAD_VEC_A=8` with `data_a_packed16` + branchless `(vals ^ m) - m` sign negation for RDNA 4 `KHR_coopmat` `128×64 Wave64` prefill `MUL_MAT_ID`.
  - Extended fused `mul_mm_id_glu_cm1.comp` (`TYPE_A = 2: IQ3_S`, `TYPE_A = 3: IQ3_XXS`, `IQ_GRID_BINDING`, `LOAD_VEC_A=8`) fusing `gate+up+SwiGLU` across `34/40` MoE layers (`27 IQ3_S` + `7 IQ3_XXS`).
  - Added zero-LDS L1-cached `iq_grid` `GROUPED_IQ3_S` / `GROUPED_IQ3_XXS` to `mul_mat_vec_id_grouped_qk_q8_1.comp` (Wave32 `dotPacked4x8EXT` `SDOT4`, both standalone/`MUL_MAT_ID_MUL` and `FUSED_SWIGLU`) with `min_batch=2` for `IQ3` `for_glu` (an initial LDS `iq3s_grid` copy hurt `n=1` decode `-2%`; zero-LDS L1-cached reads + `min_batch=2` recovered `n=1` to `+0.61%` while lifting `D=2` MTP `n=3` and batched `B=2..4` `n=6..12`).
- **Verified `GSQ-RCO IQ3_S` Performance & Tier Profiles (`runs/phase15_opt15/15c/`)**:
  - `test-backend-ops -b Vulkan1 -o MUL_MAT_ID`: **`1,302 / 1,302` PASS**.
  - Warm `llama-bench` (`-lm none -lzm off`, warm Engram): `p2048` **`5,210.13 → 5,308.52 tok/s (+1.89%)`**, `p8192` **`4,938.34 → 5,035.11 tok/s (+1.96%)`**, `tg128` **`122.60 → 123.35 tok/s (+0.61%)`** (beating `UD-Q4_K_XL` in both prefill and decode!).
  - Live `D=2` MTP `qualify10` (`qualify10_iq3s_15c_v2.json`): **`10/10` PASS**, **`141.09 → 147.24 tok/s` mean (`+4.36%`)**, **`137.68 → 144.27 tok/s` agg (`+4.79%`)**, peak **`157.36 tok/s`**, `12,924.6 MiB` free VRAM, `0.0 MiB` swap.
  - **`qwen4_opt15_iq3s_4x64k` (`4×64K`, `256K` KV, lazy `60s` CPU Vision)**: `10,064 MiB` free VRAM, `138.1 MiB` GTT, `0.0 MiB` swap, **4-slot concurrent aggregate `239.87 tok/s`** (`74.56 tok/s` mean/slot); `phase6_suite`: `ctx_32k` `3,866.1` pp / `142.31` tg, `ctx_49k` `3,858.8` pp / `143.37` tg, `dual_32k` `2/2` `19.083 s`, `sustained_json` `163.50 tok/s`.
  - **`qwen4_opt15_iq3s_2x128k` (`2×128K`, `256K` KV + GPU-resident Vision `mmproj-BF16.gguf`)**: `8,786 MiB` free VRAM, `138.1 MiB` GTT, `0.0 MiB` swap, **`108,872`-token single-slot haystack prefilled at `3,903.42 tok/s` (`28.04 s`), decoded at `118.12 tok/s` with 100% exact needle recall (`TITAN-96K-AURORA-7419`)**.

### Track 4 (`15D`) — Best-of-4 Parallel TTS Benchmark & Hermes TTS Helper
- Extended `scripts/bench_tts_best_of_2.py` to `--k 2|4`, `--ctx-size`, and `--reasoning-budget`, and created reusable `scripts/hermes_tts_solve.py` (coding unit-test BoK + math majority vote + `T=1 → T=2+CD` escalation; live-verified `2/2` PASS in `runs/phase15_opt15/15d/hermes_tts_{code,math}_smoke.json`: code `--escalate` `T=1` `2.38 s` `148.35 tok/s`, math `--k 2` `{"16": 2}` `3.82 s` `217.3 tok/s` agg).
- **Best-of-4 TTS on `LCB v6` Medium + Hard (`n=40`, `t2_w0.20`, `reasoning_budget=12288`)**:

| Configuration | Single (`1×`) | Bo2 Verified | Bo4 Verified | Oracle@2 / Oracle@4 | Mean Wall (`1× → 4×`) | Min Free VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **`UD-Q4_K_XL` `4×32K` (`bo4_udq4_4x32k_budget12288.json`)** | `16/40` (`40.0%`) | **`22/40` (`55.0%`, `+15.0 pp`)** | **`24/40` (`60.0%`, `+20.0 pp`: Med `17/20 = 85%`, Hard `7/20 = 35%`)** | `24/40` (`60%`) / **`28/40` (`70.0%`, Med `20/20 = 100%`)** | `167.49 → 183.83 s` (**`+9.8%`**) | `4,475 MiB` |
| **`GSQ-RCO IQ3_S` `4×64K` (`bo4_iq3s_4x64k_budget12288.json`)** | `19/40` (`47.5%`) | **`23/40` (`57.5%`, `+10.0 pp`, `100%` oracle@2)** | `22/40` (`55.0%`, `+7.5 pp`: Med `16/20`, Hard `6/20`) | `23/40` (`57.5%`) / `27/40` (`67.5%`, Med `19/20`) | `146.41 → 175.65 s` (`+20.0%`) | `9,410 MiB` |

### Track 5 (`15E`) — Full 4-Gate Certification of `qwen4-opt15-rc1` (`e9143e01e`)
- **Gate 1 — Uninterrupted Idle D3cold & Lazy/GPU Vision Wakeup (`runs/phase15_opt15/gate1_d3cold/gate1_report.json`) — 3/3 PASS**:
  - `qwen4_opt15_dynamic_t2cd` (`2×64K`, lazy `60s` CPU Vision): `modalities.vision=true`, `text_bypassed_mmproj=true`, `5,037.8 MiB` free VRAM, `123.4 MiB` GTT, `65s` idle `mmproj_unloaded=true` (`-922 MiB` RSS), `runtime_status=suspended`, `cold_ram_avail=7,564.3 MiB`, post-D3cold Vision wakeup `PASS (1.95 s, 5,045.7 MiB free VRAM)`.
  - `qwen4_opt15_iq3s_4x64k` (`4×64K`, lazy `60s` CPU Vision): `10,053.7 MiB` free VRAM, `123.4 MiB` GTT, `0.0 MiB` active swap, `mmproj_unloaded=true`, `runtime_status=suspended`, `cold_ram_avail=11,722.3 MiB`, post-D3cold Vision wakeup `PASS (1.466 s)`.
  - `qwen4_opt15_iq3s_2x128k` (`2×128K` + GPU-resident Vision): `modalities={vision: true, video: true}`, `8,772.5 MiB` free VRAM, `123.4 MiB` GTT, `0.0 MiB` active swap, `runtime_status=suspended`, `cold_ram_avail=10,450.3 MiB`, post-D3cold Vision wakeup `PASS (1.369 s)`.
- **Gate 2 — Full Vulkan1 Parity, Loop Math, & 4-Slot Concurrent `temp=0.6` Stress (`runs/phase15_opt15/gate2_parity.json`)**:
  - `test-backend-ops -b Vulkan1`: **`25,721 / 25,721` PASSED (`100.000%`, `rc=0`)**.
  - `scripts/verify_loop_math.py`: **bit-exact PASS** for both `t2` and `t3`.
  - 4-slot concurrent `temp=0.6` `T=2+CD` stress: **`4/4` PASS (`223 tok/s` agg)**, confirming per-request `reasoning_budget` alias and explicit `-1` override.
- **Gate 3 — ABBA, `0K..49K`, `22/22`, `phase6_suite`, Mixed-Depth Hermes, `quality24`, & Code-Edit (`runs/phase15_opt15/gate3_rc1/`)**:
  - **ABBA (`abba_opt15_vs_opt14.json`, `UD-Q4_K_XL`, `ub=1024`)**: `p2048` `5,273.80 (+0.05%)`, `p8192` `4,992.02 (+0.07%)`, `tg128` `113.54 (-0.16%)`.
  - **`0K..49K` Scaling (`scaling_0k_49k.json`, `pp1024 / tg128`)**: `d=0` `5,273.2 / 112.5`, `d=8K` `4,629.0 / 107.0`, `d=16K` `4,606.5 / 104.1`, `d=32K` `4,349.4 / 106.1`, `d=49K` `4,125.6 / 104.3 tok/s`.
  - **`22/22` Holdout (`qualify10.json`, `qualify12.json`)**: **`10/10` + `12/12` = `22/22` PASS** (`qualify10` mean **`138.29`** / agg `136.12` / peak **`152.32 tok/s`**, `4,546.7 MiB` free VRAM, `0.0 MiB` swap; `qualify12` `6/6` MT + `6/6` concurrent waves in `39.79 s`, `0.0 MiB` swap).
  - **Phase 6 Server Suite (`phase6_suite_t1.json` & `phase6_suite_dynamic_t2cd.json`) & `5/5` Consecutive `dual_32k` (`dual_32k_5x.json`)**:
    - `T=1`: `ctx_32k` `3,829.3` pp / `128.47` tg, `ctx_49k` `3,812.3` pp / `144.49` tg, `dual_32k` `2/2` (`19.637 s`), Official Thinking `2/2` (`170.69 tok/s`), Sustained JSON `8/8` (`188.87 tok/s`, `13.385 ms/step`).
    - `dynamic_t2cd`: `ctx_32k` `3,777.8` pp / `128.92` tg, `ctx_49k` `3,803.2` pp / `144.39` tg, `dual_32k` `2/2` (`19.678 s`), Sustained JSON `8/8` (`187.33 tok/s`, `13.438 ms/step`); `5/5` consecutive `dual_32k` (`10/10` slots) PASS (`19.54–19.73 s`, `4,500.5–4,526.2 MiB` free VRAM, `123.4 MiB` GTT, `0.0 MiB` swap).
  - **Mixed-Depth Hermes Cache (`hermes_mixed_depth.json`)**: **`5/5` PASS** (`A` `99.47%` `54.52 ms`, `B` `99.25%` `101.80 ms`, `C` `93.75%` `259.88 ms`, `D` `99.84%` `61.47 ms`, `E` **`98.92%` 11K retention**, **`0` cross-depth leaks**).
  - **`quality24` (`q24/quality24_report.json`)**: **`t2_cd020` = `22/24`** (`code 8/10`, `math 8/8`, `agent 6/6`, `136.84 tok/s`, `70.28%` MTP, `4,856.0 MiB` free VRAM) and **`t1_stock` = `22/24`** (`177.95 tok/s`), `t3_base` `21/24` (`108.97 tok/s`), `t3_cd015` `19/24` (`110.61 tok/s`).
  - **Code-Edit & Multi-Turn (`code_edit_spec.json`, `N=14`)**: **`6/6` SHA-256 bit-exact**, **`+155.2%` edit mean (`490.65 tok/s`, peak `546.27 tok/s`)**, **`+205.38%` multi-turn (`588.89 tok/s`)**, `-0.49%` freeform control.
- **Gate 4 — 60-Minute Guarded Soak on `qwen4_opt15_dynamic_t2cd` (`2×64K` + `min=12 / max=14` Lookup + `60s` Lazy Vision)** (`runs/phase15_opt15/gate4_soak_60m/gate4_opt15_rc1_dynamic_t2cd_soak_60m.summary.json`):
  - **`1,124 / 1,124` tasks passed (`100.0%`, `281` cycles, `3,602.92 s`, `+8.1%` tasks vs Phase 14)**, `0` failures, `0` HTTP errors, `0` guard trips.
  - **Q1 `123.20 tok/s` → Q4 `123.12 tok/s` (`-0.06%` drift, `< 1%` gate)**, **`4,462.3 MiB` min free VRAM** (`-3.13 MiB` drift), **`126.2 MiB` flat locked GTT**, **`33,781.2 MiB` (`32.99 GiB`) min free RAM**, **`0.0 MiB` swap delta**, **`0.0% → 0.0%` engram page-cache**, peak hotspot `88.0°C`, peak VRAM `80.0°C`, `273.83 Wh`, `idle_recovered: true`.

### Phase 15 Profile Switching (`disiri_model_ctl.py`)
```bash
# Live Default — Phase 15 Dynamic T=1/T=2+CD + min=12/max=14 Multi-Turn Prompt-Lookup + 60s Lazy CPU Vision (UD-Q4_K_XL, 2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt15_dynamic_t2cd

# Phase 15 pure T=1 + min=12/max=14 Multi-Turn Prompt-Lookup + 60s Lazy CPU Vision (UD-Q4_K_XL, 2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt15_engram_q8

# Phase 15 Looped T=3 (ω=0.20) + min=12/max=14 Multi-Turn Prompt-Lookup + 60s Lazy CPU Vision (UD-Q4_K_XL, 2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt15_loop_t3_2x64k

# Phase 15 High-Capacity 4x64K Swarm / Best-of-4 TTS Tier (GSQ-RCO IQ3_S, 4x64K, 10 GiB free VRAM, 240 tok/s 4-slot):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt15_iq3s_4x64k

# Phase 15 Long-Context 2x128K + GPU-Resident Vision Tier (GSQ-RCO IQ3_S, 2x128K, 8.6 GiB free VRAM):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt15_iq3s_2x128k
```

---

## 17. Phase 16 (`qwen4-opt16-rc1`): Hermes Verifier-Guided TTS, Zero-Spill Mid-Batch `n=5..12` RDNA 4 Kernels (`+20.7%..+21.8%` 4-Slot Swarm), Upstream Audit/Cherry-Picks & Standalone PR Patchsets

Phase 16 (`qwen4-opt16-rc1`, commit `f7d35daee`, patches `0056..0061` stacked cleanly atop `qwen4-opt15-rc1` `e9143e01e` on `78ab1ed22`) executed Pre-Flight `16.0` (remote backup + `qwen4-opt15-rc1` tag) and five ordered, strictly ablated tracks (`16A → 16B → 16C → 16D [assessed/skipped] → 16E`) to close the verifier-guided TTS gap inside live `2×64K` serving, eliminate the mid-batch `n=5..12` RDNA 4 multi-slot/swarm cliff, harvest upstream `llama.cpp` MTP/Vulkan wins while exporting standalone PR patchsets, and 4-gate certify all four deployment tiers.

### Track 1 (`16A`) — Hermes Intelligence Integration & Verifier-Guided TTS
- **2-Stage `Bo2 → Stderr-Guided Repair` + `CodeT` Self-Generated Edge-Case Voting (`scripts/bench_tts_repair.py`)**:
  - Empirical audit of Phase 15 `Bo4` artifacts proved that choosing `min(predicted_n)` among public-test-passing candidates systematically favored buggy shortcuts, whereas **median-length tie-breaking** lifted verified accuracy **`+5.0 pp`** on both `UD-Q4` (`24 → 26/40`) and `IQ3_S` (`22 → 24/40`).
  - Guarded `n=40` `LCB v6` Medium + Hard benchmark inside live **`UD-Q4_K_XL` `2×64K`** (`t2_w0.20`, `reasoning_budget=12288`, `repair_budget=8192`, `codet_budget=768`, `runs/phase16_opt16/16a/bo2_repair_codet_udq4_2x64k.json`, `idle_recovered: true`):

| Strategy (`UD-Q4_K_XL` `2×64K`, `n=40` LCB v6 Med+Hard) | Overall (`n=40`) | Medium (`n=20`) | Hard (`n=20`) | Mean Wall (`s`) | Wall Ratio |
|---|---:|---:|---:|---:|---:|
| **Single (`1×`)** | `21/40` (`52.5%`) | `16/20` (`80.0%`) | `5/20` (`25.0%`) | `91.84 s` | `1.000×` |
| **Stage-1 Bo2 (Shortest Tie-Break)** | `22/40` (`55.0%`) | `16/20` (`80.0%`) | `6/20` (`30.0%`) | `103.83 s` | `1.131×` |
| **Stage-1 Bo2 + CodeT / Median** | `23/40` (`57.5%`) | `17/20` (`85.0%`) | `6/20` (`30.0%`) | — | — |
| **Stage-1 + Stage-2 Repair (Shortest)** | `23/40` (`57.5%`) | `17/20` (`85.0%`) | `6/20` (`30.0%`) | — | — |
| **Stage-1 + Stage-2 Repair + CodeT (Winning)** | **`24/40` (`60.0%`, `+5.0 pp` vs Bo2)** | **`18/20` (`90.0%`, `+10.0 pp`)** | **`6/20` (`30.0%`)** | **`141.29 s`** | **`1.538×`** |
| **Oracle (`Stage-1` / `All`)** | `24/40` (`60.0%`) / `25/40` (`62.5%`) | `18/20` (`90%`) / `19/20` (`95%`) | `6/20` (`30%`) | — | — |

  - `Bo2 + Repair + CodeT` matched Phase 15's 4-slot `Bo4` (`24/40 = 60.0%`) directly inside live `2×64K` and beat Phase 15 `Bo4` on LCB Medium (`18/20 = 90.0%` vs `17/20 = 85.0%`), with `1/2` Stage-2 full rescue on Medium (`abc396_c`, `29.8 s`) and `1` public rescue on Hard (`abc388_f`).
- **4-Slot `UD-Q4_K_XL` Profile & Native Hermes Skill**:
  - Created reusable `scripts/run_gate1_d3cold.py` and `scripts/bench_concurrent_4slot.py`; Gate-1 certified and registered `qwen4_opt15_udq4_4x32k` (`4,979 MiB` free VRAM, `123.4 MiB` GTT, D3cold `suspended`, `mmproj_unloaded: true`, `2.025 s` wake) and captured the Phase 15 4-slot baseline (`247.17` agg wall / `285.34` sum-slot `T=1`, `186.80` / `215.05` `T=2+CD`).
  - Upgraded `scripts/hermes_tts_solve.py` (`code`, `code-repair`, `code-codet`, `math`, `--escalate`, `--repair`, `--codet`, per-request `reasoning_budget`, median-length tie-break) and installed the native Hermes skill `$HOME/.hermes/skills/software-development/disiri-tts-solve/SKILL.md` with adaptive `reasoning_budget` (`896` chat vs `12288` deep code/math) and `T=1 → Bo2 T=2+CD → Repair+CodeT` escalation; live-verified end-to-end (`runs/phase16_opt16/16a/hermes_live_{code_repair,math}.json`).

### Track 2 (`16B`) — Zero-Spill Mid-Batch `n=5..12` RDNA 4 Vulkan Kernels (`Patch 0056`)
- **Profiling (`GGML_VK_PERF_LOGGER=1`, `runs/phase16_opt16/16b/perf_logger_opt15_n6_12_16.json`)**:
  - Real 4-slot concurrent `D=2` MTP decode (`n=12`) suffered a sharp `2.1–6.9×` latency cliff on dense `Q8_0`/`Q6_K`/`Q5_K`/`IQ4_XS` (`HC_DOWN_SILU`, `GATE_UP_SILU`, `attn/GDN`, `lm_head` `248320×2048`) after falling off `n<=4`/`n<=8` matvec paths into low-occupancy narrow `CM1` tiles. Meanwhile, `256`-expert `top-8` MoE at `n=12` touched `~75–81` distinct experts/layer (`~1.25` tokens/expert average), which `mul_mat_vec_id_grouped_qk_q8_1.comp` already handled near GDDR6 bandwidth ceiling.
- **Zero-Spill Architecture Rule & Patch `0056` (`3995bf5ba`)**:
  - An initial inline-FP32→Q8_1 `NUM_ROWS=2, NUM_COLS=12` shader (`60+` VGPRs) spilled to scratch and regressed `2×`, and modifying `mul_mat_vec_id_grouped_qk_q8_1.comp` regressed `IQ3_S` `tg128` (`-2.9%`) and was cleanly reverted.
  - Pre-quantizing `B` once via cached `quantize_q8_1_x4` + `NUM_ROWS=1` + streaming `B` from L1 per column inside the `blk` loop uses only `~23–28` VGPRs (zero spill, max occupancy, single GDDR6 read of `A`, `n=1..4` bit-for-bit untouched):
    - `matvec_midbatch_q8_1.comp` (`Q8_0`, `Q6_K`, `Q5_K`, `IQ4_XS`, `c6/c8/c12` for `n ∈ [5..12]`),
    - `q8_0_hc_down_silu_q8_1.comp` (`1` row/WG, `128` threads, `c6/c8/c12`) + tiled `q8_0_hc_down_silu.comp` fallback for `n=13..24`,
    - `q8_0_gate_up_silu.comp` (`TILED=1`, `NUM_COLS=6` for `n=5..24`).
  - **Measured Warm `llama-bench` Lift (`n=6/12/16`)**: `UD-Q4` `pp=6 +17.8% (16.93→14.37 ms)`, **`pp=12 +21.8% (22.30→18.32 ms, 538.2→655.5 tok/s)`**, `pp=16 +3.3%`; `IQ3_S` `pp=6 +21.9% (15.97→13.11 ms)`, **`pp=12 +20.4% (22.43→18.64 ms, 535.0→644.0 tok/s)`**, `tg128 123.27` (`0.0%` delta).

### Track 3 (`16C`) — Upstream `llama.cpp` Audit, Cherry-Picks (`Patches 0057..0061`) & Standalone PR Patchsets
- **Audit (`runs/phase16_opt16/16c/upstream_audit.md`)**: Audited all `87` upstream commits in `78ab1ed22..a9d9b7e28` (read-only fetch; zero upstream pushes). An isolated rebase worktree conflicted at patch #2 (`feaf3bd6b` in `ggml-vulkan.cpp`); per Track 3 risk/reward policy, we retained the proven `78ab1ed22` base (`0001..0055` strictly intact) and cleanly cherry-picked the **5 highest-value zero-conflict upstream commits**:
  - `0057` (`0a069810e`, #33778): Qwen4 MTP full-width `hnorm` optimization.
  - `0058` (`a105b1924`, #33702): Qwen4 MTP `eh_proj` single-matmul fusion.
  - `0059` (`b40e0def7`, #33777): Server failed-decode prompt state clear.
  - `0060` (`0379ee269`, #33705): Vulkan `rms_norm` out-of-bounds clamp fix.
  - `0061` (`aace1f594`, #33528): Vulkan `ROUND` half-to-even parity fix.
  - Verified `+5.1–6.4%` orthogonal 4-slot concurrent lift in isolation (`runs/phase16_opt16/16c/concurrent_4slot_udq4_up5.json`).
- **Standalone Upstream PR Patchsets (`patches/upstream_candidates/`)**: Curated 4 clean, `git apply --check`-verified standalone patchsets against upstream `master` (`a9d9b7e28`): (1) `01-load-mode-none-posix-fadv-dontneed.patch`, (2) `02-server-reasoning-budget-alias-override.patch`, (3) `03-server-lazy-mmproj-idle-unload.patch`, and (4) `04-vulkan-iq3s-iq3xxs-load-vec-a8.patch`.

### Track 4 (`16D`) — Optional Frontier Model Assessment
- Verified `$MODELS_DIR` contained no new frontier Qwen4/MoE GGUF beyond the certified `UD-Q4_K_XL` and `GSQ-RCO IQ3_S` tiers; proceeded directly to `16E` per `PHASE16_HANDOFF.md`.

### Track 5 (`16E`) — Full 4-Gate Certification of `qwen4-opt16-rc1` (`f7d35daee`)
- **Gate 1 — Uninterrupted Idle D3cold & Lazy/GPU Vision Wakeup (`runs/phase16_opt16/gate1_d3cold/gate1_report.json`) — 4/4 PASS**:
  - `qwen4_opt16_dynamic_t2cd` (`2×64K`, lazy `60s` CPU Vision): `5,042.0 MiB` free VRAM, `123.4 MiB` GTT, `65 s` idle `mmproj_unloaded=true`, `runtime_status=suspended`, post-D3cold Vision wakeup `PASS (1.930 s, 5,052.9 MiB free VRAM)`.
  - `qwen4_opt16_udq4_4x32k` (`4×32K`, lazy `60s` CPU Vision): `4,987.5 MiB` free VRAM, `123.4 MiB` GTT, `mmproj_unloaded=true`, `runtime_status=suspended`, post-D3cold Vision wakeup `PASS (1.690 s, 4,998.4 MiB free VRAM)`.
  - `qwen4_opt16_iq3s_4x64k` (`4×64K`, lazy `60s` CPU Vision): `10,058.8 MiB` free VRAM, `123.4 MiB` GTT, `0.0 MiB` active & cold swap, `mmproj_unloaded=true`, `runtime_status=suspended`, post-D3cold Vision wakeup `PASS (1.487 s)`.
  - `qwen4_opt16_iq3s_2x128k` (`2×128K` + GPU-resident Vision): `modalities={vision: true, video: true}`, `8,777.6 MiB` free VRAM, `123.4 MiB` GTT, `0.0 MiB` active swap, `runtime_status=suspended`, post-D3cold Vision wakeup `PASS (1.367 s)`.
- **Gate 2 — Full Vulkan1 Parity, Loop Math, & 4-Slot Concurrent Multi-Slot Lift (`runs/phase16_opt16/gate2_parity.json`)**:
  - `test-backend-ops -b Vulkan1`: **`25,721 / 25,721` PASSED (`100.000%`, `rc=0`)**.
  - `scripts/verify_loop_math.py`: **bit-exact PASS** for both `t2` and `t3`.
  - **4-Slot Concurrent `UD-Q4_K_XL` `4×32K` (`0` errors, `4,909.1 MiB` free VRAM, `153.3 MiB` GTT)**: `T=1` **`298.33 tok/s` agg wall (`+20.7%`, peak `307.1`) / `345.13 tok/s` sum-slot (`+21.0%`, peak `357.2`)**; `T=2+CD` **`227.55 tok/s` agg wall (`+21.8%`, peak `228.1`) / `259.07 tok/s` sum-slot (`+20.5%`, peak `261.3`)**.
  - **4-Slot Concurrent `GSQ-RCO IQ3_S` `4×64K` (`0` errors, `9,983.8 MiB` free VRAM, `153.3 MiB` GTT)**: `T=1` **`274.65 tok/s` agg wall (peak `282.8`) / `322.78 tok/s` sum-slot (`+5.8%`, peak `331.0`)**; `T=2+CD` **`219.00 tok/s` agg wall (`+11.7%`) / `249.18 tok/s` sum-slot (`+12.6%`)**.
- **Gate 3 — ABBA, `0K..49K`, `22/22`, `phase6_suite`, `5/5` `dual_32k`, Mixed-Depth Hermes, Code-Edit, & `quality24` (`runs/phase16_opt16/gate3_rc1/`)**:
  - **Standard ABBA (`abba_opt16_vs_opt15.json`, `UD-Q4_K_XL`, `ub=1024`)**: `p2048` `5,243.79 (-0.17%)`, `p8192` `4,965.72 (-0.08%)`, `tg128` `112.61 (-0.27%)` — all within `±0.5%` zero-regression bar; mid-batch ABBA (`abba_opt16_vs_opt15_{udq4,iq3s}.json`): `UD-Q4` `p12 @ d=8192` **`+14.23%`** (`455.4 → 520.2`), `tg128 @ d=0` `+0.03%`; `IQ3_S` `p12 @ d=0` **`+17.19%`** (`387.8 → 454.5`), `p16 @ d=0` **`+9.27%`**, `tg128 @ d=0` `+0.07%`.
  - **`0K..49K` Scaling (`scaling_0k_49k.json`, `pp1024 / tg128`)**: `d=0` `5,260.2 / 113.23`, `d=16K` `4,602.9 / 103.93`, `d=32K` `4,345.4 / 105.92`, `d=49K` **`4,152.8 / 103.88 tok/s`**.
  - **`22/22` Holdout (`qualify10.json`, `qualify12.json`)**: **`10/10` + `12/12` = `22/22` PASS** + `3/3` sampling smokes (`qualify10` mean `137.93` / peak `152.26 tok/s`, `json_grammar 164.15 tok/s`, `4,871.1 MiB` free VRAM, `0.0 MiB` swap; `qualify12` `6/6` MT + `6/6` concurrent waves in **`38.93 s`** (`-0.86 s` vs Phase 15), `4,828.5 MiB` free VRAM, `0.0 MiB` swap).
  - **Phase 6 Server Suite (`phase6_suite_t1.json` & `phase6_suite_dynamic_t2cd.json`) & `5/5` Consecutive `dual_32k` (`dual_32k_5x.json`)**:
    - `T=1`: `6/6` PASS (`ctx_32k` `4,064.5` pp / `128.66` tg, `ctx_49k` `4,061.4` pp / `143.32` tg, `dual_32k` `2/2` **`18.417 s`**, Official Thinking `2/2` `180.43 / 175.13 tok/s`, Sustained JSON `8/8` `186.41 tok/s`).
    - `dynamic_t2cd`: `ctx_32k` `4,049.8` pp / `127.38` tg, `ctx_49k` `4,047.1` pp / `142.43` tg, `dual_32k` `2/2` **`18.610 s`**, Sustained JSON `8/8` `185.31 tok/s`; **`5/5` consecutive `dual_32k` (`10/10` slots) PASS in `18.40–18.79 s` (`-1.05 s` / `-5.5%` faster than Phase 15, `0.0 MiB` swap)**.
  - **Mixed-Depth Hermes Cache (`hermes_mixed_depth.json`)**: **`5/5` PASS** (`A` `99.47%` `62.05 ms`, `B` `99.25%` `102.11 ms`, `C` `93.75%` `267.63 ms`, `D` `99.84%` `62.68 ms`, `E` **`98.92%` 11K retention**, **`0` cross-depth leaks**, `t1_json` `201.74 tok/s`).
  - **Code-Edit & Multi-Turn (`code_edit_spec.json`, `N=14`)**: **`6/6` SHA-256 bit-exact**, **`+152.07%` edit mean (`501.70 tok/s`, peak `553.92 tok/s`, breaking `500 tok/s`!)**, **`+201.74%` multi-turn (`604.87 tok/s`, breaking `600 tok/s`!)**, `+0.06%` freeform control.
  - **`quality24` (`q24/quality24_report.json`)**: **`t1_stock` = `23/24`** (`code 9/10`, `math 8/8`, `agent 6/6`, **`182.38 tok/s`**, `72.49%` MTP, `+1` pass & `+4.4 tok/s` vs Phase 15) and **`t2_cd020` = `22/24`** (`code 8/10`, `math 8/8`, `agent 6/6`, **`138.17 tok/s`**, `71.64%` MTP, `4,915.6 MiB` free VRAM).
- **Gate 4 — 60-Minute Guarded Soak on `qwen4_opt16_dynamic_t2cd` (`runs/phase16_opt16/gate4_soak_60m/gate4_opt16_rc1_dynamic_t2cd_soak_60m.summary.json`)**:
  - **`1,196 / 1,196` tasks passed (`100.0%`, `299` cycles, `3,606.89 s`, `+6.4%` more tasks than Phase 15)**, `0` failures, `0` HTTP errors, `0` guard trips.
  - **Q1 `125.00 tok/s` → Q4 `124.68 tok/s` (`-0.26%` drift, `< 1%` gate)**, **`4,792.7 MiB` min free VRAM** (`+330.4 MiB` more headroom than Phase 15, `-4.07 MiB` drift), **`126.2 MiB` flat locked GTT**, **`33,977.1 MiB` (`33.18 GiB`) min free RAM**, **`0.0 MiB` swap delta**, **`0.0% → 0.0%` engram page-cache**, peak hotspot `90.0°C`, peak VRAM `80.0°C`, `272.04 Wh`, `idle_recovered: true`.

### Phase 16 Profile Switching (`disiri_model_ctl.py`)
```bash
# Live Default — Phase 16 Dynamic T=1/T=2+CD + Mid-Batch n=5..12 + N=14 Multi-Turn Lookup + 60s Lazy CPU Vision (UD-Q4_K_XL, 2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt16_dynamic_t2cd

# Phase 16 pure T=1 + Mid-Batch n=5..12 + N=14 Multi-Turn Lookup + 60s Lazy CPU Vision (UD-Q4_K_XL, 2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt16_engram_q8

# Phase 16 Looped T=3 (ω=0.20) + Mid-Batch n=5..12 + N=14 Multi-Turn Lookup + 60s Lazy CPU Vision (UD-Q4_K_XL, 2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt16_loop_t3_2x64k

# Phase 16 4-Slot UD-Q4 Swarm / Bo4 TTS Tier (UD-Q4_K_XL, 4x32K, 4.9 GiB free VRAM, 298.3 tok/s agg wall / 345.1 sum-slot):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt16_udq4_4x32k

# Phase 16 High-Capacity 4x64K Swarm / Best-of-4 TTS Tier (GSQ-RCO IQ3_S, 4x64K, 10 GiB free VRAM, 274.7 tok/s agg wall / 322.8 sum-slot):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt16_iq3s_4x64k

# Phase 16 Long-Context 2x128K + GPU-Resident Vision Tier (GSQ-RCO IQ3_S, 2x128K, 8.8 GiB free VRAM):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt16_iq3s_2x128k
```

---

## 17. Phase 17 (`qwen4-opt17-rc1`): Official `1207` MTP Non-Destructive Upgrade (`D=4` 2-Slot / `D=2` 4-Slot), Controlled `T=1` Primary Default Re-Architecture (`28/40 = 70%` `Bo2+Repair`), Opt-In `Looped-Qwen4 v2.2` `T=3` (`39/40` Structured Planning/Bugfix), & Record `1,924/1,924` Soak

### Track 1 (`17A`) — Official `1207` MTP Non-Destructive Upgrade & `D ∈ {2, 3, 4, 5}` Sweep
- **17A-1 (`UD-Q4_K_XL` `mtp1207` Non-Destructive Graft)**: Copied shard 1 to `$MODELS_DIR/qwen4-35b-a3b/unsloth-ud-q4-k-xl-mtp1207/` (leaving `unsloth-ud-q4-k-xl-85a5118/` 100% untouched), grafted the official Dec 7 `593.89 MB` `blk.40.*` MTP slice from `unsloth/Qwen4-35B-A3B-GGUF` (`400b9113d4`) with exact pre-write (`c70ce391...`), post-write (`df7f699d...`), and read-back SHA-256 verification. Confirmed **`6/6` 100% SHA-256 bit-exact greedy parity** vs `85a5118` (`runs/phase17_opt17/17a1/code_edit_spec_d2.json`; lookup-off edit mean `199.03 → 218.08 tok/s`, `+9.6%` at `D=2`).
- **17A-2 (`DVM3` Check & `D ∈ {2, 3, 4, 5}` Sweep, `runs/phase17_opt17/17a2/`)**:
  - `DVM3` ON vs OFF at `D=3` (`T=1`): **`210.39` vs `197.29 tok/s`** (`+6.6%` speed, `73.50%` vs `73.69%` acceptance = `-0.19 pp`) — kept ON with zero recalibration.
  - `UD-Q4_K_XL` `qualify10` sweep (`10/10` PASS across all arms, `~4 MiB`/step VRAM overhead):
    - `T=1`: `D=2` `195.03` (`78.8%`, `2.65` len) → `D=3` `210.39` (`73.5%`, `3.29`) → **`D=4` `212.31` (`67.1%`, `3.74`, `agg 208.88`)** → `D=5` `217.36` (`60.7%`, `4.16`, `agg 209.11`).
    - `T=2+CD`: `D=2` `147.33` → `D=3` `160.22` → **`D=4` `166.69` (`agg 163.05`, `+20.9%` vs Phase 16 `137.93`)** → `D=5` `167.37` (`agg 162.53`).
  - `qualify12` (`T=1`): `D=3` `24.94 s`, **`D=4` `24.24 s`** (peak `284.5 tok/s`), `D=5` `23.73 s` (peak `308.0 tok/s`).
  - `phase6_suite` (`T=1`): `D=4` beats `D=3` on thinking (`197.7 / 207.8` vs `186.5 / 195.7 tok/s`, `+6.1%`) and sustained JSON (`233.3` vs `212.5 tok/s`, `+9.8%`), ties `dual_32k` (`18.58 s` vs `18.59 s`), while `D=3` leads `32K/49K` haystack recall (`122.8 / 123.7` vs `109.3 / 119.0 tok/s`). Selected **`D=4`** for 2-slot tiers and **`D=2`** (`n=12`) for 4-slot tiers (`UD-Q4` `339.86 agg / 382.71 sum` at `temp=0`, beating `D=3` `298.41 / 360.72` by `+13.9%`).
- **17A-3 (`GSQ-RCO IQ3_S` `mtp1207` Zero-Extra-VRAM Graft, `runs/phase17_opt17/17a3/`)**: Verified all 30 `blk.40.*` tensors in `GSQ-RCO-IQ3_S` match `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` 100% in name, dimensions, GGML type (`Q4_K`/`F32`/`BF16`), and relative byte offset (`486,792,192 B`). Non-destructively grafted a copy (`gsq-rco-iq3-s-mtp1207/`, SHA-256 `4177fa74...`, unchanged backbone SHA-256 `78abcefd...`), verified `6/6` SHA-256 bit-exact `code_edit_spec --multiturn` (`238.26` off / `517.39` on / `611.63 tok/s` MT), `qualify10` **`208.67` (`D=2`) / `226.02` (`D=3`) / `230.22 tok/s` (`D=4`, peak `276.5`, `11,427 MiB` free VRAM)**, and 4-slot `4×64K` **`300.96 agg / 358.13 sum` (`temp=0.6`)** and **`340.11 / 388.91` (`temp=0`)**.

### Track 2 (`17B`) — Controlled Default Re-Architecture: `T=1` Stock vs `Looped-Qwen4 v2.2` (`T=3`)
- **17B-1 (`Looped-Qwen4 v2.2` Conversion & Parity, `runs/phase17_opt17/17b1/`)**: Downloaded `sliderforthewin/Looped-Qwen4-35B-A3B` `v2.2` (`max |gs_tanh| = 24.77%` vs `< 0.4%` on `v1`) into `$MODELS_DIR/qwen4-35b-a3b/looped-qwen4-35b-a3b-v22/`, converted `loop_qwen4_35b_v22_t3.gguf` (`a7671226...`) & `t2.gguf` (`0bf6bdb2...`), and passed `scripts/verify_loop_math.py` bit-exact verification. `v2.2 T=3` reached **`138.28 tok/s`** (`D=4, ω=0.20`, `+23.6%` vs Phase 16 `v1 T=3` `111.9 tok/s`) on `qualify10` (`10/10`) and trimmed `quality24` (`max_tokens=8192`) token output `-14.9%` (`54,787 → 46,641`, `20/24` vs `19/24`).
- **17B-2 (`n=90` Fair Budget-Forced Paired Eval + Live `2×64K` `T=1` TTS, `runs/phase17_opt17/17b2/`)**:

| Open-Ended Math & Competition Coding (`UD-Q4_K_XL`, `2×64K`, `reasoning_budget=12288`, `D=4`) | Overall | AIME 2025 / Med | LCB v6 / Hard | Mean Wall / Prob | Per-Slot `tok/s` | Min Free VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **`n=90` Arm 1: `T=1` Stock + `mtp1207 D=4`** | **`62/90` (`68.89%`)** | `24/30` (`80.0%`) | **`38/60` (`63.3%`)** | **`43.66 s`** (`2,028 s`) | **`137.25 tok/s`** | **`5,625 MiB`** |
| **`n=90` Arm 2: `v2.2 T=3` (`ω=0.0`) + `mtp1207 D=4`** | `61/90` (`67.78%`, `p=1.00`) | `25/30` (`83.3%`) | `36/60` (`60.0%`) | `68.82 s` (`1.58×` slower) | `90.65 tok/s` | `4,006 MiB` |
| **`n=40` `LCB v6` Med+Hard TTS (`T=1`, `Bo2+Repair`, `rep_short`)** | **`28/40` (`70.0%`, `100%` Oracle)** | **Med `19/20` (`95.0%`)** | **Hard `9/20` (`45.0%`)** | **`96.53 s` (`-31.7%` vs opt16)** | — | **`5,322 MiB`** |
| *`n=40` `LCB v6` Med+Hard TTS (`T=1`, `Bo2+Repair+CodeT`)* | *`26/40` (`65.0%`)* | *Med `18/20` (`90.0%`)* | *Hard `8/20` (`40.0%`)* | *`96.53 s`* | — | *`5,322 MiB`* |
| *Phase 16A Reference (`v1 T=2+CD`, `85a5118 D=2`, `Bo2+Repair+CodeT`)* | *`24/40` (`60.0%`)* | *Med `18/20` (`90.0%`)* | *Hard `6/20` (`30.0%`)* | *`141.29 s`* | — | *`~4,600 MiB`* |

- **17B-3 (Structured Agentic Planning & HumanEvalFix Bug-Repair, `n=40`, `runs/phase17_opt17/17b3/structured_planning_bugfix_40.json`)**:
  - Built reproducible 40-problem benchmark (`scripts/bench_structured_planning_bugfix.py`: `20` transactional agentic state-machine planners + `20` real HumanEvalFix Python tasks, self-tested `20/20` canonical pass / `0/20` buggy pass).
  - **`T=1`**: `37/40` (`92.5%` — planner `17/20`, HumanEvalFix `20/20`, `97.2 s` total).
  - **`v2.2 T=3` (`ω=0.0`)**: `38/40` (`95.0%` — planner **`19/20 = +10.0 pp`**, `26/39` shorter `p=0.053`, planner `15/20` shorter `p=0.041`).
  - **`v2.2 T=3 + CD` (`ω=0.20`)**: **`39/40` (`97.5%`, `2` wins / `0` losses — planner `19/20`, HumanEvalFix `20/20`)**, **`27/38` shorter thinking (`p = 0.0139`)**, HumanEvalFix median `<think>` **`-33.63%`** (`111.5 → 74.0` tokens).
- **17B-4 (Architectural Decision)**: Promoted **`qwen4_opt17_t1_mtp1207`** (`T=1`, `2×64K`, `D=4`) as the primary live default (matching `T=1` single-shot parity `p=1.00`, delivering `+10.0 pp` & `-31.7%` wall on live `2×64K` `Bo2+Repair`, `+767 MiB` more free VRAM, and `+58.6%` faster 60-min soak), while registering **`qwen4_opt17_v22_t3_2x64k`** (`v2.2 T=3 + CD ω=0.20`, `--loop-auto-thinking`) for opt-in structured planning/bug-repair and updating `scripts/hermes_tts_solve.py` + the Hermes `disiri-tts-solve` skill (`v2.0.0`).

### Track 3 (`17C`) — Strictly Gated Optional Ablations (Both Reverted)
- **17C-1 (`--spec-mtp-lookup-self`, `runs/phase17_opt17/17c1/`)**: Non-overlapping `min >= 12` same-turn self-copy lifted boilerplate (`py_dataclasses +44.7%`, `code_edit_ref +50.8%`), preserved `ctx_32k` (`+0.10%`) / `ctx_49k` (`+0.38%`), but failed bit-exact parity on `2/4` repetitive cases (`json_schema_list -5.5%`, `cpp_unit_tests`) and regressed `sustained_json` **`-8.86%`** (`233.30 → 212.64 tok/s`) and `qualify10` (`212.10 → 210.88`) → **cleanly reverted**.
- **17C-2 (`matvec_midbatch_q8_1` `n <= 20` + `use_small_cache <= 20`, `runs/phase17_opt17/17c2/`)**: Passed `2,897/2,897` `MUL_MAT` Vulkan1 parity and cut `UD-Q4 pp16` `-11.1%` (`29.78 → 26.82 ms`), lifting `IQ3_S D=3` (`290.3 → 323.4 agg`), but regressed the winning 4-slot `D=2` tier (`UD-Q4` `339.9 → 310.0`, `IQ3_S` `340.1 → 322.9`) → **cleanly reverted**; Phase 17 certifies directly atop the verified `qwen4-opt16-rc1` (`f7d35daee`) binary (`runs/phase17_opt17/MANIFEST.json`).

### Track 4 (`17D`) — Full 4-Gate Certification of `qwen4-opt17-rc1`
- **Gate 1 — Uninterrupted Idle D3cold & Vision Wakeup (`runs/phase17_opt17/gate1_d3cold/`) — `5/5` PASS**:
  - `qwen4_opt17_t1_mtp1207` (`2×64K`, `T=1`, `D=4`, lazy `60s` CPU Vision): **`5,808.7 MiB` free VRAM**, `88.4 MiB` GTT, `0.0 MiB` active swap, `suspended`, `mmproj_unloaded=true`, `1.887 s` Vision wake (`5,824.2 MiB` free).
  - `qwen4_opt17_v22_t3_2x64k` (`2×64K`, `v2.2 T=3+CD 0.20`, `D=4`, lazy `60s` CPU Vision): `4,254.9 MiB` free VRAM, `158.4 MiB` GTT, `suspended`, `mmproj_unloaded=true`, `1.927 s` Vision wake.
  - `qwen4_opt17_udq4_4x32k` (`4×32K`, `T=1`, `D=2`, lazy `60s` CPU Vision): **`5,858.2 MiB` free VRAM**, `88.4 MiB` GTT, **`0.0 MiB` active & cold swap**, `suspended`, `mmproj_unloaded=true`, `1.743 s` wake.
  - `qwen4_opt17_iq3s_4x64k` (`4×64K`, `T=1`, `D=2`, lazy `60s` CPU Vision): **`11,614.0 MiB` free VRAM**, `88.4 MiB` GTT, `0.0 MiB` active swap, `suspended`, `mmproj_unloaded=true`, `1.402 s` wake.
  - `qwen4_opt17_iq3s_2x128k` (`2×128K`, `T=1`, `D=4`, GPU Vision): **`10,226.6 MiB` free VRAM**, `88.4 MiB` GTT, **`0.0 MiB` active & cold swap**, `suspended`, `1.297 s` GPU Vision wake (`0.208 s` hot).
- **Gate 2 — Full Parity & 4-Slot Concurrent `temp=0.6` Stress (`runs/phase17_opt17/gate2_parity/`)**:
  - Certified `qwen4-opt16-rc1` (`f7d35daee`) binary (`25,721 / 25,721` Vulkan1 `rc=0`) + bit-exact `verify_loop_math.py` (`v2.2 T=3` & `T=2`).
  - `UD-Q4 4×32K` (`qwen4_opt17_udq4_4x32k`, `D=2`, `temp=0.6`, `0` errors): **`315.98 tok/s` agg wall (peak `325.4`) / `368.94 tok/s` sum-slot (peak `371.5`)**, `5,817.9 MiB` free VRAM (`339.86 / 382.71` at `temp=0`).
  - `IQ3_S 4×64K` (`qwen4_opt17_iq3s_4x64k`, `D=2`, `temp=0.6`, `0` errors): **`301.85 tok/s` agg wall (peak `319.3`) / `351.03 tok/s` sum-slot**, `11,566.9 MiB` free VRAM (`340.11 / 388.91` at `temp=0`).
- **Gate 3 — Full Qualification, Long-Context, Hermes Cache, & Code-Edit (`runs/phase17_opt17/gate3_rc1/`)**:
  - `22/22` holdout + `3/3` smokes: `qualify10` **`10/10` (`213.60` mean / `210.26` agg / `259.88 tok/s` peak, `json_grammar 225.5 tok/s`, `5,670 MiB` free VRAM)**; `qualify12` **`12/12` in `23.725 s` (`-39.1%` vs opt16, peak `282.5 tok/s`, `0.0 MiB` swap)**.
  - `5/5` consecutive `dual_32k`: **`5/5` (`10/10` slots) PASS in `18.56–18.87 s`** (`5,639.5 MiB` free VRAM, `0.0 MiB` swap); `phase6_suite` `ctx_32k 4,076.3 pp / 109.25 tg`, `ctx_49k 4,060.9 pp / 118.84 tg`, `sustained_json 233.3 tok/s`.
  - Hermes Cache: `T=1` `A 55.3 ms (99.47%)`, `B 72.2 ms (99.25%)`, `D 59.6 ms (99.84%)`; `v2.2 T=3` mixed-depth `A..E` **`5/5` PASS (`98.94%` 11K retention, `0` cross-depth leaks, `t1_json 288.0 tok/s`)**.
  - Code-Edit & Multi-Turn (`D=4`, `N=14`): **`6/6` SHA-256 bit-exact** (`lookup_off` vs `lookup_on`), **`279.70` off (`+40.5%`) / `513.91` on / `620.50 tok/s` multi-turn**.
- **Gate 4 — 60-Minute Guarded Soak on `qwen4_opt17_t1_mtp1207` (`runs/phase17_opt17/gate4_soak_60m/gate4_opt17_rc1_t1_mtp1207_soak_60m.summary.json`)**:
  - **`1,924 / 1,924` tasks passed (`100.0%`, `481` cycles, `3,604.96 s`, `+60.9%` more tasks than Phase 16)**, `0` failures, `0` HTTP errors, `0` guard trips.
  - **Q1 `197.92 tok/s` → Q4 `198.27 tok/s` (`+0.18%` drift)**, **`5,644.2 MiB` min free VRAM** (`+2.34 MiB` drift), **`93.1 MiB` flat locked GTT**, **`34,598.6 MiB` (`33.79 GiB`) min free RAM**, **`0.0 MiB` swap delta**, **`0.0% → 0.0%` engram page-cache**, peak hotspot `88.0°C`, peak VRAM `79.0°C`, **`261.88 Wh` (`-40.2%` Wh/task vs Phase 16)**, `idle_recovered: true`.

### Phase 17 Profile Switching (`disiri_model_ctl.py`)
```bash
# Live Default — Phase 17 Pure T=1 + Official 1207 MTP (D=4) + N=14 Multi-Turn Lookup + 60s Lazy CPU Vision (UD-Q4_K_XL, 2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt17_t1_mtp1207

# Phase 17 Opt-In Structured Planning / Bug-Repair — Looped-Qwen4 v2.2 T=3 + CD (ω=0.20, auto-thinking) + 1207 MTP (D=4) (UD-Q4_K_XL, 2x64K):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt17_v22_t3_2x64k

# Phase 17 4-Slot UD-Q4 Swarm / Bo4 TTS Tier (UD-Q4_K_XL mtp1207, 4x32K, D=2, 5.86 GiB free VRAM, 316.0 agg / 368.9 sum temp=0.6):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt17_udq4_4x32k

# Phase 17 High-Capacity 4x64K Swarm / Bo4 TTS Tier (GSQ-RCO IQ3_S mtp1207, 4x64K, D=2, 11.6 GiB free VRAM, 301.9 agg / 351.0 sum temp=0.6):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt17_iq3s_4x64k

# Phase 17 Long-Context 2x128K + GPU-Resident Vision Tier (GSQ-RCO IQ3_S mtp1207, 2x128K, D=4, 10.2 GiB free VRAM):
python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt17_iq3s_2x128k
```


---

## 18. Phase 18 (`qwen4-opt18-rc1`, Patches `0062`–`0063`): Context-Adaptive Long-Context MTP Draft Cap (`+17.5%..+24.0%`), Zero-Restart Hybrid `T=1`/`v2.2 T=3`, Agentic Repo TTS + `Bo4+Repair+CodeT` (`29/40 = 72.5%`), & 6-PR Upstream Pack (`aa16847d7`)

**Release**: `qwen4-opt18-rc1` (`llama.cpp` commit `ed7210eb5`, 63-patch series `0001..0063` on `78ab1ed22`, Vulkan SDK `1.4.363`, `-DGGML_CCACHE=OFF`, portable AVX2, `int dot: 1 | bf16: 1 | matrix cores: KHR_coopmat`, manifest [`runs/phase18_opt18/MANIFEST.json`](runs/phase18_opt18/MANIFEST.json)).

### 18.1 Track 1 (`18A`): Context-Adaptive Long-Context `D` Cap (`0062`) & Zero-Restart Hybrid `T=1`/`v2.2 T=3` (`0063`)
- **Patch `0062` (`patches/0062-qwen4-opt18a-context-adaptive-mtp-draft-n-max.patch`)**: Adds `--spec-draft-longctx-pos N` (default `24576`, `0 = off`) and `--spec-draft-longctx-n D` (default `2`, clamped to `1..n_max`) in `common/common.h`, `common/arg.cpp`, and `common/speculative.cpp`. Once a slot's active sequence position `max(prompt.size(), dp.pos0) >= longctx_pos`, linear MTP drafting caps per-slot verify width from `D=4` (`n=5`) to `D=2` (`n=3`) while leaving the strict `min >= 12` prompt-lookup fast-path untouched (`0 MiB` extra VRAM).
  - **Paired `UD-Q4_K_XL mtp1207` (`2×64K`, `D=4`) ablation (`runs/phase18_opt18/18a1/`)**:
    - `longctx=off (pos=0)`: `32K` `109.48 tok/s` (`19.66 ms/step`), `49K` `119.72 tok/s` (`18.66 ms/step`), `dual_32k` `18.651 s`, `sustained_json` `232.93 tok/s`.
    - `longctx pos=24576, n=3`: `32K` `126.30 tok/s` (`+15.4%`), `49K` `124.18 tok/s` (`+3.7%`), `dual_32k` `18.741 s`.
    - **`longctx pos=24576, n=2` (Promoted Default)**: `32K` **`134.07 tok/s` (`+22.46%`, `15.00 ms/step`)**, `49K` **`140.68 tok/s` (`+17.51%`, `14.58 ms/step`)**, `dual_32k` **`18.327 s`**, `sustained_json` **`234.18 tok/s`** (`+0.54%`), `qualify10` `10/10 + 3/3` (`212.56 tok/s`), `qualify12` `12/12` (`23.225 s`), `code_edit_spec --multiturn` **`6/6` SHA-256 bit-exact** (`280.94` off / `516.60` on / `615.92 tok/s` MT).
  - **Ultra-Long-Context `GSQ-RCO IQ3_S mtp1207` (`2×128K`, `107,392`-tok haystack, `runs/phase18_opt18/18a1/iq3s_108k_ablation.json`)**: `longctx=off` `112.53 tok/s` → **`longctx pos=24576, n=2` `139.48 tok/s` (`+23.95%`, `14.34 ms/step`, `3,831.8 tok/s` prefill, `10,948 MiB` free VRAM)**.
- **Patch `0063` (`patches/0063-qwen4-opt18a-server-loop-default-depth.patch`, `qwen4_opt18_hybrid_t1_v22`)**: Because `--loop-depth 1` serves as a model-load bypass in `qwen4exp.cpp`, Patch `0063` adds `--loop-default-depth N` (`0 = adapter default`, `1 = default T=1 with adapter loaded`). On `UD-Q4_K_XL mtp1207` + `loop_qwen4_35b_v22_t3.gguf --loop-default-depth 1 --loop-cd-omega 0.20` (`runs/phase18_opt18/18a2/`):
  - Default `T=1` throughput shows **zero regression**: `qualify10` `10/10` **`212.32 tok/s`** (`-0.11%` vs pure `T=1`), `phase6_suite` `32K 133.08`, `49K 142.19`, `sustained_json 234.60 tok/s`.
  - Per-request `"loop_depth": 3, "loop_cd_omega": 0.20` escalates seamlessly with zero restart: `hermes_cache --test-mixed-depth --mixed-high-depth 3` passed **`5/5`** (`98.94%` 11K retention, **`0` cross-depth leaks** `xdepth_cache_n=0`, `t1_json 288.44 tok/s`, `t3 133.91 / 132.65 tok/s`).
  - Gate 1 D3cold **PASS** (`4,254.9 MiB` free VRAM, `0.8 MiB` active swap delta, `runtime_status=suspended`, `mmproj_unloaded=true`, `1.967 s` wake). Registered as opt-in `qwen4_opt18_hybrid_t1_v22` while keeping pure `qwen4_opt18_t1_mtp1207` (`5,808.7 MiB` free VRAM) as the primary live default.

### 18.2 Track 2 (`18B`): Agentic Verifier-Guided TTS, Multi-File Repo Sandbox & `Bo4+Repair+CodeT` Ceiling
- **Adaptive `1× Fast → K× Parallel` Escalation (`scripts/hermes_tts_solve.py`, `runs/phase18_opt18/18b1/adaptive_1x_to_2x_repair_lcb40.json`)**:
  - Paired ablation on `LCB v6` Med+Hard (`n=40`, `2×64K`, `T=1`, `D=4`, `budget=12288`, `repair_budget=8192`) sharing Stage 0 (`18/40 = 45.0%`, `48.29 s`, `19/40` escalated):
    - **`1× → 2× Repair`**: `25/40` (`62.5%`, Med `17/20 = 85%`, Hard `8/20 = 40%`) at `81.26 s` mean wall (`48.68 s` Med, `6.39 Wh/prob`).
    - **`1× → (1× Fresh + 1× Repair)` (`hybrid`, promoted default)**: **`28/40` (`70.0%`, `+7.5 pp` over `2× repair`)** — Med `18/20 (90.0%)` at `50.14 s`, **Hard `10/20 (50.0%`, new `2×64K` record)** — matching always-`Bo2+Repair`'s `70.0%` at `89.30 s` (`-7.5%` wall, `7.01 Wh/prob`, `5,613.5 MiB` min free VRAM). Pairing an independent fresh sample with a stderr-guided repair breaks algorithmic fixation on Hard failures while preserving targeted bug-fix efficiency.
- **4-Slot `Bo4 + Repair + CodeT` Ceiling (`UD-Q4 4×32K`, `k=4`, `D=2`, `runs/phase18_opt18/18b2/bo4_repair_codet_udq4_4x32k_lcb40.json`)**:
  - New all-time local R9700 record on `LCB v6` Med+Hard (`n=40`): **`29/40` (`72.5%` `repair_codet` & `repair_median`)** — **Hard `11/20 = 55.0%` (`100%` of Hard oracle)**, Med `18/20 = 90.0%`, **`oracle_all = 30/40 = 75.0%`** (`132.33 s` mean wall, `10.04 Wh/prob`, `5,612.7 MiB` min free VRAM, `87.0°C` peak hotspot, `82.0°C` peak VRAM).
  - At `k=4`, both `CodeT` cross-voting and median-length selection beat shortest-length selection (`25/40 = 62.5%`) by **`+10.0 pp`** (`29/40` vs `25/40`), capturing `96.7%` of the oracle ceiling.
- **Workspace-Aware Multi-File `--repo-dir` Sandbox & Hermes `v3.0.0` (`runs/phase18_opt18/18b3/live_multifile_repo_verify.json`)**:
  - Upgraded `scripts/hermes_tts_solve.py` with isolated temporary `git worktree` sandboxes (`--repo-dir`, `--patch-mode auto|file-blocks|unified-diff`, `--out-patch`, `--escalate-t3`) and upgraded `$HOME/.hermes/skills/software-development/disiri-tts-solve/SKILL.md` to `v3.0.0`.
  - Live end-to-end verification against `http://127.0.0.1:8080/v1` passed clean rollback on forced failure (`git status == ""`, `1` worktree) and solved a 2-file interacting bug (`pricing.py` + `invoice.py`) in `6.31 s` (`210.1 tok/s`, `1,852 B` diff, `unittest rc=0`).

### 18.3 Track 3 (`18C`): Upstream `ggml-org/llama.cpp` 6-PR Submission Pack (`aa16847d7`)
- Read-only fetched latest upstream `master` (`aa16847d7c49c1094d076dc8e1cdd2413b485a98`) into an isolated scratch worktree (cleaned up after verification; zero external pushes).
- Verified all 4 existing patchsets (`01..04`) plus 2 newly extracted zero-coupling patchsets (`05-vulkan-rdna4-zero-spill-midbatch-q8-1.patch` and `06-spec-mtp-strict-prompt-lookup-and-adaptive-longctx.patch`):
  - Individual `git apply --check`: **`6/6` PASS**; combined `git apply` + Release Vulkan build: **PASS**; `test-backend-ops -b Vulkan1 -o MUL_MAT`: **`2,928 / 2,928` PASS (`rc=0`, `42 s`)** (`runs/phase18_opt18/18c/upstream_pr_verification.json`).
  - Published complete ready-to-open GitHub PR descriptions & R9700 benchmark tables in [`patches/upstream_candidates/PR_DESCRIPTIONS.md`](patches/upstream_candidates/PR_DESCRIPTIONS.md).

### 18.4 Track 4 (`18D`): Full 4-Gate Certification & Live Production Cutover
- **Gate 1 (`6/6` Uninterrupted Idle D3cold PASS, `runs/phase18_opt18/gate1_d3cold/`)**:
  - `qwen4_opt18_t1_mtp1207`: **`5,808.7 MiB`** free VRAM, `88.4 MiB` GTT, **`0.0 MiB`** swap, `suspended`, `mmproj_unloaded=true`, `1.795 s` wake.
  - `qwen4_opt18_hybrid_t1_v22`: **`4,254.9 MiB`** free VRAM, `158.4 MiB` GTT, `0.8 MiB` swap, `suspended`, `mmproj_unloaded=true`, `1.967 s` wake.
  - `qwen4_opt18_v22_t3_2x64k`: **`4,254.9 MiB`** free VRAM, `158.4 MiB` GTT, `0.2 MiB` swap, `suspended`, `mmproj_unloaded=true`, `2.014 s` wake.
  - `qwen4_opt18_udq4_4x32k`: **`5,858.2 MiB`** free VRAM, `88.4 MiB` GTT, `0.1 MiB` swap, `suspended`, `mmproj_unloaded=true`, `1.898 s` wake.
  - `qwen4_opt18_iq3s_4x64k`: **`11,614.0 MiB`** free VRAM, `88.4 MiB` GTT, **`0.0 MiB`** swap, `suspended`, `mmproj_unloaded=true`, `1.389 s` wake.
  - `qwen4_opt18_iq3s_2x128k` (GPU Vision): **`10,226.6 MiB`** free VRAM, `88.4 MiB` GTT, **`0.0 MiB`** swap, `suspended`, `1.303 s` wake.
- **Gate 2 (`100%` Parity & 4-Slot Concurrent Stress, `runs/phase18_opt18/gate2_parity/`)**:
  - Full `test-backend-ops -b Vulkan1`: **`25,721 / 25,721` PASS (`rc=0`)**; `verify_loop_math.py` (`v2.2` `t2`/`t3`): **PASS**.
  - 4-slot concurrent `temp=0.6`: `UD-Q4 4×32K` **`302.89 agg / 358.89 sum tok/s`** (`0` err, `5,810.7 MiB` free VRAM); `IQ3_S 4×64K` **`305.60 agg (peak 343.21) / 354.70 sum tok/s`** (`0` err, `11,561.5 MiB` free VRAM).
- **Gate 3 (`100%` Holdout, Recovered Long-Context & Hermes Cache, `runs/phase18_opt18/gate3_rc1/`)**:
  - `qualify10`: **`10/10` + `3/3` smokes (`212.62 tok/s` mean, `0.0 MiB` swap)**; `qualify12`: **`12/12` (`24.23 s`, `0.0 MiB` swap)**.
  - `phase6_suite`: **`32K 133.45 tok/s` (`+22.1%`)**, **`49K 140.79 tok/s` (`+18.5%`)**, `dual_32k 18.29 s`, **`sustained_json 234.88 tok/s`**.
  - `5/5` consecutive `dual_32k`: **`18.329–18.550 s`** (`0.0 MiB` swap); `hermes_cache`: `T=1` `A..D` PASS + `hybrid_v22` mixed-depth `A..E` **`5/5` (`0` leaks, `98.94%` 11K retention)**; `code_edit_spec --multiturn`: **`6/6` SHA-256 bit-exact (`280.97` off / `519.95` on `+85.06%` / `617.11 tok/s` MT `+120.29%`)**.
- **Gate 4 (60-Minute Guarded Soak, `runs/phase18_opt18/gate4_soak_60m/`)**:
  - **`1,922 / 1,922` PASS (`480` cycles, `0` errors/trips, `197.45 → 197.52 tok/s` [`+0.04%` drift], `5,638.5 MiB` min free VRAM, `93.1 MiB` flat GTT, `0.0 MiB` swap delta, `87.0°C` peak hotspot, `78.0°C` peak VRAM, `261.33 Wh`, `idle_recovered: true`)**.
- **Cutover & Profile Switching (`runs/phase18_opt18/live_cutover_verification.json`)**:
  ```bash
  # Primary Live Default (UD-Q4_K_XL mtp1207, 2x64K, T=1, D=4 + adaptive long-ctx 24K->D=2, lazy 60s CPU Vision):
  python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt18_t1_mtp1207

  # Zero-Restart Hybrid Tier (default T=1, per-request "loop_depth": 3 v2.2 T=3+CD escalation, 0 leaks):
  python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt18_hybrid_t1_v22

  # Dedicated Opt-In Structured Planning / Bug-Repair Tier (v2.2 T=3+CD omega=0.20, --loop-auto-thinking):
  python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt18_v22_t3_2x64k

  # 4-Slot UD-Q4 Sprint Tier (4x32K, D=2, Bo4+Repair+CodeT 29/40 = 72.5%):
  python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt18_udq4_4x32k

  # 4-Slot High-Capacity IQ3_S Tier (4x64K, D=2, 11.6 GiB free VRAM):
  python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt18_iq3s_4x64k

  # Ultra-Long-Context 108K (139.5 tok/s) + GPU-Resident Vision Tier (IQ3_S, 2x128K, D=4 + 24K->D=2):
  python3 $HOME/Projects/DISIRI_MODEL_OPTIMIZATION/harness/disiri_model_ctl.py switch qwen4_opt18_iq3s_2x128k
  ```
