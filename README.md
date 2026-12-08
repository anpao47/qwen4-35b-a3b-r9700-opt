# Qwen4-35B-A3B Optimization on AMD Radeon AI PRO R9700 (Vulkan / RDNA 4)

Performance optimization, Vulkan RDNA 4 kernel fusion, and 4-gate certification repository for running **Qwen4-35B-A3B** (`UD-Q4_K_XL` backbone + embedded `Q5_K` MTP in VRAM + `engram-Q8_0` in CPU RAM) on an **AMD Radeon AI PRO R9700** (`Navi 48 / RDNA 4 gfx1201`, `32 GiB` GDDR6, Mesa RADV `Vulkan1`) with `llama.cpp`.

See [`QWEN4_R9700_OPTIMIZATION_REPORT.md`](QWEN4_R9700_OPTIMIZATION_REPORT.md) for the complete Phases 1–18 engineering report and [`CAMPAIGN_PLAN.md`](CAMPAIGN_PLAN.md) for the campaign methodology and promotion gates.

---

## Certified Headline Results (`qwen4-opt10-rc1` vs Phase 9 `qwen4-opt9-rc1` vs Stock `llama.cpp` `78ab1ed22`)

Configuration: `2 × 64K` (`--ctx-size 131072 --parallel 2 -ctk q8_0 -ctv q8_0 --flash-attn on --load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50 --spec-type draft-mtp --spec-draft-n-max 2 --backend-sampling`), `LLAMA_MTP_DRAFT_VOCAB_MAP=profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin`, `GGML_VK_MMVQ_W32_MIN_N=2`.

| Metric | Stock Default (`mmap`) | Stock Best (`--load-mode none`, `D=2`) | Phase 9 `qwen4-opt9-rc1` | **Phase 10 `qwen4-opt10-rc1`** | Gain vs Phase 9 | Gain vs Best Stock |
|---|---:|---:|---:|---:|---:|---:|
| **`qualify10` Total Task Wall / Energy** | — | — | `15.81 s` / `1.592 Wh` | **`13.685 s` / `1.183 Wh`** | **`-13.4%` wall / `-25.7%` Wh** | — |
| **`qualify10` Mean / Peak / Peak MT Decode** | `86.29` / `102.71` | `133.20` / `149.26` | `185.39` / `202.41` / `196.27` | **`183.50` / `198.45` / `200.69 tok/s`** | **`+2.3%` peak MT** | **`+37.8%`** (`+112.7%` vs `mmap`) |
| **12K Context Prefill / Decode (`long_1`)** | `2,337` / `102.7` | `2,717` / `128.5` | `3,375.4` / `175.27` | **`3,682.1` / `170.55 tok/s`** | **`+9.1%` pp** | **`+35.5%` pp / `+32.7%` tg** |
| **Server `32K` Prefill / TTFT / Decode** | — | — | `3,194.1` / `10.217 s` / `139.93` (`14.71 ms`) | **`3,451.4` / `9.455 s` / `135.07 tok/s` (`14.89 ms`)** | **`+8.1%` pp / `-762 ms` TTFT** | — |
| **Server `49K` Prefill / TTFT / Decode** | — | — | `3,130.5` / `15.631 s` / `134.29` (`13.97 ms`) | **`3,374.8` / `14.500 s` / `141.16 tok/s` (`14.10 ms`)** | **`+7.8%` pp / `-1.13 s` TTFT / `+5.1%` tg** | — |
| **`dual_32k` Wall / Slot Streams** | — | — | `22.93 s` (`[135.61, 63.31]`) | **`21.133 s` (`[137.88, 76.05]`, `2/2` PASS)** | **`-7.8%` wall / `+20.1%` slow slot** | — |
| **Official Thinking / Sustained JSON (`phase6_suite`)** | — | — | `174.29` (`13.56 ms`) / `189.86` (`12.91 ms`) | **`174.12` (`13.28 ms`) / `192.63 tok/s` (`12.88 ms`)** | **`-0.28 ms` Think step / `+1.5%` JSON** | — |
| **JSON Grammar Smoke (`json_grammar`)** | — | — | `148.67 tok/s` | **`183.31 tok/s`** (`3/3` PASS) | **`+23.3%`** | — |
| **Hermes Warm Turn (`8.2K`, Non-Think / Think)** | — | — | `87.17` / `91.55 ms` (unpatched) | **`47.31` min (`63.5` mean) / `70.25 ms` (`>=99.25%` hit)** | **`-27%..-46%` warm TTFT** | — |
| **Hermes Sys-Prompt Mutation / `11.3K` Aux Isolation** | — | — | `0%` (`2,095 ms`) / Evicted (`4,536 ms`) | **`93.75%` (`250.5 ms`) / `99.84%` (`58.2 ms`, retained)** | **`8.4×` / `78.0×` faster** | — |
| **`qualify12` Extended Wall** | — | `36.67 s` | `28.23 s` (`12/12`) | **`26.429 s` (`12/12` PASS, `0.0 MiB` swap)** | **`-6.4%` wall** | **`-27.9%` wall** |
| **ABBA `llama-bench` `tg128` (`d=0` / `d=8192`)** | — | `89.87` / `85.86` | `114.34` / `108.64` (paired) | **`114.25` / `108.60 tok/s`** (`114.35`/`108.59` vs stock) | **Parity (`-0.08%` / `-0.03%`)** | **`+27.2%` / `+26.5%`** |
| **ABBA `llama-bench` `p2048` (`d=0` / `d=8192`)** | — | `3,770.6` / `3,266.6` | `4,540.6` / `3,913.9` (paired) | **`4,954.6` / `4,338.8 tok/s`** (`4,935.1`/`4,328.1` vs stock) | **`+9.1%` / `+10.9%`** | **`+30.9%` / `+32.5%`** |
| **ABBA `llama-bench` `p8192` (`d=0` / `d=8192`)** | — | `3,519.8` / `3,123.7` | `4,320.0` / `3,831.0` (paired) | **`4,707.6` / `4,159.4 tok/s`** (`4,689.4`/`4,146.3` vs stock) | **`+9.0%` / `+8.6%`** | **`+33.2%` / `+32.7%`** |
| **Long-Context `pp1024` Warm (`d=0` / `32K` / `49K`)** | — | — | `4,401.8` / `3,460.6` / `3,307.2` | **`4,915.6` / `3,752.1` / `3,568.2 tok/s`** (`tg128`: `109.2`/`107.0`) | **`+11.7%` / `+8.4%` / `+7.9%`** | `91.6%` of `d=0` `tg128` at `49K` |
| **Vulkan1 `test-backend-ops` Parity** | — | — | `25,721 / 25,721` | **`25,721 / 25,721` (`100%`)** | Full suite certified | Certified |
| **Held-Out Qualification + Smokes** | `10/10` | `22/22` | `22/22` + `3/3` | **`22/22` + `3/3` smokes (`0` hall.)** | Parity | Certified |
| **60-Minute Guarded Soak** | — | — | `1,577/1,577` (`161.38→161.79`, `+0.25%`) | **`1,662/1,662` (`163.22→163.26 tok/s`, `+0.02%`, `0.0 MiB` swap)** | **`+5.4%` tasks / `+1.1%` tok/s** | Certified |

---

## Phase 11 (`qwen4-opt11-rc1`): Opt-In Recurrent-Depth Looping (`Looped-Qwen4-35B-A3B`)

Patch `0040` adds zero-overhead opt-in recurrent-depth inference (`--loop-adapter <gguf>`, `--loop-depth`, `--loop-cd-omega`) for [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`22.5–22.8 MiB` zero-LoRA BF16 sidecar converted via `scripts/convert_loop_adapter_gguf.py`, looping `L12..27` with isolated virtual per-pass QSA KV/indexer/GDN states `L41..72`). When `--loop-adapter` is omitted (`T=1`), `qwen4-opt11-rc1` matches `qwen4-opt10-rc1` with **0% regression** (`tg128 @ d=0`: `114.29 → 114.36` `+0.07%`).

| Metric (Same `UD-Q4_K_XL` + `engram-Q8_0` + Stock `Q5_K` MTP `D=2`) | `T=1` (`qwen4-opt11-rc1`, `2×64K`) | **`T=2 + LoopCD (ω=0.20)` (`2×64K`, 4-Gate Certified)** | `T=3` (`2×48K`, Gate 1 Certified) |
|---|---:|---:|---:|
| **24-Problem 8K Eval (10 Hard Coding + 8 Math + 6 Agentic)** | `18/24` (`code 4/10`, `math 8/8`, `agent 6/6`) | **`22/24` (`code 8/10` `+40 pp`, `+4/-0` paired)** | **`22/24` (`code 8/10` `+40 pp`, `+4/-0` paired)** |
| **Stock `Q5_K` MTP Acceptance (`24`-prob suite)** | `67.32%` (`178.20 tok/s`) | **`70.46%` (`+3.14 pp`, `137.81 tok/s`, `-3.4%` tok)** | **`70.31%` (`+2.99 pp`, `111.67 tok/s`)** |
| **`qualify10` Mean / Peak / `qualify12` Peak MT Decode** | `183.50` / `198.45` / `200.69 tok/s` | **`139.83` / `148.78` / `151.58 tok/s` (`22/22` + `3/3` smokes)** | — |
| **Server `32K` / `49K` TTFT & Decode (`phase6_suite`)** | `9.46 s` / `14.50 s` (`135.1` / `141.2 tok/s`) | **`13.02 s` / `20.00 s` (`101.3` / `109.1 tok/s`, `2/2` PASS)** | `17.84 s` `32K` (`89.8 tok/s`) |
| **Official Thinking / Sustained JSON (`phase6_suite`)** | `174.12` / `192.63 tok/s` | **`133.31` / `143.70 tok/s` (`2.47 tok/step` JSON)** | — |
| **Hermes Multi-Turn Cache (Warm Non-Think / Think / Sys-Mut / Aux-Iso)** | `63.5` / `70.3 ms` / `93.8%` / `99.8%` | **`51.8` / `72.0 ms` / `93.75%` (`240 ms`) / `99.83%` (`56 ms`)** | — |
| **Gate 1 Idle D3cold (`18 s`, Free VRAM / GTT / RAM / Wake)** | `7,140 MiB` / `68 MiB` / `34.5 GiB` / `0.126 s` | **`4,663 MiB` / `95.3 MiB` / `34.3 GiB` / `0.178 s` (`0 MiB` swap)** | **`5,370 MiB` / `122.4 MiB` / `34.2 GiB` / `0.233 s`** |
| **Gate 4 60-Minute Guarded Soak** | `1,662/1,662` (`163.22→163.26`, `+0.02%`) | **`1,217/1,217` (`123.02→123.14 tok/s`, `+0.10%`, `0.0 MiB` swap, `98.2 MiB` locked GTT)** | — |

---

## Phase 18 (`qwen4-opt18-rc1`): Context-Adaptive Long-Context MTP Draft Cap (`+17.5%..+24.0%` at `32K–108K`), Zero-Restart Hybrid `T=1`/`v2.2 T=3`, Agentic Repo TTS + `Bo4+Repair+CodeT` (`29/40 = 72.5%` / `55%` Hard), & 6-PR Upstream Pack (`aa16847d7`)

Patches `0062`–`0063` (commit `ed7210eb5`, 63-patch series `0001..0063` on `78ab1ed22`, manifest `runs/phase18_opt18/MANIFEST.json`) close the final long-context throughput tradeoff, add zero-restart hybrid `T=1`/`v2.2 T=3` serving, ship workspace-aware multi-file repo TTS + 4-slot `Bo4+Repair+CodeT` scaling, and deliver a 6-PR upstream submission pack verified on latest `ggml-org/llama.cpp` `master`:

- **Track 1 (`18A` — Surgical Engine Polish: Patches `0062` & `0063`)**:
  - **Patch `0062` (`--spec-draft-longctx-pos 24576 --spec-draft-longctx-n 2`)**: Caps linear MTP drafting per slot from `D=4` to `D=2` once `max(prompt.size(), dp.pos0) >= 24576` while leaving the strict `min >= 12` prompt-lookup fast-path untouched (`0 MiB` VRAM change). Recovers and exceeds Phase 16 long-context speed: `UD-Q4` `32K` **`109.48 → 134.07 tok/s` (`+22.46%`)**, `49K` **`119.72 → 140.68 tok/s` (`+17.51%`)**, `dual_32k` **`18.65 → 18.33 s`**, and `GSQ-RCO IQ3_S 2×128K` `108K` haystack **`112.53 → 139.48 tok/s` (`+23.95%`, `10,948 MiB` free VRAM)** — with **`0.0%` short-context regression** (`qualify10 212.6 tok/s`, `sustained_json 234.9 tok/s`, `6/6` SHA-256 bit-exact `code_edit_spec` at `520.0` / `617.1 tok/s` MT) and **`25,721/25,721` Vulkan1 parity (`rc=0`)**.
  - **Patch `0063` (`--loop-default-depth 1`, `qwen4_opt18_hybrid_t1_v22`)**: Keeps `loop_qwen4_35b_v22_t3.gguf` loaded while defaulting both thinking and non-thinking requests to `T=1` (`212.32 tok/s` `q10`, `-0.11%` vs pure `T=1`; `32K 133.08`, `49K 142.19`, `JSON 234.60 tok/s`) and escalating seamlessly to `v2.2 T=3+CD (ω=0.20)` on explicit per-request `"loop_depth": 3` (`133.9 tok/s`) with **`5/5` Hermes mixed-depth (`98.94%` 11K retention, `0` cross-depth leaks)** and **Gate 1 D3cold PASS (`4,254.9 MiB` free VRAM, `0.8 MiB` swap)**.
- **Track 2 (`18B` — Agentic Verifier-Guided TTS, Multi-File Repo Sandbox & `Bo4+Repair+CodeT` Ceiling)**:
  - Upgraded `scripts/hermes_tts_solve.py` with adaptive `1× Fast → K× Parallel` escalation (`--escalate`, `--escalate-mix hybrid|repair`, `--escalate-t3`) and isolated multi-file **`--repo-dir`** `git worktree` sandboxing (`--patch-mode auto|file-blocks|unified-diff`, `--out-patch`, guaranteed zero-dirtying rollback on failure).
  - **Paired `LCB v6` Med+Hard (`n=40`, `2×64K`, `T=1`, `budget=12288`) ablation**: Adaptive `1× → (1× Fresh + 1× Repair)` (`hybrid`) scored **`28/40` (`70.0%`, `+7.5 pp` over `2× repair`'s `25/40 = 62.5%`)** — Med `18/20 (90.0%)` at `50.1 s`, Hard **`10/20 (50.0%`, new `2×64K` record)** — matching always-`Bo2+Repair`'s `70.0%` at `89.3 s` mean wall (`-7.5%`, `7.01 Wh/prob`, vs `81.3 s` / `6.39 Wh/prob` for `2× repair`).
  - **4-Slot `Bo4 + Repair + CodeT` (`UD-Q4 4×32K`, `k=4`, `D=2`, `n=40`)**: New all-time local R9700 record **`29/40` (`72.5%` `repair_codet` & `repair_median`, `+10.0 pp` over `repair_shortest`'s `25/40`)** — **Hard `11/20 (55.0%`, 100% of Hard oracle)**, Med `18/20 (90.0%)`, **`oracle_all = 30/40 (75.0%)`** (`132.3 s` mean wall, `5,612.7 MiB` min free VRAM, `87.0°C` peak hotspot).
  - Upgraded native Hermes skill (`disiri-tts-solve` `v3.0.0`) and verified live end-to-end multi-file repo bug fixing + clean failure rollback against `http://127.0.0.1:8080/v1` (`6.31 s` initial / `2.12 s` post-cutover, `unittest rc=0`, `0` leaked worktrees).
- **Track 3 (`18C` — Upstream `llama.cpp` 6-PR Submission Pack)**: Read-only verified all 6 standalone zero-coupling patchsets (`01..06` in `patches/upstream_candidates/`) against `ggml-org/llama.cpp` `master` (`aa16847d7`) — `6/6` clean `git apply --check`, clean combined Release build, **`2,928/2,928` `test-backend-ops -b Vulkan1 -o MUL_MAT` PASS (`rc=0`)**, and ready-to-open PR pack in [`patches/upstream_candidates/PR_DESCRIPTIONS.md`](patches/upstream_candidates/PR_DESCRIPTIONS.md).
- **Track 4 (`18D` — Full 4-Gate Certification & Live Cutover)**: **`6/6` Gate 1 D3cold PASS**, **Gate 2 `100%` PASS** (`25,721/25,721` Vulkan1 + `v2.2` math + 4-slot `UD-Q4 302.9/358.9` & `IQ3_S 305.6/354.7` `temp=0.6`, `0` err), **Gate 3 `100%` PASS** (`22/22` + `32K 133.5` / `49K 140.8` / `JSON 234.9` + `5/5 dual_32k` `18.33–18.55 s` + `6/6` bit-exact `code_edit_spec` `520.0`/`617.1 tok/s` MT), and **Gate 4 60-minute guarded soak `1,922/1,922` (`197.45 → 197.52 tok/s`, `+0.04%` drift, `5,638.5 MiB` free VRAM, `93.1 MiB` GTT, `0.0 MiB` swap, `261.33 Wh`)**. Live cutover verified on `qwen4_opt18_t1_mtp1207`.

| Metric (`qwen4-opt18-rc1`, `ed7210eb5`, 63-patch series `0001..0063`) | Phase 17 `qwen4-opt17-rc1` (`D=4` fixed) | **Phase 18 `qwen4-opt18-rc1` (4-Gate Certified & Live)** | Delta vs Phase 17 |
|---|---:|---:|---:|
| **Server `32K` / `49K` Decode (`UD-Q4 2×64K`)** | `109.25` / `118.84 tok/s` | **`133.45` (`134.07` abl.) / `140.79 tok/s`** | **`+22.1%` / `+18.5%`** |
| **Server `108K` Haystack Decode (`IQ3_S 2×128K`)** | `112.53 tok/s` (`longctx=off`) | **`139.48 tok/s` (`10,948 MiB` free VRAM)** | **`+23.95%`** |
| **5/5 Consecutive `dual_32k` & Sustained JSON** | `18.56–18.87 s` / `233.3 tok/s` | **`18.33–18.55 s` (`5/5` PASS) / `234.88 tok/s`** | **`-0.3 s` / `+0.7%`** |
| **Code-Edit & Multi-Turn Lookup (`N=14`, `temp=0`)** | `279.7` / `513.9` / `620.5 tok/s` | **`281.0` / `520.0` (`+85.1%`) / `617.1 tok/s` (`6/6` bit-exact)** | **Parity (`+1.2%` on)** |
| **Zero-Restart Hybrid `T=1`/`v2.2 T=3` (`qwen4_opt18_hybrid_t1_v22`)** | Restart required | **`212.3 tok/s` `T=1` (`-0.11%`) + `133.9 tok/s` per-req `T=3`, `0` leaks, Gate 1 PASS** | **New opt-in tier** |
| **Adaptive `1× → (1× Fresh + 1× Repair)` (`LCB v6` `n=40`, `2×64K`)** | Always-`Bo2+Repair`: `28/40` (`96.5 s`) | **`28/40` (`70.0%`, Hard `10/20 = 50%`) at `89.3 s` (`2× repair`: `25/40`, `81.3 s`)** | **`-7.5%` wall / `+5 pp` Hard** |
| **4-Slot `Bo4 + Repair + CodeT` (`LCB v6` `n=40`, `UD-Q4 4×32K`)** | — | **`29/40` (`72.5%`, Hard `11/20 = 55%` [100% oracle], `30/40 = 75%` oracle)** | **New R9700 record** |
| **Upstream `llama.cpp` PR Patchsets (`patches/upstream_candidates/`)** | 4 patches (`a9d9b7e28`) | **6 standalone patches (`01..06`, `aa16847d7`, `2,928/2,928` `MUL_MAT` PASS)** | **+2 major PRs + PR pack** |
| **Gate 1 Uninterrupted D3cold & Gate 2 Parity** | `5/5` Gate 1, `25,721/25,721` | **`6/6` Gate 1 PASS (`0.0 MiB` default swap), `25,721/25,721` (`rc=0`)** | **`6/6` profiles certified** |
| **Gate 4 60-Minute Guarded Soak (`qwen4_opt18_t1_mtp1207`)** | `1,924/1,924` (`+0.18%`, `261.9 Wh`) | **`1,922/1,922` (`197.45→197.52 tok/s`, `+0.04%`, `5,639 MiB`, `93.1 MiB` GTT, `0.0 MiB` swap)** | **`+0.04%` ultra-flat drift** |

---

## Phase 17 (`qwen4-opt17-rc1`): Official `1207` MTP Upgrade (`D=4` 2-Slot / `D=2` 4-Slot), Controlled `T=1` Default Re-Architecture (`28/40 = 70%` `Bo2+Repair` at `-31.7%` Wall), Opt-In `Looped-Qwen4 v2.2` `T=3` (`39/40` Structured Planning/Bugfix), & Record `1,924/1,924` Soak (`198.3 tok/s`)

Certified directly atop the verified `qwen4-opt16-rc1` (`f7d35daee`, 61-patch series `0001..0061`) binary (`runs/phase17_opt17/MANIFEST.json`) after non-destructively grafting the official Dec 7 `1207` MTP weights onto both `UD-Q4_K_XL` and `GSQ-RCO IQ3_S` (`0 MiB` extra VRAM, `100%` SHA-256 bit-exact backbone parity) and strictly ablating/reverting both optional Track `17C` C++/shader candidates:

- **Track 1 (`17A` — Non-Destructive Official `1207` MTP Upgrade & `D ∈ {2, 3, 4, 5}` Sweep)**:
  - Non-destructively copied shard 1 of both `UD-Q4_K_XL` (`unsloth-ud-q4-k-xl-mtp1207/`, `593.89 MB` MTP slice, SHA-256 `df7f699d...`) and `GSQ-RCO IQ3_S` (`gsq-rco-iq3-s-mtp1207/`, `486.79 MB` exact-layout `Q4_K` MTP slice from `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf`, SHA-256 `4177fa74...`), leaving `85a5118` and original `gsq-rco-iq3-s` 100% untouched. Verified **`6/6` 100% SHA-256 bit-exact greedy parity** (`code_edit_spec --multiturn`) on both tiers.
  - Verified **`DVM3` ON vs OFF** at `D=3` (`T=1`): `210.39` vs `197.29 tok/s` (**`+6.6%`**, acceptance `-0.19 pp`) — retained ON with zero recalibration.
  - Swept `D ∈ {2, 3, 4, 5}` (`~4 MiB`/step VRAM): selected **`D=4`** for 2-slot profiles (`UD-Q4` `qualify10` **`213.60 tok/s`** mean / `259.9` peak, `qualify12` **`23.73 s`** peak `282.5 tok/s`, sustained JSON **`233.3 tok/s`**, thinking **`198–208 tok/s`**, lookup-off code-edit **`279.7 tok/s`** `+40.5%`, lookup-on **`513.9`** / multi-turn **`620.5 tok/s`**; `IQ3_S` `qualify10` **`230.22 tok/s`** mean / `276.5` peak) and **`D=2`** (`n=12`) for 4-slot concurrent profiles (`UD-Q4 4×32K` **`315.98 agg / 368.94 sum`** `temp=0.6`, **`339.86 / 382.71`** `temp=0`; `IQ3_S 4×64K` **`301.85 / 351.03`** `temp=0.6`, **`340.11 / 388.91`** `temp=0`).
- **Track 2 (`17B` — Controlled Default Re-Architecture: `T=1` Stock vs `Looped-Qwen4 v2.2` `T=3`)**:
  - Converted `sliderforthewin/Looped-Qwen4-35B-A3B` `v2.2` (`max |gs_tanh| = 24.77%` vs `< 0.4%` on `v1`) to `loop_qwen4_35b_v22_t3.gguf` & `t2.gguf` (`PASS` bit-exact `verify_loop_math.py`, `v2.2 T=3` `qualify10` **`138.28 tok/s`** `+23.6%` vs Phase 16 `v1 T=3`).
  - **Open-ended math & coding (`n=90` AIME25+LCB v6, fair `reasoning_budget=12288`, `D=4`)**: `T=1` **`62/90` (`68.89%`, `43.66 s` mean wall, `137.3 tok/s` per-slot, `5,625 MiB` free VRAM)** vs `v2.2 T=3` **`61/90` (`67.78%`, `68.82 s`, `1.58×` slower, `4,006 MiB` free VRAM)** — exact statistical tie (**McNemar `p = 1.0000`**), replicating the Dec 7 controlled reanalysis on R9700.
  - **Live `2×64K` Verifier-Guided TTS (`LCB v6` Med+Hard `n=40`, `T=1 + mtp1207 D=4`)**: **`28/40` (`70.0%` `repair_shortest`, `100%` of Oracle; `26/40 = 65.0%` `repair_codet`)** — Medium **`19/20` (`95.0%`)**, Hard **`9/20` (`45.0%`, `+15 pp`)** — at **`96.53 s` mean wall (`-31.7%` faster than Phase 16 `141.29 s`)**!
  - **Structured Agentic Planning & HumanEvalFix Bug-Repair (`n=40`, `scripts/bench_structured_planning_bugfix.py`)**: `v2.2 T=3 + CD` (`ω=0.20`) won **`39/40` (`97.5%`, `+5.0 pp` over `T=1`'s `37/40`, `agentic_planner 19/20 = +10.0 pp`)** with statistically significant shorter thinking (**`27/38` shorter, `p = 0.0139`**, HumanEvalFix median `<think>` **`-33.6%`**).
  - **Decision**: Promoted **`qwen4_opt17_t1_mtp1207`** (`T=1`, `2×64K`, `D=4`) as the new primary live default, registered **`qwen4_opt17_v22_t3_2x64k`** (`v2.2 T=3 + CD ω=0.20`, `--loop-auto-thinking`) as the opt-in structured planning/bug-repair tier, and updated `scripts/hermes_tts_solve.py` + the Hermes `disiri-tts-solve` skill routing policy.
- **Track 3 (`17C` — Ablated & Cleanly Reverted)**:
  - `17C-1` (`--spec-mtp-lookup-self`, strict `min >= 12` non-overlapping same-turn self-copy) accelerated boilerplate (`+44.7%..+50.8%`) but failed bit-exact parity on `2/4` repetitive cases and regressed `sustained_json` `-8.86%` (`233.3 → 212.6 tok/s`) → **reverted**.
  - `17C-2` (extending `matvec_midbatch_q8_1` to `n <= 20` + `use_small_cache <= 20`) lifted `UD-Q4 pp16` `+11.1%` (`29.78 → 26.82 ms`) and `IQ3_S D=3` `+11.4%`, but regressed winning 4-slot `D=2` (`UD-Q4` `339.9 → 310.0`, `IQ3_S` `340.1 → 322.9`) → **reverted**.
- **Track 4 (`17D` — Full 4-Gate Certification)**: **`5/5` Gate 1 D3cold profiles PASS** (`5,809` / `4,255` / `5,858` / `11,614` / `10,227 MiB` free VRAM, `0.0 MiB` active swap), **Gate 2 `100%` PASS** (`25,721/25,721` Vulkan1 + `v2.2` bit-exact + 4-slot `0` err), **Gate 3 `100%` PASS**, and **Gate 4 record `1,924/1,924` 60-minute soak (`197.92 → 198.27 tok/s`, `+0.18%` drift, `5,644.2 MiB` free VRAM, `93.1 MiB` GTT, `0.0 MiB` swap, `261.88 Wh`, `-40.2%` Wh/task)**.

| Metric (`qwen4-opt17-rc1`, `f7d35daee` + `mtp1207` + `v2.2`) | Phase 16 `qwen4-opt16-rc1` (`dynamic_t2cd`, `85a5118` `D=2`) | **Phase 17 `qwen4-opt17-rc1` (`t1_mtp1207`, `mtp1207` `D=4` / `4-slot D=2`)** | Delta vs Phase 16 |
|---|---:|---:|---:|
| **`qualify10` Mean / Peak (`2×64K` Primary Default)** | `137.93` / `152.26 tok/s` (`T=1`: `183.5`) | **`213.60` / `259.88 tok/s` (`+3/3` smokes, `json 225.5`)** | **`+54.9%` vs live (`+16.4%` vs `T=1`)** |
| **`qualify12` Extended Suite (`12/12` PASS)** | `38.93 s` (`4,829 MiB` free VRAM) | **`23.725 s` (peak `282.5 tok/s`, `5,647 MiB` free VRAM)** | **`-39.1%` wall** |
| **Live `2×64K` Verifier-Guided TTS (`LCB v6` Med+Hard `n=40`)** | `24/40` (`60.0%`, Med `18/20`, Hard `6/20`, `141.3 s`) | **`28/40` (`70.0%` `rep_short`, Med `19/20`, Hard `9/20`, `96.5 s`)** | **`+10.0 pp` (`-31.7%` wall)** |
| **Structured Planning & Bug-Repair (`n=40`, Opt-In `v2.2 T=3+CD`)** | — | **`39/40` (`97.5%`, planner `+10 pp`, `-33.6%` med HEFix think, `p=0.0139`)** | **New opt-in tier** |
| **Code-Edit & Multi-Turn Speculative Decode (`N=14`, `temp=0`)** | `199.0` off / `501.7` on / `604.9` MT | **`279.7` off (`+40.5%`) / `513.9` on / `620.5 tok/s` MT (`6/6` bit-exact)** | **`+40.5%` off / `+2.4%` on / `+2.6%` MT** |
| **4-Slot Concurrent `UD-Q4` `4×32K` (`T=1`, `D=2`)** | `298.33` agg / `345.13` sum (`temp=0.6`) | **`315.98` / `368.94` (`temp=0.6`); `339.86` / `382.71` (`temp=0`)** | **`+5.9%` / `+6.9%` (`+13.9%` `temp=0`)** |
| **4-Slot Concurrent `IQ3_S` `4×64K` (`T=1`, `D=2`)** | `274.65` agg / `322.78` sum (`temp=0.6`) | **`301.85` / `351.03` (`temp=0.6`); `340.11` / `388.91` (`temp=0`)** | **`+9.9%` / `+8.8%` (`+23.8%` `temp=0`)** |
| **Sustained JSON & `5/5` Consecutive `dual_32k`** | `185.3 tok/s` / `18.40–18.79 s` | **`233.3 tok/s` (`+25.9%`) / `18.56–18.87 s` (`5/5` PASS, `0` swap)** | **`+25.9%` JSON** |
| **Hermes Cache (`T=1` + `v2.2 T=3` Mixed-Depth `A..E`)** | `5/5` (`98.92%`, `0` leaks, `t1_json 201.7`) | **`5/5` PASS (`98.94%`, `0` leaks, `t1_json 288.0 tok/s` `+42.8%`)** | **`+42.8%` `t1_json`, `0` leaks** |
| **Gate 1 Uninterrupted D3cold (`5` Profiles)** | `4/4` (`5,042 MiB` default, `123.4 MiB` GTT) | **`5/5` PASS (`5,809` / `4,255` / `5,858` / `11,614` / `10,227 MiB`, `88.4 MiB` GTT)** | **`+767 MiB` VRAM, `-35 MiB` GTT** |
| **Gate 4 60-Minute Guarded Soak (Primary Live Default)** | `1,196/1,196` (`125.0→124.7`, `4,793 MiB`, `272 Wh`) | **`1,924/1,924` (`197.92→198.27 tok/s`, `+0.18%`, `5,644 MiB`, `93.1 MiB` GTT, `262 Wh`)** | **`+60.9%` tasks, `+58.6%` tok/s, `-40.2%` Wh/task** |

---

## Phase 16 (`qwen4-opt16-rc1`): Zero-Spill Mid-Batch `n=5..12` RDNA 4 Kernels (`+20.7%..+21.8%` 4-Slot Swarm), Verifier-Guided Bo2+Repair+CodeT (`60%` / `90%` Med in `2×64K`), Upstream MTP/Vulkan Cherry-Picks (`604.9 tok/s` MT Edit), & Standalone PR Patchsets

Patches `0056`–`0061` (commit `f7d35daee`, 61-patch series on `78ab1ed22`) extend `qwen4-opt15-rc1` across five ordered tracks while retaining `UD-Q4_K_XL` `2×64K` (`qwen4_opt16_dynamic_t2cd`) as the primary live default and certifying all four deployment tiers (`dynamic_t2cd`, `udq4_4x32k`, `iq3s_4x64k`, `iq3s_2x128k`):

- **Phase 16A (Hermes Intelligence Integration & Verifier-Guided TTS)**: Built `scripts/bench_tts_repair.py` and upgraded `scripts/hermes_tts_solve.py` with 2-stage `Bo2 → stderr-guided repair` + `CodeT` self-generated edge-case cross-voting + median-length tie-breaking, and installed the native Hermes skill (`disiri-tts-solve`) with adaptive per-request `reasoning_budget` (`896` interactive chat vs `12288` deep code/math) and `T=1 → Bo2 T=2+CD → Repair+CodeT` escalation. On `LCB v6` Med+Hard (`n=40`, `budget=12288`) inside live **`UD-Q4_K_XL` `2×64K`**, `Bo2 + Repair + CodeT` lifted verified pass rate from `21/40 (52.5%)` single / `22/40 (55.0%)` shortest-Bo2 to **`24/40 (60.0%, +5.0 pp vs Bo2)`** — matching Phase 15's 4-slot `Bo4` without switching profiles — and achieved **`18/20 (90.0%)` on LCB Medium** (beating Phase 15 `Bo4` `17/20 = 85%`) at `1.538×` mean wall. Also Gate-1/3 certified & registered `qwen4_opt16_udq4_4x32k`.
- **Phase 16B (`0056`, Zero-Spill L1-Streaming Mid-Batch `n=5..12` RDNA 4 Vulkan Kernels)**: Eliminated the `n=5..12` dense GEMM cliff (`Q8_0`, `Q6_K`, `Q5_K`, `IQ4_XS` + `HC_DOWN_SILU` + `GATE_UP_SILU`) where 4-slot concurrent `D=2` MTP decode (`n=12`) fell off `n<=4` matvec into low-occupancy narrow `CM1` tiles. Added zero-spill L1-streaming `matvec_midbatch_q8_1.comp` (`NUM_ROWS=1`, `~23–28` VGPRs, single GDDR6 read of `A`, `n=1..4` bit-for-bit untouched), `q8_0_hc_down_silu_q8_1.comp` (`c6/c8/c12` + tiled `n=13..24`), and tiled `q8_0_gate_up_silu.comp` (`NUM_COLS=6` for `n=5..24`). Lifted warm `llama-bench` `pp=12` by **`+21.8%` (`UD-Q4`) / `+20.4%` (`IQ3_S`)** at `0.0%` single-slot `tg128` delta.
- **Phase 16C (`0057`–`0061`, Upstream `llama.cpp` Audit, Cherry-Picks & Standalone PR Patchsets)**: Audited all `87` commits in `78ab1ed22..a9d9b7e28` (`runs/phase16_opt16/16c/upstream_audit.md`), retained the `78ab1ed22` base (`0001..0055` strictly intact), cleanly cherry-picked the 5 highest-value zero-conflict upstream commits (`0a069810e` MTP full-width `hnorm`, `a105b1924` MTP `eh_proj` single matmul, `b40e0def7` server failed-decode prompt clear, `0379ee269` Vulkan `rms_norm` OOB clamp, `aace1f594` Vulkan `ROUND` fix) adding `+5.1–6.4%` orthogonal 4-slot lift, and curated 4 `git apply --check`-verified standalone PR patchsets against upstream `master` in `patches/upstream_candidates/`.
- **Phase 16E (`qwen4-opt16-rc1`, 4-Gate Certification)**: Passed `25,721/25,721` Vulkan1 parity, bit-exact `t2`/`t3`, **`4/4` Gate 1 D3cold profiles**, **4-slot `UD-Q4` `4×32K` `+20.7%` (`T=1`: `298.33 tok/s` agg wall / `345.13` sum-slot, peak `357.2`) and `+21.8%` (`T=2+CD`: `227.55` agg wall / `259.07` sum-slot)**, **`501.70 tok/s` edit / `604.87 tok/s` multi-turn** (`6/6` SHA-256 bit-exact), `5/5` consecutive `dual_32k` **`18.40–18.79 s`** (`-1.05 s`), `quality24` **`23/24` (`t1_stock`) / `22/24` (`t2_cd020`)**, and a record **`1,196/1,196` 60-minute soak (`+6.4%` tasks, `125.00→124.68 tok/s`, `-0.26%` drift, `4,792.7 MiB` free VRAM, `0.0 MiB` swap)**.

| Metric (`qwen4-opt16-rc1`, commit `f7d35daee`, 61-patch series `0001..0061`) | Phase 15 `qwen4-opt15-rc1` | **Phase 16 `qwen4-opt16-rc1` (4-Gate Certified)** | Delta vs Phase 15 |
|---|---:|---:|---:|
| **4-Slot Concurrent `UD-Q4` `4×32K` (`T=1` agg wall / sum-slot)** | `247.17` / `285.34 tok/s` | **`298.33` (peak `307.1`) / `345.13 tok/s` (peak `357.2`)** | **`+20.7%` / `+21.0%`** |
| **4-Slot Concurrent `UD-Q4` `4×32K` (`T=2+CD` agg wall / sum-slot)** | `186.80` / `215.05 tok/s` | **`227.55` (peak `228.1`) / `259.07 tok/s` (peak `261.3`)** | **`+21.8%` / `+20.5%`** |
| **4-Slot Concurrent `IQ3_S` `4×64K` (`T=1` / `T=2+CD` agg wall)** | `239.9` / `196.1 tok/s` | **`274.65` (`322.8` sum) / `219.00 tok/s` (`249.2` sum)** | **`+14.5%` / `+11.7%`** |
| **Live `2×64K` Verifier-Guided TTS (`LCB v6` Med+Hard `n=40`)** | `22/40` (`55.0%` Bo2, Med `80%`) | **`24/40` (`60.0%` Bo2+Repair+CodeT, Med `18/20 = 90.0%`)** | **`+5.0 pp` (`+10 pp` Med)** |
| **Code-Edit & Multi-Turn Speculative Decode (`N=14`, `temp=0`)** | `490.65` / `588.89 tok/s` | **`501.70` edit mean / `604.87 tok/s` multi-turn (`6/6` bit-exact)** | **`+2.3%` / `+2.7%`** |
| **ABBA `llama-bench` `p2048` / `p8192` / `tg128` (`UD-Q4`, `ub=1024`)** | `5,252.8` / `4,969.5` / `112.91` | **`5,243.8` / `4,965.7` / `112.61 tok/s`** (`IQ3_S` `tg128`: `+0.07%`) | **Parity (`-0.17%` / `-0.08%` / `-0.27%`)** |
| **Mid-Batch `llama-bench` `pp12` (`UD-Q4` / `IQ3_S`)** | `538.2` / `535.0 tok/s` (warm) | **`655.5` (`+21.8%`) / `644.0 tok/s` (`+20.4%`)** (ABBA `+14.2%`/`+17.2%`) | **`+20.4%..+21.8%` warm** |
| **Server `5/5` Consecutive `dual_32k` (`dynamic_t2cd`)** | `19.54–19.73 s` (`5/5`) | **`18.40–18.79 s` (`5/5`, `0.0 MiB` swap)** | **`-1.05 s` (`-5.5%` wall)** |
| **`22/22` Holdout (`qualify10` / `qualify12`) + `quality24`** | `22/22` (`39.79 s`), `22/24` / `22/24` | **`22/22` (`137.9` mean, `38.93 s`), `t1=23/24` (`182.4`), `t2=22/24` (`138.2`)** | **`+1` `t1_stock`, `-0.86 s` `q12`** |
| **Hermes Mixed-Depth Cache (`A..E`)** | `5/5` (`98.92%`, `0` leaks) | **`5/5` PASS (`98.92%` 11K, `0` leaks, `t1_json` `201.7 tok/s`)** | **Parity, `0` leaks** |
| **Gate 1 Uninterrupted D3cold (`4` Profiles)** | `3/3` PASS | **`4/4` PASS (`5,042` / `4,988` / `10,059` / `8,778 MiB` free VRAM, `123.4 MiB` GTT)** | **`4/4` profiles certified** |
| **Gate 2 Full `test-backend-ops -b Vulkan1` & Loop Math** | `25,721 / 25,721` | **`25,721 / 25,721` (`100.000%`, `rc=0`) + bit-exact `t2`/`t3` + `4×` `0` err** | **100% Certified** |
| **Gate 4 60-Minute Guarded Soak (`qwen4_opt16_dynamic_t2cd`)** | `1,124/1,124` (`123.2→123.1`, `4,462 MiB`) | **`1,196/1,196` (`125.00→124.68 tok/s`, `-0.26%`, `4,793 MiB` free VRAM, `0.0 MiB` swap)** | **`+6.4%` tasks, `+330 MiB` VRAM** |

---

## Phase 15 (`qwen4-opt15-rc1`): Thinking-Budget Rescue (`+10.0 pp` LCB v6), `max_draft=14` Multi-Turn Prompt-Lookup (`490.7` / `588.9 tok/s`), RDNA 4 `IQ3_S` Fused MoE Tier (`4×64K` & `2×128K`), & Best-of-4 Parallel TTS (`+20.0 pp`)

Patches `0053`–`0055` (commit `e9143e01e`, 55-patch series on `78ab1ed22`) extend the certified `qwen4-opt14-rc1` anchor across four strictly ablated tracks while retaining `UD-Q4_K_XL` `2×64K` (`qwen4_opt15_dynamic_t2cd`) as the primary live default:

- **Phase 15A (`0053`, De-Confounded Thinking-Budget Rescue & Phase-Split Temperature Ablation)**: Added per-request `reasoning_budget` alias (plus explicit `-1` override of non-negative server defaults) in `tools/server/server-common.cpp` with zero backend-sampling or MTP overhead. On strictly de-confounded paired `16K` `n=90` (`AIME 2025 30` + `LCB v6 60`, `t2_w0.20`), pure thinking budget (`temp=0.6, reasoning_budget=12288`) lifted overall accuracy **`+4.44 pp`** (**`64/90 → 68/90 = 75.56%`**) and **LCB v6 by `+10.0 pp` (`36/60 → 42/60`, Medium `11 → 16/20`, `0/90` truncations, `-16.5%` wall time `81.05 → 67.68 s`)**, while phase-split temperature (`think_temp=0.9 / answer_temp=0.6`, same `budget=12288`) regressed **`-5.56 pp`** (`63/90`, `+17%` wall time) and was definitively rejected. Because AIME25 dipped `28 → 26/30`, `--reasoning-budget` stays opt-in/per-request rather than overriding default reasoning length.
- **Phase 15B (`0054`, `max_draft=14` Multi-Turn Prompt-Lookup + `small_graph_cache <= 16`)**: Added `--spec-mtp-lookup-max N` (`3..15`, default `14`), incremental multi-turn prompt/tool corpus indexing (`append_prompt_tokens()`, strictly excluding current-turn generated tokens), and raised `use_small_cache` from `<= 8` to `<= 16` tokens (unlocking zero-rebuild graph caching for both `N=14` verify batches and 4-slot concurrent `D=2` decode). On `scripts/bench_code_edit_spec.py` (`--multiturn`), **`6/6` outputs are 100% SHA-256 bit-exact at `temp=0`**, lifting edit mean decode **`+155.2%`** (`192.26 → 490.65 tok/s`, peak `546.27 tok/s`), **multi-turn refactor `+205.4%` (`192.84 → 588.89 tok/s`)**, and `-0.49%` on freeform control, with zero regression on `qualify10`, `phase6_suite`, or `hermes_mixed_depth`.
- **Phase 15C (`0055`, RDNA 4 `IQ3_S`/`IQ3_XXS` Fused MoE Kernels & High-Capacity `GSQ-RCO IQ3_S` Tier)**: Upgraded `IQ3_S`/`IQ3_XXS` `MUL_MAT_ID` prefill to `LOAD_VEC_A=8` + branchless sign negation, extended fused `mul_mm_id_glu_cm1.comp` to `IQ3_S`/`IQ3_XXS` (`34/40` MoE layers), and added zero-LDS L1-cached `iq_grid` Wave32 `SDOT4` grouped `IQ3_S`/`IQ3_XXS` decode (`min_batch=2` for `for_glu`), passing `1,302/1,302` `MUL_MAT_ID` parity. On `GSQ-RCO IQ3_S`, warm `llama-bench` hits **`5,308.5 tok/s` (`p2048`) / `5,035.1 tok/s` (`p8192`) / `123.35 tok/s` (`tg128`)** (beating `UD-Q4_K_XL` prefill & decode!), live `D=2` MTP `qualify10` jumps `+4.36%` to **`147.24 tok/s` mean (`157.36` peak, `12,925 MiB` free VRAM)**, certifying optional **`qwen4_opt15_iq3s_4x64k`** (`4×64K`, `10,054 MiB` free VRAM, **`239.87 tok/s`** 4-slot agg) and **`qwen4_opt15_iq3s_2x128k`** (`2×128K` + GPU Vision, `8,773 MiB` free VRAM, **`108,872`-tok haystack at `3,903.4 tok/s` prefill / `118.12 tok/s` decode, exact recall**).
- **Phase 15D (Best-of-4 Parallel TTS & Hermes Helper)**: Extended `scripts/bench_tts_best_of_2.py` to `--k 2|4` and shipped reusable `scripts/hermes_tts_solve.py` (coding unit-test BoK + math majority vote + `T=1 → T=2+CD` escalation). On `LCB v6` Med+Hard (`n=40`, `budget=12288`), `UD-Q4_K_XL` `4×32K` jumped from `16/40 (40.0%)` single → **`22/40 (55.0%, +15 pp)` Bo2** → **`24/40 (60.0%, +20.0 pp)` Bo4** (`17/20 = 85%` Med, `7/20 = 35%` Hard, `28/40 = 70%` `oracle@4`, `100%` Med `oracle@4`) for only **`+9.8%` batch wall overhead** (`167.5 → 183.8 s`); `GSQ-RCO IQ3_S` `4×64K` achieved `19/40 → 23/40 (57.5%, 100% oracle@2)` Bo2 / `27/40 (67.5%)` `oracle@4` with `9,410 MiB` free VRAM.

| Metric (`qwen4-opt15-rc1`, commit `e9143e01e`, 55-patch series `0001..0055`) | Phase 14 `qwen4-opt14-rc1` | **Phase 15 `qwen4-opt15-rc1` (4-Gate Certified)** | Delta vs Phase 14 |
|---|---:|---:|---:|
| **Code-Edit & Multi-Turn Speculative Decode (`N=14`, `temp=0`)** | `357.15` / `396.55 tok/s` (`N=6`) | **`490.65` edit mean / `588.89 tok/s` multi-turn (`6/6` SHA-256 bit-exact)** | **`+37.4%` edit / `+48.5%` MT (`+155%` / `+205%` vs off)** |
| **Paired `16K` `n=90` with `reasoning_budget=12288` (`UD-Q4_K_XL` `t2_w0.20`)** | `64/90` (`71.11%`, LCB `36/60`, `25` trunc) | **`68/90` (`75.56%`, LCB `42/60 = 70.0%`, `0/90` trunc, `-16.5%` wall)** | **`+4.44 pp` (`+10.0 pp` LCB v6)** |
| **Parallel Best-of-4 TTS (`LCB v6` Med+Hard `n=40`, `budget=12288`)** | `18/40` (`45.0%` Bo2, `UD-Q4` `2×64K`) | **`24/40` (`60.0%`, `+20 pp` vs `1×`, `+9.8%` wall, `28/40` `oracle@4`)** | **`+15.0 pp` vs Phase 14 Bo2** |
| **ABBA `llama-bench` `p2048` / `p8192` / `tg128` (`UD-Q4_K_XL`, `d=0`)** | `5,271.0` / `4,988.8` / `113.72` | **`5,273.8` / `4,992.0` / `113.54 tok/s`** | **Parity (`+0.05%` / `+0.07%` / `-0.16%`)** |
| **Long-Context `pp1024` / `tg128` Warm (`UD-Q4`, `32K` / `49K`)** | `4,358.5` / `4,130.3` (`106.1`/`104.1`) | **`4,349.4` / `4,125.6 tok/s` (`106.05` / `104.27 tok/s`)** | **Parity (`±0.2%`)** |
| **`22/22` Holdout (`qualify10` Mean / Peak) + `quality24` (`t2_cd020`)** | `138.14` / `152.51` / `21/24` | **`22/22` (`138.29` / `152.32 tok/s`) + `22/24` (`code 8/10`, `136.84 tok/s`)** | **Parity + `+1` on `quality24`** |
| **Sustained JSON (`T=1` / `dynamic_t2cd`) & Hermes Mixed-Depth (`A..E`)** | `190.09` / `187.93` / `5/5` (`0` leaks) | **`188.87` / `187.33 tok/s` & `5/5` PASS (`98.92%` 11K, `0` leaks)** | **Parity, `0` leaks** |
| **High-Capacity `GSQ-RCO IQ3_S` Tier (`0055`: `4×64K` & `2×128K`)** | `5,210` pp / `141.1` `q10` (pre-`0055`) | **`5,308.5` `p2048` / `147.24` `q10` / `239.9 tok/s` 4-slot / `108.9K` recall @ `3,903` pp** | **`+4.36%` live `q10`, `4×64K` & `2×128K` certified** |
| **Gate 1 Uninterrupted D3cold (`dynamic_t2cd` / `iq3s_4x64k` / `iq3s_2x128k`)** | `5,010 MiB` free VRAM (`1` profile) | **`3/3` PASS (`5,038` / `10,054` / `8,773 MiB` free VRAM, `123 MiB` GTT, D3cold wake PASS)** | **`3/3` profiles certified** |
| **Gate 2 Full `test-backend-ops -b Vulkan1` + Loop Math + 4-Slot `temp=0.6`** | `25,721 / 25,721` + `t2`/`t3` | **`25,721 / 25,721` (`100.000%`, `rc=0`) + bit-exact `t2`/`t3` + `4/4` `temp=0.6` (`223 tok/s`)** | **100% Certified** |
| **Gate 4 60-Minute Guarded Soak (`qwen4_opt15_dynamic_t2cd`)** | `1,040/1,040` (`-0.04%`) | **`1,124/1,124` (`123.20→123.12 tok/s`, `-0.06%`, `4,462 MiB` free VRAM, `126.2 MiB` GTT, `0.0 MiB` swap)** | **`+8.1%` tasks, zero drift (`-0.06%`)** |

---

## Phase 14 (`qwen4-opt14-rc1`): Strict `>= 12`-Token Prompt-Lookup + MTP Hybrid, Untruncated `16K` Paired `ω` Sweep, Parallel Slot-2 TTS (`+10.0 pp`), & Ablated `14A`/`14C` Gates

Patch `0051` (commit `1f19e8389`) adds a prompt-only exact-span (`--spec-mtp-lookup-min 12`, `0 = off`) rolling-hash prompt-lookup fast path before `ctx_dft` that skips MTP drafting and emits `min(avail, 6)` draft tokens strictly on verified `>= 12`-token prompt matches (falling straight through to `D=2` `draft-mtp` otherwise), paired with runtime skipping of inactive dummy backend sampler chains in `src/llama-graph.cpp` (`build_sampling()`). On code-editing & log-quoting workloads (`scripts/bench_code_edit_spec.py`), it delivers **`+86.14%` mean decode speedup (`191.88 → 357.15 tok/s`, peak `371.53 tok/s`) with 5/5 100% SHA-256 bit-exact output parity** at `temp=0` and zero regression on standard workloads (`sustained_json` improved to **`187.93 tok/s`** on `dynamic_t2cd` and **`190.09 tok/s`** on `T=1`, `qualify10` peak **`152.51 tok/s`**).

In parallel, Phase 14 completed four strict empirical tracks:
- **14A (Audited, Ablated & Reverted)**: `GGML_VK_PERF_LOGGER=1` + an `f16` zero-dequant ceiling run proved `dequant_transpose[Q8_0]` costs only `~160–240 us/layer` at `32K–49K` on R9700's `640 GB/s` GDDR6 and its head-major transpose pays for itself across `~900K` row loads/layer in `fa_sparse_union_cm1_f16`; both direct-`Q8_0` variants (`v1` packed16 `3,177 us/layer`, `v2` 4-row LDS `3,730 us/layer`) trailed `opt13-rc1` (`2,910 us/layer`) and were reverted.
- **14B (`16K` Paired 7-Arm Sweep + Slot-2 TTS + `60s` Vision Idle Unload)**: Extending `scripts/bench_lcb_aime_paired.py` to `max_tokens=16384` (`n=90`, `AIME 2025 30` + `LCB v6 60`) confirmed `--loop-cd-omega 0.20` as optimal (`t2_w0.20` **`64/90 (71.11%)`** with **`28/30 (93.33%)` AIME 2025** (`3–0` undefeated vs `T=1`), `t3_w0.20` **`65/90 (72.22%)`** `+4.44 pp` over `t3 ω=0` — below the `+3 pp` / AIME+LCB-Hard gate for dual-adapter `14B-2`, keeping `T=3` as an opt-in profile upgraded to `ω=0.20`). Parallel Slot-2 Best-of-2 with public unit-test verification (`scripts/bench_tts_best_of_2.py`, `n=40` LCB medium+hard under `--parallel 2`) lifted pass@1 from `14/40 (35.0%) → 18/40 (45.0%, +10.0 pp)` (`18/19 = 94.7%` oracle@2 capture, Hard `2×` `2/20 → 4/20`) for only `+7.0%` wall time (`113.4 → 121.4 s`). Default `--mmproj-idle-unload` was tuned `10 → 60 s`.
- **14C (Evaluated & `UD-Q4_K_XL` Retained)**: A `+1.163 GiB` (`24.184 GiB`) selective hybrid GGUF (`scripts/build_qwen4_opt14c_hybrid.py`) violated Gate 1 zero-swap D3cold (`+115.3 MiB` swap growth) while adding only `+0.22 pp` MTP acceptance at `-2.77%` decode speed (`qualify10`); `UD-Q4_K_XL` was retained.

| Metric (`qwen4-opt14-rc1`, `UD-Q4_K_XL` + `engram-Q8_0` + `D=2` `Q5_K` MTP + `min=12` Lookup + Lazy Vision `60s`) | Phase 13 `qwen4-opt13-rc1` | **Phase 14 `qwen4-opt14-rc1` (`1f19e8389`, 4-Gate Certified)** | Delta vs Phase 13 |
|---|---:|---:|---:|
| **Code-Edit Speculative Decode (`bench_code_edit_spec.py`, 4 edits, `temp=0`)** | `191.88 tok/s` (`min=0`) | **`357.15 tok/s` mean (peak `371.53 tok/s`, `5/5` SHA-256 bit-exact)** | **`+86.14%` (lossless)** |
| **Sustained JSON (`phase6_suite`, `T=1` / `dynamic_t2cd`)** | `189.06` / `187.36 tok/s` | **`190.09` (`13.30 ms`) / `187.93 tok/s` (`13.39 ms`)** | **`+0.54%` / `+0.30%`** |
| **ABBA `llama-bench` `p512` / `p2048` / `p8192` / `tg128` (`d=0`)** | `4,373` / `5,269` / `4,999` / `112.9` | **`4,406` / `5,260` / `4,991` / `113.8 tok/s`** | **Parity (`+0.76%`..`+0.78%`)** |
| **Long-Context `pp1024` Warm (`d=32K` / `d=49K`) & `dual_32k` (`5/5` consec.)** | `4,240.6` / `4,046.4` | **`4,358.5` / `4,130.3 tok/s` (`dual_32k` `5/5` PASS `17.25–17.51 s`)** | **`+2.8%` / `+2.1%`** |
| **`22/22` Holdout (`qualify10` Mean / Peak) + `quality24` (`t2_cd020`)** | `137.68` / `151.60` / `20/24` | **`22/22` (`138.14` / `152.51 tok/s` record) + `21/24` (`code 7/10`)** | **`+0.91` peak / `+1` pass** |
| **Hermes Mixed-Depth Cache (`A..E`)** | `5/5` (`98.92%`, `0` leaks) | **`5/5` PASS (`98.92%` 11K retention, `0` cross-depth leaks)** | **Parity, `0` leaks** |
| **Untruncated `16K` Paired `n=90` (`AIME25 30` + `LCB v6 60`)** | `53/90` (`6K` cap) | **`t2_w0.20` `64/90` (`71.11%`, AIME `28/30 = 93.33%`), `t3_w0.20` `65/90` (`72.22%`)** | **Confirmed `ω=0.20`** |
| **Parallel Slot-2 TTS Best-of-2 (`LCB v6` Med+Hard `n=40`, `--parallel 2`)** | `14/40` (`35.0%` `1×`) | **`18/40` (`45.0%`, `+10.0 pp`, `94.7%` oracle@2, `+7.0%` wall)** | **`+10.0 pp` (`2×` Hard)** |
| **Gate 1 Uninterrupted 20s D3cold + `60s` Lazy Vision Wakeup** | `5,012 MiB` / `95.4 MiB` GTT | **`5,010 MiB` free VRAM / `104.7 MiB` GTT / `mmproj_unloaded=true` / `0.0 MiB` swap** | **PASS (`3/3` + wake)** |
| **Gate 2 Full `test-backend-ops -b Vulkan1` & Loop Math** | `25,721 / 25,721` | **`25,721 / 25,721` (`100.000%`, `rc=0`) + bit-exact `t2`/`t3`** | **100% Certified** |
| **Gate 4 60-Minute Guarded Soak (`qwen4_opt14_dynamic_t2cd`)** | `1,128/1,128` (`+0.02%`) | **`1,040/1,040` (`122.43→122.38 tok/s`, `-0.04%`, `4,482 MiB` free VRAM, `107.5 MiB` GTT, `0.0 MiB` swap)** | **Zero drift (`-0.04%`)** |

---

## Phase 13 (`qwen4-opt13-rc1`): Prefill Breakthroughs (Direct-Index Sparse FA + Chunked WMMA GDN + Fused MoE Gate+Up), High-Occupancy HC Decode, Always-On Zero-VRAM Lazy Vision & Paired `n=90` Routing Validation

Patches `0045`–`0050` (commit `bc8344bfb`) deliver three lossless RDNA 4 Vulkan prefill breakthroughs — direct-index block-union `G=8` Wave32 `KHR_coopmat` sparse FlashAttention (`0045`, with strict `use_dequant_kv` sync + assertion `0050`), Wave32 `V=64, NSUB=16` `KHR_coopmat` chunked `GATED_DELTA_NET` prefill (`0046`, `14.21 → 7.67 ms`, `1.85×`), and fused `Q4_K`/`Q5_K` prefill `MUL_MAT_ID` `gate+up+SwiGLU` (`0047`) — plus 64-WG 512-thread `Q8_0_HC_DOWN_SILU` decode (`0048`, `393 GB/s`, `-141 us/step` on `T=2+CD`), and lazy on-demand CPU Vision with `--mmproj-idle-unload` (`0049`, `0 MiB` VRAM, 100% zero-leak `VmRSS` unload via `mtmd_free` + `malloc_trim(0)`, merging always-on Vision directly into the live default). A paired `n=90` local `UD-Q4_K_XL` evaluation (AIME 2025 `n=30` + stratified LiveCodeBench v6 `n=60` at official thinking sampling `temp=0.6, top_p=0.95, top_k=20`) empirically confirmed `T=2+CD (ω=0.20)` at **`53/90` (`58.89%`, `+8.89 pp` vs `T=1`'s `45/90`, discordant `14–6`)**, validating `--loop-auto-thinking --loop-cd-omega 0.20` as the default routing policy.

| Metric (`qwen4-opt13-rc1`, `UD-Q4_K_XL` + `engram-Q8_0` + `D=2` `Q5_K` MTP + Always-On Lazy Vision) | Phase 12 `qwen4-opt12-rc1` | **Phase 13 `qwen4-opt13-rc1` (`bc8344bfb`, 4-Gate Certified)** | Gain vs Phase 12 |
|---|---:|---:|---:|
| **ABBA `llama-bench` `p2048` / `p8192` (`d=0`)** | `4,971.4` / `4,722.0` | **`5,284.1` / `4,997.4 tok/s`** | **`+6.29%` / `+5.83%`** |
| **ABBA `llama-bench` `p512` / `p8192` (`d=8192`)** | `3,345.4` / `4,171.4` | **`3,666.9` / `4,602.1 tok/s`** | **`+9.61%` / `+10.33%`** |
| **Long-Context `pp1024` Warm (`d=32K` / `d=49K`)** | `3,693.9` / `3,366.0` | **`4,240.6` / `4,046.4 tok/s`** | **`+14.8%` / `+20.2%`** |
| **Server `32K` / `49K` TTFT (`T=1` & `dynamic_t2cd`)** | `9.499 s` / `14.538 s` | **`8.476 s` (`8.516 s`) / `12.814 s`** | **`-1.02 s` (`+12.1%`) / `-1.72 s` (`+13.5%`)** |
| **Server `dual_32k` Wall (`T=1` & `dynamic_t2cd`)** | `21.202 s` (`2/2`) | **`19.402 s` (`19.466 s`, `2/2`, 7/7 consecutive PASS)** | **`-1.80 s` (`+9.3%`)** |
| **Always-On Lazy CPU Vision (`mmproj-BF16`, `0 MiB` VRAM)** | Opt-in `1,234 MiB` VRAM | **`3/3` PASS (`1.09–1.12 s`), `0 MiB` VRAM, 100% idle unload** | **Always-on, `0 MiB` VRAM** |
| **Paired `n=90` Thinking Eval (AIME25 `30` + LCB v6 `60`)** | — | **`T=2+CD` `53/90` (`58.89%`) vs `T=2` `50/90` vs `T=1` `45/90`** | **`+8.89 pp` (`14–6` wins vs `T=1`)** |
| **`22/22` Holdout + Hermes Mixed-Depth Cache (`A..E`)** | `22/22`, `5/5` (`0` leaks) | **`22/22` PASS (`137.7` mean / `151.6` peak) + `5/5` (`98.92%` 11K, `0` leaks)** | **Full parity, `0` leaks** |
| **Gate 2 Full `test-backend-ops -b Vulkan1` & Loop Math** | `25,721 / 25,721` | **`25,721 / 25,721` (`100.000%`, `rc=0`) + bit-exact `t2`/`t3`** | **100% Certified** |
| **Gate 4 60-Minute Guarded Soak (`dynamic_t2cd` + Lazy Vision)** | `1,158/1,158` (`-0.26%`) | **`1,128/1,128` (`122.54→122.57 tok/s`, `+0.02%`, `4,518 MiB` free VRAM, `98.2 MiB` GTT, `0.0 MiB` swap)** | **Zero drift (`+0.02%`)** |

---

## Phase 12 (`qwen4-opt12-rc1`): Dynamic Recurrent Depth (`T=1`/`T=2+CD`), Fused LoopBridge, `T=3` `2×64K` KV Split & Vision Co-Residency

Patches `0041`–`0044` (commit `ab271cc81`) eliminate the Phase 11 `T=3 @ 2×64K` GTT spill (`1,019 → 122.5–137.2 MiB`) via whole-layer `<= 768 MiB` KV buffer splitting (`0041`), fuse all 3 recurrent-depth `LoopBridge` epilogues into a single `gl_NumSubgroups`-portable shader (`20.64 us` total, `-290 us/step`, `1.4e-6..3.8e-6` max abs error vs CPU, `0042`–`0043`), add zero-restart per-request dynamic `loop_depth`/`loop_cd_omega` + `--loop-auto-thinking` with strict depth-tagged slot affinity and `SMALL_GRAPH_CACHE_MAX = 8` (`0044`), and certify optional `mmproj-BF16.gguf` Vision co-residency (`3/3` vision smokes, `0.00%` text regression).

| Metric (`qwen4-opt12-rc1`, `UD-Q4_K_XL` + `engram-Q8_0` + `D=2` `Q5_K` MTP) | **`qwen4_opt12_dynamic_t2cd` (`2×64K`, 4-Gate Certified Champion)** | `qwen4_opt12_vision_t2cd` (+ `mmproj-BF16`, `2×64K`) | `qwen4_opt12_loop_t3_2x64k` (`T=3` `2×64K`, `12A-1`) |
|---|---:|---:|---:|
| **`22/22` Holdout + `3/3` Smokes** | **`22/22` + `3/3` PASS** (`q10` `140.46` mean / **`151.23` peak**, `q12` **`155.87` peak MT**) | `10/10` (`140.08` mean / `150.66` peak, **`0.00%`** text delta) + **`3/3` vision** | — |
| **Sustained JSON (`phase6_suite`) / Mixed-Depth `T=1` JSON** | **`191.66 tok/s`** (`+36.0%` vs always-`T=2+CD`) / **`202.67 tok/s`** | **`202.46 tok/s`** mixed-depth `T=1` JSON | — |
| **Server `32K` / `49K` TTFT & `dual_32k` (`phase6_suite`)** | **`9.499 s` / `14.538 s` (`135.4` / `140.4 tok/s`), `dual_32k` `21.20 s`** | — | `dual_32k` `30.49 s` (`122.4 MiB` GTT) |
| **Hermes Mixed-Depth Cache (`A..E`, `16.7K` `T=2` + `T=1` aux/JSON/collision)** | **`5/5` PASS** (`99.98%` Turn-1 prefix retained, **`0` cross-depth leaks**) | **`5/5` PASS** (`99.84%` aux-iso, `0` cross-depth leaks) | — |
| **24-Problem 8K Eval (`quality24`)** | `21/24` (`140.23 tok/s` `+2.42` vs opt11, `70.21%` MTP) | — | **`22/24` (`code 8/10`)**, `112.61 tok/s`, **`137.2 MiB` GTT** |
| **Gate 1 Uninterrupted 20s D3cold (Free VRAM / GTT / Cold RAM / Wake)** | **`5,084 MiB` / `95→105 MiB` / `8,322 MiB` (`>=8 GiB`) / `1.62 s`** | `3,850 MiB` / `95→99 MiB` / `6,436 MiB` / `1.76 s` | `4,347 MiB` / **`123→131 MiB`** / `7,572 MiB` / `1.70 s` |
| **Gate 2 Full `test-backend-ops -b Vulkan1` & `verify_loop_math.py`** | **`25,721 / 25,721` (`100.000%`, `rc=0`) + bit-exact `t2`/`t3`** | Shared binary (`100%`) | Shared binary (`100%`) |
| **Gate 4 60-Minute Guarded Soak** | **`1,158/1,158` (`124.43→124.11 tok/s`, `-0.26%`, `5,199 MiB` free VRAM, `98.2 MiB` GTT, `0.0 MiB` swap)** | — | — |

---

## Repository Layout

```text
├── LICENSE                             # MIT License
├── README.md
├── CAMPAIGN_PLAN.md                    # Multi-phase optimization & 4-gate certification plan
├── QWEN4_R9700_OPTIMIZATION_REPORT.md  # Full Phases 1–15 engineering report, profiles, and results
├── GOAL_STARTING_PROMPT.md             # Campaign specification and invariants
├── model_manifest.json                 # Exact HF commit & SHA-256 checksums for weights
├── patches/                            # Unified git patch series (0001..0055) on llama.cpp 78ab1ed22
├── profiles/                           # Qwen4 DVM2 (64K/128K) and DVM3 (32K/64K/128K) draft vocab maps
├── harness/                            # Standalone Linux amdgpu hardware guard + qualification/soak harness
├── scripts/                            # ABBA llama-bench runner, Phase 6–15 suites, paired 16K LCB/AIME & Bo2/Bo4 TTS evals, hermes_tts_solve, code-edit spec bench, loop converter, DVM3 builder
├── builds/qwen4-opt-rc1/SHA256SUMS     # Certified Phase 4 release binary checksums
├── builds/qwen4-opt5-rc1/SHA256SUMS    # Certified Phase 5 release binary checksums
├── builds/qwen4-opt6-rc1/SHA256SUMS    # Certified Phase 6 release binary checksums
├── builds/qwen4-opt7-rc1/SHA256SUMS    # Certified Phase 7 release binary checksums
├── builds/qwen4-opt8-rc1/SHA256SUMS    # Certified Phase 8 release binary checksums
├── builds/qwen4-opt9-rc1/SHA256SUMS    # Certified Phase 9 release binary checksums
├── builds/qwen4-opt10-rc1/SHA256SUMS   # Certified Phase 10 release binary checksums
├── builds/qwen4-opt11-rc1/SHA256SUMS   # Certified Phase 11 release binary checksums (+ opt-in recurrent depth)
├── builds/qwen4-opt12-rc1/SHA256SUMS   # Certified Phase 12 release binary checksums (+ KV split, LoopBridge, dynamic depth)
├── builds/qwen4-opt13-rc1/SHA256SUMS   # Certified Phase 13 release binary checksums (+ sparse FA/GDN/MoE prefill, HC decode, lazy Vision)
├── builds/qwen4-opt14-rc1/SHA256SUMS   # Certified Phase 14 release binary checksums (+ strict 12-tok prompt-lookup + MTP hybrid & sampler skip)
├── builds/qwen4-opt15-rc1/SHA256SUMS   # Certified Phase 15 release binary checksums (+ reasoning_budget alias, max_draft=14 multi-turn lookup, RDNA 4 IQ3_S MoE)
├── handoff/phase5-opt5-handoff/        # Phase 5 (qwen4-opt5) specification & handoff package
├── handoff/phase6-opt6-handoff/        # Phase 6 (qwen4-opt6) roadmap & /goal handoff package
├── handoff/phase7-opt7-handoff/        # Phase 7 (qwen4-opt7) roadmap & /goal handoff package
├── handoff/phase8-opt8-handoff/        # Phase 8 (qwen4-opt8) roadmap & /goal handoff package
├── handoff/phase9-opt9-handoff/        # Phase 9 (qwen4-opt9, Tracks 1–3 + Hermes cutover) handoff package
├── handoff/phase10-opt10-handoff/      # Phase 10 (qwen4-opt10, WMMA MUL_MAT_ID + Hermes cache + Thinking sampler) handoff package
├── handoff/phase12-opt12-handoff/      # Phase 12 (qwen4-opt12, KV split + WMMA HC + dynamic depth + Q5_K_M/Vision) handoff package
├── handoff/phase13-opt13-handoff/      # Phase 13 (qwen4-opt13, Prefill sparse FA/GDN/MoE + HC decode + lazy Vision + paired eval) handoff package
├── handoff/phase14-opt14-handoff/      # Phase 14 (qwen4-opt14, Native Q8_0 FA audit + 16K sweep/TTS + selective precision + 12-tok lookup) handoff package
├── handoff/phase15-opt15-handoff/      # Phase 15 (qwen4-opt15, Thinking budget/split-temp + max_draft 8..12 + IQ3_S RDNA4 MoE + Bo4 TTS) handoff package
├── handoff/phase16-opt16-handoff/      # Phase 16 (qwen4-opt16, Hermes TTS/CodeT/Repair + mid-batch n=6..24 kernels + upstream rebase/PRs) handoff package
├── handoff/phase17-opt17-handoff/      # Phase 17 (qwen4-opt17, official 1207 MTP upgrade + D=2..5 sweep + T=1 vs v2.2 T=3 default re-architecture) handoff package
└── runs/                               # Structured JSON/JSONL evidence across Phases 1–16
```

---

## Reproducing the Certified Release Build (`qwen4-opt16-rc1`)

Apply the unified patch series (`patches/0001..0061`) onto upstream `llama.cpp` commit `78ab1ed22` using **Vulkan SDK 1.4.363+** (`glslc` with `GL_EXT_integer_dot_product`, `GL_KHR_cooperative_matrix`, and `GL_EXT_bfloat16` support):

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout -b qwen4-opt16 78ab1ed22
git am /path/to/qwen4-35b-a3b-r9700-opt/patches/*.patch

cmake -S . -B build-opt16-rc1 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_CCACHE=OFF \
  -DVulkan_GLSLC_EXECUTABLE=/path/to/vulkan-sdk/x86_64/bin/glslc \
  -DVulkan_INCLUDE_DIR=/path/to/vulkan-sdk/x86_64/include \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON \
  -DGGML_AVX512=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-opt16-rc1 --target llama-server llama-bench llama-cli test-backend-ops -j $(nproc)
```

### Patch Series Summary (`patches/`)
- `0001`–`0006`: Forward-ported RDNA 4 (`gfx1201`) R9700 optimizations (`opt4`–`opt7`): Q8_0 multi-column `B`-preload, FlashAttention `kvsep`/Wave32 tuning, `VkEvent` reclamation, grouped NVFP4/BF16 `MUL_MAT_ID`, Adaptive MTP + `DVM2` nested draft vocab + GDN replay fusion, 2-pass Vulkan `ARGMAX`, and `rbudget` GPU backend sampling.
- `0007`: Wave32 active-expert grouped `Q4_K`/`Q5_K`/`Q6_K` `MUL_MAT_ID` shader (`mul_mat_vec_id_grouped_qk_q8_1.comp`) + 2-op `HC_POST_GATE2` fusion.
- `0008`: Safe 3× `count_experts` caching (`ARGSORT`/`TOP_K`), Qwen4 `DVM2` nested 64K/128K draft head wiring, decode-guarded (`n_tokens <= 16`) K/V+QSA-`kpool`-only MTP catch-up, and `LLAMA_BENCH_PLE` split loader shim.
- `0009`: `SCALE_SILU` fusion in `unary.comp`, pre-sliced 4-op `HC_POST_GATE` in `qwen4exp.cpp`, and grouped `MUL_MAT_ID_MUL` routing-weight fusion across all 40 MoE down-projections.
- `0010`: **Phase 5A** — Fused Wave32 grouped MoE `gate + up + SwiGLU` (`MUL_MAT_ID_GLU`, `NUM_ROWS=2`, `MIN_BATCH=1`) across all 40/40 MoE layers (`-80` dispatches/step).
- `0011`: **Phase 5B** — Hoisted-A multi-column `Q8_0 × F32` MatVec on RDNA 4 bypassing `quantize_q8_1` + barrier (`-300` dispatches/step).
- `0012`: **Phase 5C** — Zero-extra-VRAM 3-tier nested `DVM3` (`32K/64K/128K`) draft vocab head (`ggml_view_2d` prefix slices) with Qwen4-calibrated vocab map (`scripts/build_qwen4_dvm2.py`).
- `0013`: **Phase 5D** — `QWEN4_PLE_GATE` (11-op Engram gate → 1 Wave32 shader), `SIGMOID_MUL_ADD` (40× shared-expert tails), `ADD_SOFTPLUS_MUL` (30× GDN alpha gates), and strided `UNARY_MUL` recovery.
- `0014`: **Phase 6B** — Zero-atomic 4-bit VGPR 1-VRAM-pass Wave32 radix `TOP_K` (`topk_radix_select.comp`, routed for `k >= 256 && ncols > 1024`), 4× unrolled `WG=1024` `TOP_K_MASK`, and per-graph QSA constant `FILL` hoisting (`-27` dispatches, `-205 us` at `49K`).
- `0015`: **Phase 6C-a** — `RMS_NORM_SCALE` (`-60` GDN L2-norm `SCALE` dispatches), `RMS_NORM_MUL_IMROPE` (`-40` QSA `ROPE` dispatches + MTP draft `VIEW_SET_ROWS`), and strided 3D gate `SIGMOID_MUL` (`-10` `CONT` dispatches).
- `0016`: **Phase 6C-b** — Fused `GDN_CONV_REPLAY_SILU` (`gdn_conv_replay_silu.comp`) collapsing 5 GDN conv-state ops (`GET_ROWS + CONCAT + CONT(TRANSPOSE) + CPY + SSM_CONV_SILU`) into 1 shader (`-120` dispatches/step in MTP, `-60` in `llama-bench`, `-839 us` logged).
- `0017`: **Phase 6D-a** — Fused Wave32 `Q8_0_HC_PRE_GATED` (`q8_0_hc_pre_gated.comp`, `m=8192, k=256`, zero LDS/barriers) collapsing `80×` `MUL_MAT_VEC + DSV4_HC_PRE` (`-80` dispatches, `-798 us/step`, 2.48× faster).
- `0018`: **Phase 6D-b** — Fused 2-row-per-WG DP4A `Q8_0_HC_DOWN_SILU` (`q8_0_hc_down_silu.comp`, `m=260, k=8192`, `vec4` B loads + in-register `packSnorm4x8` + `dotPacked4x8EXT`) collapsing `80×` `MUL_MAT_VEC + SCALE_SILU` (`-80` dispatches, `-220 us/step`).
- `0019`: **Phase 6E** — Wave32 decode `LIGHTNING_INDEXER` and native `Q8_0` fused `GET_ROWS_LIGHTNING_INDEXER` (`lightning_indexer_decode.comp`, 4 Wave32s/WG, zero LDS/barriers, cutting `49K` QSA indexer VRAM traffic 8.5× from `143.2 MB → 16.8 MB` and latency from `917 us → ~150 us`).
- `0020`: **Phase 6F** — Guard `SIGMOID_MUL_ADD` against internal `sig`/`mul` reuse in tail `ADD`, fixing a pre-existing Phase 5 edge case for **`25,721 / 25,721` (`100.000%`)** full Vulkan1 `test-backend-ops` parity.
- `0021`: **Phase 7A-1** — 4-lane coalesced Wave32 DP4A `Q8_0_GATE_UP_SILU` (`q8_0_gate_up_silu.comp`, `pack32(i16vec2)` + 2-op `subgroupShuffleXor` `amax` + `packSnorm4x8` + `dotPacked4x8EXT`) fusing shared-expert `gate + up + SwiGLU` across all 40 MoE layers (`-80` dispatches/step, shared-expert cluster `985 → 353 us` / `198 us` warm).
- `0022`: **Phase 7A-2/3** — 32-WG fused `ROUTER_TOPK_MOE` (`router_topk_moe.comp`, 4× unrolled `vec4`, coherent scratch/counter ring with per-wave `memoryBarrierBuffer()`) and Wave32 `DOT_SIGMOID_MUL_ADD` (`dot_sigmoid_mul_add.comp`, folding `40× m=1` shared-expert sigmoid gates into `SIGMOID_MUL_ADD`, `-40` dispatches/step, `465 → 210 us`).
- `0023`: **Phase 7B** — Single-pass Wave32 `rms_norm_vec4_128.comp` (4 rows/WG, zero barriers, `-53%` on `30× (128,32,3)`) and `rms_norm_vec4_2048.comp` (2 `vec4`/thread in registers, `-55%` on `82× (2048,4,3)`, total `-658 us/step` on `RMS_NORM`), `pack32(i16vec2)` in `q8_0_hc_down_silu.comp`, and RDNA 4 `Q8_0`/`Q5_K`/`Q6_K` `NUM_ROWS=2` in `mul_mat_vecq`.
- `0024`: **Phase 7C-1** — 128-bit `uvec4` `block_q4_K_packed128`/`block_q5_K_packed128` + `pack32(u16vec2)` `Q6_K` + `fma` in `mul_mat_vec_id_grouped_qk_q8_1.comp` (keeping `NUM_ROWS=2, MIN_BATCH=1`), and restricting `ROUTER_TOPK_MOE` default to `n_rows == 1` (`GGML_VK_ROUTER_MAX_N=1`).
- `0025`: **Phase 7C-2** — Hardware INT8 DP4A `q8_0_hc_pre_gated.comp` (`vec4` B quantized once via 4-lane `packSnorm4x8` and reused 4× across HC streams via `dotPacked4x8EXT`) and coalesced `vec4` `dsv4_hc_post_v4.comp` (`HAS_COMB==0` fast path for `80× HC_POST_GATE`).
- `0026`: **Phase 8A** — Dedicated coalesced 4-lane-per-block Wave32 DP4A `Q8_0` MatVec shader (`q8_0_matvec_dp4a.comp`, `NUM_ROWS=4, WAVES_PER_WG=8`, bypassing `quantize_q8_1` + barrier) dispatched strictly for `n == 4` (`m >= 1024, k >= 256, k % 32 == 0`).
- `0027`: **Phase 8B** — GDN dispatch collapse (`-90` dispatches/step): `rms_norm_vec4_128_mul_sigmoid.comp` (`RMS_NORM_MUL_SIGMOID_MUL`, `-30` `SIGMOID_MUL`), `gdn_beta_gate_prep.comp` (`GDN_BETA_GATE_PREP`, `-30` standalone `SIGMOID`), and `rms_norm_vec4_128_scale_pair.comp` (`RMS_NORM_SCALE_PAIR`, `-30` back-to-back `q_conv`/`k_conv` L2-norm `RMS_NORM+SCALE` pairs).
- `0028`: **Phase 8C** — Zero-realloc multi-size small-batch `ggml_cgraph` cache in `llama_context` (`SMALL_GRAPH_CACHE_MAX = 4`, configurable via `LLAMA_GRAPH_CACHE_SLOTS`, `n_tokens <= 8`), eliminating per-step `ctx_dft` draft (`n=1`) ↔ catch-up (`n=3`) graph rebuilds/reallocations at only ~25 MiB VRAM overhead.
- `0029`: **Phase 8C Fix** — Validate `graph->leafs[i]` sizes in `ggml_gallocr_needs_realloc()` (`ggml/src/ggml-alloc.c`), fixing a latent upstream-class buffer-overlap bug when unconsumed input leaves (e.g., QSA `pool_mask` in `kv_only` cached graphs) grow across concurrent multi-slot prefill+decode rebuilds.
- `0030`: **Phase 9A-1** — Built-in Linux `posix_fadvise(..., POSIX_FADV_DONTNEED)` incremental chunked page-cache eviction under `--load-mode none` in `src/llama-model-loader.cpp`, guaranteeing `0.0 MiB` startup swap and `0.0%` redundant page-cache residency even immediately after `mmap` runs.
- `0031`: **Phase 9A-2** — GPU-assisted lossless grammar sampling (`include/llama.h`, `src/llama-context.cpp`, `src/llama-sampler.cpp`, `common/sampling.cpp`): lazy single-row raw logits D2H (`llama_get_raw_logits_ith`), GPU top-1 speculative grammar verification (~95.6% accept rate on `sustained_json`), lossless top-K (`128/1024`) greedy fallback, and pure-greedy `temp=0` filter-chain collapse (`sustained_json` `140.93 → 189.86 tok/s`, `+34.7%` / `-3.46 ms/step`, bit-for-bit exact parity; `qualify10` `+4.5 tok/s`, peak `202.41 tok/s`).
- `0032`: **Phase 9B-1a** — Sparse GQA FlashAttention prefill folding (`gqa_ratio = qk_ratio`) in `ggml-vulkan.cpp` gated at the exact empirical breakeven `KV >= max(4096, 9 * n_kv_max)` (zero `0K–16K` regression, `-1.35 s` `49K` TTFT).
- `0033`: **Phase 9B-1c** — `KHR_coopmat` `16×16×16` FP16→FP32 WMMA prefill `LIGHTNING_INDEXER` (`lightning_indexer_cm1.comp`, 4 Wave32s, `BT=32 × BK=32`, causal all-`-inf` tile early-exit, `264/264` parity, `p1024 @ 32K/49K` `+22% / +35%`).
- `0034`: **Phase 9B-1d** — Fused MoE expert weighting `MUL + VIEW + MULTI_ADD` into single-pass `moe_weighted_sum.comp` (`n_exp ∈ [2..15]`), eliminating `5.23 GB`/chunk VRAM round-trips (`-11.6 ms/chunk`, `p8192 @ d=0` `4,333 tok/s`, `ctx_32k` TTFT `10.22 s`, `ctx_49k` TTFT `15.63 s`).
- `0035`: **Phase 9B-2** — Decode-priority prefill interleaving (`K=16` pure decode steps per concurrent long-prompt chunk, configurable via `LLAMA_SERVER_DECODE_PRIO_STEPS`, zero single-slot overhead), boosting `dual_32k` slow-slot streaming **`4.8×`** (`13.2 → 63.31 tok/s`) while cutting total `dual_32k` wall time `25.27 → 22.93 s`.
- `0036`: **Phase 10A-1** — RDNA 4 `KHR_coopmat` `128×64 Wave64` FP16→FP32 WMMA `MUL_MAT_ID` (`Q4_K`/`Q5_K`/`Q6_K`), removing the Intel-only `prefer_f16_b` gate, adding safe `count_experts` caching (`-78` single-WG dispatches/chunk), hoisting `row_ids` + `B` indexing out of the `K` loop in `mul_mm.comp`/`mul_mm_funcs.glsl`, and using subgroup barriers in the `COOPMAT` epilogue (`1,302/1,302` `MUL_MAT_ID` parity; `p8192` `+4.3%`, `ctx_32k` `-364 ms`, `ctx_49k` `-591 ms`).
- `0037`: **Phase 10A-2** — Fused Wave32 `KHR_coopmat` `Q8_0_HC_PRE_GATED` prefill shader (`q8_0_hc_pre_gated_mm_cm1.comp`, `n >= 5`, `BM_EMBD=32, BN=64, BK=32`, `16×16×16` WMMA), eliminating `5.30 GB`/chunk of intermediate gate VRAM traffic across all 79 HC pre-gates (`22.26 → 9.31 ms/chunk`, pushing `p2048 @ d=0` to **`4,954.6 tok/s`**, `p8192 @ d=0` to **`4,707.6 tok/s`** (`+9.0%`), `ctx_32k` TTFT to **`9.455 s`**, `ctx_49k` TTFT to **`14.500 s`**).
- `0038`: **Phase 10B** — Multi-turn Hermes prefix caching & GDN checkpoint latency (`tools/server/server-context.cpp`): gate trailing `n_last = 4` batch split and `is_done_prompt` checkpoint writes on `n_tokens > last_ckpt + 256` (`LLAMA_SERVER_FAST_CKPT_TAIL_STEP`), add automatic static system+tools prefix anchor checkpoint for `>= 4K` prompts while preserving `checkpoints.front()` under `--ctx-checkpoints 2`, and promote `--slot-prompt-similarity 0.50` (`--cache-ram 0` retained per Gate 1 ablation). Cuts warm Non-Thinking turn TTFT from `87.2 → 47.3 ms` min (`63.5 ms` mean), accelerates late system-prompt mutation **`8.4×`** (`0% → 93.75%` cache hit, `2,095 → 250.5 ms`), and eliminates `41`-tok auxiliary-request eviction (**`78.0×` faster**, `99.84%` hit, `58.2 ms`).
- `0039`: **Phase 10C-1** — Fused single-WG Vulkan probabilistic sampler (`fused_prob_sampler.comp`, `k <= 64`, registered in `ggml_vk_graph_optimize` to keep per-row MTP sampling chains contiguous) collapsing 23–30 post-`TOP_K` ops (`top_p + [min_p] + [temp] + dist`) per row (`69–90` ops/step across `n=3`) into `3 × 2.96 us = 8.88 us` (`47×` GPU op reduction, `-0.18..0.28 ms/step` on Official Thinking, **100% bit-exact parity** on `min_p=0.0` and `min_p=0.05`).
- `0040`: **Phase 11 (`qwen4-opt11-rc1`)** — Opt-in recurrent-depth sidecar adapter (`--loop-adapter`, `--loop-depth`, `--loop-cd-omega` / `LLAMA_LOOP_*`) for `Looped-Qwen4-35B-A3B`: allocates isolated virtual per-pass QSA KV, indexer `kpool`, and GDN recurrent/conv caches (`L41..72`) reusing physical `L12..27` weights with zero weight duplication, wires 4-stream `HCWorkspaceEntry`, 4× `HCCrossPassMixer` (`delta_rms_match=true`), and `LoopCD-Hidden` (`~269 us/step` total bridge cost, zero `T=1` overhead when disabled). Doubles hard algorithmic coding accuracy on `UD-Q4_K_XL` (`4/10 → 8/10`, `+4/-0` paired wins) while lifting stock `Q5_K` MTP acceptance (`67.3% → 70.5%`), certified across Gates 1–4 (`1,217/1,217` 60-min soak at `123.1 tok/s`, `+0.10%` drift, `0.0 MiB` swap).
- `0041`: **Phase 12A-1** — Whole-layer `<= 768 MiB` device KV cache buffer splitting (`src/llama-kv-cache.cpp`) when expected non-host KV size exceeds `1,536 MiB`, eliminating the `1,019 MiB` `T=3 @ 2×64K` RADV GTT spill down to `122.5–137.2 MiB` GTT while leaving `T=1` (`1,360 MiB`) untouched.
- `0042`–`0043`: **Phase 12A-3** — Fused `gl_NumSubgroups`-portable `LoopBridge` epilogue shader (`loop_bridge_epilogue.comp`, Modes 0/1/2 for `HCCrossPassMixer`, `HCWorkspaceEntry`, and `LoopCD-Hidden`), collapsing 52 dispatches/step at `T=2+CD` into `20.64 us` (`-290 us/step`, `1.4e-6..3.8e-6` max abs error vs CPU, `+2.4 tok/s` live `quality24`, `+4.3 tok/s` `qualify12` peak MT, `0%` `T=1` regression).
- `0044`: **Phase 12B (`qwen4-opt12-rc1`)** — Zero-restart per-request dynamic `loop_depth`/`loop_cd_omega`, `--loop-auto-thinking`, opt-in `--loop-cd-mode always|thinking`, `SMALL_GRAPH_CACHE_MAX = 8` keyed on `(loop_depth, loop_cd_omega)`, strict depth-tagged `server_prompt::loop_depth` slot/cache affinity with `<1024`-token `T=1` slot recycling, and virtual-layer `build_rope(..., il_w)` OOB fix (`sustained_json` `191.66 tok/s`, `T=1` mixed-depth JSON `202.67 tok/s`, `0` cross-depth leaks, `1,158/1,158` 60-min soak at `124.11 tok/s`, `-0.26%` drift, `0.0 MiB` swap).
- `0045` & `0050`: **Phase 13A-1** — Direct-index block-union `G=8` Wave32 `KHR_coopmat` sparse FlashAttention prefill (`fa_sparse_from_topk.comp`, `fa_sparse_union_from_topk.comp`, `flash_attn_sparse_cm1.comp`, `flash_attn_sparse_union_cm1.comp`), eliminating dense `TOP_K_MASK` + `fa_sparse_compact` scanning for QSA `top-k=512` (`pp1024 @ d=32K/49K` `+14.8% / +20.2%`, `ctx_32k` `-594 ms`, `ctx_49k` `-1.11 s`), with strict `Q8_0` `use_dequant_kv` eligibility sync and `direct_sparse` consumption assertion (`0050`, fixing `32 <= N < 64` remainder ubatches in concurrent `dual_32k`).
- `0046`: **Phase 13A-2** — Wave32 `V=64, NSUB=16, C=16, PAD=4` `KHR_coopmat` chunked `GATED_DELTA_NET` prefill (2048×-scaled FP16 hi/lo split, zero `maintenance1` dependency; `98/98` parity, `14.21 → 7.67 ms/chunk` `1.85×`, `ctx_32k` `-310 ms`, `ctx_49k` `-291 ms`).
- `0047`: **Phase 13A-3** — Prefill `MUL_MAT_ID` `Q4_K`/`Q5_K` `gate+up+SwiGLU` fusion (`mul_mm_id_glu_cm1.comp`, `f32acc`, `1,302/1,302` parity + `20/20` standalone CPU-vs-Vulkan1 `NMSE = 3.18e-5`, `+3.33%` `p8192`, `ctx_32k` `-304 ms`, `ctx_49k` `-441 ms`).
- `0048`: **Phase 13B-1** — 64-WG 512-thread 2-lane/block warp-reduced `Q8_0_HC_DOWN_SILU` decode shader (`q8_0_hc_down_silu.comp`, `393 GB/s`, `5.75 us/call`, `20/20` CPU-vs-Vulkan1 `NMSE = 3.5e-8`, `-141 us/step` on `T=2+CD`, `-102 us/step` on `T=1`).
- `0049`: **Phase 13C-1 (`qwen4-opt13-rc1`)** — Lazy on-demand CPU Vision (`--no-mmproj-offload --mmproj-idle-unload <sec>`) with text-only bypass and zero-leak `mtmd_free` + `malloc_trim(0)` unload (`0 MiB` R9700 VRAM, `3/3` vision smokes `1.09–1.12 s`, `0%` text regression, `-220.2 MiB` net `VmRSS` post-unload vs startup).
- `0051`: **Phase 14D (`qwen4-opt14-rc1`)** — Strict long-span (`--spec-mtp-lookup-min 12`, `0 = off`) prompt-only rolling-hash prompt-lookup fast path before `ctx_dft` emitting `min(avail, 6)` draft tokens on exact verified `>= 12`-token prompt matches (with `need_n_rs_seq >= 6` under Qwen4 `rs_replay` at `< 5 MiB` VRAM), plus runtime skipping of inactive dummy backend sampler chains in `src/llama-graph.cpp:build_sampling()` (`+86.14%` mean decode on code-edit/log-quote tasks `191.88 → 357.15 tok/s`, peak `371.53 tok/s`, `5/5` SHA-256 bit-exact at `temp=0`, zero regression and `+0.3%..+0.5%` faster `sustained_json`).
- `0052`: **Phase 14 Hotfix (`f79b2ba13`)** — Fixes concurrent probabilistic (`temp > 0`) backend-sampling graph reuse under `SMALL_GRAPH_CACHE_MAX = 8` by checking per-sequence `sampling_rows` in `llm_graph_input_sampling::can_reuse()`, skipping `backend_reset` on zero-output prefill ubatches, and invalidating sibling cached slots (`free_sched=false`) when active backend sampling rebinds `llama_sampler_dist::inp_uniforms`.
- `0053`: **Phase 15A (`a488744e8`)** — Accepts per-request `reasoning_budget` JSON alias alongside `reasoning_budget_tokens`/`thinking_budget_tokens` in `tools/server/server-common.cpp` and honors explicit `-1` (unrestricted) override against a non-negative server default, preserving full GPU backend sampling & MTP throughput (`+10.0 pp` LCB v6 rescue at `budget=12288`, `0/90` truncations, `-16.5%` wall time).
- `0054`: **Phase 15B (`450091e8c`)** — Configurable `--spec-mtp-lookup-max N` (`3..15`, default `14`, env `LLAMA_ARG_SPEC_MTP_LOOKUP_MAX`), incremental multi-turn prompt/tool corpus indexing (`append_prompt_tokens()`, strictly excluding current-turn generated tokens), and raising `use_small_cache` token cap from `8 → 16` in `src/llama-context.cpp` (eliminating graph rebuilds for both `N=14` prompt-lookup verify and 4-slot concurrent `D=2` decode; **`490.65 tok/s` edit mean `+155.2%`**, **`588.89 tok/s` multi-turn `+205.4%`**, `6/6` SHA-256 bit-exact at `temp=0`).
- `0055`: **Phase 15C (`e9143e01e`, `qwen4-opt15-rc1`)** — RDNA 4 `IQ3_S`/`IQ3_XXS` `LOAD_VEC_A=8` + branchless sign-negation `KHR_coopmat` `MUL_MAT_ID` prefill (`vulkan-shaders-gen.cpp`, `mul_mm_funcs.glsl`), fused `gate+up+SwiGLU` prefill (`mul_mm_id_glu_cm1.comp`, `34/40` MoE layers), and zero-LDS L1-cached `iq_grid` Wave32 `SDOT4` grouped `IQ3_S`/`IQ3_XXS` decode (`mul_mat_vec_id_grouped_qk_q8_1.comp`, `min_batch=2` for `for_glu`), passing `1,302/1,302` `MUL_MAT_ID` parity and enabling certified `GSQ-RCO IQ3_S` `4×64K` (`239.9 tok/s` 4-slot) and `2×128K` + GPU Vision (`108.9K` haystack exact recall) profiles.
- `0056`: **Phase 16B (`3995bf5ba`)** — Zero-spill L1-streaming RDNA 4 mid-batch (`n ∈ [5..12]`) `Q8_1` MatVec (`matvec_midbatch_q8_1.comp` for `Q8_0`/`Q6_K`/`Q5_K`/`IQ4_XS`, `NUM_ROWS=1`, `~23–28` VGPRs, `c6/c8/c12`), `q8_0_hc_down_silu_q8_1.comp` (`c6/c8/c12` + tiled `n=13..24`), and tiled `q8_0_gate_up_silu.comp` (`NUM_COLS=6`, `n=5..24`), eliminating the mid-batch dense GEMM cliff (`+21.8%` `UD-Q4` / `+20.4%` `IQ3_S` warm `pp=12`, `0.0%` `n=1..4` delta).
- `0057`–`0061`: **Phase 16C (`f7d35daee`, `qwen4-opt16-rc1`)** — Cleanly cherry-picked upstream `llama.cpp` wins (`0a069810e` MTP full-width `hnorm`, `a105b1924` MTP `eh_proj` single matmul, `b40e0def7` server failed-decode prompt clear, `0379ee269` Vulkan `rms_norm` OOB clamp, `aace1f594` Vulkan `ROUND` fix), delivering `+5.1–6.4%` additional orthogonal 4-slot lift (total **`+20.7%..+21.8%`** on `UD-Q4` `4×32K`), `501.70` / `604.87 tok/s` code-edit/multi-turn, and `1,196/1,196` 60-min soak. Standalone upstream-ready PR patchsets against `origin/master` (`a9d9b7e28`) are curated in `patches/upstream_candidates/`.

---

## Operational Notes

- **Engram RAM residency & zero startup swap**: Always launch with `--load-mode none --lazy-mode off --cache-ram 0 --slot-prompt-similarity 0.50` when placing `engram-Q8_0` (`20.27 GiB`) in CPU RAM (`--ple <engram> -ot per_layer_token_embd=CPU`). Patch `0030` automatically evicts Linux page cache via `POSIX_FADV_DONTNEED` during shard reads, keeping startup and steady-state swap at `0.0 MiB`, while `--slot-prompt-similarity 0.50` prevents short auxiliary requests from evicting long interactive agent sessions.
- **Idle D3cold safety**: Keep `--cache-ram 0` on 64 GiB-class hosts so `amdgpu` D3cold eviction of the `26.7 GiB` VRAM working set retains `> 8 GiB` free host RAM (`9,234–35,494 MiB` measured) alongside the `20.27 GiB` engram and wakes cleanly (`0.127–1.51 s`).
- **Portable AVX2**: CPU `engram-Q8_0` gather is DDR5 random-row-read bound (`~25–45 us/step`); `AVX-512` yielded `0.0%` speedup in A/B testing, so `qwen4-opt9-rc1` builds with portable `AVX2`.
