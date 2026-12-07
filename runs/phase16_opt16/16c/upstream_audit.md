# Phase 16C — Upstream `llama.cpp` Delta Audit & Rebase Decision

- **Campaign Anchor Base**: `78ab1ed22` (`55` patches `0001..0055` through `qwen4-opt15-rc1` `e9143e01e`, plus `0056` `qwen4-opt16b`).
- **Audited Upstream Tip**: `ggml-org/llama.cpp` `origin/master` `a9d9b7e28` (`87` commits ahead of `78ab1ed22`, read-only fetch; zero upstream pushes).

## 1. Upstream Commit Classification (`78ab1ed22..a9d9b7e28`)

| Commit | Area | Summary | Disposition for `qwen4-opt16` |
|---|---|---|---|
| `0a069810e` | `qwen4exp` | Normalize MTP hidden input (`nextn.hnorm`) over full `hc*n_embd` width (#33778) — improves MTP self-fed draft acceptance with identical target output | **PROMOTED** (`0057`, clean cherry-pick, `+5.1–6.4%` orthogonal 4-slot lift with `a105b1924`) |
| `a105b1924` | `qwen4exp` | Run MTP `eh_proj` as one matmul over all streams & tokens (#33702) — eliminates `12×` separate `Q5_K` weight reads per 4-slot MTP step (`-0.28 ms/step`) | **PROMOTED** (`0058`, clean cherry-pick) |
| `b40e0def7` | `server` | Clear cached prompt of slots aborted by failed decode (#33777) — prevents stale slot cache after transient failure | **PROMOTED** (`0059`, clean cherry-pick) |
| `0379ee269` | `vulkan` | Clamp `rms_norm_mul_rope` read to avoid OOB (#33705) | **PROMOTED** (`0060`, clean cherry-pick) |
| `aace1f594` | `vulkan` | Fix `ROUND` for values just below 0.5 and large odd integers (#33528) | **PROMOTED** (`0061`, clean cherry-pick) |
| `b11253a1d` | `vulkan` | FlashAttention `split_k` reduce & MLA GQA grouping (#33267) | Deferred (touches `get_fa_tuning_params` signature conflicting with our RDNA 4 sparse FA patch series; Qwen4 uses sparse FA / GQA=8, not MLA) |
| `c3e91d61a`, `f5e106b4e` | `vulkan` | RDNA 3/4 FA flip shader large-ubatch & Vision encoder tuning (#33683, #33800) | Deferred (conflicts with our custom RDNA 4 FA patch series in `ggml-vulkan.cpp`; Vision is lazy CPU on primary profiles) |
| `8b8de44c2`, `7a7142b20`, `56354d960` | `server` | Jinja bitmask media marking & mmproj loading event cleanup | Reflected in rebased upstream PR candidate `patches/upstream_candidates/03-server-lazy-mmproj-idle-unload.patch` |
| `04b24aa53` | `qwen35` | Upstream `d2t` draft-vocab trim for Qwen3.5 MTP (#29143) | Informational (Qwen4 already uses our `DVM3` nested `32K/64K/128K` draft vocab map) |
| Remaining ~76 commits | WebGPU / Metal / CUDA / SYCL / OpenVINO / Hexagon / UI / other models | Non-Vulkan / non-Qwen4 changes | Not needed for RDNA 4 Qwen4 production binary |

## 2. Isolated Test-Rebase Verdict

- Created isolated worktree `wt-opt16-rebase` (`qwen4-opt16-rebase`) on the build host and ran `git rebase --onto origin/master 78ab1ed22`.
- Rebase halted immediately at patch #2 (`feaf3bd6b`) in `ggml/src/ggml-vulkan/ggml-vulkan.cpp` due to upstream `get_fa_tuning_params` signature changes (`#33683`/`#33800`/`#33267`), with 19 overlapping files across the 55-patch stack.
- **Decision**: Retain `78ab1ed22` as the clean, zero-conflict base preserving patches `0001..0055` strictly intact (Hard Invariant #2), and **cherry-pick the 5 clean, zero-conflict, high-value upstream commits** (`0a069810e`, `a105b1924`, `b40e0def7`, `0379ee269`, `aace1f594`) directly on top as patches `0057..0061`.
- Empirical validation of the 5 cherry-picks in isolation on `UD-Q4_K_XL` `4×32K` (`bench_concurrent_4slot.py`, `temp=0.6`, `0` errors):
  - `T=1`: `247.17 → 259.67 tok/s` agg wall (`+5.1%`), `285.34 → 303.47 tok/s` sum-of-slots (`+6.4%`)
  - `T=2+CD`: `186.80 → 197.88 tok/s` agg wall (`+5.9%`), `215.05 → 224.68 tok/s` sum-of-slots (`+4.5%`)

## 3. Standalone Upstream-Ready PR Patchsets (`patches/upstream_candidates/`)

All 4 standalone patchsets were curated without Qwen4-private coupling and verified with `git apply --check` against `origin/master` (`a9d9b7e28`):
1. `patches/upstream_candidates/01-load-mode-none-posix-fadv-dontneed.patch` (`0030`)
2. `patches/upstream_candidates/02-server-reasoning-budget-alias-override.patch` (`0053`)
3. `patches/upstream_candidates/03-server-lazy-mmproj-idle-unload.patch` (`0049`, cleanly rebased onto `a9d9b7e28` media bitmask chat path)
4. `patches/upstream_candidates/04-vulkan-iq3s-iq3xxs-load-vec-a8.patch` (`0055` coopmat1 `LOAD_VEC_A=8` subset)
