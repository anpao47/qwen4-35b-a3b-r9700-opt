# Autonomous `/goal` Starting Prompt — Qwen4-35B-A3B DISIRI R9700 Optimization Campaign

Copy/paste this prompt with `/goal` once Phase 0 downloads are verified and you are ready to execute Phases 1–4 autonomously:

---

> Execute the Qwen4-35B-A3B (`UD-Q4_K_XL` in VRAM + `engram-Q8_0` in CPU RAM) optimization campaign on DISIRI (`AMD Radeon AI PRO R9700`, `Vulkan1`, `gfx1201`) following `<repo-root>/CAMPAIGN_PLAN.md`.
>
> **Resources & Paths**:
> - Campaign workspace & plan: `<repo-root>/CAMPAIGN_PLAN.md`
> - Model manifest & verified weights: `<repo-root>/model_manifest.json`
>   - Backbone (`23.02 GiB`): `$MODELS_DIR/qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
>   - Engram (`20.27 GiB` CPU RAM): `$MODELS_DIR/qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file`
> - Build host: `<build-host>` (`Linux x86_64`, Vulkan SDK `1.4.363`, `-DGGML_CCACHE=OFF`)
> - Prior R9700 patches & guarded harnesses: `$HOME/Projects/DISIRI_MODEL_OPTIMIZATION/handoff/opt7-tier2-phased-handoff/`
>
> **Hard Invariants**:
> 1. Zero OS/driver/kernel/firmware/GGUF changes. Never push to external Git remotes.
> 2. Stop `disiri-llama-server.service` before any guarded R9700 run and restore it cleanly when done (unless explicitly instructed to cut over live).
> 3. Enforce all 4 promotion gates: `disiri_guard.py` (+ RAM/swap & idle D3cold recovery), 100% `test-backend-ops -b Vulkan1` parity, counterbalanced ABBA `llama-bench` + 22/22 holdout qualification (greedy + Qwen4 official `temp=1.0/0.7, top_k=20` + JSON grammar), and a 60-minute guarded soak.
>
> **Execution Order**:
> 1. **Phase 1**: Build stock `llama.cpp >= v1.1.1` on `<build-host>`, capture guarded `llama-bench`, `2×64K` `llama-server` baseline, RAM/VRAM/engram residency, and `GGML_VK_PERF_LOGGER=1` traces (`M=1`, MTP `M=3/4`, `pp8192`).
> 2. **Phase 2**: Forward-port applicable `opt4–opt7` patches (`0001..0006`) onto `v1.1.1+` and verify ABBA + parity + qualification gains.
> 3. **Phase 3**: Profile-driven Qwen4 optimizations (256-expert indirect active-expert `MUL_MAT_ID` compaction + grouped `Q4_K`/`Q5_K`/`Q6_K`, MTP depth + `248K` DVM2 + K/V-only catch-up, Hyper-Connections / GDN / QSA dispatch reduction, and CPU engram + D3cold RAM tuning).
> 4. **Phase 4**: Full 4-gate certification including 60-minute guarded soak, unified patch export, `disiri_model_ctl.py` profile registration, and final engineering report.
