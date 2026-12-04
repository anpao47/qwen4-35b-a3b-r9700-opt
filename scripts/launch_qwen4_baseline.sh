#!/usr/bin/env bash
# Baseline launcher for Qwen4-35B-A3B UD-Q4_K_XL (VRAM) + Q8_0 engram (CPU system RAM) on DISIRI R9700.
# Requires a llama.cpp build >= v1.1.1 (includes PR #33626 Qwen4 + PR #31185 --ple).
set -euo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-}"
MODEL_PATH="${MODEL_PATH:-${MODELS_DIR:-$HOME/Models}/qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
ENGRAM_PATH="${ENGRAM_PATH:-${MODELS_DIR:-$HOME/Models}/qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8081}"
CTX_SIZE="${CTX_SIZE:-131072}"
PARALLEL="${PARALLEL:-2}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
UBATCH_SIZE="${UBATCH_SIZE:-512}"
MTP_DRAFT_N="${MTP_DRAFT_N:-2}"
LAZY_MODE="${LAZY_MODE:-off}"       # "off" loads/keeps engram resident in RAM; test vs "on" in Phase 3
LOAD_MODE="${LOAD_MODE:-none}"      # "none" keeps engram 100% resident in RAM without mmap backbone eviction
CACHE_RAM_MIB="${CACHE_RAM_MIB:-0}" # start at 0 to avoid GTT/RAM pressure; sweep carefully in Phase 3
PREWARM="${PREWARM:-0}"

if [[ -z "$LLAMA_SERVER" ]]; then
  echo "ERROR: Set LLAMA_SERVER=/path/to/llama-server (must be llama.cpp >= v1.1.1 with Qwen4 + --ple)" >&2
  exit 2
fi

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "ERROR: Model backbone not found: $MODEL_PATH" >&2
  exit 2
fi

if [[ ! -f "$ENGRAM_PATH" ]]; then
  echo "ERROR: Q8_0 engram not found: $ENGRAM_PATH" >&2
  exit 2
fi

if [[ "$PREWARM" == "1" ]]; then
  python3 "$(dirname "$0")/prewarm_engram.py" --engram "$ENGRAM_PATH"
fi

# NOTE: Stop disiri-llama-server.service before launching on DISIRI R9700 (Vulkan1).
exec "$LLAMA_SERVER" \
  -m "$MODEL_PATH" \
  --ple "$ENGRAM_PATH" \
  --alias "Qwen4-35B-A3B-UD-Q4_K_XL-engram-Q8_0" \
  --device Vulkan1 \
  --split-mode none \
  -ngl 999 \
  --fit off \
  -ot "per_layer_token_embd=CPU" \
  --load-mode "$LOAD_MODE" \
  --lazy-mode "$LAZY_MODE" \
  --flash-attn on \
  -ctk q8_0 -ctv q8_0 \
  --parallel "$PARALLEL" \
  --no-kv-unified \
  --ctx-size "$CTX_SIZE" \
  --batch-size "$BATCH_SIZE" \
  --ubatch-size "$UBATCH_SIZE" \
  --ctx-checkpoints 2 \
  --no-context-shift \
  --cache-reuse 0 \
  --cache-ram "$CACHE_RAM_MIB" \
  --spec-type draft-mtp \
  --spec-draft-n-max "$MTP_DRAFT_N" \
  --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --metrics \
  --host "$HOST" \
  --port "$PORT" \
  "$@"
