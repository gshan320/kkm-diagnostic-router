#!/usr/bin/env bash
# [Linux] Fetch the model files platforms/linux.env points at, into ~/llm/models:
# Qwen3.5-9B (5.7 GB download) and the passage reranker, converted here from the
# original weights. Files already present are kept. Run build_llama_cpp.sh first.
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/platform_env.sh
SRC="${LLM_HOME:-$HOME/llm}/src/llama.cpp"
QWEN_URL="${QWEN_URL:-https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf}"

if [[ ! -f "$LLAMA_MODEL" ]]; then
  [[ "$(basename "$LLAMA_MODEL")" == "$(basename "$QWEN_URL")" ]] || { echo "LLAMA_MODEL is $LLAMA_MODEL: set QWEN_URL to its download address" >&2; exit 1; }
  mkdir -p "$(dirname "$LLAMA_MODEL")"
  curl -fL --retry 3 -C - -o "$LLAMA_MODEL.part" "$QWEN_URL"
  mv "$LLAMA_MODEL.part" "$LLAMA_MODEL"
fi
echo "Language model: $LLAMA_MODEL"

if [[ ! -f "$RERANK_MODEL_FILE" ]]; then
  [[ -f "$SRC/convert_hf_to_gguf.py" ]] || { echo "No llama.cpp source at $SRC - run tools/build_llama_cpp.sh" >&2; exit 1; }
  mkdir -p "$(dirname "$RERANK_MODEL_FILE")"
  WEIGHTS="$(../.venv/bin/python -c '
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], allow_patterns=["*.json", "model.safetensors", "sentencepiece*"]))' "${RERANKER_MODEL:-BAAI/bge-reranker-base}" | tail -1)"
  # 32-bit on purpose: 16-bit runs 3x slower on a GTX 16-series card, and 8-bit
  # chose different passages in 5 of 26 recorded calls.
  PYTHONPATH="$SRC/gguf-py" ../.venv/bin/python "$SRC/convert_hf_to_gguf.py" "$WEIGHTS" --outtype f32 --outfile "$RERANK_MODEL_FILE.part"
  mv "$RERANK_MODEL_FILE.part" "$RERANK_MODEL_FILE"
fi
echo "Reranker:       $RERANK_MODEL_FILE"
