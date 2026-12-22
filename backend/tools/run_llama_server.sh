#!/usr/bin/env bash
# [Linux] Serve the model for the app on an NVIDIA GPU. run.sh does this for you;
# run it by hand to keep the model loaded between API restarts.
#
#   tools/run_llama_server.sh              Qwen, for the app (platforms/linux.env)
#   tools/run_llama_server.sh rerank       the passage reranker, beside Qwen
#   tools/run_llama_server.sh reviewer     MedGemma 2, the second-model reviewer
#                                          for the Mac (docs/workstation-setup-mac-dell.md):
#                                          set REVIEWER_BIND and REVIEWER_KEY_FILE
# The 6 GB card holds Qwen with the reranker, or MedGemma - not all three.
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/platform_env.sh

if [[ "${1:-app}" == reviewer ]]; then
  args=(-m "${REVIEWER_MODEL:-$HOME/llm/models/medgemma-2-E4B-it-Q4_K_M.gguf}" -c 32768
        --host "${REVIEWER_BIND:?set REVIEWER_BIND to the Tailscale IP of this machine}" --port "${REVIEWER_PORT:-8080}"
        --api-key-file "${REVIEWER_KEY_FILE:?set REVIEWER_KEY_FILE to a file only you can read}")
elif [[ "${1:-app}" == rerank ]]; then
  # One passage at a time: 4 at once was no faster and took more memory.
  args=(-m "$RERANK_MODEL_FILE" --reranking -c 512 -b 512 --host 127.0.0.1 --port "$RERANK_PORT")
else
  args=(-m "$LLAMA_MODEL" -c "$LLAMA_CTX" -ctk "$LLAMA_KV_TYPE" -ctv "$LLAMA_KV_TYPE"
        --host 127.0.0.1 --port "$LLAMA_PORT")
  layers="$LLAMA_GPU_LAYERS"
fi
[[ -x "$LLAMA_SERVER_BIN" ]] || { echo "No llama-server at $LLAMA_SERVER_BIN - run backend/tools/build_llama_cpp.sh" >&2; exit 1; }
# -fit off: fail loudly when VRAM is short instead of silently moving layers to the CPU.
exec tools/hold_performance.py "$LLAMA_SERVER_BIN" "${args[@]}" \
  -ngl "${layers:-99}" -fit off -fa on -ub 512 --parallel 1 --no-webui
