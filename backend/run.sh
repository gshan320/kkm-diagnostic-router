#!/usr/bin/env bash
# Start the KKM Diagnostic Router API on http://127.0.0.1:8000
# Docs: http://127.0.0.1:8000/docs
#
# The platform (backend/platforms/macos.env or linux.env) is chosen by
# KKM_PLATFORM, "auto" by default. On Linux this also starts llama-server, and
# stops it again on exit; one that is already running is used and left alone.
set -euo pipefail

cd "$(dirname "$0")"

if [[ -d "../.venv" ]]; then
  # shellcheck source=/dev/null
  source "../.venv/bin/activate"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  echo "Using already-active virtualenv: $VIRTUAL_ENV"
else
  echo "No virtualenv found. Run ./init_project.sh from the project root first." >&2
  exit 1
fi

# backend/.env is optional: every setting has a working default and there is
# no API key to supply. See .env.example for the overrides that exist.
source tools/platform_env.sh
echo "Platform: $KKM_PLATFORM (engine: $LLM_ENGINE)"

CHUNKS=$(python - <<'PY'
try:
    from app.ingest import get_collection
    print(get_collection().count())
except Exception:
    print(0)
PY
)
CHUNKS="${CHUNKS##*$'\n'}"   # log lines come before the count
if [[ "$CHUNKS" == "0" ]]; then
  echo "WARNING: the vector index is empty. Run: python -m app.ingest --reset" >&2
else
  echo "Vector index: $CHUNKS chunks."
fi

API=(uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir app)

if [[ "$LLM_ENGINE" != llamacpp ]]; then
  exec "${API[@]}"
fi

mkdir -p data/logs
STARTED=()
trap 'kill "${STARTED[@]}" 2>/dev/null || true; wait "${STARTED[@]}" 2>/dev/null || true' EXIT

# serve <mode> <url> <log>: start one llama-server unless it is already up.
serve() {
  local pid
  if curl -sf --max-time 2 "$2/health" >/dev/null; then
    echo "Model server ($1): already running at $2"
    return 0
  fi
  tools/run_llama_server.sh "$1" > "data/logs/$3" 2>&1 &
  pid=$!
  STARTED+=("$pid")
  echo "Model server ($1): loading ..."
  for _ in $(seq 240); do
    curl -sf --max-time 2 "$2/health" >/dev/null && { echo "Model server ($1): ready at $2"; return 0; }
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
  done
  echo "Model server ($1): did not start. Last lines of data/logs/$3:" >&2
  tail -8 "data/logs/$3" >&2
  return 1
}

serve app "$LLAMA_SERVER_URL" llama-server.log || exit 1
if [[ "$RERANK_DEVICE" == llama-server ]]; then
  serve rerank "$RERANK_SERVER_URL" rerank-server.log || echo "Reranking on the CPU instead: slower, same model." >&2
fi
"${API[@]}"
