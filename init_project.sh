#!/usr/bin/env bash
# One-shot setup for the KKM Diagnostic Router prototype.
#
#   ./init_project.sh              # venv + pip + npm + directories
#   ./init_project.sh --ingest     # also build the ChromaDB index (few minutes)
#
# Safe to re-run: nothing is deleted and existing files are left alone.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

BOLD=$'\033[1m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'; OFF=$'\033[0m'
step() { printf "\n%s==> %s%s\n" "$BOLD" "$1" "$OFF"; }
ok()   { printf "  %s✓%s %s\n" "$GREEN" "$OFF" "$1"; }
warn() { printf "  %s!%s %s\n" "$YELLOW" "$OFF" "$1"; }
die()  { printf "  %s✗%s %s\n" "$RED" "$OFF" "$1" >&2; exit 1; }

# Same switch as the app: KKM_PLATFORM=auto|macos|linux (backend/platforms/).
source backend/tools/platform_env.sh
ok "platform: $KKM_PLATFORM (engine: $LLM_ENGINE)"

RUN_INGEST=0
[[ "${1:-}" == "--ingest" ]] && RUN_INGEST=1

# ---------------------------------------------------------------- directories
step "Creating directories"
mkdir -p backend/data/raw_pdfs backend/data/raw_json backend/data/chroma_db \
         backend/app frontend/src/app frontend/src/components frontend/src/lib
ok "backend/data/{raw_pdfs,raw_json,chroma_db}"

# --------------------------------------------------------------------- python
step "Python environment"
if [[ -d .venv ]]; then
  PYTHON_BIN=.venv/bin/python
elif [[ -z "${PYTHON_BIN:-}" ]]; then
  # Fedora 45's python3 is 3.15, for which onnxruntime (chromadb) has no wheel yet.
  PYTHON_BIN=python3
  if [[ "$KKM_PLATFORM" == linux ]]; then
    for v in 3.14 3.13 3.12; do command -v "python$v" >/dev/null && { PYTHON_BIN="python$v"; break; }; done
  fi
fi
command -v "$PYTHON_BIN" >/dev/null || die "python3 not found (macOS: brew install python; Fedora: sudo dnf install python3.14)"
"$PYTHON_BIN" -c 'import sys; sys.exit(sys.version_info >= (3, 15))' \
  || die "Python 3.15 is too new for chromadb. Fedora: sudo dnf install python3.14, then run this again"
PY_VERSION="$("$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
ok "using $PYTHON_BIN (Python $PY_VERSION)"

if [[ ! -d .venv ]]; then
  "$PYTHON_BIN" -m venv .venv
  ok "created .venv"
else
  ok ".venv already present"
fi
# shellcheck source=/dev/null
source .venv/bin/activate

python -m pip install --quiet --upgrade pip
if [[ "$KKM_PLATFORM" == linux ]]; then
  # The plain Linux torch wheel brings ~3 GB of CUDA libraries. Retrieval runs on
  # the CPU here (the GPU is full with the language model), so use the CPU wheel.
  python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
fi
step "Installing backend dependencies (torch + chromadb take a few minutes)"
python -m pip install --quiet -r backend/requirements.txt
ok "$(python -m pip list 2>/dev/null | wc -l | tr -d ' ') packages installed"

if [[ ! -f backend/.env ]]; then
  cp backend/.env.example backend/.env
  ok "created backend/.env (optional overrides only — no API key needed)"
else
  ok "backend/.env already present"
fi

# --------------------------------------------------------------------- inputs
step "Checking corpus inputs"
PDF_COUNT=$(find backend/data/raw_pdfs -name '*.pdf' | wc -l | tr -d ' ')
if [[ "$PDF_COUNT" == "0" ]]; then
  warn "no PDFs in backend/data/raw_pdfs/ — add the KKM CPG / QR / MTS / Paediatric PDFs"
else
  ok "$PDF_COUNT PDF(s) in backend/data/raw_pdfs/"
fi
if [[ -f backend/data/raw_json/fukkm_database.json ]]; then
  ok "fukkm_database.json present"
else
  warn "no fukkm_database.json — build it with: cd backend && python -m app.scrape_fukkm"
fi

# ------------------------------------------------------------------- frontend
step "Frontend dependencies"
command -v npm >/dev/null || die "npm not found (macOS: brew install node; Fedora: sudo dnf install nodejs)"
( cd frontend && npm install --no-fund --no-audit )
ok "node_modules installed"
if [[ ! -f frontend/.env.local ]]; then
  cp frontend/.env.local.example frontend/.env.local
  ok "created frontend/.env.local"
fi

# ---------------------------------------------------------------- local model
if [[ "$LLM_ENGINE" == llamacpp ]]; then
  step "Local model (llama.cpp)"
  [[ -x "$LLAMA_SERVER_BIN" ]] && ok "llama-server present" \
    || warn "no llama-server yet - build it with: backend/tools/build_llama_cpp.sh"
  [[ -f "$LLAMA_MODEL" ]] && ok "$(basename "$LLAMA_MODEL") present" \
    || warn "no model file at $LLAMA_MODEL - fetch it with: backend/tools/get_llama_models.sh"
  if [[ "$RERANK_DEVICE" == llama-server ]]; then
    [[ -f "$RERANK_MODEL_FILE" ]] && ok "$(basename "$RERANK_MODEL_FILE") present" \
      || warn "no reranker file (reports still work, ~25 s slower) - backend/tools/get_llama_models.sh"
  fi
fi

# --------------------------------------------------------------------- ingest
if [[ "$RUN_INGEST" == "1" ]]; then
  step "Building the vector index"
  ( cd backend && python -m app.ingest --reset )
else
  step "Skipping ingestion (pass --ingest to build the index now)"
fi

cat <<EOF

${BOLD}Setup complete.${OFF}

  1. Build the index        ${BOLD}source .venv/bin/activate && cd backend && python -m app.ingest --reset${OFF}
  2. Start the API          ${BOLD}./backend/run.sh${OFF}                  -> http://127.0.0.1:8000/docs
  3. Start the UI           ${BOLD}cd frontend && npm run dev${OFF}        -> http://localhost:3000

On macOS the first request downloads the MLX model weights from Hugging Face (a
few GB) and loads them into memory — expect it to be slow. On Linux run.sh loads
the model file above through llama-server before the API starts.

EOF
