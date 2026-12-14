#!/usr/bin/env bash
# One-command local run (macOS / Linux) with a REAL vision model, your webcam and mic.
#
#   ./run_local.sh                 # local Qwen3-VL 2B through Ollama (free, private, fastest)
#   ./run_local.sh ollama qwen3-vl:4b-instruct
#   GEMINI_API_KEY=... ./run_local.sh gemini      # free-tier key from aistudio.google.com
#   ./run_local.sh mock            # offline grounded mock (synthetic scenes only)
#
# Then open http://localhost:8765, allow camera + microphone, press Start.
# Use headphones (or tick "On speakers"). "● Record demo" saves a video of the session.
set -euo pipefail
cd "$(dirname "$0")"
BACKEND="${1:-ollama}"
case "$BACKEND" in
  ollama) MODEL="${2:-qwen3-vl:2b-instruct}" ;;
  gemini) MODEL="${2:-default}" ; [ "$MODEL" != default ] && export RTMM_GEMINI_MODEL="$MODEL" ;;
  *)      MODEL="${2:-default}" ;;
esac

PY=""
for c in python3.12 python3.13 python3.11 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; exit(0 if sys.version_info >= (3, 10) else 1)'; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "Python 3.10+ needed (macOS: brew install python@3.12)"; exit 1; }

if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
# shellcheck disable=SC1091
source .venv/bin/activate
if [ ! -f .venv/.deps-ok ]; then        # first run only
  pip install -q --upgrade pip
  pip install -q -r requirements.txt
  touch .venv/.deps-ok
fi
./scripts/download_models.sh           # skips models already downloaded

export PYTHONPATH="$PWD" RTMM_LLM_BACKEND="$BACKEND"
case "$BACKEND" in
  ollama)
    command -v ollama >/dev/null || { echo "Install Ollama first: https://ollama.com/download (or: brew install ollama)"; exit 1; }
    if ! curl -fs http://localhost:11434/api/version >/dev/null; then
      echo "starting ollama serve ..."; (ollama serve >/tmp/ollama.log 2>&1 &); sleep 3
    fi
    ollama pull "$MODEL" || { echo "pull failed: Qwen3-VL needs Ollama 0.12.7 or newer (update the Ollama app)"; exit 1; }
    export RTMM_OLLAMA_MODEL="$MODEL"
    ;;
  gemini)
    : "${GEMINI_API_KEY:?set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)}"
    export RTMM_GEMINI_API_KEY="$GEMINI_API_KEY"
    ;;
esac

if [ "$BACKEND" != "mock" ] && [ "${RTMM_PROBE:-0}" = 1 ]; then
  echo; echo "Measuring the VLM (cold vs warmed first token) ..."
  python -m bench.vlm_probe --backend "$BACKEND" --models "$MODEL" --rounds 2 || true
fi

echo; echo "Open http://localhost:8765  (Ctrl+C to stop)"
( sleep 2; command -v open >/dev/null && open http://localhost:8765 || true ) &
exec python -m agent.server
