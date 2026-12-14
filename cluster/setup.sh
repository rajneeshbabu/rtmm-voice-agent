#!/usr/bin/env bash
# One-time setup on the cluster LOGIN node (it has internet; compute nodes often do not).
#
#   bash cluster/setup.sh                                  # Qwen3-VL-8B-Instruct (24 GB+ GPU)
#   RTMM_HF_MODEL=Qwen/Qwen3-VL-4B-Instruct bash cluster/setup.sh   # 16 GB GPU
#
# Creates two virtual environments in the project folder:
#   .venv       the agent (VAD, ASR, TTS, server)            ~1 GB
#   .venv-vllm  vLLM + PyTorch (GPU model server)             ~10 GB
# and downloads the speech models (~400 MB) and the VLM weights (~17 GB for 8B).
# Put the project on a filesystem with space (e.g. $SCRATCH or /data/$USER), not a small $HOME.
set -euo pipefail
cd "$(dirname "$0")/.."
# Shared accounts often have an unwritable ~/.cache; pip, vLLM, Triton and
# PyTorch all write caches there. Fall back to a cache inside the project.
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}"
if ! mkdir -p "$CACHE" 2>/dev/null || ! [ -w "$CACHE" ]; then CACHE="$PWD/.cache"; fi
mkdir -p "$CACHE"
export XDG_CACHE_HOME="$CACHE" PIP_CACHE_DIR="$CACHE/pip" VLLM_CACHE_ROOT="$CACHE/vllm" \
       TRITON_CACHE_DIR="$CACHE/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor"
MODEL="${RTMM_HF_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
export HF_HOME="${HF_HOME:-$PWD/.hf-cache}"

PY=""
for c in python3.12 python3.11 python3.13 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; exit(0 if sys.version_info >= (3, 10) else 1)'; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Need Python 3.10+. Try: module avail python   then   module load python/3.11   and re-run."; exit 1
fi
echo "using $PY ($($PY --version))"

echo "== agent venv (.venv)"
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
./scripts/download_models.sh
# GPU speech recognition for the final transcript (Whisper large-v3-turbo, ~1.6 GB)
.venv/bin/pip install -q "faster-whisper>=1.1"

echo "== vLLM venv (.venv-vllm) - takes a few minutes"
[ -d .venv-vllm ] || "$PY" -m venv .venv-vllm
.venv-vllm/bin/pip install -q --upgrade pip
.venv-vllm/bin/pip install -q "vllm>=0.11" "huggingface_hub>=0.25"

echo "== downloading $MODEL to $HF_HOME"
.venv-vllm/bin/python - <<PYEOF
from huggingface_hub import snapshot_download
p = snapshot_download("$MODEL")
print("model files in", p)
w = snapshot_download("mobiuslabsgmbh/faster-whisper-large-v3-turbo")
print("whisper files in", w)
PYEOF

echo
echo "Setup done. Start the agent with:   ./run.sh"
echo "(SLURM clusters: sbatch cluster/agent.sbatch)"
