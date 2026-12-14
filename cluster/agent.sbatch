#!/usr/bin/env bash
# Runs the VLM (vLLM, with prefix caching) and the voice agent on one GPU node.
# SLURM:          sbatch cluster/agent.sbatch
# Plain server:   CUDA_VISIBLE_DEVICES=0 bash cluster/agent.sbatch   (inside tmux, so it survives logout)
# Edit the #SBATCH lines for your cluster (partition, account, GPU type).
#SBATCH --job-name=rtmm-agent
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=rtmm-agent-%j.log
##SBATCH --partition=gpu
##SBATCH --account=your_account
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# Shared accounts often have an unwritable ~/.cache; pip, vLLM, Triton and
# PyTorch all write caches there. Fall back to a cache inside the project.
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}"
if ! mkdir -p "$CACHE" 2>/dev/null || ! [ -w "$CACHE" ]; then CACHE="$PWD/.cache"; fi
mkdir -p "$CACHE"
export XDG_CACHE_HOME="$CACHE" PIP_CACHE_DIR="$CACHE/pip" VLLM_CACHE_ROOT="$CACHE/vllm" \
       TRITON_CACHE_DIR="$CACHE/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor"

MODEL="${RTMM_HF_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
export HF_HOME="${HF_HOME:-$PWD/.hf-cache}" HF_HUB_OFFLINE=1      # weights were downloaded by setup.sh
free_port() { .venv/bin/python -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])'; }
VLLM_PORT="${VLLM_PORT:-$(free_port)}"
AGENT_PORT="${AGENT_PORT:-$(free_port)}"
AGENT_BIND="${AGENT_BIND:-127.0.0.1}"    # set to 0.0.0.0 only if your tunnel must target the node by name
NODE="$(hostname)"
ME="${USER:-$(id -un)}"
LOGIN="${SLURM_SUBMIT_HOST:-<login-node>}"

echo "node=$NODE gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"
# Fail early and clearly if the vLLM venv's PyTorch cannot use this node's GPU/driver
# (most common cause: the cluster's NVIDIA driver is older than the CUDA vLLM was built for).
.venv-vllm/bin/python - <<'PYEOF' || { echo "PyTorch in .venv-vllm cannot use the GPU - see the message above"; exit 1; }
import sys, torch
print(f"torch {torch.__version__} built for CUDA {torch.version.cuda}; cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("no usable GPU: check --gres in #SBATCH, and that `nvidia-smi` driver supports CUDA " + str(torch.version.cuda))
cc = torch.cuda.get_device_capability(0)
print(f"GPU 0: {torch.cuda.get_device_name(0)} (compute capability {cc[0]}.{cc[1]})")
if cc < (7, 0):
    sys.exit("vLLM needs compute capability 7.0 or newer")
PYEOF

# ---- 1. VLM server (GPU). Prefix caching keeps the camera image prefilled while you talk.
# 24 GB GPU + 8B model + Whisper: MAX_MODEL_LEN=4096 GPU_UTIL=0.85 (a turn uses < 2k tokens)
.venv-vllm/bin/vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$VLLM_PORT" \
  --max-model-len "${MAX_MODEL_LEN:-8192}" --max-num-seqs 4 \
  --limit-mm-per-prompt '{"image": 2, "video": 0}' \
  --enable-prefix-caching --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
  ${VLLM_EXTRA_ARGS:-} > "vllm-${SLURM_JOB_ID:-local}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
echo "waiting for vLLM on port $VLLM_PORT (first start: 1-5 min) ..."
for i in $(seq 1 600); do
  curl -fs "http://127.0.0.1:$VLLM_PORT/v1/models" >/dev/null && break
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited - see vllm-${SLURM_JOB_ID:-local}.log"; exit 1; }
  sleep 1
done

# ---- 2. Voice agent (CPU: VAD, ASR, TTS; talks to vLLM over localhost)
# Qwen3-VL merges 16 px patches 2x2 -> one token per 32x32 px (Qwen2.5-VL: 28)
case "$MODEL" in *Qwen3-VL*|*qwen3-vl*) export RTMM_VLM_PATCH="${RTMM_VLM_PATCH:-32}" ;; esac
export PYTHONPATH="$PWD" RTMM_LLM_BACKEND=openai RTMM_OPENAI_BASE_URL="http://127.0.0.1:$VLLM_PORT/v1" \
       RTMM_OPENAI_MODEL="$MODEL" RTMM_OPENAI_API_KEY=none RTMM_OPENAI_PREWARM=1 \
       RTMM_HOST="$AGENT_BIND" RTMM_PORT="$AGENT_PORT" RTMM_TTS_THREADS=4 \
       RTMM_ASR_BACKEND="${RTMM_ASR_BACKEND:-whisper}"   # Whisper on the GPU (~1.6 GB) for the final transcript

if [ "${RTMM_PROBE:-0}" = 1 ]; then     # optional: RTMM_PROBE=1 measures the VLM's latency first
  echo; echo "== measuring the VLM (cold vs warmed first token)"
  .venv/bin/python -m bench.vlm_probe --backend openai --models default --rounds 3 || true
fi

if [ -n "${SLURM_JOB_ID:-}" ]; then
cat <<MSG

==================================================================
 Agent is starting on $NODE:$AGENT_PORT
 On your LAPTOP, open a terminal and run ONE of these, then keep it open:

   ssh -N -L 8765:localhost:$AGENT_PORT -J $ME@$LOGIN $ME@$NODE
   # if compute nodes refuse direct ssh: resubmit with AGENT_BIND=0.0.0.0, then
   ssh -N -L 8765:$NODE:$AGENT_PORT $ME@$LOGIN

 Then open http://localhost:8765 in Chrome on your laptop.
 (Use the login node's public address if '$LOGIN' is an internal name.)
==================================================================

MSG
else
ADDR="${SERVER_ADDR:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
cat <<MSG

==================================================================
 Agent is starting on this server, port $AGENT_PORT
 On your LAPTOP, open a terminal and run, then keep it open:

   ssh -N -L 8765:localhost:$AGENT_PORT $ME@${ADDR:-<server-address>}

 Then open http://localhost:8765 in Chrome on your laptop.
==================================================================

MSG
fi
# not `exec`: the EXIT trap must survive so vLLM is stopped (and the GPU freed) on Ctrl+C
.venv/bin/python -m agent.server &
AGENT_PID=$!
trap 'kill $AGENT_PID $VLLM_PID 2>/dev/null || true' EXIT INT TERM
wait $AGENT_PID
