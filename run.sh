#!/usr/bin/env bash
# One entry point for the whole project.
#
#   ./run.sh                              on a Linux GPU machine: first run installs everything
#                                         (~30 min, once), then starts vLLM + the agent
#   ./run.sh --remote user@host:/path     from your laptop: logs in, starts the agent on the
#                                         server if it is not running, forwards the port and
#                                         opens the agent in your browser
#   ./run.sh --stop                       stop the agent (add --remote user@host:/path to stop it remotely)
#   ./run.sh                              on a Mac / machine without an NVIDIA GPU: local run
#                                         with Ollama (same as ./run_local.sh)
#
# Nothing is re-done on later runs: setup is skipped once complete (.setup-done),
# models are reused from disk, and no tests or benchmarks run. Nothing is trained.
#
# Options (environment variables):
#   RTMM_HF_MODEL   VLM to serve (default: picked from GPU memory, see below)
#   AGENT_PORT      agent port on the server (default 8765, or a free one)
#   RTMM_PROBE=1    measure the VLM's latency at start-up
#   LOCAL_PORT      port on your laptop for --remote (default 8765)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
SESSION=rtmm-agent

# ------------------------------------------------------------------ args
MODE=serve REMOTE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --remote) REMOTE="${2:?--remote needs user@host:/path/to/rtmm-voice-agent}"; shift 2 ;;
    --stop) MODE=stop; shift ;;
    --background|-d) MODE=background; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown option $1 (see ./run.sh --help)"; exit 1 ;;
  esac
done

# ------------------------------------------------------------------ laptop side: --remote
if [ -n "$REMOTE" ]; then
  HOSTSPEC="${REMOTE%%:*}" RPATH="${REMOTE#*:}"
  [ "$RPATH" != "$REMOTE" ] && [ -n "$RPATH" ] || { echo "use --remote user@host:/path/to/rtmm-voice-agent"; exit 1; }
  # one SSH login (password asked at most once), reused for every step below
  SOCK="$HOME/.ssh/cm-rtmm-$(echo "$HOSTSPEC" | tr '@:/' '___')"
  mkdir -p "$HOME/.ssh"
  SSH=(ssh -o ControlPath="$SOCK")
  if ! "${SSH[@]}" -O check "$HOSTSPEC" 2>/dev/null; then
    echo "connecting to $HOSTSPEC ..."
    ssh -o ControlMaster=yes -o ControlPath="$SOCK" -o ControlPersist=8h -fN "$HOSTSPEC"
  fi
  if [ "$MODE" = stop ]; then
    "${SSH[@]}" "$HOSTSPEC" "cd '$RPATH' && ./run.sh --stop" 2>&1 | sed '/chdir to home/d' 
    exit 0
  fi
  "${SSH[@]}" "$HOSTSPEC" "cd '$RPATH' && ./run.sh --background" 2>&1 | sed '/chdir to home/d' 
  RPORT="$("${SSH[@]}" "$HOSTSPEC" "cat '$RPATH/.agent-port'" 2>/dev/null)"
  [ -n "$RPORT" ] || { echo "agent did not report its port; see $RPATH/agent.log on the server"; exit 1; }
  LPORT="${LOCAL_PORT:-8765}"
  free_local() { ! (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
  if ! curl -fs "http://localhost:$LPORT/health" >/dev/null 2>&1; then
    while ! free_local "$LPORT"; do LPORT=$((LPORT + 1)); done
    "${SSH[@]}" -O forward -L "$LPORT:localhost:$RPORT" "$HOSTSPEC"
  fi
  URL="http://localhost:$LPORT"
  curl -fs "$URL/health" >/dev/null || { echo "port forward failed"; exit 1; }
  echo
  echo "Agent is open at $URL  (camera + mic need Chrome; press Start)"
  echo "Stop it with:  ./run.sh --remote $REMOTE --stop"
  # open the page in front: Chrome (camera + mic work best there), else Safari, else the default browser
  if command -v open >/dev/null; then
    open -b com.google.Chrome "$URL" 2>/dev/null || open -a Safari "$URL" 2>/dev/null || open "$URL"
  elif command -v xdg-open >/dev/null; then xdg-open "$URL"; fi
  exit 0
fi

# ------------------------------------------------------------------ no NVIDIA GPU: local Ollama run
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  [ "$MODE" = stop ] && { pkill -f "agent.server" || true; exit 0; }
  echo "No NVIDIA GPU found: running locally with Ollama (./run_local.sh)."
  exec ./run_local.sh
fi

# ------------------------------------------------------------------ GPU server side
health() { [ -f .agent-port ] && curl -fs "http://127.0.0.1:$(cat .agent-port)/health" >/dev/null 2>&1; }

if [ "$MODE" = stop ]; then
  if command -v tmux >/dev/null && tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux kill-session -t "$SESSION"
  elif [ -f .agent-pid ]; then
    kill "$(cat .agent-pid)" 2>/dev/null || true
  fi
  for _ in $(seq 1 30); do pgrep -f "$ROOT/.venv" >/dev/null || break; sleep 1; done
  rm -f .agent-port .agent-pid
  echo "agent stopped, GPU released"
  exit 0
fi

if health; then
  echo "agent already running on port $(cat .agent-port)"
  exit 0
fi

# accounts without a usable home folder (common on shared lab servers)
if ! { [ -d "$HOME" ] && [ -w "$HOME" ]; }; then
  export HOME="$ROOT/.home"
  mkdir -p "$HOME"
fi

# pick the model + memory settings from the GPU (8B needs ~17 GB of weights)
GPU_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')"
if [ -z "${RTMM_HF_MODEL:-}" ]; then
  if [ "$GPU_MB" -ge 22000 ]; then RTMM_HF_MODEL=Qwen/Qwen3-VL-8B-Instruct; else RTMM_HF_MODEL=Qwen/Qwen3-VL-4B-Instruct; fi
fi
export RTMM_HF_MODEL
if [ "$GPU_MB" -lt 40000 ]; then
  export MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}" GPU_UTIL="${GPU_UTIL:-0.85}"   # leaves room for Whisper
fi

# one-time setup (skipped once it has completed)
if [ ! -f .setup-done ] || [ "$(cat .setup-done)" != "$RTMM_HF_MODEL" ]; then
  echo "== first run: installing environments and downloading models (once, ~30 min)"
  bash cluster/setup.sh
  echo "$RTMM_HF_MODEL" > .setup-done
fi

# agent port: 8765 if free on this machine, otherwise any free port
if [ -z "${AGENT_PORT:-}" ]; then
  AGENT_PORT="$(.venv/bin/python - <<'PY'
import socket
for p in [8765] + [0]:
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", p)); print(s.getsockname()[1]); break
    except OSError:
        pass
    finally:
        s.close()
PY
)"
fi
export AGENT_PORT CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
echo "$AGENT_PORT" > .agent-port

if [ "$MODE" = serve ]; then
  exec bash cluster/agent.sbatch
fi

# --background: keep running after logout, return once the agent answers
if command -v tmux >/dev/null; then
  # pass the settings explicitly: a tmux server that is already running (other users'
  # sessions on a shared account) would not inherit this shell's exports
  ENVS="HOME='$HOME' AGENT_PORT=$AGENT_PORT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES RTMM_HF_MODEL='$RTMM_HF_MODEL'"
  for v in MAX_MODEL_LEN GPU_UTIL RTMM_PROBE VLLM_EXTRA_ARGS AGENT_BIND RTMM_ASR_BACKEND; do
    [ -n "${!v:-}" ] && ENVS="$ENVS $v='${!v}'"
  done
  tmux new-session -d -s "$SESSION" "env $ENVS bash cluster/agent.sbatch 2>&1 | tee agent.log"
else
  nohup setsid bash cluster/agent.sbatch > agent.log 2>&1 &
  echo $! > .agent-pid
fi
echo "starting vLLM + agent on the GPU (first start ~2-3 min, later ~1 min) ..."
for _ in $(seq 1 600); do
  health && { echo "agent ready on port $AGENT_PORT (log: $ROOT/agent.log)"; exit 0; }
  if grep -qE "vLLM exited|cannot use the GPU|Traceback" agent.log 2>/dev/null; then
    echo "start failed - last lines of agent.log:"; tail -20 agent.log; rm -f .agent-port; exit 1
  fi
  sleep 2
done
echo "agent did not come up in 20 min; see agent.log"; exit 1
