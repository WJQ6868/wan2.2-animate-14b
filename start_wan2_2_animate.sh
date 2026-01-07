#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/aiuser/wolong/bigmodel/wan2.2-animate-14b"
ENV_NAME="wan22animate"
CONDA_PREFIX="/home/aiuser/wolong/miniconda"
PID_FILE="${PROJECT_DIR}/run.pid"
LOG_DIR="${PROJECT_DIR}/logs"
HOST="0.0.0.0"
PORT=8030
MODELS_BASE_DIR="/home/aiuser/wolong/bigmodel/models"
HF_CACHE_BASE="${MODELS_BASE_DIR}/hf_cache"
MODEL_CACHE_ROOT="${HF_CACHE_BASE}/Wan2.2-Animate-14B"
GRADIO_ENTRY="${PROJECT_DIR}/gradio_app.py"

export MKL_INTERFACE_LAYER=${MKL_INTERFACE_LAYER:-GNU}
export MKL_THREADING_LAYER=${MKL_THREADING_LAYER:-GNU}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$MODEL_CACHE_ROOT" "$LOG_DIR"
export MODELSCOPE_CACHE="$MODEL_CACHE_ROOT"
export HF_HOME="${HF_CACHE_BASE}/_hf_home"
export TRANSFORMERS_CACHE="${HF_CACHE_BASE}/_hf_home"

if [ -f "$PID_FILE" ] && ps -p "$(cat "$PID_FILE")" >/dev/null 2>&1; then
  echo "Wan2.2-Animate service already running with PID $(cat "$PID_FILE")"
  exit 0
fi

if [ ! -f "${CONDA_PREFIX}/bin/activate" ]; then
  echo "conda activate script not found at ${CONDA_PREFIX}/bin/activate" >&2
  exit 1
fi

if [ ! -d "$PROJECT_DIR/.git" ] && [ ! -d "$PROJECT_DIR/wan" ]; then
  echo "Wan2.2 repo not found in ${PROJECT_DIR}." >&2
  exit 1
fi

if [ ! -f "$GRADIO_ENTRY" ]; then
  cat >&2 <<'EOF'
Missing gradio_app.py. Provide the official Gradio entry here and ensure it binds to port 8030 (use WAN_GRADIO_PORT or --port 8030).
EOF
  exit 1
fi

cd "$PROJECT_DIR"
# shellcheck source=/dev/null
source "${CONDA_PREFIX}/bin/activate" "$ENV_NAME"

PYTHONUNBUFFERED=1 WAN_GRADIO_PORT="$PORT" nohup setsid python "$GRADIO_ENTRY" --host "$HOST" --port "$PORT" >"${LOG_DIR}/gradio_app.log" 2>&1 < /dev/null &
PID=$!
echo "$PID" >"$PID_FILE"
echo "Started Wan2.2-Animate Gradio on ${HOST}:${PORT} (PID ${PID})"
