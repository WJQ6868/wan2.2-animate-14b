#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/aiuser/wolong/bigmodel/wan2.2-animate-14b"
PID_FILE="${PROJECT_DIR}/run.pid"

if [ ! -f "$PID_FILE" ]; then
  echo "No PID file found; service not running?"
  exit 0
fi

PID=$(cat "$PID_FILE")
if ps -p "$PID" >/dev/null 2>&1; then
  kill -15 "$PID"
  wait "$PID" 2>/dev/null || true
  echo "Stopped Wan2.2-Animate service (PID ${PID})"
else
  echo "Process ${PID} not running"
fi
rm -f "$PID_FILE"
