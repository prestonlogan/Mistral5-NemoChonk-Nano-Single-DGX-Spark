#!/usr/bin/env bash
# Run the server in the foreground for the Hibana dashboard, which sets every value used here.
# To start by hand, use ./start.sh instead.
set -euo pipefail
: "${STATE_DIR:?set by the dashboard}" "${CACHE_DIR:?set by the dashboard}" "${MODEL_PATH:?set by the dashboard}"
: "${SERVED_MODEL_NAME:?set by the dashboard}" "${PORT:?set by the dashboard}"
# Keep what the engine's libraries save out of the home folder. Compiled kernels belong to one version.
export XDG_CACHE_HOME="$CACHE_DIR" HF_HOME="$CACHE_DIR/huggingface"
export FLASHINFER_WORKSPACE_BASE="$STATE_DIR" CUDA_CACHE_PATH="$STATE_DIR/cuda"
exec "$(dirname "$0")/../start.sh" --serve
