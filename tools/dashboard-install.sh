#!/usr/bin/env bash
# Install the engine for the Hibana dashboard, which sets STATE_DIR and CACHE_DIR.
# To install by hand, use ./start.sh instead.
set -euo pipefail
: "${STATE_DIR:?set by the dashboard}" "${CACHE_DIR:?set by the dashboard}"
# The dashboard can run with a short PATH; uv is usually in the first of these.
export PATH="$HOME/.local/bin:/usr/local/bin:/snap/bin:$PATH"
# Keep uv's downloads and its Python out of the home folder, and share them between versions.
export UV_CACHE_DIR="$CACHE_DIR/uv" UV_PYTHON_INSTALL_DIR="$CACHE_DIR/python"
exec "$(dirname "$0")/../start.sh" --install
