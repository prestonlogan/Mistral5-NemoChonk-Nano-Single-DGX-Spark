#!/usr/bin/env bash
# Install (first run) and start NemoChonk Nano 95B on one DGX Spark.
set -euo pipefail
cd "$(dirname "$0")"
RECIPE="$PWD"
die() { echo "start.sh: $*" >&2; exit 1; }

# Read KEY=value files. Variables already set in the shell win, and empty values are skipped.
load_env() {
  local line key val
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in ''|'#'*) continue ;; esac
    key="${line%%=*}"; val="${line#*=}"
    case "$key" in ''|*[!A-Za-z0-9_]*) continue ;; esac
    if [ -n "$val" ] && [ -z "${!key+x}" ]; then export "$key=$val"; fi
  done <"$1"
}
if [ -f .env ]; then load_env .env; fi
case "${FAST_MODE:-0}" in
  0) ;;
  1) export HIBANA_NEMOCHONK_4BIT="${HIBANA_NEMOCHONK_4BIT:-gdp}" ;;
  *) die "FAST_MODE must be 0 or 1" ;;
esac
load_env tools/engine.env

HIBANA_REPO="${HIBANA_REPO:-https://github.com/prestonlogan/hibana.git}"
HIBANA_REV=bd398ac01ff5006167122089d242933e29f87bf4
B12X_REPO=https://github.com/local-inference-lab/flashinfer.git
B12X_REV=5c93d1018ecea3faacf9feacf222daf058a4e535
MODEL_REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview
MODEL_REV=734979ee6f2e51b194a223139ce58b00f7a6dde2

export HOST="${HOST:-127.0.0.1}" PORT="${PORT:-8000}"
export MAX_CONTEXT="${MAX_CONTEXT:-1048576}" MAX_BATCH="${MAX_BATCH:-12}"
STATE="${STATE_DIR:-~/.cache/nemochonk-hibana}"; STATE="${STATE/#\~/$HOME}"
MODEL_PATH="${MODEL_PATH:-}"; MODEL_PATH="${MODEL_PATH/#\~/$HOME}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
PIDFILE="$STATE/server.pid"; LOG="$STATE/server.log"

[ "$(uname -m)" = aarch64 ] || die "this recipe is for the DGX Spark (aarch64)"
command -v uv >/dev/null || die "uv is required: https://docs.astral.sh/uv/getting-started/installation/"
command -v git >/dev/null || die "git is required"
[ -x "$CUDA_HOME/bin/nvcc" ] || die "nvcc not found in $CUDA_HOME/bin (Hibana compiles its kernels on first start)"
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  die "already running (pid $(cat "$PIDFILE")); run ./stop.sh first"
fi
if curl -s -o /dev/null "http://127.0.0.1:$PORT/"; then die "port $PORT is already in use"; fi
mkdir -p "$STATE"

# Fetch exactly one commit of a repository.
checkout() { # repo rev dir
  if [ "$(git -C "$3" rev-parse HEAD 2>/dev/null)" = "$2" ]; then return; fi
  echo "start.sh: fetching $1 at ${2:0:12}"
  mkdir -p "$3"
  [ -d "$3/.git" ] || git -C "$3" init -q
  git -C "$3" fetch -q --depth 1 "$1" "$2"
  git -C "$3" checkout -q --force --detach FETCH_HEAD
}

# 1. The engine, and a newer b12x kernel library than PyPI has.
checkout "$HIBANA_REPO" "$HIBANA_REV" "$STATE/hibana"
checkout "$B12X_REPO" "$B12X_REV" "$STATE/flashinfer"
if ! git -C "$STATE/flashinfer" apply --reverse --check "$RECIPE/patches/b12x-plan-query.patch" 2>/dev/null; then
  git -C "$STATE/flashinfer" apply "$RECIPE/patches/b12x-plan-query.patch"
fi
mkdir -p "$STATE/b12x"
ln -sfn ../flashinfer/flashinfer/experimental/b12x "$STATE/b12x/b12x"
ln -sfn ../flashinfer/_flashinfer_device_constants.py "$STATE/b12x/_flashinfer_device_constants.py"
ln -sfn ../flashinfer/_flashinfer_filelock.py "$STATE/b12x/_flashinfer_filelock.py"
echo "start.sh: installing Python packages (about 8 GB the first time)"
(cd "$STATE/hibana" && uv sync --quiet --frozen)

# 2. The weights.
if [ -z "$MODEL_PATH" ]; then
  echo "start.sh: checking the weights (about 63 GB the first time)"
  MODEL_PATH="$("$STATE/hibana/.venv/bin/python" - "$MODEL_REPO" "$MODEL_REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2]))
PY
)"
fi
[ -f "$MODEL_PATH/consolidated.safetensors.index.json" ] || die "no NemoChonk weights in $MODEL_PATH"

# 3. Free memory. Loading on top of a full page cache has frozen Sparks before.
sync
if docker image inspect busybox:1 >/dev/null 2>&1; then
  docker run --rm --privileged busybox:1 sh -c 'echo 3 > /proc/sys/vm/drop_caches' || true
fi
avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 100 ] || die "only $avail GiB of memory is available and this model needs 100; stop other models first"

# 4. Serve.
export HIBANA_MODEL_PATH="$MODEL_PATH" HIBANA_MODEL_ALIAS="${SERVED_MODEL_NAME:-NemoChonk-Nano-95B}"
export CUDA_HOME PATH="$CUDA_HOME/bin:$STATE/hibana/.venv/bin:$PATH" PYTHONUNBUFFERED=1
# Without expandable segments, prompts past about 200K tokens fragment GPU memory until the Spark runs out.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$STATE/b12x" TRITON_CACHE_DIR="$STATE/triton" TORCH_EXTENSIONS_DIR="$STATE/torch_ext"
[ -f "$LOG" ] && mv -f "$LOG" "$LOG.1"
cd "$STATE/hibana"
nohup .venv/bin/python "$RECIPE/tools/serve.py" >"$LOG" 2>&1 &
pid=$!
echo "$pid" >"$PIDFILE"
nohup "$RECIPE/tools/watchdog.sh" "$pid" "${MEMORY_FLOOR_GIB:-3}" "$STATE/memory.txt" >/dev/null 2>&1 &
echo "start.sh: loading in $([ "${FAST_MODE:-0}" = 1 ] && echo fast || echo normal) mode (pid $pid, log $LOG). The first start also compiles kernels."
for _ in $(seq 1 360); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo
    echo "NemoChonk Nano 95B is ready at http://127.0.0.1:$PORT/v1 (model name: $HIBANA_MODEL_ALIAS)"
    echo "./tools/check.py tests it, ./stop.sh stops it."
    exit 0
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    tail -n 40 "$LOG" >&2; rm -f "$PIDFILE"; die "the server stopped during startup"
  fi
  sleep 5
done
die "not ready after 30 minutes; see $LOG"
