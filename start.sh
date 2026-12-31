#!/usr/bin/env bash
# Install (first run) and start NemoChonk Nano 95B on one DGX Spark.
# The Hibana dashboard calls it through tools/dashboard-install.sh (--install: only install the
# engine) and tools/dashboard-serve.sh (--serve: only run it, in the foreground).
set -euo pipefail
cd "$(dirname "$0")"
RECIPE="$PWD"
die() { echo "start.sh: $*" >&2; exit 1; }

MODE="${1:-start}"
case "$MODE" in start|--install|--serve) ;; *) die "unknown option $MODE" ;; esac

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
if [ "$MODE" = start ] && [ -f .env ]; then load_env .env; fi
load_env tools/engine.env

HIBANA_REPO="${HIBANA_REPO:-https://github.com/prestonlogan/hibana.git}"
HIBANA_REV=a099362e7efbc36c66277c130166b7b969e2385d
B12X_REPO=https://github.com/local-inference-lab/flashinfer.git
B12X_REV=5c93d1018ecea3faacf9feacf222daf058a4e535
MODEL_REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview
MODEL_REV=734979ee6f2e51b194a223139ce58b00f7a6dde2
# Smaller copies of some of the weights, used while writing. Made from the revision above.
REQUANT_URL="${REQUANT_URL:-https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark/releases/download/v1.4.0}"
REQUANT_FILES="gdp5.safetensors:3de8c2101b94524ffbe187ed9340328279fec703d04f92505f9c158f35cff6e6
mxfp6.safetensors:bb8047adaf014168ea4b4a51997cc8d5f13a7492e8cb3c8c98b433ab5f0d409a"

export HOST="${HOST:-127.0.0.1}" PORT="${PORT:-8000}"
export MAX_CONTEXT="${MAX_CONTEXT:-1048576}" MAX_BATCH="${MAX_BATCH:-12}"
STATE="${STATE_DIR:-~/.cache/nemochonk-hibana}"; STATE="${STATE/#\~/$HOME}"
MODEL_PATH="${MODEL_PATH:-}"; MODEL_PATH="${MODEL_PATH/#\~/$HOME}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
PIDFILE="$STATE/server.pid"; LOG="$STATE/server.log"; REQUANT="$STATE/requant-v1.4.0"

[ "$(uname -m)" = aarch64 ] || die "this recipe is for the DGX Spark (aarch64)"
if [ "$MODE" != --serve ]; then
  command -v uv >/dev/null || die "uv is required: https://docs.astral.sh/uv/getting-started/installation/"
  command -v git >/dev/null || die "git is required"
  command -v curl >/dev/null || die "curl is required"
fi
[ -x "$CUDA_HOME/bin/nvcc" ] || die "nvcc not found in $CUDA_HOME/bin (Hibana compiles its kernels on first start)"
if [ "$MODE" = start ]; then
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    die "already running (pid $(cat "$PIDFILE")); run ./stop.sh first"
  fi
  if curl -s -o /dev/null "http://127.0.0.1:$PORT/"; then die "port $PORT is already in use"; fi
fi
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
if [ "$MODE" != --serve ]; then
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
  mkdir -p "$REQUANT"
  for entry in $REQUANT_FILES; do
    file="$REQUANT/${entry%%:*}"
    [ -f "$file" ] && continue
    echo "start.sh: downloading ${entry%%:*} (2.1 GB for both files, the first time)"
    curl -fL --retry 5 --retry-connrefused -o "$file.part" "$REQUANT_URL/${entry%%:*}" || die "could not download ${entry%%:*}"
    echo "${entry#*:}  $file.part" | sha256sum -c --quiet - || { rm -f "$file.part"; die "${entry%%:*} is damaged; run this again"; }
    mv "$file.part" "$file"
  done
fi
if [ "$MODE" = --install ]; then echo "start.sh: the engine is installed in $STATE"; exit 0; fi
[ -x "$STATE/hibana/.venv/bin/python" ] || die "the engine is not installed in $STATE"
for entry in $REQUANT_FILES; do [ -f "$REQUANT/${entry%%:*}" ] || die "$REQUANT/${entry%%:*} is missing"; done

# 2. The weights.
if [ -z "$MODEL_PATH" ]; then
  [ "$MODE" = start ] || die "MODEL_PATH is not set"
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
available() { awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo; }
if [ "$MODE" = --serve ]; then
  # A model that was just stopped can take a moment to give its memory back.
  for _ in $(seq 1 60); do [ "$(available)" -lt 100 ] || break; sleep 1; done
else
  sync
fi
if [ "$MODE" = start ] && docker image inspect busybox:1 >/dev/null 2>&1; then
  docker run --rm --privileged busybox:1 sh -c 'echo 3 > /proc/sys/vm/drop_caches' || true
fi
avail=$(available)
[ "$avail" -ge 100 ] || die "only $avail GiB of memory is available and this model needs 100; stop other models first"

# 4. Serve.
export HIBANA_NEMOCHONK_REQUANT_DIR="${HIBANA_NEMOCHONK_REQUANT_DIR:-$REQUANT}"
if [ "$HIBANA_NEMOCHONK_REQUANT_DIR" = none ]; then HIBANA_NEMOCHONK_REQUANT_DIR=; fi
export HIBANA_MODEL_PATH="$MODEL_PATH" HIBANA_MODEL_ALIAS="${SERVED_MODEL_NAME:-NemoChonk-Nano-95B}"
export CUDA_HOME PATH="$CUDA_HOME/bin:$STATE/hibana/.venv/bin:$PATH" PYTHONUNBUFFERED=1
# Without expandable segments, prompts past about 200K tokens fragment GPU memory until the Spark runs out.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$STATE/b12x" TRITON_CACHE_DIR="$STATE/triton" TORCH_EXTENSIONS_DIR="$STATE/torch_ext"
cd "$STATE/hibana"
if [ "$MODE" = --serve ]; then
  # exec keeps this process ID, so SIGTERM reaches the server and the watchdog watches it.
  "$RECIPE/tools/watchdog.sh" $$ "${MEMORY_FLOOR_GIB:-3}" "$STATE/memory.txt" </dev/null >/dev/null 2>&1 &
  exec .venv/bin/python "$RECIPE/tools/serve.py"
fi
[ -f "$LOG" ] && mv -f "$LOG" "$LOG.1"
nohup .venv/bin/python "$RECIPE/tools/serve.py" >"$LOG" 2>&1 &
pid=$!
echo "$pid" >"$PIDFILE"
nohup "$RECIPE/tools/watchdog.sh" "$pid" "${MEMORY_FLOOR_GIB:-3}" "$STATE/memory.txt" >/dev/null 2>&1 &
echo "start.sh: loading (pid $pid, log $LOG). The first start also compiles kernels."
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
