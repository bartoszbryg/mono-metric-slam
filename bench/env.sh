# Source this. Keeps the environment, caches and settings inside $BENCH_ROOT.
export BENCH_ROOT="${BENCH_ROOT:-$HOME/mono-bench}"
export HOME="$BENCH_ROOT/home"
export XDG_CACHE_HOME="$BENCH_ROOT/cache" XDG_CONFIG_HOME="$BENCH_ROOT/home/.config"
export UV_CACHE_DIR="$BENCH_ROOT/cache/uv" UV_PYTHON_INSTALL_DIR="$BENCH_ROOT/python"
export HF_HOME="$BENCH_ROOT/cache/hf" HF_HUB_DISABLE_TELEMETRY=1
export YOLO_CONFIG_DIR="$BENCH_ROOT/cache/ultralytics" MPLCONFIGDIR="$BENCH_ROOT/cache/mpl"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
export PATH="$BENCH_ROOT/bin:$PATH"
if [ -f "$BENCH_ROOT/.venv/bin/activate" ]; then . "$BENCH_ROOT/.venv/bin/activate"; fi
