#!/usr/bin/env bash
# Create $BENCH_ROOT/.venv (default ~/mono-bench/.venv) with everything the benchmark needs.
# x86_64 Linux with an NVIDIA GPU and glibc 2.35 or newer.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/env.sh"
CUVSLAM=17.0.1
RELEASE="https://github.com/nvidia-isaac/cuVSLAM/releases/download/v$CUVSLAM"

if ! command -v uv >/dev/null; then
  mkdir -p "$BENCH_ROOT/bin"
  curl -fsSL https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz \
    | tar -xz -C "$BENCH_ROOT/bin" --strip-components=1
fi

# cuVSLAM wheels: cp310 (glibc 2.35+) and cp312-abi3 (glibc 2.39+, also newer Pythons).
PYVER="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo none)"
GLIBC="$(ldd --version | sed -n '1s/.* //p')"
at_least() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }
if at_least "$GLIBC" 2.39 && [ "$PYVER" != none ] && at_least "$PYVER" 3.12; then
  TAG=cp312-abi3-manylinux_2_39_x86_64
else
  PYVER=3.10 TAG=cp310-cp310-manylinux_2_35_x86_64
fi

CUDA="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\).*/\1/p' | head -1)"
if [ "${CUDA:-0}" -ge 13 ]; then CU=cu13 TORCH=cu130; else CU=cu12 TORCH=cu126; fi
echo "python $PYVER, glibc $GLIBC, cuVSLAM $CUVSLAM+$CU, torch $TORCH"

[ -d "$BENCH_ROOT/.venv" ] || uv venv --python "$PYVER" "$BENCH_ROOT/.venv"
. "$BENCH_ROOT/.venv/bin/activate"

uv pip install "torch==2.14.1" torchvision --index-url "https://download.pytorch.org/whl/$TORCH"
# ultralytics asks for opencv-python, which needs GUI libraries; keep only the headless build.
echo "opencv-python ; sys_platform == 'never'" > "$BENCH_ROOT/cache/overrides.txt"
REQ="$HERE/requirements.txt"
uv pip install -r "$REQ" --override "$BENCH_ROOT/cache/overrides.txt"
uv pip install "$RELEASE/cuvslam-$CUVSLAM%2B$CU-$TAG.whl"

python - <<'PY'
import cuvslam, cv2, torch, transformers, ultralytics
assert torch.cuda.is_available(), "torch cannot use CUDA"
print("torch", torch.__version__, "| transformers", transformers.__version__, "| ultralytics", ultralytics.__version__)
print("cuvslam", cuvslam.get_version() if hasattr(cuvslam, "get_version") else "imported", "| cv2", cv2.__version__)
PY
