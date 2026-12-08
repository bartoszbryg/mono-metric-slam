#!/usr/bin/env bash
# Starts the viewer, then the camera sender, and opens the page. Ctrl+C stops both.
#   ./start_demo.sh                      depth viewer, camera 0
#   ./start_demo.sh map                  depth viewer with the map (needs camera.yaml)
#   ./start_demo.sh map --source 1       everything after the mode goes to camera_sender.py
# Extra viewer flags:  VIEWER_ARGS="--record" ./start_demo.sh
# Uses .venv in this folder if it exists, otherwise python3. Set PYTHON to use another one.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${PYTHON:-}" ]; then
  PYTHON=python3
  if [ -x "$HERE/.venv/bin/python" ]; then PYTHON="$HERE/.venv/bin/python"; fi
fi

SCRIPT=live_depth_viewer.py
case "${1:-}" in
  map)
    SCRIPT=live_map.py
    shift
    # cuVSLAM does not find the CUDA libraries that pip installed with torch
    if N="$("$PYTHON" -c 'import nvidia; print(nvidia.__path__[0])' 2>/dev/null)"; then
      export LD_LIBRARY_PATH="$N/cublas/lib:$N/cusolver/lib:$N/cusparse/lib:$N/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi ;;
  depth) shift ;;
esac

read -ra VIEWER_FLAGS <<< "${VIEWER_ARGS:-}"
PORT=8250
for ((i = 0; i < ${#VIEWER_FLAGS[@]}; i++)); do
  case "${VIEWER_FLAGS[i]}" in
    --port) PORT="${VIEWER_FLAGS[i + 1]:-}" ;;
    --port=*) PORT="${VIEWER_FLAGS[i]#*=}" ;;
  esac
done

listening() { (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; }

VIEWER='' SENDER=''
stop() {
  trap - EXIT
  trap '' INT TERM HUP
  # one at a time, so the viewer can finish a recording
  for pid in $SENDER $VIEWER; do
    kill "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
  done
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

if listening; then
  echo "Port $PORT is already in use. Is another viewer running?" >&2
  exit 1
fi
"$PYTHON" "$HERE/$SCRIPT" ${VIEWER_FLAGS[@]+"${VIEWER_FLAGS[@]}"} &
VIEWER=$!
echo "Waiting for the viewer. The first start downloads the models and can take some minutes."
until listening; do
  if ! kill -0 "$VIEWER" 2>/dev/null; then
    echo "The viewer did not start, see the error above." >&2
    exit 1
  fi
  sleep 1
done

"$PYTHON" "$HERE/camera_sender.py" "$@" &
SENDER=$!
if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null; then
  xdg-open "http://localhost:$PORT" >/dev/null 2>&1 &
  disown
fi
wait -n "$VIEWER" "$SENDER"
