"""WSL side: receive camera frames, estimate metric depth, find people and serve the result as a web page."""
import argparse
import json
import signal
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForDepthEstimation
from ultralytics import YOLO

from depth_calibration import Calibration, person_distance
from recorder import DEFAULT_DIR, Recorder

HEADER = struct.Struct("!Id")  # must match camera_sender.py
MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
FONT = cv2.FONT_HERSHEY_SIMPLEX
STAGES = ("wait", "decode", "depth", "people", "map", "draw", "encode")
PAGE = b"""<!doctype html><title>Live depth</title>
<body style="margin:0;background:#111;color:#eee;font:16px sans-serif">
<img src="/stream" style="width:100%">
<form id="f" style="padding:12px">
Stand <input id="m" type="number" value="1.0" min="0.3" max="10" step="0.05" style="width:5em"> m from the camera,
then <input id="m2" type="number" value="3.0" min="0.3" max="10" step="0.05" style="width:5em"> m
<button value="2">Calibrate with both distances</button>
<button value="1">Calibrate with the first only</button> <span id="s"></span></form>
<script>
document.getElementById("f").onsubmit = async e => {
  e.preventDefault();
  const v = id => document.getElementById(id).value;
  const second = e.submitter && e.submitter.value === "1" ? "" : "&m2=" + v("m2");
  const r = await fetch("/calibrate?delay=5&m=" + v("m") + second);
  document.getElementById("s").textContent = await r.text();
};
</script></body>"""


class Latest:
    """One-slot mailbox: writers overwrite, readers wait for something newer."""

    def __init__(self):
        self.cond = threading.Condition()
        self.seq, self.value = 0, None

    def put(self, value):
        with self.cond:
            self.seq += 1
            self.value = value
            self.cond.notify_all()

    def get(self, after, timeout):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > after, timeout)
            return self.seq, self.value


def read_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        part = conn.recv(n - len(buf))
        if not part:
            raise ConnectionError("sender disconnected")
        buf += part
    return bytes(buf)


def receive(srv, frames):
    """Reads as fast as frames arrive; the mailbox keeps only the newest, so stale frames are never processed."""
    while True:
        conn, _ = srv.accept()
        print("sender connected", flush=True)
        source = "unknown"
        try:
            with conn:
                conn.settimeout(10)
                while True:
                    size, ts = HEADER.unpack(read_exact(conn, HEADER.size))
                    if size > 20_000_000:
                        raise ConnectionError("bad packet")
                    data = read_exact(conn, size)
                    if ts < 0:
                        source = str(json.loads(data)["source"])
                    else:
                        frames.put((ts, time.perf_counter(), source, data))
        except (OSError, ValueError, KeyError) as e:
            print(f"sender lost: {e}", flush=True)


class DepthModel:
    def __init__(self, device, half, size):
        self.device, self.size = device, size
        self.dtype = torch.float16 if half else torch.float32
        self.net = AutoModelForDepthEstimation.from_pretrained(MODEL).to(device, self.dtype).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def input_hw(self, h, w):
        s = self.size / min(h, w)
        return tuple(max(round(v * s / 14), 1) * 14 for v in (h, w))

    @torch.inference_mode()
    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        x = torch.from_numpy(bgr).to(self.device).flip(-1).permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, self.input_hw(h, w), mode="bicubic", align_corners=False)
        d = self.net(pixel_values=((x - self.mean) / self.std).to(self.dtype)).predicted_depth
        return F.interpolate(d[None].float(), (h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()


def text(img, s, org, scale=0.6):
    s = s.replace("\u00d7", "x")  # the OpenCV font is ASCII only
    (w, h), _ = cv2.getTextSize(s, FONT, scale, 1)
    if w > img.shape[1] - 12:
        scale *= (img.shape[1] - 12) / w
        (w, h), _ = cv2.getTextSize(s, FONT, scale, 1)
    x, y = max(min(org[0], img.shape[1] - w - 6), 0), max(org[1], h + 8)
    cv2.rectangle(img, (x, y - h - 7), (x + w + 6, y + 4), (0, 0, 0), -1)
    cv2.putText(img, s.replace("×", "x"), (x + 3, y - 2), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)


def colorize(depth, vmax):
    return cv2.applyColorMap((np.clip(depth / vmax, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)


def make_bar(vmax, h):
    bar = np.full((h, 70, 3), 17, np.uint8)
    ramp = np.linspace(0, vmax, h - 60, dtype=np.float32)[:, None].repeat(18, 1)
    bar[40:h - 20, 8:26] = colorize(ramp, vmax)
    cv2.putText(bar, "metres", (6, 22), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    for m in range(int(vmax) + 1):
        y = 40 + int(m / vmax * (h - 61))
        cv2.putText(bar, str(m), (34, y + 5), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def make_handler(output, calib, status):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, kind="text/plain; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def calibrate(self, query):
            try:
                q = parse_qs(query)
                distances = [float(q[k][0]) for k in ("m", "m2") if k in q]
                delay = float(q.get("delay", ["0"])[0])
            except ValueError:
                distances = []
            if not distances or "m" not in q:
                return self.reply(400, b"use /calibrate?m=2.0 or /calibrate?m=1.0&m2=3.0 (optional &delay=5)")
            if not (all(0.3 <= d <= 10 for d in distances) and 0 <= delay <= 60):
                return self.reply(400, b"distances must be 0.3-10 m and delay 0-60 s")
            try:
                calib.start(distances, delay)
            except ValueError as e:
                return self.reply(409, str(e).encode())
            self.reply(200, b"started, follow the instructions in the picture")

        def stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            while True:
                new, jpg = output.get(seq, 2)
                if new == seq:
                    continue
                seq = new
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n")

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path == "/calibrate":
                    self.calibrate(url.query)
                elif url.path == "/status":
                    self.reply(200, json.dumps(dict(status, calibration=calib.status())).encode(), "application/json")
                elif url.path == "/":
                    self.reply(200, PAGE, "text/html")
                elif url.path == "/stream":
                    self.stream()
                else:
                    self.send_error(404)
            except OSError:
                pass

    return Handler


def waiting_image():
    img = np.zeros((480, 1350, 3), np.uint8)
    text(img, "waiting for camera_sender.py", (20, 40), 0.8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def add_arguments(ap):
    ap.add_argument("--port", type=int, default=8250, help="web page port")
    ap.add_argument("--frame-port", type=int, default=8251, help="port camera_sender.py connects to")
    ap.add_argument("--size", type=int, default=392,
                    help="depth model input, short side in pixels, multiple of 14; smaller is faster. Each size needs its own calibration")
    ap.add_argument("--people-every", type=int, default=2, metavar="N", help="look for people on every Nth frame")
    ap.add_argument("--max-depth", type=float, default=6.0, help="top of the colour range in metres")
    ap.add_argument("--record", nargs="?", const=DEFAULT_DIR, type=Path, metavar="FOLDER",
                    help="save frames, depth and results (default folder: data/my_walks next to the repo)")
    ap.add_argument("--fp16", action="store_true", help="half precision; gives NaN on GTX 16xx cards")
    ap.add_argument("--yolo", default=str(Path.home() / ".cache/mono_live/yolov8n.pt"), help="person detector weights")
    ap.add_argument("--scale-file", type=Path, default=Path(__file__).resolve().parent / "camera_scale.json")


def check_arguments(ap, a):
    if a.size < 14 or a.size % 14:
        ap.error("--size must be a multiple of 14")
    if a.people_every < 1:
        ap.error("--people-every must be at least 1")


def run(a, panel=None):
    """panel, if given, adds one more picture: panel.update(img, depth, boxes, ts) and panel.draw(height), both per frame."""
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available in this environment")
    depth_model = DepthModel("cuda", a.fp16, a.size)
    yolo = YOLO(a.yolo)
    blank = np.zeros((480, 640, 3), np.uint8)
    if not np.isfinite(depth_model(blank)).all():
        raise SystemExit("depth model returned NaN; run without --fp16")
    yolo.predict(blank, device=0, verbose=False)

    frames, output, status = Latest(), Latest(), {"fps": 0.0}
    calib = Calibration(a.scale_file, a.size, MODEL)
    try:
        frame_server = socket.create_server(("127.0.0.1", a.frame_port))
        server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(output, calib, status))
    except OSError as e:
        raise SystemExit(f"cannot use ports {a.port} and {a.frame_port} ({e}); is another viewer running?")
    threading.Thread(target=receive, args=(frame_server, frames), daemon=True).start()
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    recorder = Recorder(a.record) if a.record else None
    stop = threading.Event()  # a flag instead of an exception, so Ctrl+C cannot interrupt a lock or a half-written recording
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())
    print(f"open http://localhost:{a.port}  ({'fp16' if a.fp16 else 'fp32'}, depth input {a.size})", flush=True)
    try:
        loop(a, depth_model, yolo, frames, output, status, calib, recorder, panel, stop)
    finally:
        if recorder:
            recorder.close()


def loop(a, depth_model, yolo, frames, output, status, calib, recorder, panel, stop):
    waiting = waiting_image()
    seq, count, fps, bar = 0, 0, 0.0, None
    boxes = np.zeros((0, 4), int)
    last, n, t0, spent = None, 0, time.perf_counter(), np.zeros(len(STAGES))
    idle_since = time.perf_counter()
    while not stop.is_set():
        clock = [time.perf_counter()]
        new, item = frames.get(seq, 0.5)
        if new == seq:
            if clock[0] - idle_since < 2:
                continue
            output.put(waiting)
            last, fps, n, t0, spent = None, 0.0, 0, time.perf_counter(), np.zeros(len(STAGES))
            status["fps"] = 0.0
            continue
        seq, idle_since = new, time.perf_counter()
        ts, received, source, jpg = item
        clock.append(time.perf_counter())

        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        calib.select(source, w, h)
        clock.append(time.perf_counter())

        raw = depth_model(img)
        clock.append(time.perf_counter())

        fresh = count % a.people_every == 0
        if fresh:
            found = yolo.predict(img, classes=[0], conf=0.5, device=0, verbose=False)[0].boxes
            boxes = found.xyxy.cpu().numpy().astype(int)
            calib.update(raw, boxes)
        count += 1
        clock.append(time.perf_counter())

        depth = calib.apply(raw)
        people = [(box, d) for box in boxes if (d := person_distance(depth, box)) is not None]
        if panel:
            panel.update(img, depth, people, ts)
        clock.append(time.perf_counter())

        if recorder:
            info = dict(t_capture=ts, source=source, scale=float(calib.scale), offset=float(calib.offset),
                        calibrated=bool(calib.points), depth_input=a.size, people_detected_this_frame=fresh,
                        people=[dict(box=[int(v) for v in box], distance_m=round(d, 3)) for box, d in people])
            if panel:
                info.update(panel.record())
            recorder.add(jpg, depth, info)

        color = colorize(depth, a.max_depth)
        for box, dist in people:
            x1, y1, x2, y2 = map(int, box)
            for view in (img, color):
                cv2.rectangle(view, (x1, y1), (x2, y2), (0, 212, 255), 2)
                text(view, f"{dist:.1f} m", (x1, y1), 0.7)
        now = time.perf_counter()
        if last is not None:
            fps = 1 / (now - last) if fps == 0 else 0.9 * fps + 0.1 / (now - last)
        last = now
        text(img, f"{fps:.1f} fps | {calib.status()}" + (f" | {recorder.status()}" if recorder else ""), (8, h - 10))
        if bar is None or bar.shape[0] != h:
            bar = make_bar(a.max_depth, h)
        views = [img, color, bar] + ([panel.draw(h)] if panel else [])
        canvas = np.hstack(views)
        clock.append(time.perf_counter())
        output.put(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
        clock.append(time.perf_counter())

        n += 1
        spent += np.diff(clock)
        if clock[-1] - t0 >= 5:
            ms = dict(zip(STAGES, (round(v, 1) for v in (spent / n * 1000).tolist())))
            rate = n / (clock[-1] - t0)
            age = (clock[-1] - received) * 1000  # since arrival: the Windows and WSL clocks drift apart
            status.update(fps=round(rate, 2), ms=ms, arrival_to_output_ms=round(age), people=len(people), source=source, frame=[w, h])
            print(f"{rate:.1f} fps | " + ", ".join(f"{k} {v:.0f}" for k, v in ms.items())
                  + f" ms | arrival to output {age:.0f} ms | people {len(people)}", flush=True)
            n, t0, spent = 0, clock[-1], np.zeros(len(STAGES))


def main():
    ap = argparse.ArgumentParser(description="Live depth and people distances from one camera.")
    add_arguments(ap)
    a = ap.parse_args()
    check_arguments(ap, a)
    run(a)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
