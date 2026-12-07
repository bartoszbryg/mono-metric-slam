"""Windows side: send camera, video or image-folder frames to the viewer as JPEGs.

Packet: uint32 length, float64 unix time, payload. The first packet of a connection has time -1 and a JSON
payload describing the source; every later packet is one JPEG.
"""
import argparse
import json
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")  # probing missing cameras is noisy
import cv2

from recorder import DATA_DIR, outside_repo

HEADER = struct.Struct("!Id")  # must match live_depth_viewer.py
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_source(text):
    """Return (kind, value, name). The name keys the calibration, so it must be stable and free of passwords."""
    if text.isdigit():
        return "camera", int(text), f"camera:{int(text)}"
    if "://" in text:
        u = urlsplit(text)
        port = f":{u.port}" if u.port else ""
        return "url", text, f"url:{u.hostname}{port}{u.path}"
    path = Path(text)
    if path.is_dir():
        return "folder", path, "folder:" + "/".join(path.resolve().parts[-2:])
    if path.is_file():
        return "file", path, f"file:{path.name}"
    raise SystemExit(f"--source {text}: not a camera index, a URL or an existing file or folder")


def camera_backend():
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def fit(frame, width, height):
    """Resize to the requested size. With neither given, only shrink frames wider than 640."""
    h, w = frame.shape[:2]
    if width and height:
        size = (width, height)
    elif width or height:
        s = width / w if width else height / h
        size = (round(w * s), round(h * s))
    elif w > 640:
        size = (640, round(h * 640 / w))
    else:
        return frame
    return frame if size == (w, h) else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


class Source(threading.Thread):
    """Reads in the background and keeps only the newest frame, so a slow viewer drops frames instead of queueing them."""

    def __init__(self, kind, value, width, height, fps, loop):
        super().__init__(daemon=True)
        self.kind, self.value, self.loop = kind, value, loop
        self.width, self.height, self.fps = width, height, fps
        if kind == "camera":
            self.width, self.height = width or 640, height or 480
        self.images = []
        if kind == "folder":
            self.images = sorted(p for p in value.iterdir() if p.suffix.lower() in IMAGE_TYPES)
            if not self.images:
                raise SystemExit(f"no images in {value}")
        self.cap = None if kind == "folder" else self.open()
        if self.cap is not None and not self.cap.isOpened():
            hint = (": is another app using it, or is camera access off in Windows Settings > Privacy & security "
                    "> Camera? Try --list" if kind == "camera" else "")
            raise SystemExit(f"cannot open {kind} {value if kind != 'url' else '(address not shown)'}{hint}")
        self.cond = threading.Condition()
        self.item, self.ended = None, None

    def open(self):
        if self.kind != "camera":
            return cv2.VideoCapture(str(self.value))
        cap = cv2.VideoCapture(self.value, camera_backend())
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps:
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        return cap

    def put(self, frame):
        with self.cond:
            self.item = (time.time(), fit(frame, self.width, self.height))
            self.cond.notify()

    def finish(self, reason):
        with self.cond:
            self.ended = reason
            self.cond.notify()

    def run(self):
        try:
            self.run_live() if self.kind in ("camera", "url") else self.run_recorded()
        except Exception as e:  # otherwise the main thread would wait forever
            self.finish(f"reading failed: {e}")

    def run_live(self):
        misses, last = 0, 0.0
        while True:
            ok, frame = self.cap.read()
            if ok:
                misses = 0
                now = time.monotonic()
                if not self.fps or now - last >= 0.9 / self.fps:
                    last = now
                    self.put(frame)
                continue
            misses += 1
            time.sleep(0.05)
            if misses >= 30:
                if self.kind == "camera":
                    return self.finish("camera stopped delivering frames")
                print("stream lost; reconnecting", flush=True)
                self.cap.release()
                time.sleep(2)
                self.cap, misses = self.open(), 0

    def run_recorded(self):
        """Play at the recorded speed, so the viewer skips frames exactly as it would with a camera."""
        if self.kind == "folder":
            fps = self.fps or 30
        else:
            fps = self.fps or self.cap.get(cv2.CAP_PROP_FPS) or 30
        while True:
            start, n = time.monotonic(), 0
            while True:
                if self.kind == "folder":
                    frame = cv2.imread(str(self.images[n])) if n < len(self.images) else None
                    ok = n < len(self.images)
                else:
                    ok, frame = self.cap.read()
                if not ok:
                    break
                n += 1
                if frame is not None:
                    self.put(frame)
                time.sleep(max(0.0, start + n / fps - time.monotonic()))
            if not self.loop or n == 0:
                return self.finish("end of recording")
            if self.cap is not None:
                self.cap.release()
                self.cap = self.open()

    def newest(self):
        with self.cond:
            self.cond.wait_for(lambda: self.item is not None or self.ended)
            if self.item is None:
                raise SystemExit(self.ended)
            item, self.item = self.item, None
            return item


def list_cameras(limit=10):
    found = 0
    for i in range(limit):
        cap = cv2.VideoCapture(i, camera_backend())
        if cap.isOpened():
            ok, frame = cap.read()
            state = f"{frame.shape[1]}x{frame.shape[0]}" if ok else "opens but gives no picture (in use?)"
            print(f"{i}: {state}", flush=True)
            found += 1
        cap.release()
    if not found:
        print("no cameras found")


def take_photos(source, folder):
    """Preview window for calibration photos: Space saves, Q or Esc quits."""
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob("photo_*.png")))
    print(f"Space = save, Q = quit. Saving to {folder} ({n} there already)", flush=True)
    title = "Space = save photo, Q = quit"
    while True:
        _, frame = source.newest()
        view = frame.copy()
        cv2.putText(view, f"{n} saved", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 212, 255), 2, cv2.LINE_AA)
        cv2.imshow(title, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            while (path := folder / f"photo_{n:03d}.png").exists():
                n += 1
            cv2.imwrite(str(path), frame)
            n += 1
            print(f"saved {path.name}", flush=True)
        elif key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            return


def send(source, name, host, port):
    while True:
        try:
            with socket.create_connection((host, port), timeout=5) as s:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                hello = json.dumps({"source": name}).encode()
                s.sendall(HEADER.pack(len(hello), -1.0) + hello)
                print(f"connected to {host}:{port}", flush=True)
                n, t0 = 0, time.time()
                while True:
                    ts, frame = source.newest()
                    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if not ok:
                        continue
                    s.sendall(HEADER.pack(len(jpg), ts) + jpg.tobytes())
                    n += 1
                    if time.time() - t0 >= 5:
                        print(f"sending {n / (time.time() - t0):.1f} fps", flush=True)
                        n, t0 = 0, time.time()
        except OSError as e:
            print(f"viewer not reachable ({e}); retrying", flush=True)
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser(description="Send frames from a camera, video, image folder or stream to the depth viewer.")
    ap.add_argument("--source", default="0",
                    help="camera index, video file, image folder or RTSP/HTTP URL (default 0, the first camera)")
    ap.add_argument("--list", action="store_true", help="print the camera indexes that open, then exit")
    ap.add_argument("--name", help="calibration name for this source; use it if camera indexes change when you replug")
    ap.add_argument("--width", type=int, help="frame width (cameras default to 640; others keep their size up to 640 wide)")
    ap.add_argument("--height", type=int, help="frame height (cameras default to 480)")
    ap.add_argument("--fps", type=float, help="frame rate to ask the camera for, or playback speed for recordings")
    ap.add_argument("--loop", action="store_true", help="repeat a video file or image folder")
    ap.add_argument("--photos", nargs="?", type=Path, const=DATA_DIR / "calibration_photos", metavar="FOLDER",
                    help="take calibration photos with a preview window instead of sending (default folder: data/calibration_photos "
                         "next to the repo)")
    ap.add_argument("--host", default="127.0.0.1", help="viewer address")
    ap.add_argument("--port", type=int, default=8251, help="viewer --frame-port")
    a = ap.parse_args()
    if a.list:
        return list_cameras()

    photos = outside_repo(a.photos) if a.photos else None
    kind, value, name = parse_source(a.source)
    source = Source(kind, value, a.width, a.height, a.fps, a.loop)
    source.start()
    _, f = source.newest()
    print(f"source {a.name or name} open, {f.shape[1]}x{f.shape[0]}; Ctrl+C to stop", flush=True)
    if photos:
        take_photos(source, photos)
    else:
        send(source, a.name or name, a.host, a.port)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
