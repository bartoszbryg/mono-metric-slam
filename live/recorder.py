"""Save received frames, depth and per-frame results without slowing the viewer."""
import json
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO.parent / "data"
DEFAULT_DIR = DATA_DIR / "my_walks"
MIN_FREE_BYTES = 2 * 1024**3


def outside_repo(path):
    """Return the full path, or stop if it is inside the repo: camera pictures can show people."""
    path = Path(path).resolve()
    if any(p.exists() and p.samefile(REPO) for p in (path, *path.parents)):
        raise SystemExit(f"camera pictures can show people, so they must be saved outside the repo: {path}")
    return path


class Recorder:
    """Layout: rgb/000000.jpg (as received), depth/000000.png (uint16 mm, 0 = no value), json/000000.json."""

    def __init__(self, root):
        self.dir = outside_repo(root) / time.strftime("%Y-%m-%d_%H-%M-%S")
        for sub in ("rgb", "depth", "json"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.count = self.written = self.dropped = 0
        self.stopped = None
        self.queue = queue.Queue(maxsize=30)
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()
        print(f"recording to {self.dir}", flush=True)

    def add(self, jpg, depth_m, info):
        if self.stopped:
            return
        mm = np.clip(np.nan_to_num(depth_m) * 1000 + 0.5, 0, 65535).astype(np.uint16)
        try:
            self.queue.put_nowait((self.count, jpg, mm, info))
            self.count += 1
        except queue.Full:
            self.dropped += 1

    def work(self):
        while (item := self.queue.get()) is not None:
            if self.stopped:
                continue
            n, jpg, mm, info = item
            try:
                if n % 30 == 0 and shutil.disk_usage(self.dir).free < MIN_FREE_BYTES:
                    raise OSError("less than 2 GB free on the drive")
                (self.dir / "rgb" / f"{n:06d}.jpg").write_bytes(jpg)
                png = cv2.imencode(".png", mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
                (self.dir / "depth" / f"{n:06d}.png").write_bytes(png.tobytes())
                (self.dir / "json" / f"{n:06d}.json").write_text(json.dumps(dict(frame=n, **info)))
                self.written += 1
            except OSError as e:
                self.stopped = str(e)
                print(f"recording stopped: {e}", flush=True)

    def status(self):
        return "recording stopped" if self.stopped else f"REC {self.count}" + (f" ({self.dropped} skipped)" if self.dropped else "")

    def close(self):
        self.queue.put(None)
        self.thread.join(timeout=20)
        print(f"recorded {self.written} frames, skipped {self.dropped}: {self.dir}", flush=True)
