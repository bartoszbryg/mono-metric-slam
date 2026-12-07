"""Per-source correction of model depth: true = scale * predicted + offset, from one or two measured distances."""
import json
import math
import threading
import time

import numpy as np

SAMPLES = 20
MIN_GAP_M = 0.5  # smallest difference between the two distances
MAX_SPREAD = 0.25  # allowed p10-p90 range of the samples, relative to their median
SCALE_RANGE = (0.1, 4.0)


def person_distance(depth, box):
    """Median depth of the middle half of the box, which is mostly person rather than background."""
    x1, y1, x2, y2 = (int(v) for v in box)
    mx, my = (x2 - x1) // 4, (y2 - y1) // 4
    roi = depth[max(y1 + my, 0):max(y2 - my, 0), max(x1 + mx, 0):max(x2 - mx, 0)]
    return float(np.median(roi)) if roi.size else None


def check_scale(scale):
    if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
        raise ValueError(f"the fit gives an implausible scale of {scale:.2f}; try again")
    return scale


def fit_line(true_m, predicted_m):
    """Return (scale, offset). One point fixes the scale only. Raises ValueError if two points cannot give a sane line."""
    if len(true_m) == 1:
        return check_scale(true_m[0] / predicted_m[0]), 0.0
    (t1, t2), (p1, p2) = true_m, predicted_m
    if abs(t2 - t1) < MIN_GAP_M:
        raise ValueError(f"the two distances must differ by at least {MIN_GAP_M} m")
    if (p2 - p1) * (t2 - t1) <= 0:
        raise ValueError(f"the model read {p1:.2f} m and {p2:.2f} m, which does not follow the real distances")
    scale = check_scale((t2 - t1) / (p2 - p1))
    return scale, t1 - scale * p1


class Calibration:
    """Values are kept per source, frame size and model input size, because each of them changes the model's scale."""

    def __init__(self, path, input_size, model):
        self.path, self.input_size, self.model = path, input_size, model
        self.lock = threading.Lock()
        self.source, self.variant = None, None
        self.scale, self.offset, self.points = 1.0, 0.0, 0
        self.job, self.note, self.note_until = None, "", 0.0
        self.saved = self.read()

    def read(self):
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text())
        if "scale" in data:  # first file format: one value, always made with camera 0 at 640x480
            old = dict(scale=data["scale"], offset=0.0, true_m=[data["true_m"]], predicted_m=[data["predicted_m"]],
                       model=data["model"], saved=data["saved"])
            return {"camera:0": {f"640x480@{data['size']}": old}}
        return data

    def select(self, source, width, height):
        """Switch to the stored values for this source. Called for every frame, so it does nothing unless something changed."""
        variant = f"{width}x{height}@{self.input_size}"
        with self.lock:
            if (source, variant) == (self.source, self.variant):
                return
            self.source, self.variant, self.job = source, variant, None
            entry = self.saved.get(source, {}).get(variant)
            if entry and entry["model"] == self.model:
                self.scale, self.offset, self.points = entry["scale"], entry["offset"], len(entry["true_m"])
                print(f"{source}: loaded {self.describe()}", flush=True)
            else:
                self.scale, self.offset, self.points = 1.0, 0.0, 0
                print(f"{source}: not calibrated for {variant}", flush=True)

    def describe(self):
        offset = f" {self.offset:+.2f} m" if self.points == 2 else ""
        return f"calibrated ×{self.scale:.2f}{offset}" if self.points else "not calibrated"

    def apply(self, depth):
        if not self.points:
            return depth
        return np.maximum(depth * np.float32(self.scale) + np.float32(self.offset), 0)

    def start(self, distances, delay):
        with self.lock:
            if self.source is None:
                raise ValueError("no camera connected yet")
            if len(distances) == 2 and abs(distances[0] - distances[1]) < MIN_GAP_M:
                raise ValueError(f"the two distances must differ by at least {MIN_GAP_M} m")
            self.job = dict(targets=list(distances), delay=delay, predicted=[], samples=[], begin=time.monotonic() + delay)

    def fail(self, message):
        self.note, self.note_until, self.job = f"calibration failed: {message}", time.monotonic() + 10, None
        print(self.note, flush=True)

    def update(self, raw_depth, boxes):
        """Feed one frame that has fresh person boxes. Uses the largest person."""
        with self.lock:
            job, now = self.job, time.monotonic()
            if job is None or now < job["begin"]:
                return
            if len(boxes):
                area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                d = person_distance(raw_depth, boxes[np.argmax(area)])
                if d is not None and d > 0.05:
                    job["samples"].append(d)
            if len(job["samples"]) >= SAMPLES:
                s = job["samples"]
                low, median, high = np.percentile(s, (10, 50, 90))
                if high - low > MAX_SPREAD * median:
                    return self.fail(f"reading moved between {low:.2f} and {high:.2f} m, stand still")
                job["predicted"].append(float(median))
                print(f"{job['targets'][len(job['predicted']) - 1]:.2f} m: model read {np.median(s):.2f} m "
                      f"(range {min(s):.2f}-{max(s):.2f})", flush=True)
                if len(job["predicted"]) < len(job["targets"]):
                    job["samples"], job["begin"] = [], now + max(job["delay"], 5)
                else:
                    self.finish(job)
            elif now > job["begin"] + 20:
                self.fail(f"person seen in {len(job['samples'])}/{SAMPLES} frames")

    def finish(self, job):
        try:
            scale, offset = fit_line(job["targets"], job["predicted"])
        except ValueError as e:
            return self.fail(str(e))
        self.scale, self.offset, self.points, self.job = scale, offset, len(job["targets"]), None
        self.saved.setdefault(self.source, {})[self.variant] = dict(
            scale=scale, offset=offset, true_m=job["targets"], predicted_m=job["predicted"],
            model=self.model, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.saved, indent=2) + "\n")
        tmp.replace(self.path)
        print(f"{self.source}: {self.describe()}", flush=True)

    def status(self):
        with self.lock:
            now, job = time.monotonic(), self.job
            if job:
                target = job["targets"][len(job["predicted"])]
                step = f" ({len(job['predicted']) + 1} of 2)" if len(job["targets"]) == 2 else ""
                if now < job["begin"]:
                    return f"stand at {target:.2f} m{step}: {math.ceil(job['begin'] - now)}"
                return f"calibrating {len(job['samples'])}/{SAMPLES}{step}, hold still"
            return self.note if now < self.note_until else self.describe()
