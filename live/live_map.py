"""The depth viewer plus a top-down map: predicted depth and camera.yaml drive cuVSLAM in RGBD mode."""
import argparse
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
MAX_DEPTH_M = 8.0  # farther predictions are too rough to track against
GAP_S = 1.0
MAX_SPEED_M_S, MAX_TURN_DEG_S = 2.5, 300.0  # faster than a person carrying a camera: a tracking error
PERSON_TRAIL_S = 10.0
ACCENT, PEOPLE, GRID = (0, 212, 255), (90, 90, 255), (60, 60, 60)


def load_camera(path, w, h):
    """Return K and distortion from camera.yaml, rescaled if the frames have another size but the same shape."""
    c = yaml.safe_load(Path(path).read_text())
    sx, sy = w / c["image_width"], h / c["image_height"]
    if abs(sx / sy - 1) > 0.01:
        raise SystemExit(f"{path} is for {c['image_width']}x{c['image_height']} but the frames are {w}x{h}; recalibrate at this size")
    return (np.array([[c["fx"] * sx, 0, c["cx"] * sx], [0, c["fy"] * sy, c["cy"] * sy], [0, 0, 1]]),
            np.array(c["distortion"], float))


def camera_from_fov(hfov_deg, w, h):
    f = w / 2 / math.tan(math.radians(hfov_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), np.zeros(5)


def to_matrix(pose):
    x, y, z, w = pose.rotation
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = pose.translation
    return T


class Tracker:
    """cuVSLAM for one source. Poses are 4x4 camera-to-world; the world starts at the first camera position."""

    def __init__(self, K, dist, w, h, mask_people=False, use_slam=False, async_sba=False):
        import cuvslam as cv
        self.K, self.dist, self.mask_people, self.use_slam = K, dist, mask_people, use_slam
        self.maps = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1) if np.any(dist) else None
        camera = cv.Camera(size=(w, h), principal=(K[0, 2], K[1, 2]), focal=(K[0, 0], K[1, 1]))
        odometry = cv.Tracker.OdometryConfig(
            odometry_mode=cv.Tracker.OdometryMode.RGBD, async_sba=async_sba, max_frame_delta_s=GAP_S,
            rgbd_settings=cv.Tracker.OdometryRGBDSettings(depth_scale_factor=1000.0, depth_camera_id=0))
        self.slam = cv.Tracker(cv.Rig(cameras=[camera]), odometry, cv.Tracker.SlamConfig(sync_mode=False))

    def track(self, img, depth, boxes, ts):
        """Return the pose, or None when tracking is lost."""
        mm = np.where((depth > 0) & (depth < MAX_DEPTH_M), depth * 1000, 0).astype(np.uint16)
        mask = np.zeros(depth.shape, np.uint8)
        if self.mask_people:
            for x1, y1, x2, y2 in boxes:
                mx, my = (x2 - x1) // 10, (y2 - y1) // 10
                mask[max(y1 - my, 0):y2 + my, max(x1 - mx, 0):x2 + mx] = 255
        if self.maps:
            img = cv2.remap(img, *self.maps, cv2.INTER_LINEAR)
            mm = cv2.remap(mm, *self.maps, cv2.INTER_NEAREST)
            mask = cv2.remap(mask, *self.maps, cv2.INTER_NEAREST)
        rgb = np.ascontiguousarray(img[..., ::-1])
        extra = dict(masks=[mask]) if self.mask_people else {}
        estimate, slam_pose = self.slam.track(int(ts * 1e9), [rgb], depths=[mm], **extra)
        if estimate.world_from_rig is None:
            return None
        return to_matrix(slam_pose if self.use_slam and slam_pose is not None else estimate.world_from_rig.pose)

    def locate(self, box, distance, pose):
        """World position of a person from the box centre and the measured depth."""
        u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        x, y = cv2.undistortPoints(np.array([[[u, v]]], float), self.K, self.dist)[0, 0]
        return (pose @ [x * distance, y * distance, distance, 1])[:3]


def plausible(before, after, dt):
    """cuVSLAM can report a pose metres away from the last one without calling it lost."""
    step = np.linalg.inv(before) @ after
    turn = math.degrees(math.acos(float(np.clip((np.trace(step[:3, :3]) - 1) / 2, -1, 1))))
    return np.linalg.norm(step[:3, 3]) <= MAX_SPEED_M_S * dt and turn <= MAX_TURN_DEG_S * dt


class MapPanel:
    """x to the right and z up the picture, both in metres from where the camera started."""

    def __init__(self, make_tracker):
        self.make_tracker = make_tracker
        self.tracker, self.shape, self.last_ts = None, None, None
        self.segments, self.people, self.pose, self.state = [], deque(), None, "starting"
        self.base, self.current = np.eye(4), []
        self.last_raw, self.broken, self.jumps = None, False, 0

    def update(self, img, depth, people, ts):
        h, w = img.shape[:2]
        if self.tracker is None or self.shape != (w, h):
            self.__init__(self.make_tracker)
            self.tracker, self.shape = self.make_tracker(w, h), (w, h)
        if self.last_ts is not None and not 0 < ts - self.last_ts <= GAP_S:
            self.restart(w, h)
        dt, self.last_ts = ts - (self.last_ts or ts), ts
        raw = self.tracker.track(img, depth, [b for b, _ in people], ts)
        self.current = []
        if raw is None:
            self.state = "tracking lost"
            self.broken = True
            return
        if self.last_raw is not None and not self.broken and not plausible(self.last_raw, raw, dt):
            self.jumps += 1
            self.broken = True
        self.last_raw = raw
        if self.broken:  # carry on from the last known position
            self.base = (self.pose if self.pose is not None else np.eye(4)) @ np.linalg.inv(raw)
            self.broken = False
            self.segments.append([])
        self.pose, self.state = self.base @ raw, "tracking"
        if not self.segments:
            self.segments.append([])
        self.segments[-1].append(self.pose[[0, 2], 3])
        self.current = [self.tracker.locate(b, d, self.pose)[[0, 2]] for b, d in people]
        self.people.extend((ts, p) for p in self.current)
        while self.people and ts - self.people[0][0] > PERSON_TRAIL_S:
            self.people.popleft()

    def restart(self, w, h):
        """A pause or a jump in time breaks tracking, so start a new tracker at the last known position."""
        self.tracker, self.broken = self.make_tracker(w, h), True

    def length(self):
        return sum(float(np.linalg.norm(np.diff(np.array(s), axis=0), axis=1).sum()) for s in self.segments if len(s) > 1)

    def record(self):
        return dict(tracking=self.state, camera_to_world=None if self.state != "tracking" else np.round(self.pose, 5).tolist(),
                    people_map_xz=[np.round(p, 3).tolist() for p in self.current])

    def draw(self, size):
        out = np.full((size, size, 3), 17, np.uint8)
        pts = [p for s in self.segments for p in s] + [p for _, p in self.people] or [np.zeros(2)]
        low, high = np.min(pts, axis=0), np.max(pts, axis=0)
        span = max(4.0, float((high - low).max()) + 1.0)
        centre, scale = (low + high) / 2, size / span

        def px(p):
            return int(size / 2 + (p[0] - centre[0]) * scale), int(size / 2 - (p[1] - centre[1]) * scale)

        step = next(s for s in (0.5, 1, 2, 5, 10, 20, 50, 1e9) if span / s <= 10)
        for axis in (0, 1):
            k = math.ceil((centre[axis] - span / 2) / step)
            while k * step <= centre[axis] + span / 2:
                x, y = px((k * step, centre[1]) if axis == 0 else (centre[0], k * step))
                a, b, label = ((x, 0), (x, size), (x + 3, size - 34)) if axis == 0 else ((0, y), (size, y), (3, y - 4))
                cv2.line(out, a, b, GRID, 1)
                cv2.putText(out, f"{k * step:g}", label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
                k += 1
        for ts, p in self.people:
            age = min((self.last_ts - ts) / PERSON_TRAIL_S, 1)
            cv2.circle(out, px(p), 3, tuple(int(17 + (c - 17) * (1 - age) * 0.5) for c in PEOPLE), -1, cv2.LINE_AA)
        for s in self.segments:
            if len(s) > 1:
                cv2.polylines(out, [np.array([px(p) for p in s], np.int32)], False, ACCENT, 2, cv2.LINE_AA)
        for p in self.current:
            cv2.circle(out, px(p), 7, PEOPLE, -1, cv2.LINE_AA)
        if self.pose is not None:
            tip = self.pose[[0, 2], 3] + self.pose[[0, 2], 2] * 18 / scale
            cv2.arrowedLine(out, px(self.pose[[0, 2], 3]), px(tip), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.4)
        cv2.putText(out, f"experimental map, metres | {self.state} | path {self.length():.1f} m", (8, size - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return out


def main():
    import live_depth_viewer as viewer
    ap = argparse.ArgumentParser(description="Depth viewer with a top-down map. Run 'source env.sh' from the cuVSLAM environment first.")
    viewer.add_arguments(ap)
    ap.add_argument("--camera-yaml", type=Path, default=HERE / "camera.yaml", help="intrinsics from calibrate_camera.py")
    ap.add_argument("--hfov", type=float, metavar="DEG", help="no camera.yaml yet: guess the intrinsics from the horizontal field of view")
    ap.add_argument("--ignore-people", action="store_true", help="do not track image points on people; did not help on the test recording")
    a = ap.parse_args()
    viewer.check_arguments(ap, a)
    if a.hfov is None and not a.camera_yaml.exists():
        ap.error(f"{a.camera_yaml} not found: run calibrate_camera.py, or use --hfov 70 for a rough map")
    try:
        import cuvslam  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"cannot load cuVSLAM ({e}); run 'source env.sh' from its environment first")

    def make_tracker(w, h):
        K, dist = camera_from_fov(a.hfov, w, h) if a.hfov else load_camera(a.camera_yaml, w, h)
        return Tracker(K, dist, w, h, a.ignore_people)

    viewer.run(a, MapPanel(make_tracker))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
