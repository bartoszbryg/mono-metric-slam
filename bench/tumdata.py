"""TUM RGB-D sequences: calibration, timestamp association, image loading."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEPTH_FACTOR = 5000.0  # raw uint16 units per metre
MAX_DT = 0.02  # seconds, default of the TUM associate tool


@dataclass(frozen=True)
class Sequence:
    name: str
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)  # k1 k2 p1 p2 k3
    people: bool = False

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])


FR3 = dict(fx=535.4, fy=539.2, cx=320.1, cy=247.6, people=True)
SEQUENCES = {
    "fr1_xyz": Sequence("freiburg1_xyz", 517.3, 516.5, 318.6, 255.3, (0.2624, -0.9531, -0.0054, 0.0026, 1.1633)),
    "fr3_walking_xyz": Sequence("freiburg3_walking_xyz", **FR3),
    "fr3_sitting_xyz": Sequence("freiburg3_sitting_xyz", **FR3),
}


def read_list(path):
    """Read a TUM text file into (timestamps, remaining columns)."""
    rows = [l.split() for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")]
    return np.array([float(r[0]) for r in rows]), [r[1:] for r in rows]


def associate(a, b, max_dt=MAX_DT):
    """One-to-one index pairs of two timestamp arrays, closest pairs first (TUM associate rule)."""
    a, b = np.asarray(a), np.asarray(b)
    order = np.argsort(b)
    bs = b[order]
    cand = []
    for i, t in enumerate(a):
        lo, hi = np.searchsorted(bs, [t - max_dt, t + max_dt])
        cand += [(abs(bs[j] - t), i, int(order[j])) for j in range(lo, hi) if abs(bs[j] - t) < max_dt]
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in sorted(cand):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j))
    return sorted(pairs)


@dataclass(frozen=True)
class Frame:
    t: float
    t_depth: float
    rgb: Path
    depth: Path
    gt: object  # (t, tx, ty, tz, qx, qy, qz, qw) or None


def load_frames(data_root, key):
    """RGB-depth pairs in time order, each with the nearest ground-truth pose if one is within MAX_DT."""
    root = Path(data_root) / f"rgbd_dataset_{SEQUENCES[key].name}"
    t_rgb, f_rgb = read_list(root / "rgb.txt")
    t_dep, f_dep = read_list(root / "depth.txt")
    t_gt, gt = read_list(root / "groundtruth.txt")
    pairs = associate(t_rgb, t_dep)
    to_gt = dict(associate(t_rgb[[i for i, _ in pairs]], t_gt))
    frames = []
    for n, (i, j) in enumerate(pairs):
        g = to_gt.get(n)
        pose = None if g is None else (t_gt[g], *map(float, gt[g]))
        frames.append(Frame(t_rgb[i], t_dep[j], root / f_rgb[i][0], root / f_dep[j][0], pose))
    return frames


def read_rgb(frame):
    img = cv2.imread(str(frame.rgb), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(frame.rgb)
    return img[..., ::-1].copy()


def read_depth_raw(frame):
    d = cv2.imread(str(frame.depth), cv2.IMREAD_UNCHANGED)
    if d is None or d.dtype != np.uint16:
        raise ValueError(f"bad depth image {frame.depth}")
    return d


class Rectifier:
    """Removes lens distortion. Depth uses nearest neighbour so edges are not blended."""

    def __init__(self, seq, size=(640, 480)):
        self.K = seq.K
        self.maps = None
        if any(seq.dist):
            dist = np.array(seq.dist)
            self.K, _ = cv2.getOptimalNewCameraMatrix(seq.K, dist, size, 0)
            self.maps = cv2.initUndistortRectifyMap(seq.K, dist, None, self.K, size, cv2.CV_32FC1)

    def rgb(self, img):
        return img if self.maps is None else cv2.remap(img, *self.maps, cv2.INTER_LINEAR)

    def depth(self, img):
        return img if self.maps is None else cv2.remap(img, *self.maps, cv2.INTER_NEAREST)
