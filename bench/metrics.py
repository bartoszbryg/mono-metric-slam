"""Depth, person-distance and trajectory measures used by the benchmark."""
import numpy as np

BINS = [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, np.inf)]
PERSON_HEIGHT = 1.70


def bin_label(lo, hi):
    return f"{lo}+" if np.isinf(hi) else f"{lo}-{hi}"


def depth_metrics(pred, real):
    """Raw metric errors on pixels where the sensor returned a depth. No scaling."""
    ok = real > 0
    if not ok.any():
        return None
    p, r = pred[ok].astype(np.float64), real[ok].astype(np.float64)
    ratio = p / r
    return dict(
        valid_fraction=ok.mean(),
        absrel=np.mean(np.abs(p - r) / r),
        rmse_m=np.sqrt(np.mean((p - r) ** 2)),
        delta125=np.mean(np.maximum(ratio, 1 / np.maximum(ratio, 1e-9)) < 1.25),
        scale_ratio=np.median(ratio),
    )


def shrink_box(box, trim=0.25):
    """Cut `trim` of the width and height off each side, leaving the middle of the box."""
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * trim, (y2 - y1) * trim
    return int(round(x1 + mx)), int(round(y1 + my)), int(round(x2 - mx)), int(round(y2 - my))


def box_median(depth, box, min_valid=0.5):
    """Median of positive depths in the box, or None if too few pixels are valid."""
    x1, y1, x2, y2 = box
    roi = depth[max(y1, 0):y2, max(x1, 0):x2]
    ok = roi > 0
    return float(np.median(roi[ok])) if roi.size and ok.mean() >= min_valid else None


def pinhole_distance(box, fy, height=PERSON_HEIGHT):
    return fy * height / (box[3] - box[1])


def touches_border(box, w=640, h=480, margin=3):
    return box[0] <= margin or box[1] <= margin or box[2] >= w - margin or box[3] >= h - margin


def block_ids(t, seconds=2.0, t0=None):
    t = np.asarray(t, dtype=float)
    return np.floor((t - (t.min() if t0 is None else t0)) / seconds).astype(int)


def block_bootstrap(values, blocks, stat=np.mean, n=2000, seed=0):
    """95% percentile interval of stat(values), resampling whole blocks with replacement."""
    values, blocks = np.asarray(values, dtype=float), np.asarray(blocks)
    groups = [values[blocks == b] for b in np.unique(blocks)]
    if len(groups) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(n, len(groups)))
    s = [stat(np.concatenate([groups[i] for i in row])) for row in draws]
    lo, hi = np.percentile(s, [2.5, 97.5])
    return float(lo), float(hi)


def depth_to_uint16(depth_m, factor):
    """Metres to uint16 for the tracker; values that do not fit become 0 (no depth)."""
    raw = np.rint(depth_m * factor)
    raw[~np.isfinite(raw) | (raw < 0) | (raw > 65535)] = 0
    return raw.astype(np.uint16)


def start_to_end_drift(est, gt, scale=1.0):
    """Compare first-to-last motion of two matched lists of 4x4 camera-to-world poses.

    Each motion is expressed in its own first camera frame, so no alignment is involved.
    """
    rel_e = np.linalg.inv(est[0]) @ est[-1]
    rel_g = np.linalg.inv(gt[0]) @ gt[-1]
    dt = float(np.linalg.norm(rel_e[:3, 3] * scale - rel_g[:3, 3]))
    R = rel_e[:3, :3].T @ rel_g[:3, :3]
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    path = float(np.sum(np.linalg.norm(np.diff([p[:3, 3] for p in gt], axis=0), axis=1)))
    return dict(drift_m=dt, drift_deg=ang, gt_path_m=path, drift_pct=100 * dt / path if path else np.nan)
