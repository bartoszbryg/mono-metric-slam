"""Camera intrinsics from checkerboard photos -> camera.yaml.

Take the photos with:  camera_sender.py --photos
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_PHOTOS = Path(__file__).resolve().parents[2] / "data" / "calibration_photos"
MIN_PHOTOS = 8


def find_corners(gray, board):
    found, corners = cv2.findChessboardCorners(gray, board, None, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    return cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3))


def calibrate(corners, board, square_m, size):
    """Return rms, K, distortion (k1 k2 p1 p2 k3) and the error of each photo, all errors in pixels."""
    grid = np.zeros((board[0] * board[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square_m
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera([grid] * len(corners), corners, size, None, None)
    errors = []
    for c, r, t in zip(corners, rvecs, tvecs):
        p, _ = cv2.projectPoints(grid, r, t, K, dist)
        errors.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - c.reshape(-1, 2)) ** 2, axis=1)))))
    return rms, K, dist.ravel()[:5], errors


def yaml_text(size, K, dist, rms, n, board, square_mm):
    return f"""# made by calibrate_camera.py on {time.strftime("%Y-%m-%d")}; valid only for this camera at this resolution and focus
image_width: {size[0]}
image_height: {size[1]}
fx: {K[0, 0]:.4f}
fy: {K[1, 1]:.4f}
cx: {K[0, 2]:.4f}
cy: {K[1, 2]:.4f}
# OpenCV order: k1, k2, p1, p2, k3
distortion: [{", ".join(f"{v:.6f}" for v in dist)}]
reprojection_error_px: {rms:.4f}
photos_used: {n}
board_inner_corners: [{board[0]}, {board[1]}]
square_mm: {square_mm:g}
"""


def main():
    ap = argparse.ArgumentParser(description="Compute camera.yaml from checkerboard photos.")
    ap.add_argument("square_mm", type=float, help="side of one square in mm; measure it on the printed board")
    ap.add_argument("--photos", type=Path, default=DEFAULT_PHOTOS, help="photo folder (default: data/calibration_photos next to the repo)")
    ap.add_argument("--board", type=int, nargs=2, default=(9, 6), metavar=("COLS", "ROWS"), help="inner corners (default 9 6)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "camera.yaml")
    a = ap.parse_args()
    board = tuple(a.board)

    files = sorted(p for p in a.photos.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    corners, used, size = [], [], None
    for f in files:
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"{f.name}: cannot read")
            continue
        size = size or gray.shape[::-1]
        if gray.shape[::-1] != size:
            raise SystemExit(f"{f.name} is {gray.shape[1]}x{gray.shape[0]} but the first photo is {size[0]}x{size[1]}")
        c = find_corners(gray, board)
        if c is None:
            print(f"{f.name}: board not found, skipped")
        else:
            corners.append(c)
            used.append(f.name)
    if len(corners) < MIN_PHOTOS:
        raise SystemExit(f"board found in {len(corners)} of {len(files)} photos in {a.photos}; need at least {MIN_PHOTOS}, better 20")

    rms, K, dist, errors = calibrate(corners, board, a.square_mm / 1000, size)
    for name, e in zip(used, errors):
        print(f"{name}: {e:.2f} px" + ("  <- high, consider deleting this photo" if e > 2 * np.median(errors) and e > 0.5 else ""))
    print(f"\nreprojection error: {rms:.3f} px from {len(used)} photos "
          + ("(good)" if rms < 0.5 else "(usable)" if rms < 1 else "(too high: retake blurred photos and check the board is flat)"))
    print(f"fx {K[0, 0]:.1f}  fy {K[1, 1]:.1f}  cx {K[0, 2]:.1f}  cy {K[1, 2]:.1f}  at {size[0]}x{size[1]}")
    a.out.write_text(yaml_text(size, K, dist, rms, len(used), board, a.square_mm))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
