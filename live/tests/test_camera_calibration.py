import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibrate_camera import calibrate, find_corners

BOARD, SQUARE, SIZE = (9, 6), 0.025, (640, 480)
K_TRUE = np.array([[560.0, 0, 325], [0, 555.0, 236], [0, 0, 1]])
DIST = np.array([0.08, -0.15, 0.001, -0.001, 0.0])


def photo(rvec, tvec):
    """Render the board by casting one ray per pixel through the lens model."""
    v, u = np.mgrid[0:SIZE[1], 0:SIZE[0]].astype(np.float64)
    rays = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), K_TRUE, DIST).reshape(-1, 2)
    R = cv2.Rodrigues(np.array(rvec, float))[0]
    d = np.c_[rays, np.ones(len(rays))] @ R
    o = -R.T @ np.array(tvec, float)
    p = o + d * (-o[2] / d[:, 2])[:, None]
    i, j = np.floor(p[:, 0] / SQUARE) + 1, np.floor(p[:, 1] / SQUARE) + 1
    on_board = (i >= 0) & (i <= BOARD[0]) & (j >= 0) & (j <= BOARD[1])
    img = np.where(on_board & ((i + j) % 2 == 0), 30, 220).astype(np.uint8).reshape(SIZE[::-1])
    return cv2.GaussianBlur(img, (3, 3), 0)


class CheckerboardCalibration(unittest.TestCase):
    def test_recovers_known_intrinsics_from_rendered_photos(self):
        rng = np.random.default_rng(1)
        corners = []
        for _ in range(20):
            tvec = [rng.uniform(-0.18, -0.02), rng.uniform(-0.12, -0.02), rng.uniform(0.3, 0.5)]
            c = find_corners(photo(rng.uniform(-0.5, 0.5, 3), tvec), BOARD)
            if c is not None:
                corners.append(c)
        self.assertGreaterEqual(len(corners), 12)
        rms, K, dist, errors = calibrate(corners, BOARD, SQUARE, SIZE)
        self.assertLess(rms, 0.3)
        self.assertEqual(len(errors), len(corners))
        np.testing.assert_allclose([K[0, 0], K[1, 1]], [560, 555], rtol=0.01)
        np.testing.assert_allclose([K[0, 2], K[1, 2]], [325, 236], atol=5)


if __name__ == "__main__":
    unittest.main()
