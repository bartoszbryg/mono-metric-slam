import numpy as np
import pytest

from tumdata import SEQUENCES, Rectifier, associate


def brute_force(a, b, max_dt):
    cand = sorted((abs(x - y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if abs(x - y) < max_dt)
    ua, ub, out = set(), set(), []
    for _, i, j in cand:
        if i not in ua and j not in ub:
            ua.add(i), ub.add(j), out.append((i, j))
    return sorted(out)


def test_associate_matches_brute_force_on_random_times():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a, b = np.sort(rng.uniform(0, 3, 90)), np.sort(rng.uniform(0, 3, 80))
        assert associate(a, b) == brute_force(a, b, 0.02)


def test_associate_prefers_the_closest_pair_and_uses_each_stamp_once():
    assert associate([0.000, 0.010], [0.009]) == [(1, 0)]


def test_associate_drops_pairs_further_apart_than_the_limit():
    assert associate([0.0, 1.0], [0.5, 1.001]) == [(1, 1)]


def test_rectifier_leaves_freiburg3_images_unchanged():
    r = Rectifier(SEQUENCES["fr3_walking_xyz"])
    img = np.arange(640 * 480, dtype=np.uint16).reshape(480, 640)
    assert r.depth(img) is img
    assert np.allclose(r.K, SEQUENCES["fr3_walking_xyz"].K)


def test_rectified_freiburg1_view_has_no_empty_border():
    r = Rectifier(SEQUENCES["fr1_xyz"])
    out = r.depth(np.full((480, 640), 5000, np.uint16))
    assert (out == 5000).mean() > 0.995


def test_rectified_freiburg1_pixel_follows_the_calibration():
    cv2 = pytest.importorskip("cv2")
    seq = SEQUENCES["fr1_xyz"]
    r = Rectifier(seq)
    ray = np.array([[0.3, -0.2, 1.0]])
    src = cv2.projectPoints(ray, np.zeros(3), np.zeros(3), seq.K, np.array(seq.dist))[0].ravel()
    dst = (r.K @ ray[0])[:2]
    u, v = np.rint(dst).astype(int)
    assert np.allclose([r.maps[0][v, u], r.maps[1][v, u]], src, atol=1.0)
