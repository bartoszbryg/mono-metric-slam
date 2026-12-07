import numpy as np
import pytest

import metrics as m


def pose(x=0.0, yaw=0.0):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    T[0, 3] = x
    return T


def test_depth_metrics_ignore_pixels_without_sensor_depth():
    real = np.array([[2.0, 0.0], [4.0, 0.0]])
    pred = np.array([[2.2, 99.0], [4.4, 99.0]])
    out = m.depth_metrics(pred, real)
    assert out["absrel"] == pytest.approx(0.1)
    assert out["scale_ratio"] == pytest.approx(1.1)
    assert out["rmse_m"] == pytest.approx(np.sqrt((0.04 + 0.16) / 2))
    assert out["delta125"] == 1.0
    assert out["valid_fraction"] == 0.5


def test_delta125_counts_errors_in_both_directions():
    real = np.ones((1, 4))
    assert m.depth_metrics(np.array([[1.3, 0.7, 1.2, 0.9]]), real)["delta125"] == 0.5


def test_shrink_box_keeps_the_middle_half():
    assert m.shrink_box((100, 100, 200, 300)) == (125, 150, 175, 250)


def test_box_median_is_none_when_most_pixels_have_no_depth():
    d = np.zeros((10, 10))
    d[:2] = 3.0
    assert m.box_median(d, (0, 0, 10, 10)) is None
    d[:6] = 3.0
    assert m.box_median(d, (0, 0, 10, 10)) == 3.0


def test_pinhole_distance_recovers_a_fully_visible_person():
    fy, z = 539.2, 3.0
    h_px = fy * m.PERSON_HEIGHT / z
    assert m.pinhole_distance((0, 0, 50, h_px), fy) == pytest.approx(z)


def test_blocks_are_two_seconds_long():
    assert m.block_ids([10.0, 11.9, 12.0, 14.1]).tolist() == [0, 0, 1, 2]


def test_block_bootstrap_is_wider_than_frame_bootstrap_for_correlated_frames():
    rng = np.random.default_rng(0)
    blocks = np.repeat(np.arange(15), 6)
    x = np.repeat(rng.normal(size=15), 6)
    lo, hi = m.block_bootstrap(x, blocks)
    lo_f, hi_f = m.block_bootstrap(x, np.arange(len(x)))
    assert hi - lo > 1.5 * (hi_f - lo_f)
    assert lo < x.mean() < hi


def test_block_bootstrap_gives_no_interval_for_a_single_block():
    assert np.isnan(m.block_bootstrap([1.0, 2.0], [0, 0])).all()


def test_uint16_depth_round_trips_to_half_a_unit_and_zeroes_overflow():
    d = np.array([0.5, 2.3456, 70.0, np.nan])
    raw = m.depth_to_uint16(d, 1000)
    assert raw.dtype == np.uint16
    assert np.allclose(raw[:2] / 1000, d[:2], atol=0.0005 + 1e-9)
    assert raw[2:].tolist() == [0, 0]


def test_drift_is_zero_when_only_the_world_frame_differs():
    gt = [pose(0.1 * i, 0.02 * i) for i in range(20)]
    world = pose(5.0, 1.0)
    out = m.start_to_end_drift([world @ p for p in gt], gt)
    assert out["drift_m"] == pytest.approx(0, abs=1e-9)
    assert out["drift_deg"] == pytest.approx(0, abs=1e-4)


def test_drift_reports_the_missing_distance_and_angle():
    gt = [pose(0.0), pose(1.0)]
    out = m.start_to_end_drift([pose(0.0), pose(0.9, np.radians(10))], gt)
    assert out["drift_m"] == pytest.approx(0.1)
    assert out["drift_pct"] == pytest.approx(10)
    assert out["drift_deg"] == pytest.approx(10)
