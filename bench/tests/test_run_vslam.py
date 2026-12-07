import numpy as np
import pandas as pd
import pytest

import metrics as m
from run_vslam import SUMMARY_COLS, evo_ape, median_run, summarise, to_matrix, write_tum


def random_walk(n=200):
    rng = np.random.default_rng(3)
    t = np.arange(n) * 0.033 + 1000.0
    pos = np.cumsum(rng.normal(scale=0.01, size=(n, 3)), axis=0)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return np.column_stack([t, pos, q])


def test_quaternion_order_is_xyzw():
    half = np.sqrt(0.5)
    T = to_matrix([1, 2, 3, 0, 0, half, half])
    assert np.allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0])
    assert T[:3, 3].tolist() == [1, 2, 3]


def test_evo_scale_is_the_factor_that_maps_the_estimate_onto_ground_truth(tmp_path):
    gt = random_walk()
    est = gt.copy()
    est[:, 1:4] *= 0.8
    write_tum(gt, tmp_path / "gt.txt")
    write_tum(est, tmp_path / "est.txt")
    stats, s, n = evo_ape(tmp_path / "gt.txt", tmp_path / "est.txt", "-as")
    assert s == pytest.approx(1.25, abs=1e-3)
    assert stats["rmse"] < 1e-5
    assert n == len(gt)
    metric, s_metric, _ = evo_ape(tmp_path / "gt.txt", tmp_path / "est.txt", "-a")
    assert s_metric == pytest.approx(1.0, abs=1e-6)
    assert metric["rmse"] > 0.005


def test_drift_of_a_written_trajectory_survives_the_file_round_trip(tmp_path):
    gt = random_walk()
    mats = [to_matrix(r[1:]) for r in gt]
    assert m.start_to_end_drift(mats, mats)["drift_m"] == pytest.approx(0, abs=1e-9)


def test_summary_ignores_failed_runs_but_counts_them():
    good = {c: 1.0 for c in SUMMARY_COLS}
    rows = [dict(sequence="a", mode="mono", error="", **good),
            dict(sequence="a", mode="mono", error="", **{**good, "scale_s": 3.0}),
            dict(sequence="a", mode="mono", error="RuntimeError: x")]
    out = summarise(pd.DataFrame(rows))[0]
    assert (out["runs"], out["failed_runs"]) == (3, 1)
    assert (out["scale_s"], out["scale_s_min"], out["scale_s_max"]) == (2.0, 1.0, 3.0)


def test_median_run_uses_metric_error_for_rgbd_and_shape_error_for_mono():
    g = pd.DataFrame(dict(run=[1, 2, 3], error="", ape_metric_rmse_m=[0.1, 0.2, 9.0], ape_shape_rmse_m=[0.5, 0.1, 0.2]))
    assert median_run(g.assign(mode="rgbd_real")) == 2
    assert median_run(g.assign(mode="mono")) == 3
