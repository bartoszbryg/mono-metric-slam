"""Part B: cuVSLAM odometry with real depth, predicted depth and no depth, scored with evo."""
import argparse
import contextlib
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import metrics as m
from common import parser, record_environment, save_csv
from tumdata import DEPTH_FACTOR, SEQUENCES, Rectifier, associate, load_frames, read_depth_raw, read_list, read_rgb

PRED_FACTOR = 1000.0  # predicted depth is stored as uint16 millimetres
MODES = ["rgbd_real", "rgbd_pred", "mono"]
BORDER = dict(border_top=20, border_bottom=20, border_left=10, border_right=50)  # cuVSLAM's advice for this data

SUMMARY_COLS = ["ape_metric_rmse_m", "ape_shape_rmse_m", "scale_s", "drift_m", "drift_pct_of_path", "drift_deg",
                "drift_after_scale_m", "tracked", "lost", "solver_warnings"]
APE_LIMIT = 0.5  # metres; only used to count runs that went badly wrong


def make_tracker(mode, K, size):
    import cuvslam as vs
    cam = vs.Camera(size=size, principal=[K[0, 2], K[1, 2]], focal=[K[0, 0], K[1, 1]], **BORDER)
    T = vs.Tracker
    kw = dict(async_sba=False)  # bundle adjustment in step with the frames, so runs repeat better
    if mode == "mono":
        cfg = T.OdometryConfig(odometry_mode=T.OdometryMode.Mono, **kw)
    else:
        factor = DEPTH_FACTOR if mode == "rgbd_real" else PRED_FACTOR
        rgbd = T.OdometryRGBDSettings(depth_scale_factor=factor, depth_camera_id=0, enable_depth_stereo_tracking=False)
        cfg = T.OdometryConfig(odometry_mode=T.OdometryMode.RGBD, rgbd_settings=rgbd, **kw)
    return T(vs.Rig([cam]), cfg)


@contextlib.contextmanager
def captured_native_output(path):
    """Send stdout/stderr of the C++ library to a file."""
    flush = ctypes.CDLL(None).fflush
    saved = os.dup(1), os.dup(2)
    with open(path, "wb") as fh:
        os.dup2(fh.fileno(), 1), os.dup2(fh.fileno(), 2)
        try:
            yield
        finally:
            flush(None)
            os.dup2(saved[0], 1), os.dup2(saved[1], 2)
            os.close(saved[0]), os.close(saved[1])


def track(mode, frames, rect, depth_model):
    tracker = make_tracker(mode, rect.K, (640, 480))
    poses, lost = [], []
    for i, f in enumerate(frames):
        rgb = np.ascontiguousarray(rect.rgb(read_rgb(f)))
        depths = None
        if mode == "rgbd_real":
            depths = [np.ascontiguousarray(rect.depth(read_depth_raw(f)))]
        elif mode == "rgbd_pred":
            depths = [m.depth_to_uint16(depth_model(rgb), PRED_FACTOR)]
        est, _ = tracker.track(int(round(f.t * 1e9)), images=[rgb], depths=depths)
        if est.world_from_rig is None:
            lost.append(i)
            continue
        p = est.world_from_rig.pose
        poses.append((f.t, *p.translation, *p.rotation))
    return np.array(poses), lost


def write_tum(poses, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write("# timestamp tx ty tz qx qy qz qw\n")
        for r in poses:
            fh.write(f"{r[0]:.6f} " + " ".join(f"{v:.7f}" for v in r[1:]) + "\n")


def evo_ape(gt, est, flag):
    """Run the evo_ape command line tool and read back its result archive."""
    with tempfile.TemporaryDirectory() as d:
        z = Path(d) / "r.zip"
        subprocess.run(["evo_ape", "tum", str(gt), str(est), flag, "--save_results", str(z), "--no_warnings"],
                       check=True, capture_output=True, text=True)
        with zipfile.ZipFile(z) as zf:
            stats = json.loads(zf.read("stats.json"))
            names = [n for n in zf.namelist() if "alignment" in n]
            with zf.open(names[0]) as fh:
                T = np.load(fh)
            n = len(np.load(zf.open("error_array.npy")))
    return stats, float(np.cbrt(np.linalg.det(T[:3, :3]))), n


def to_matrix(row):
    x, y, z, w = np.array(row[3:7]) / np.linalg.norm(row[3:7])
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = row[:3]
    return T


def score(key, mode, gt_file, est_file):
    se3, _, n = evo_ape(gt_file, est_file, "-a")
    sim3, s, _ = evo_ape(gt_file, est_file, "-as")
    t_e, e = read_list(est_file)
    t_g, g = read_list(gt_file)
    pairs = associate(t_e, t_g, 0.01)  # evo's default matching limit
    est = [to_matrix(list(map(float, e[i]))) for i, _ in pairs]
    gt = [to_matrix(list(map(float, g[j]))) for _, j in pairs]
    raw, fixed = m.start_to_end_drift(est, gt), m.start_to_end_drift(est, gt, scale=s)
    return dict(matched_poses=n, ape_metric_rmse_m=se3["rmse"], ape_metric_mean_m=se3["mean"], ape_metric_max_m=se3["max"],
                ape_shape_rmse_m=sim3["rmse"], ape_shape_mean_m=sim3["mean"], scale_s=s,
                drift_m=raw["drift_m"], drift_pct_of_path=raw["drift_pct"], drift_deg=raw["drift_deg"],
                drift_after_scale_m=fixed["drift_m"], gt_path_m=raw["gt_path_m"])


def summarise(df):
    """Median, lowest and highest value over the repeated runs."""
    out = []
    for (key, mode), g in df.groupby(["sequence", "mode"], sort=False):
        ok = g[g.error.fillna("") == ""]
        row = dict(sequence=key, mode=mode, runs=len(g), failed_runs=len(g) - len(ok),
                   runs_metric_ape_above_limit=int((ok.ape_metric_rmse_m > APE_LIMIT).sum()), ape_limit_m=APE_LIMIT)
        for c in SUMMARY_COLS:
            if len(ok):
                row.update({c: ok[c].median(), c + "_min": ok[c].min(), c + "_max": ok[c].max()})
        out.append(row)
    return out


def median_run(g):
    """Number of the run in the middle by APE: metric for RGBD, shape for mono (which has no scale)."""
    ok = g[g.error.fillna("") == ""]
    col = "ape_shape_rmse_m" if g["mode"].iloc[0] == "mono" else "ape_metric_rmse_m"
    return int(ok.sort_values(col).run.iloc[(len(ok) - 1) // 2]) if len(ok) else None


def single_run(a, key, mode, run):
    """One tracker run in this process. Writes its trajectory and a JSON row into the work folder."""
    cv2.setNumThreads(4)
    seq = SEQUENCES[key]
    stem = a.work / "runs" / f"{key}_{mode}_run{run}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    row = dict(sequence=key, mode=mode, run=run, error="")
    try:
        frames, depth_model = load_frames(a.data, key), None
        if mode == "rgbd_pred":
            from models import DepthModel
            depth_model = DepthModel(a.device, half=not a.fp32)
        log = stem.with_suffix(".log")
        with captured_native_output(log):
            poses, lost = track(mode, frames, Rectifier(seq), depth_model)
        row.update(frames=len(frames), tracked=len(poses), lost=len(lost),
                   solver_warnings=log.read_text(errors="replace").count("Can't do"))
        write_tum(poses, stem.with_suffix(".txt"))
        row.update(score(key, mode, a.data / f"rgbd_dataset_{seq.name}" / "groundtruth.txt", stem.with_suffix(".txt")))
    except Exception as e:
        traceback.print_exc()
        row["error"] = f"{type(e).__name__}: {e}".splitlines()[0][:300]
    stem.with_suffix(".json").write_text(json.dumps(row))


def main():
    p = parser(__doc__)
    p.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    p.add_argument("--repeat", type=int, default=11, help="runs per sequence and mode, each in its own process")
    p.add_argument("--single", nargs=3, metavar=("SEQUENCE", "MODE", "RUN"), help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.single:
        return single_run(a, a.single[0], a.single[1], int(a.single[2]))

    record_environment(a.out, a.device)
    shutil.rmtree(a.work / "runs", ignore_errors=True)
    rows = []
    for key in SEQUENCES:
        for mode in a.modes:
            for run in range(1, a.repeat + 1):
                # A new process each time: repeats inside one process can share state and come out identical.
                cmd = [sys.executable, __file__, "--data", a.data, "--out", a.out, "--work", a.work, "--device", a.device,
                       "--single", key, mode, run] + (["--fp32"] if a.fp32 else [])
                r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
                result = a.work / "runs" / f"{key}_{mode}_run{run}.json"
                if result.exists():
                    rows.append(json.loads(result.read_text()))
                else:
                    last = (r.stderr.strip().splitlines() or ["no output"])[-1]
                    rows.append(dict(sequence=key, mode=mode, run=run, error=f"process exited {r.returncode}: {last}"[:300]))
                x = rows[-1]
                print(key, mode, run, x["error"] or f"APE metric {x['ape_metric_rmse_m']:.4f} shape {x['ape_shape_rmse_m']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df["shown_in_figure"] = False
    for (key, mode), g in df.groupby(["sequence", "mode"]):
        mid = median_run(g)
        if mid is not None:
            df.loc[g.index[g.run == mid], "shown_in_figure"] = True
            (a.out / "trajectories").mkdir(parents=True, exist_ok=True)
            shutil.copy(a.work / "runs" / f"{key}_{mode}_run{mid}.txt", a.out / "trajectories" / f"{key}_{mode}.txt")
    save_csv(df, a.out / "trajectory_scores.csv")
    save_csv(summarise(df), a.out / "trajectory_summary.csv")


if __name__ == "__main__":
    main()
