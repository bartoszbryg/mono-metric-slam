"""Part C: write README_bench.md next to the results folder. Every number is read from a CSV in that folder."""
import pandas as pd

from common import parser
from models import DEPTH_MODEL, DEPTH_REVISION

MODE = {"rgbd_real": "RGBD, real depth", "rgbd_pred": "RGBD, predicted depth", "mono": "Mono"}
METHOD = {"depth_model": "Depth model", "pinhole_1.70m": "Box height, all boxes",
          "pinhole_1.70m_box_inside_image": "Box height, box not cut by the image edge"}


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def ci(r, c, d=2):
    if pd.isna(r[c]):
        return "-"
    return f"{r[c]:.{d}f}" + ("" if pd.isna(r[c + "_lo"]) else f" ({r[c + '_lo']:.{d}f} to {r[c + '_hi']:.{d}f})")


def spread(r, c, d=3):
    return f"{r[c]:.{d}f} ({r[c + '_min']:.{d}f} to {r[c + '_max']:.{d}f})"


def main():
    a = parser(__doc__).parse_args()
    read = lambda n: pd.read_csv(a.out / f"{n}.csv")
    env = read("environment").set_index("item").value
    seqs, dep, ppl = read("sequences"), read("depth_summary"), read("person_by_bin")
    fp, trj = read("fp16_vs_fp32"), read("trajectory_summary")
    D, T = dep.set_index("sequence"), trj.set_index(["sequence", "mode"])
    both = ppl[ppl.sequences == "fr3_both"].set_index(["method", "bin_m"])
    dm, ph, pin = (both.loc[(k, "all")] for k in METHOD)
    rel = max(abs(fp[f"{c}_fp16"] / fp[f"{c}_fp32"] - 1).max() for c in ("absrel", "rmse_m", "scale_ratio"))
    runs, limit = int(trj.runs.iloc[0]), trj.ape_limit_m.iloc[0]
    sp = lambda k, mode: spread(T.loc[(k, mode)], "ape_metric_rmse_m", 2)
    bad = lambda mode: ", ".join(f"{int(T.loc[(k, mode), 'runs_metric_ape_above_limit'])} of {runs}"
                                 for k in ("fr1_xyz", "fr3_sitting_xyz", "fr3_walking_xyz"))

    depth_rows = [[r.sequence, r.frames, f"{r.valid_fraction:.0%}", ci(r, "absrel"), ci(r, "rmse_m"), ci(r, "delta125"),
                   ci(r, "scale_ratio")] for _, r in dep.iterrows()]
    ppl_rows = [[METHOD[m], b, r.people, r.blocks, ci(r, "mae_m"), ci(r, "bias_m")] for (m, b), r in both.iterrows()]
    trj_rows = [[r.sequence, MODE[r["mode"]], "n/a" if r["mode"] == "mono" else spread(r, "ape_metric_rmse_m"),
                 spread(r, "ape_shape_rmse_m"), spread(r, "scale_s"),
                 "n/a" if r["mode"] == "mono" else spread(r, "drift_m"), spread(r, "drift_after_scale_m"),
                 "n/a" if r["mode"] == "mono" else f"{r.runs_metric_ape_above_limit} of {r.runs}",
                 f"{r.solver_warnings:.0f} ({r.solver_warnings_min:.0f} to {r.solver_warnings_max:.0f})"] for _, r in trj.iterrows()]

    text = f"""# Benchmark: monocular metric depth and cuVSLAM on TUM RGB-D

## Summary

On an {env.gpu}, Depth Anything V2 Metric Indoor Small, used as it comes with no scaling, puts surfaces too far away on all three sequences: the median predicted/real ratio is {D.scale_ratio.min():.2f} to {D.scale_ratio.max():.2f} and AbsRel is {D.absrel.min():.2f} to {D.absrel.max():.2f}. For people in the two fr3 sequences the mean absolute distance error is {dm.mae_m:.2f} m over {dm.people:.0f} boxes, nearly all of it overestimation (mean error {dm.bias_m:+.2f} m); the 1.70 m box-height rule gives {ph.mae_m:.2f} m on the same boxes, but {1 - pin.people / ph.people:.0%} of those boxes are cut by the image edge and many people are seated, which the rule cannot handle. cuVSLAM was run {runs} times per sequence and mode because it can give different results on identical input. Median metric APE (lowest to highest run): with real depth {sp('fr1_xyz', 'rgbd_real')} m on fr1_xyz, {sp('fr3_sitting_xyz', 'rgbd_real')} m on fr3_sitting_xyz and {sp('fr3_walking_xyz', 'rgbd_real')} m on fr3_walking_xyz; with predicted depth {sp('fr1_xyz', 'rgbd_pred')} m, {sp('fr3_sitting_xyz', 'rgbd_pred')} m and {sp('fr3_walking_xyz', 'rgbd_pred')} m. Runs that ended above {limit:g} m APE: {bad('rgbd_real')} with real depth and {bad('rgbd_pred')} with predicted depth (fr1, sitting, walking).

## Hardware and software

GPU {env.gpu} ({env.gpu_memory}), driver {env.driver}, CUDA {env.cuda_version_nvidia_smi} as reported by nvidia-smi. Another program was using the GPU at the same time, so no speed is reported. Python {env.python}, torch {env.torch}, transformers {env.transformers}, ultralytics {env.ultralytics}, cuVSLAM {env.cuvslam}, evo {env.evo}. Source: `environment.csv`. This and every other result file named below is in `{a.out.name}/`.

## Reproduce

On x86_64 Linux with an NVIDIA GPU, from the `bench` folder. Everything goes into `$BENCH_ROOT` (default `~/mono-bench`).

```bash
bash setup_remote.sh
bash download_tum.sh
source env.sh
python -m pytest -q
python run_depth.py --data "$BENCH_ROOT/data" --yolo "$BENCH_ROOT/weights/yolov8n.pt"
python run_vslam.py --data "$BENCH_ROOT/data" --repeat {runs}
python make_figures.py --data "$BENCH_ROOT/data"
python make_readme.py --data "$BENCH_ROOT/data"
```

`--device cpu` runs the depth part without a GPU, in fp32. cuVSLAM needs the GPU.

## Data

{table(["Sequence", "RGB-depth pairs", "with ground truth", "Length (s)", "Frames scored in Part A"],
       [[r.sequence, r.rgb_depth_pairs, r.pairs_with_ground_truth, f"{r.duration_s:.1f}", r.sampled_frames] for _, r in seqs.iterrows()])}

RGB, depth and ground truth are paired by nearest timestamp within 0.02 s, each stamp used once. Depth is raw / {seqs.depth_factor.iloc[0]:.0f} m. Intrinsics are the ones published per camera (`sequences.csv`). Part A uses the images as published. Part B undistorts fr1 (RGB and depth) because cuVSLAM's RGBD mode needs rectified images; fr3 is already undistorted.

## Part A: depth

Every 10th frame, pixels where the depth camera has a reading, no scaling. Each value is the mean over frames (median for the ratio), with a 95% bootstrap interval over 2 s blocks.

{table(["Sequence", "Frames", "Valid pixels", "AbsRel", "RMSE (m)", "delta < 1.25", "Median predicted/real"], depth_rows)}

fp16 against fp32 on {len(fp)} frames: AbsRel, RMSE and the ratio differ by at most {rel:.2%} per frame. Single pixels at object edges differ by up to {fp.max_abs_diff_m.max():.2f} m (`fp16_vs_fp32.csv`).

![Depth examples]({a.out.name}/depth_examples.png)

The middle scored frame of each sequence, not picked by result. The error colours saturate at the 95th percentile of each row.

### People

YOLOv8n person boxes (confidence 0.5 or more) on both fr3 sequences. Distance is the median depth in the middle half of the box in each direction. Boxes need real depth on at least half of that area. Errors are in metres with 95% intervals over 2 s blocks; bins are by real distance.

{table(["Method", "Real distance (m)", "Boxes", "2 s blocks", "Mean absolute error", "Mean error"], ppl_rows)}

Bins with few blocks say little: the 3.5+ m bin has {both.loc[('depth_model', '3.5+')].people:.0f} box. Detections are not checked by hand. `person_by_bin.csv` also has each sequence on its own.

![Person distance error]({a.out.name}/person_error_by_bin.png)

## Part B: trajectories

cuVSLAM odometry (no loop closure, no masking of people), all frames, same settings in each mode. Predicted depth is uint16 millimetres with `depth_scale_factor` 1000; real depth uses 5000. Each mode was run {runs} times, each in a new process, because cuVSLAM can give different results on identical input, and repeats inside one process can be copies of each other. The table gives the median (lowest to highest); every run is in `trajectory_scores.csv`. APE is the RMSE in metres from `evo_ape -a` (metric) and `evo_ape -as` (shape). `s` is the factor that maps the estimate onto ground truth, so below 1 means the estimate is too large. Drift compares the first-to-last camera motion with ground truth.

{table(["Sequence", "Mode", "APE metric", "APE shape", "Scale s", "Drift (m)", "Drift after scale s (m)", f"Runs with metric APE above {limit:g} m", "Solver warnings"], trj_rows)}

Mono has no metric scale, so its metric columns are left out here; the values are in `trajectory_scores.csv`. The most frames cuVSLAM reported as lost in any run was {int(T.lost_max.max())}, including the runs that went badly wrong, so its own status does not tell you when a trajectory is bad.

![Trajectories]({a.out.name}/trajectories.png)

The plots show the run in the middle of the {runs} by APE (metric for RGBD, shape for mono), marked `shown_in_figure` in `trajectory_scores.csv`. The same run is saved in `trajectories/` in TUM format.

## Limits

- Three short sequences from two depth cameras in two places. They do not stand for other cameras or places.
- The depth camera is the reference and has its own error, which grows with distance.
- The xyz sequences end close to where they start, so start-to-end drift can look small when the path is wrong. Read it together with APE.

## Sources and licences

- TUM RGB-D: J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers, "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012. The data is not included here; `download_tum.sh` gets it from the official site. Licence: CC BY 4.0. `depth_examples.png` shows frames from it.
- Depth model: `{DEPTH_MODEL}`, revision `{DEPTH_REVISION[:12]}`.
- YOLOv8n from Ultralytics (AGPL-3.0). cuVSLAM from NVIDIA (NVIDIA Community License). evo (GPL-3.0).
"""
    (a.out.resolve().parent / "README_bench.md").write_text(text, encoding="utf-8")
    print("wrote README_bench.md")


if __name__ == "__main__":
    main()
