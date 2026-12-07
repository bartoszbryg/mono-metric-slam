# Benchmark: monocular metric depth and cuVSLAM on TUM RGB-D

## Summary

On an NVIDIA L40S, Depth Anything V2 Metric Indoor Small, used as it comes with no scaling, puts surfaces too far away on all three sequences: the median predicted/real ratio is 1.30 to 1.35 and AbsRel is 0.34 to 0.40. For people in the two fr3 sequences the mean absolute distance error is 0.74 m over 326 boxes, nearly all of it overestimation (mean error +0.74 m); the 1.70 m box-height rule gives 1.10 m on the same boxes, but 75% of those boxes are cut by the image edge and many people are seated, which the rule cannot handle. cuVSLAM was run 11 times per sequence and mode because it can give different results on identical input. Median metric APE (lowest to highest run): with real depth 0.03 (0.03 to 0.03) m on fr1_xyz, 0.03 (0.03 to 0.05) m on fr3_sitting_xyz and 0.33 (0.28 to 2.35) m on fr3_walking_xyz; with predicted depth 0.08 (0.08 to 0.08) m, 0.22 (0.17 to 13.15) m and 0.26 (0.15 to 16.13) m. Runs that ended above 0.5 m APE: 0 of 11, 0 of 11, 2 of 11 with real depth and 0 of 11, 3 of 11, 5 of 11 with predicted depth (fr1, sitting, walking).

## Hardware and software

GPU NVIDIA L40S (46068 MiB), driver 565.57.01, CUDA 12.7 as reported by nvidia-smi. Another program was using the GPU at the same time, so no speed is reported. Python 3.10.12, torch 2.14.1+cu126, transformers 5.20.2, ultralytics 8.4.230, cuVSLAM 17.0.1+cu12, evo 1.38.0. Source: `environment.csv`. This and every other result file named below is in `results/`.

## Reproduce

On x86_64 Linux with an NVIDIA GPU, from the `bench` folder. Everything goes into `$BENCH_ROOT` (default `~/mono-bench`).

```bash
bash setup_remote.sh
bash download_tum.sh
source env.sh
python -m pytest -q
python run_depth.py --data "$BENCH_ROOT/data" --yolo "$BENCH_ROOT/weights/yolov8n.pt"
python run_vslam.py --data "$BENCH_ROOT/data" --repeat 11
python make_figures.py --data "$BENCH_ROOT/data"
python make_readme.py --data "$BENCH_ROOT/data"
```

`--device cpu` runs the depth part without a GPU, in fp32. cuVSLAM needs the GPU.

## Data

| Sequence | RGB-depth pairs | with ground truth | Length (s) | Frames scored in Part A |
|---|---|---|---|---|
| fr1_xyz | 792 | 790 | 26.6 | 80 |
| fr3_walking_xyz | 827 | 826 | 28.8 | 83 |
| fr3_sitting_xyz | 1219 | 1216 | 42.6 | 122 |

RGB, depth and ground truth are paired by nearest timestamp within 0.02 s, each stamp used once. Depth is raw / 5000 m. Intrinsics are the ones published per camera (`sequences.csv`). Part A uses the images as published. Part B undistorts fr1 (RGB and depth) because cuVSLAM's RGBD mode needs rectified images; fr3 is already undistorted.

## Part A: depth

Every 10th frame, pixels where the depth camera has a reading, no scaling. Each value is the mean over frames (median for the ratio), with a 95% bootstrap interval over 2 s blocks.

| Sequence | Frames | Valid pixels | AbsRel | RMSE (m) | delta < 1.25 | Median predicted/real |
|---|---|---|---|---|---|---|
| fr1_xyz | 80 | 76% | 0.34 (0.32 to 0.37) | 0.42 (0.41 to 0.44) | 0.28 (0.22 to 0.34) | 1.34 (1.30 to 1.38) |
| fr3_walking_xyz | 83 | 60% | 0.40 (0.35 to 0.45) | 1.46 (1.28 to 1.64) | 0.42 (0.34 to 0.49) | 1.30 (1.24 to 1.37) |
| fr3_sitting_xyz | 122 | 63% | 0.37 (0.34 to 0.41) | 1.21 (1.11 to 1.32) | 0.35 (0.28 to 0.43) | 1.35 (1.27 to 1.40) |

fp16 against fp32 on 15 frames: AbsRel, RMSE and the ratio differ by at most 0.44% per frame. Single pixels at object edges differ by up to 0.24 m (`fp16_vs_fp32.csv`).

![Depth examples](results/depth_examples.png)

The middle scored frame of each sequence, not picked by result. The error colours saturate at the 95th percentile of each row.

### People

YOLOv8n person boxes (confidence 0.5 or more) on both fr3 sequences. Distance is the median depth in the middle half of the box in each direction. Boxes need real depth on at least half of that area. Errors are in metres with 95% intervals over 2 s blocks; bins are by real distance.

| Method | Real distance (m) | Boxes | 2 s blocks | Mean absolute error | Mean error |
|---|---|---|---|---|---|
| Depth model | 0.5-1.5 | 32 | 12 | 0.50 (0.35 to 0.65) | 0.48 (0.32 to 0.64) |
| Depth model | 1.5-2.5 | 275 | 35 | 0.74 (0.68 to 0.80) | 0.74 (0.68 to 0.80) |
| Depth model | 2.5-3.5 | 18 | 10 | 0.77 (0.64 to 0.92) | 0.77 (0.64 to 0.92) |
| Depth model | 3.5+ | 1 | 1 | 7.94 | 7.94 |
| Depth model | all | 326 | 36 | 0.74 (0.67 to 0.81) | 0.74 (0.67 to 0.81) |
| Box height, all boxes | 0.5-1.5 | 32 | 12 | 0.82 (0.69 to 0.97) | 0.82 (0.69 to 0.97) |
| Box height, all boxes | 1.5-2.5 | 275 | 35 | 1.03 (0.84 to 1.27) | 1.03 (0.84 to 1.27) |
| Box height, all boxes | 2.5-3.5 | 18 | 10 | 1.59 (0.63 to 2.46) | 1.39 (0.22 to 2.38) |
| Box height, all boxes | 3.5+ | 1 | 1 | 21.29 | 21.29 |
| Box height, all boxes | all | 326 | 36 | 1.10 (0.88 to 1.38) | 1.09 (0.86 to 1.36) |
| Box height, box not cut by the image edge | 0.5-1.5 | 5 | 4 | 0.84 (0.64 to 0.98) | 0.84 (0.64 to 0.98) |
| Box height, box not cut by the image edge | 1.5-2.5 | 75 | 20 | 0.75 (0.63 to 0.84) | 0.74 (0.63 to 0.84) |
| Box height, box not cut by the image edge | 2.5-3.5 | 1 | 1 | 0.88 | 0.88 |
| Box height, box not cut by the image edge | 3.5+ | 1 | 1 | 21.29 | 21.29 |
| Box height, box not cut by the image edge | all | 82 | 22 | 1.00 (0.69 to 1.63) | 1.00 (0.69 to 1.63) |

Bins with few blocks say little: the 3.5+ m bin has 1 box. Detections are not checked by hand. `person_by_bin.csv` also has each sequence on its own.

![Person distance error](results/person_error_by_bin.png)

## Part B: trajectories

cuVSLAM odometry (no loop closure, no masking of people), all frames, same settings in each mode. Predicted depth is uint16 millimetres with `depth_scale_factor` 1000; real depth uses 5000. Each mode was run 11 times, each in a new process, because cuVSLAM can give different results on identical input, and repeats inside one process can be copies of each other. The table gives the median (lowest to highest); every run is in `trajectory_scores.csv`. APE is the RMSE in metres from `evo_ape -a` (metric) and `evo_ape -as` (shape). `s` is the factor that maps the estimate onto ground truth, so below 1 means the estimate is too large. Drift compares the first-to-last camera motion with ground truth.

| Sequence | Mode | APE metric | APE shape | Scale s | Drift (m) | Drift after scale s (m) | Runs with metric APE above 0.5 m | Solver warnings |
|---|---|---|---|---|---|---|---|---|
| fr1_xyz | RGBD, real depth | 0.030 (0.030 to 0.030) | 0.029 (0.029 to 0.029) | 0.979 (0.979 to 0.979) | 0.083 (0.083 to 0.083) | 0.078 (0.078 to 0.078) | 0 of 11 | 0 (0 to 0) |
| fr1_xyz | RGBD, predicted depth | 0.076 (0.076 to 0.076) | 0.037 (0.037 to 0.037) | 0.732 (0.732 to 0.732) | 0.054 (0.054 to 0.054) | 0.041 (0.041 to 0.041) | 0 of 11 | 0 (0 to 0) |
| fr1_xyz | Mono | n/a | 0.087 (0.051 to 0.182) | 0.240 (0.026 to 0.264) | n/a | 0.116 (0.085 to 0.306) | n/a | 0 (0 to 1) |
| fr3_walking_xyz | RGBD, real depth | 0.328 (0.281 to 2.347) | 0.218 (0.202 to 0.299) | 0.461 (0.018 to 0.535) | 0.688 (0.241 to 6.367) | 0.239 (0.083 to 0.452) | 2 of 11 | 0 (0 to 0) |
| fr3_walking_xyz | RGBD, predicted depth | 0.262 (0.154 to 16.132) | 0.142 (0.083 to 0.286) | 0.547 (0.006 to 0.691) | 0.545 (0.111 to 32.391) | 0.232 (0.124 to 0.538) | 5 of 11 | 0 (0 to 0) |
| fr3_walking_xyz | Mono | n/a | 0.275 (0.262 to 0.279) | 0.053 (0.026 to 0.196) | n/a | 0.458 (0.394 to 0.562) | n/a | 1 (0 to 5) |
| fr3_sitting_xyz | RGBD, real depth | 0.033 (0.033 to 0.052) | 0.033 (0.033 to 0.052) | 1.006 (1.006 to 1.018) | 0.082 (0.082 to 0.129) | 0.082 (0.082 to 0.132) | 0 of 11 | 0 (0 to 0) |
| fr3_sitting_xyz | RGBD, predicted depth | 0.221 (0.173 to 13.146) | 0.067 (0.049 to 0.302) | 0.596 (0.010 to 0.655) | 0.340 (0.180 to 26.883) | 0.175 (0.105 to 0.611) | 3 of 11 | 0 (0 to 0) |
| fr3_sitting_xyz | Mono | n/a | 0.236 (0.134 to 0.269) | 0.148 (0.096 to 0.276) | n/a | 0.395 (0.300 to 0.728) | n/a | 0 (0 to 3) |

Mono has no metric scale, so its metric columns are left out here; the values are in `trajectory_scores.csv`. The most frames cuVSLAM reported as lost in any run was 0, including the runs that went badly wrong, so its own status does not tell you when a trajectory is bad.

![Trajectories](results/trajectories.png)

The plots show the run in the middle of the 11 by APE (metric for RGBD, shape for mono), marked `shown_in_figure` in `trajectory_scores.csv`. The same run is saved in `trajectories/` in TUM format.

## Limits

- Three short sequences from two depth cameras in two places. They do not stand for other cameras or places.
- The depth camera is the reference and has its own error, which grows with distance.
- The xyz sequences end close to where they start, so start-to-end drift can look small when the path is wrong. Read it together with APE.

## Sources and licences

- TUM RGB-D: J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers, "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012. The data is not included here; `download_tum.sh` gets it from the official site. Licence: CC BY 4.0. `depth_examples.png` shows frames from it.
- Depth model: `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`, revision `8078d68a9c75`.
- YOLOv8n from Ultralytics (AGPL-3.0). cuVSLAM from NVIDIA (NVIDIA Community License). evo (GPL-3.0).
