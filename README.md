# mono-metric-slam

Estimates depth in metres and the distance to each person from one ordinary camera, and shows both live on a web page, with an
experimental top-down map. A benchmark on the public TUM RGB-D dataset measures how accurate the depth is and how well NVIDIA
cuVSLAM tracks the camera with it.

![Camera paths from cuVSLAM against ground truth on three TUM RGB-D sequences](bench/results/trajectories.png)

*Camera paths on three TUM RGB-D sequences. Black is ground truth. Each coloured line is the middle one of 11 runs by error. Top:
metric, no scaling. Bottom: after correcting the scale, which is the only fair view of the mono mode.*

![Live demo on a TUM RGB-D recording: camera image with the distance to a person, and the predicted depth in metres](docs/live_demo.png)

Live demo on a TUM RGB-D recording (CC BY 4.0), not calibrated, 12.9 fps on an NVIDIA GeForce GTX 1650.

## Results

Sequences are in the order fr1_xyz / fr3_sitting_xyz / fr3_walking_xyz. In the first two, the scene is still or people are
seated; in the third, people walk through it.

| What | Result | Hardware |
|---|---|---|
| Depth error without calibration (mean absolute relative error) | 34% / 37% / 40% | NVIDIA L40S |
| Predicted / real depth, median (1.00 is correct) | 1.34 / 1.35 / 1.30 | NVIDIA L40S |
| Distance to people without calibration, mean absolute error | 0.74 m over 326 detections (both fr3 sequences) | NVIDIA L40S |
| cuVSLAM position error with real depth, median of 11 runs | 0.030 / 0.033 / 0.328 m | NVIDIA L40S |
| cuVSLAM position error with predicted depth, median of 11 runs | 0.076 / 0.221 / 0.262 m | NVIDIA L40S |
| Runs with more than 0.5 m position error, real depth | 0 / 0 / 2 of 11 | NVIDIA L40S |
| Runs with more than 0.5 m position error, predicted depth | 0 / 3 / 5 of 11 | NVIDIA L40S |
| Depth error in the live demo on fr3_walking_xyz, before / after one fixed scale | 62% / 19% | NVIDIA GeForce GTX 1650, 4 GB |
| Live demo speed, live camera | 11.3-13.4 fps | NVIDIA GeForce GTX 1650, 4 GB |

Position error is the RMSE after aligning the path to ground truth without changing its scale (`evo_ape -a`). The live demo uses a
smaller depth input than the benchmark (392 instead of 518 pixels) to run faster, which makes its uncalibrated error larger.

Sources: the L40S rows come from `depth_summary.csv`, `person_by_bin.csv` and `trajectory_summary.csv` in
[bench/results](bench/results), the GTX 1650 rows from [live/README_live.md](live/README_live.md).

## Run the live demo

Needs Linux with an NVIDIA GPU and a camera.

```bash
cd live
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./start_demo.sh
```

The page opens at http://localhost:8250. Calibrate before trusting any distance; the page has a button for it.
[live/README_live.md](live/README_live.md) explains calibration, other video sources, recording and the experimental map.

## Run the benchmark

Needs x86_64 Linux with an NVIDIA GPU. The scripts install everything, including the dataset, into `~/mono-bench`; set `BENCH_ROOT`
to change that.

```bash
cd bench
bash setup_remote.sh
bash download_tum.sh
source env.sh
python run_depth.py --data "$BENCH_ROOT/data" --yolo "$BENCH_ROOT/weights/yolov8n.pt"
python run_vslam.py --data "$BENCH_ROOT/data" --repeat 11
python make_figures.py --data "$BENCH_ROOT/data"
python make_readme.py --data "$BENCH_ROOT/data"
```

This overwrites the files in `bench/results` and `bench/README_bench.md`. [bench/README_bench.md](bench/README_bench.md) has the
method and all results.

## Repo layout

```
live/                  live demo
  start_demo.sh          starts the viewer and the camera sender
  requirements.txt       Python packages for the live demo
  camera_sender.py       reads the camera, video, image folder or stream and sends frames
  live_depth_viewer.py   depth, people and the web page
  live_map.py            the same plus the experimental cuVSLAM map
  depth_calibration.py   distance calibration
  calibrate_camera.py    camera intrinsics from checkerboard photos
  recorder.py            saves sessions, only outside the repo
  tests/
bench/                 benchmark on TUM RGB-D
  setup_remote.sh, download_tum.sh, env.sh
  run_depth.py           Part A: depth and distance to people
  run_vslam.py           Part B: cuVSLAM with real depth, predicted depth and no depth
  make_figures.py, make_readme.py
  results/               CSV files, figures and the trajectories shown in them
  tests/
```

## Limitations

- **Distances are too long before calibration.** The depth model puts surfaces about 30-35% too far away in the benchmark.
- **Calibration helps but does not fix it.** With one fixed scale, about 19% error remains on TUM `fr3_walking_xyz`. The scale was
  fitted on the same frames it was scored on, so expect somewhat worse elsewhere.
- **Poor at close range.** Before calibration, a person at about 0.7 m read 2.3 m on one camera.
- **Poor with people moving through the scene.** On `fr3_walking_xyz` the camera path is wrong by about 0.3 m even with real depth,
  while the camera itself stays within about 1 m.
- **cuVSLAM varies between runs on the same input, and can jump by several metres while it still reports that it is tracking.** Its
  status does not tell you when a path is wrong.
- Distances to people in the live demo were not checked against a tape measure, and the map was not tested while walking through
  rooms.

## Background and credits

Inspired by slam_pjt by Min Gyeom Kim (kmg3821) and Sang-Hyun Kim (whitw), https://github.com/kmg3821/slam_pjt, which streams
Raspberry Pi camera frames to a remote computer running monocular ORB-SLAM3. This repo reuses the idea of remote single-camera SLAM;
no code from it is included.

- **ORB-SLAM3** (background, not used here): C. Campos, R. Elvira, J. J. Gómez Rodríguez, J. M. M. Montiel, J. D. Tardós,
  "ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM", IEEE Transactions on Robotics 37(6),
  2021. [arXiv:2007.11898](https://arxiv.org/abs/2007.11898)
- **cuVSLAM**: A. Korovko, D. Slepichev, A. Efitorov, A. Dzhumamuratova, V. Kuznetsov, H. Rabeti, J. Biswas, S. Pouya, "cuVSLAM: CUDA
  accelerated visual odometry and mapping", 2025. [arXiv:2506.04359](https://arxiv.org/abs/2506.04359),
  [code](https://github.com/nvidia-isaac/cuVSLAM)
- **Depth Anything V2**: L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, H. Zhao, "Depth Anything V2", NeurIPS 2024.
  [arXiv:2406.09414](https://arxiv.org/abs/2406.09414)
- **TUM RGB-D**: J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers, "A Benchmark for the Evaluation of RGB-D SLAM Systems",
  IROS 2012. [Dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
- **evo**: M. Grupp, "evo: Python package for the evaluation of odometry and SLAM", 2017. [Code](https://github.com/MichaelGrupp/evo)
- **YOLOv8**: G. Jocher, A. Chaurasia, J. Qiu, "Ultralytics YOLOv8", 2023. [Code](https://github.com/ultralytics/ultralytics)

## Licence and third-party terms

The code in this repo is under the GNU Affero General Public License v3.0, see [LICENSE](LICENSE). It uses Ultralytics YOLOv8, which
is AGPL-3.0. The parts below are not included and have their own terms:

- **cuVSLAM** is under the NVIDIA Community License, which allows use only on NVIDIA hardware. `bench/setup_remote.sh` downloads it.
- **Model weights** are downloaded on first use. YOLOv8n is AGPL-3.0. The Depth Anything V2 project releases its Small model under
  Apache-2.0; the page of the metric indoor version used here names no licence.
- **evo** is GPL-3.0.
- **TUM RGB-D data** is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `bench/download_tum.sh` downloads it.

The figures in `bench/results` are made from TUM RGB-D data by Sturm et al. (cited above), CC BY 4.0. `depth_examples.png` shows
camera frames and depth images from it, resized and coloured, next to the predictions. `trajectories.png` shows its ground-truth
paths.
