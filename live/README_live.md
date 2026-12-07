# Live depth from one camera

A normal camera goes in; a web page shows the picture, an estimated depth image in metres and the distance to each person.
`live_map.py` adds an **experimental** top-down map.

Windows captures the frames (`camera_sender.py`) because WSL cannot see the camera. WSL runs the models
(`live_depth_viewer.py`) and serves the page at http://localhost:8250.

- Depth: `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`, fp32
- People: YOLOv8n

## Start

Double-click `start_demo.bat`, or from this folder:

```
start_demo.bat                        depth viewer, camera 0
start_demo.bat depth --source 1       everything after the mode goes to camera_sender.py
start_demo.bat map                    with the experimental map
```

Extra viewer flags go in a variable: `set VIEWER_ARGS=--record`, then start the `.bat` from the same window.

It expects the environments in `..\..\envs`, which is an `envs` folder next to the repo, and the WSL distribution
`Ubuntu-22.04`. Set `ENVS` or `DISTRO` first if yours differ. The environments are not included. These versions were used:

| Environment | Where | Content |
|---|---|---|
| `win_cam` | Windows | Python 3.12, opencv-python 5.1.0.95, numpy 2.5.5 |
| `mono_eval_depth` | WSL | Python 3.10, torch 2.7.1+cu126, transformers 5.20.2, ultralytics 8.4.230, opencv-python-headless 5.1.0.95, numpy 2.2.6. For the map also PyYAML 6.0.4 and cuVSLAM 17.0.1+cu12 |
| `mono_eval/env.sh` | WSL, map only | A script that adds the `lib` folders of the CUDA pip packages (`nvidia/cublas`, `cusolver`, `cusparse`, `nvjitlink`) to `LD_LIBRARY_PATH` |

To start the two sides by hand, open this folder twice.

WSL:

```
../../envs/mono_eval_depth/bin/python live_depth_viewer.py
```

Windows:

```
..\..\envs\win_cam\Scripts\python.exe camera_sender.py
```

The first start after a reboot can take about two minutes. Stop with Ctrl+C, the sender first and then the viewer.

## What the page shows

| Panel | Content |
|---|---|
| Left | Camera picture, a box and distance for each person, then fps and calibration state |
| Middle | Depth image: dark is near, yellow is far (6 m or more by default) |
| Colour bar | Metres for each colour |
| Right, `live_map.py` only | Top-down map in metres: yellow = camera path, white arrow = camera, red = people (older positions fade) |

A person's distance is the median depth in the middle of their box. `http://localhost:8250/status` gives fps and the time of
each step as JSON.

## Calibrate the distances

**Do this before trusting any number.** Uncalibrated, the model can be wrong by a factor of two or more: a person at about
0.7 m read 2.3 m on one camera.

1. Start the demo. Only one person should be in view.
2. Measure and mark two distances from the camera, for example 1 m and 3 m.
3. Enter them under the picture and press **Calibrate with both distances**.
4. You have 5 seconds to reach the first mark. Stand still until the picture tells you to move to the second one.

**Calibrate with the first only** is the quicker one-point version. The same without the page:

```
http://localhost:8250/calibrate?m=2.0&delay=5
http://localhost:8250/calibrate?m=1.0&m2=3.0&delay=5
```

One point corrects the scale; two points correct scale and offset. Check the result at a third distance. If it is wrong,
calibrate again. A run is rejected if the person moves, if the two distances are less than 0.5 m apart, or if the fit is
implausible.

Results go to `camera_scale.json`, which git ignores; `camera_scale.example.json` shows the format. Values are stored per
source, frame size and `--size`, because each of them changes the model's scale. If camera indexes change when you replug,
start the sender with `--name desk_camera` to keep a fixed name. Use the same name to apply a camera's calibration to its
recordings.

## Camera intrinsics (needed for the map)

1. Print a checkerboard with 9x6 **inner** corners (10x7 squares), glue it to something flat and measure one square in mm.
2. Stop the demo, because only one program can use the camera. Then:

   ```
   ..\..\envs\win_cam\Scripts\python.exe camera_sender.py --photos
   ```

3. Press Space for each photo and Q to finish. Take about 20: the whole board visible every time, at different distances, in
   every corner of the picture, and tilted up to about 45 degrees left, right, up and down. Hold still to avoid blur.
4. Compute, here for 25 mm squares:

   ```
   ..\..\envs\win_cam\Scripts\python.exe calibrate_camera.py 25
   ```

It prints the reprojection error and writes `camera.yaml`. Below 0.5 px is good; above 1 px, delete the photos it marks or
retake them. Photos go to `data/calibration_photos` next to the repo; folders inside the repo are refused. Use the same `--width` and `--height` for the photos and
the demo.

## Flags

`camera_sender.py`

| Flag | Meaning |
|---|---|
| `--source` | Camera index (default 0), video file, image folder, or RTSP/HTTP URL |
| `--list` | Print the camera indexes that work |
| `--width`, `--height`, `--fps` | Size and rate. Cameras default to 640x480. For recordings, `--fps` sets the playback speed |
| `--loop` | Repeat a recording |
| `--name` | Fixed calibration name for this source |
| `--photos [FOLDER]` | Take calibration photos instead of sending |
| `--host`, `--port` | Where the viewer listens (default 127.0.0.1, 8251) |

`live_depth_viewer.py`; `live_map.py` accepts these too

| Flag | Meaning |
|---|---|
| `--size` | Depth model input, short side (default 392). Smaller is faster; each size needs its own calibration |
| `--people-every N` | Look for people on every Nth frame (default 2) |
| `--record [FOLDER]` | Save the session |
| `--max-depth` | Top of the colour range (default 6 m) |
| `--port`, `--frame-port` | Web page (8250) and incoming frames (8251) |
| `--scale-file`, `--yolo` | Other calibration file or person detector weights |
| `--fp16` | Half precision. Gives NaN on GTX 16xx cards |

`live_map.py` only

| Flag | Meaning |
|---|---|
| `--camera-yaml` | Intrinsics file (default `camera.yaml`) |
| `--hfov DEG` | No `camera.yaml` yet: guess from the horizontal field of view, for example 70. Rough |
| `--ignore-people` | Do not track image points on people |

## Recording

`--record` writes to `data/my_walks/<date-time>/` next to the repo, and refuses folders inside it because recordings can show
people.

| Folder | Content |
|---|---|
| `rgb/` | Frames as received, JPEG |
| `depth/` | Depth after calibration, 16-bit PNG in millimetres, 0 = no value |
| `json/` | Capture time, source, scale and offset, people with boxes and distances, and the camera pose with `live_map.py` |

Only processed frames are saved, about 250 MB per minute at 12 fps. Recording stops when the drive has less than 2 GB free.

## Measured speed

NVIDIA GeForce GTX 1650, 4 GB, driver 561.09, PyTorch 2.7.1 with CUDA 12.6, WSL2 Ubuntu 22.04, fp32, 640x480 input, no power
saving. Ranges leave out the first reading after start.

| Version | Recording | Live camera |
|---|---|---|
| First version: depth input 518, people on every frame | 6.7-7.4 fps | 7.2 fps (one 5 s reading) |
| Now: depth input 392, people on every 2nd frame | 12.3-13.1 fps | 11.3-13.4 fps |
| `live_map.py` while recording | 7.9-10.3 fps | not measured |

Average time per frame now, on the recording: decode 1 ms, depth 65-68 ms, people 6-9 ms, drawing 2 ms, JPEG encoding 2 ms.
Frames that arrive while the models are busy are dropped, so the picture does not fall behind.

**Power-saving modes lower the GPU speed.** With reduced GPU power the first version dropped to about 2 fps on the same GPU. The
current version was not measured that way.

## Accuracy

Tested on 67 frames of the TUM RGB-D sequence `freiburg3_walking_xyz`, against its Kinect depth from 0.4 to 6 m:

| Depth input | Depth time | Error, no calibration | Error, one fixed scale |
|---|---|---|---|
| 518 | 123 ms | 41% | 19.5% |
| **392 (default)** | 70 ms | 62% | 19.2% |
| 308 | 41 ms | 87% | 20.7% |
| 252 | 31 ms | 114% | 23.7% |

- The smaller default costs no accuracy here once calibrated, but it makes calibration more important.
- About 19% average error remains: roughly 40 cm at 2 m. The scale also drifts from frame to frame (12% spread at 392).
- The scale was fitted on the same frames it was scored on, so expect somewhat worse elsewhere.
- Distances to people were not checked against a tape measure.

## Experimental: the map

`live_map.py` feeds the predicted depth and `camera.yaml` into cuVSLAM 17.0.1 in RGBD mode. Started by hand, it needs the
cuVSLAM environment first:

```
source ../../envs/mono_eval/env.sh
../../envs/mono_eval_depth/bin/python live_map.py
```

**It runs, but do not rely on the path.** Tested on `freiburg3_walking_xyz` at 10 fps with the dataset's own intrinsics and a
scale fitted to its Kinect depth:

- **Jumps while "tracking".** cuVSLAM sometimes moved the camera by several metres between two frames (up to 16 m) without
  reporting a loss. It happened with real Kinect depth too, so predicted depth is not the only cause.
- **Plausibility guard.** Steps faster than 2.5 m/s or 300 degrees/s are dropped and the path continues from the last good
  position. Real movement during a dropped step is missing from the map.
- **Scores vary between runs.** Position error (RMSE after alignment) with the guard, median of 5 repeats, in two sessions. The
  GPU was shared with another program during part of session 1.

| Setting | Session 1 | Session 2 | Guard triggered, 10 runs |
|---|---|---|---|
| **Odometry, synchronous refinement (default)** | 11.8 cm | 18.7 cm | 0 times |
| Odometry, asynchronous | 15.8 cm | 13.2 cm | 16 times |
| SLAM pose, asynchronous | 12.9 cm | 11.0 cm | 27 times |
| Default with people ignored | 18.1 cm | 14.0 cm | 13 times |
| Odometry, asynchronous, people ignored | 15.4 cm | 12.8 cm | 37 times |
| SLAM pose, asynchronous, people ignored | 16.2 cm | 15.2 cm | 50 times |

- For comparison, assuming the camera never moved gives 30 cm: it stays within about 1 m in this recording. The path came out
  about 30% too long (8.4-9.8 m against 6.5 m).
- No setting was clearly more accurate. The default is the one that never triggered the guard.
- Not tested: walking through rooms, a real `camera.yaml`, loop closure. `live_map.py` was run by hand; `start_demo.bat map`
  opened the page, but no frames arrived because port 8251 was stuck (see Problems), and it was not retried.

The map assumes the camera starts level. Zero is where it started.

## Problems

| Symptom | Try |
|---|---|
| `cannot open camera` | Close other programs using it; check Windows Settings > Privacy & security > Camera; run `--list` |
| Page says "waiting for camera_sender.py" | Start the sender, or check that its `--port` matches the viewer's `--frame-port` |
| Sender repeats "connected", then "timed out" | The Windows-to-WSL forwarding of that port is stuck. Use another one: viewer `--frame-port 8252`, sender `--port 8252`. With the `.bat`: `set VIEWER_ARGS=--frame-port 8252`, then `start_demo.bat depth --port 8252`. `wsl --shutdown` should also clear it, but stops everything in WSL |
| `cannot use ports` | Another viewer is running, or choose other ports |
| `cannot load cuVSLAM` | Run `source env.sh` first |

## Tests

In WSL, from this folder. They need no camera or GPU:

```
../../envs/mono_eval_depth/bin/python -m unittest discover -s tests
```
