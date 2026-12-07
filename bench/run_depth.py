"""Part A: predicted metric depth and person distance against the TUM depth camera."""

import numpy as np
import pandas as pd

import metrics as m
from common import parser, record_environment, save_csv
from models import DepthModel, PersonDetector
from tumdata import DEPTH_FACTOR, SEQUENCES, load_frames, read_depth_raw, read_rgb

DEPTH_COLS = ["absrel", "rmse_m", "delta125", "scale_ratio"]


def person_rows(key, frame, idx, rgb, pred, real, detector):
    seq = SEQUENCES[key]
    rows = []
    for box, conf in zip(*detector(rgb)):
        inner = m.shrink_box(box)
        z = m.box_median(real, inner)
        rows.append(dict(
            sequence=key, frame=idx, timestamp=frame.t, conf=conf,
            x1=box[0], y1=box[1], x2=box[2], y2=box[3], touches_border=m.touches_border(box),
            real_m=z if z is not None else np.nan,
            depth_model_m=m.box_median(pred, inner) or np.nan,
            pinhole_m=m.pinhole_distance(box, seq.fy)))
    return rows


def summarise_depth(df):
    rows = []
    for key, g in df.groupby("sequence", sort=False):
        blocks = m.block_ids(g.timestamp)
        row = dict(sequence=key, frames=len(g), blocks=len(np.unique(blocks)), valid_fraction=g.valid_fraction.mean())
        for c in DEPTH_COLS:
            stat = np.median if c == "scale_ratio" else np.mean
            row[c] = stat(g[c])
            row[c + "_lo"], row[c + "_hi"] = m.block_bootstrap(g[c], blocks, stat)
        rows.append(row)
    return rows


def summarise_people(df):
    """Error by real distance. Blocks of the two sequences are kept apart when pooled."""
    df = df.dropna(subset=["real_m", "depth_model_m"]).copy()
    df["block"] = df.groupby("sequence").timestamp.transform(m.block_ids)
    df["block"] = df.sequence + "/" + df.block.astype(str)
    sets = {"fr3_both": df, **{k: g for k, g in df.groupby("sequence", sort=False)}}
    methods = {
        "depth_model": ("depth_model_m", lambda d: d),
        "pinhole_1.70m": ("pinhole_m", lambda d: d),
        "pinhole_1.70m_box_inside_image": ("pinhole_m", lambda d: d[~d.touches_border]),
    }
    rows = []
    for name, full in sets.items():
        for method, (col, pick) in methods.items():
            for lo, hi in m.BINS + [(0.5, np.inf)]:
                g = pick(full[(full.real_m >= lo) & (full.real_m < hi)])
                is_all = (lo, hi) == (0.5, np.inf)
                row = dict(sequences=name, method=method, bin_m="all" if is_all else m.bin_label(lo, hi),
                           people=len(g), blocks=g.block.nunique())
                if len(g):
                    err = (g[col] - g.real_m).to_numpy()
                    for label, v in dict(mae_m=np.abs(err), bias_m=err, absrel=np.abs(err) / g.real_m.to_numpy()).items():
                        row[label] = v.mean()
                        row[label + "_lo"], row[label + "_hi"] = m.block_bootstrap(v, g.block)
                rows.append(row)
    return rows


def main():
    p = parser(__doc__)
    p.add_argument("--step", type=int, default=10)
    p.add_argument("--yolo", default="yolov8n.pt")
    p.add_argument("--precision-frames", type=int, default=5, help="frames per sequence for the fp16/fp32 check")
    a = p.parse_args()
    record_environment(a.out, a.device)
    a.work.mkdir(parents=True, exist_ok=True)
    model = DepthModel(a.device, half=not a.fp32)
    detector = PersonDetector(a.device, a.yolo)

    counts, depth_rows, people = [], [], []
    for key, seq in SEQUENCES.items():
        frames = load_frames(a.data, key)
        sampled = list(range(0, len(frames), a.step))
        counts.append(dict(sequence=key, rgb_depth_pairs=len(frames), pairs_with_ground_truth=sum(f.gt is not None for f in frames),
                           duration_s=frames[-1].t - frames[0].t, sampled_frames=len(sampled), fx=seq.fx, fy=seq.fy,
                           cx=seq.cx, cy=seq.cy, depth_factor=DEPTH_FACTOR))
        shown = sampled[len(sampled) // 2]  # figure frame: the middle one, not picked by result
        for i in sampled:
            f = frames[i]
            rgb, real = read_rgb(f), read_depth_raw(f) / DEPTH_FACTOR
            pred = model(rgb)
            depth_rows.append(dict(sequence=key, frame=i, timestamp=f.t, **m.depth_metrics(pred, real)))
            if seq.people:
                people += person_rows(key, f, i, rgb, pred, real, detector)
            if i == shown:
                np.savez_compressed(a.work / f"figure_{key}.npz", rgb=rgb, real=real, pred=pred, frame=i)
        print(key, "done", flush=True)

    save_csv(counts, a.out / "sequences.csv")
    df = save_csv(depth_rows, a.out / "depth_frames.csv")
    save_csv(summarise_depth(df), a.out / "depth_summary.csv")
    ppl = save_csv(people, a.out / "person_detections.csv")
    save_csv(summarise_people(ppl), a.out / "person_by_bin.csv")

    if model.dtype.is_floating_point and str(model.dtype) == "torch.float16":
        ref = DepthModel(a.device, half=False)
        rows = []
        for key in SEQUENCES:
            frames = load_frames(a.data, key)
            for i in np.linspace(0, len(frames) - 1, a.precision_frames).astype(int):
                rgb, real = read_rgb(frames[i]), read_depth_raw(frames[i]) / DEPTH_FACTOR
                h, f = model(rgb), ref(rgb)
                mh, mf = m.depth_metrics(h, real), m.depth_metrics(f, real)
                rows.append(dict(sequence=key, frame=i, max_abs_diff_m=np.abs(h - f).max(), mean_abs_diff_m=np.abs(h - f).mean(),
                                 **{f"{c}_fp16": mh[c] for c in DEPTH_COLS}, **{f"{c}_fp32": mf[c] for c in DEPTH_COLS}))
        save_csv(rows, a.out / "fp16_vs_fp32.csv")


if __name__ == "__main__":
    main()
