"""Part C: figures drawn from the CSV files, saved trajectories and the stored example frames."""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from evo.core import sync
from evo.tools import file_interface
from matplotlib.colors import LinearSegmentedColormap

from common import parser
from tumdata import SEQUENCES

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
DEPTH_MAP = LinearSegmentedColormap.from_list("depth", ["#e6f0fc", "#257de0", "#0b2447"])
ERROR_MAP = LinearSegmentedColormap.from_list("error", ["#1b5fb0", "#f0f0f0", "#c8372f"])
for cmap in (DEPTH_MAP, ERROR_MAP):
    cmap.set_bad("#9a9a9a")
MODE_STYLE = {"rgbd_real": ("RGBD, real depth", BLUE), "rgbd_pred": ("RGBD, predicted depth", ORANGE), "mono": ("Mono", AQUA)}
MIN_BLOCKS = 5  # bins with fewer independent 2 s blocks are not drawn

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160})


def depth_examples(work, out):
    fig, ax = plt.subplots(3, 4, figsize=(13, 7.8), layout="constrained")
    for r, key in enumerate(SEQUENCES):
        d = np.load(work / f"figure_{key}.npz")
        real = np.where(d["real"] > 0, d["real"], np.nan)
        top = float(np.nanpercentile(np.concatenate([real.ravel(), d["pred"].ravel()]), 98))
        err = d["pred"] - real
        lim = float(np.nanpercentile(np.abs(err), 95))
        ax[r, 0].imshow(d["rgb"])
        ax[r, 1].imshow(real, cmap=DEPTH_MAP, vmin=0, vmax=top)
        im = ax[r, 2].imshow(d["pred"], cmap=DEPTH_MAP, vmin=0, vmax=top)
        er = ax[r, 3].imshow(err, cmap=ERROR_MAP, vmin=-lim, vmax=lim)
        fig.colorbar(im, ax=ax[r, 2], shrink=0.85, label="m")
        fig.colorbar(er, ax=ax[r, 3], shrink=0.85, label="m")
        ax[r, 0].set_ylabel(f"{key}\nframe {int(d['frame'])}", color=INK)
        for a in ax[r]:
            a.set_xticks([]), a.set_yticks([])
            a.spines[:].set_visible(False)
    for a, t in zip(ax[0], ["RGB", "Real depth (grey: no reading)", "Predicted depth, no scaling", "Error: predicted minus real"]):
        a.set_title(t, fontsize=11, loc="left")
    fig.savefig(out / "depth_examples.png")


def person_chart(out):
    df = pd.read_csv(out / "person_by_bin.csv")
    df = df[(df.sequences == "fr3_both") & (df.bin_m != "all")]
    methods = [("depth_model", "Depth Anything V2 (median in box)", BLUE, -0.12), ("pinhole_1.70m", "Box height, H = 1.70 m", ORANGE, 0.12)]
    bins = list(df.bin_m.unique())
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    counts = {}
    for name, label, color, dx in methods:
        g = df[df.method == name].set_index("bin_m").loc[bins]
        for i, (b, r) in enumerate(g.iterrows()):
            counts[b] = (int(r.people), int(r.blocks))
            if r.blocks < MIN_BLOCKS:
                continue
            ax.errorbar(i + dx, r.mae_m, yerr=[[r.mae_m - r.mae_m_lo], [r.mae_m_hi - r.mae_m]], color=color, fmt="o", ms=8,
                        lw=2, capsize=0, label=label if i == 0 else None)
            ax.annotate(f"{r.mae_m:.2f}", (i + dx, r.mae_m), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    for i, b in enumerate(bins):
        if counts[b][1] < MIN_BLOCKS:
            ax.text(i, 0.08, "too few\nto plot", ha="center", va="bottom", color=MUTED, fontsize=9)
    ax.set_xticks(range(len(bins)), [f"{b} m\nboxes: {counts[b][0]}\n2 s blocks: {counts[b][1]}" for b in bins])
    ax.set_xlim(-0.5, len(bins) - 0.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean absolute error (m)")
    ax.set_xlabel("Real distance from the depth camera")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Person distance error, fr3 walking + sitting (bars: 95% interval over 2 s blocks)", fontsize=11, loc="left")
    fig.savefig(out / "person_error_by_bin.png")


def trajectory_overlays(data, out):
    keys = list(SEQUENCES)
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.6), layout="constrained")
    for c, key in enumerate(keys):
        ref = file_interface.read_tum_trajectory_file(str(data / f"rgbd_dataset_{SEQUENCES[key].name}" / "groundtruth.txt"))
        for r, with_scale in enumerate([False, True]):
            a = ax[r, c]
            drawn_ref = False
            for mode, (label, color) in MODE_STYLE.items():
                path = out / "trajectories" / f"{key}_{mode}.txt"
                if not path.exists() or (mode == "mono" and not with_scale):
                    continue
                est = file_interface.read_tum_trajectory_file(str(path))
                g, e = sync.associate_trajectories(copy.deepcopy(ref), est, max_diff=0.01)
                if not drawn_ref:
                    i, j = sorted(np.argsort(np.ptp(g.positions_xyz, axis=0))[-2:])
                    a.plot(g.positions_xyz[:, i], g.positions_xyz[:, j], color=INK, lw=2, label="Ground truth")
                    a.set_xlabel(f"{'xyz'[i]} (m)"), a.set_ylabel(f"{'xyz'[j]} (m)")
                    drawn_ref = True
                e.align(g, correct_scale=with_scale)
                a.plot(e.positions_xyz[:, i], e.positions_xyz[:, j], color=color, lw=1.4, alpha=0.9, label=label)
            a.set_aspect("equal", adjustable="datalim")
            a.grid(color=GRID, lw=0.6)
            a.tick_params(length=0)
            a.set_title(f"{key}: " + ("scale corrected (evo -as)" if with_scale else "metric, no scaling (evo -a)"), fontsize=10.5, loc="left")
    handles, labels = ax[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(out / "trajectories.png")


def main():
    a = parser(__doc__).parse_args()
    depth_examples(a.work, a.out)
    person_chart(a.out)
    trajectory_overlays(a.data, a.out)


if __name__ == "__main__":
    main()
