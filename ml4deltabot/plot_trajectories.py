#!/usr/bin/env python3
"""Plot every simulated trajectory (.npz from simulated_trajectory.py).

For each trajectory: position vs time, velocity vs time, and the 3D path.
Also writes an overview grid of all 3D paths.

Usage:
    python ml4deltabot/plot_trajectories.py \
        [--input-directory ml4deltabot/trajectories] \
        [--output-directory ml4deltabot/plots/trajectories]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AXES = ("x", "y", "z")
# Categorical slots 1-3 (blue, orange, aqua), fixed order: x, y, z
AXIS_COLOURS = ("#257de0", "#f47230", "#00b894")
PATH_COLOUR = "#257de0"
TEXT = "#333333"
MUTED = "#8a8a8a"
GRID = "#e6e6e6"
MAX_POINTS = 20000  # decimate long trajectories for plotting only

plt.rcParams.update({
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": TEXT,
    "ytick.labelcolor": TEXT,
    "legend.frameon": False,
    "font.size": 9,
})


def load(path):
    data = np.load(path)
    t, pos, vel = data["t"], data["position"], data["velocity"]
    step = max(1, len(t) // MAX_POINTS)
    return t[::step], pos[::step], vel[::step]


def time_series(ax, t, values, ylabel, title):
    for i, (name, colour) in enumerate(zip(AXES, AXIS_COLOURS)):
        ax.plot(t, values[:, i], color=colour, linewidth=1.5, label=name)
    ax.set_title(title, loc="left")
    ax.set_xlabel("time (s)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(t[0], t[-1])
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, handlelength=1.5)


def path_3d(ax, pos, title=None):
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=PATH_COLOUR, linewidth=1.2)
    ax.scatter(*pos[0], color=TEXT, s=18, marker="o", label="start", depthshade=False)
    ax.scatter(*pos[-1], color=TEXT, s=24, marker="x", label="end", depthshade=False)
    ax.set_xlabel("x (µm)", labelpad=-2)
    ax.set_ylabel("y (µm)", labelpad=-2)
    ax.set_zlabel("z (µm)", labelpad=-2)
    ax.tick_params(pad=-2, labelsize=7)
    ax.set_box_aspect(None, zoom=0.85)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((1, 1, 1, 0))
    if title:
        ax.set_title(title, loc="left")


def plot_one(path, out_dir):
    t, pos, vel = load(path)
    fig = plt.figure(figsize=(13, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.6, 1))
    time_series(fig.add_subplot(grid[0, 0]), t, pos, "position (µm)", "Position")
    time_series(fig.add_subplot(grid[1, 0]), t, vel, "velocity (µm/s)", "Velocity")
    ax3d = fig.add_subplot(grid[:, 1], projection="3d")
    path_3d(ax3d, pos, "3D path")
    ax3d.legend(loc="upper left")
    fig.suptitle(path.stem, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEXT)
    out = out_dir / f"{path.stem}.png"
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out


def plot_overview(paths, out_dir):
    cols = 4
    rows = int(np.ceil(len(paths) / cols))
    fig = plt.figure(figsize=(4 * cols, 3.8 * rows), layout="constrained")
    for k, path in enumerate(paths):
        _, pos, _ = load(path)
        ax = fig.add_subplot(rows, cols, k + 1, projection="3d")
        path_3d(ax, pos, path.stem)
    fig.suptitle("All trajectories: 3D paths (● start, × end)", x=0.01, ha="left",
                 fontsize=14, fontweight="bold", color=TEXT)
    out = out_dir / "overview.png"
    fig.savefig(out, dpi=110, facecolor="white")
    plt.close(fig)
    return out


def main():
    here = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-directory", type=Path, default=here / "trajectories")
    parser.add_argument("--output-directory", type=Path, default=here / "plots" / "trajectories")
    args = parser.parse_args()

    paths = sorted(args.input_directory.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .npz files in {args.input_directory}")
    args.output_directory.mkdir(parents=True, exist_ok=True)

    for path in paths:
        print(f"Wrote {plot_one(path, args.output_directory)}")
    print(f"Wrote {plot_overview(paths, args.output_directory)}")


if __name__ == "__main__":
    main()
