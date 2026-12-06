"""Task #4 extension driver script: 3D overlay/slices and saved-state replay.

This script keeps ``main.py`` untouched so the core starter pipeline remains
verifiable via ``python main.py --completed``, while producing five additional
Task #4 deliverables in ``outputs/``:
    1. ``ext_boundary_probability_3d.png`` — 3D decision plane + probability probes.
    2. ``ext_probability_slices_3d.png``   — 2D slices at fixed sepal widths x2.
    3. ``ext_learning_states.png``         — Key epoch snapshots (0, 15, 300).
    4. ``ext_learning_history.png``        — Train/validation accuracy curves.
    5. ``ext_learning_replay.gif``         — 50-frame learning evolution animation.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless rendering backend for batch figure generation
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import (
    draw_frame,
    plot_boundary_and_probability_3d,
    plot_learning_history,
    plot_probability_slices_3d,
)


def load_learning_history(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read saved epoch indices and training/validation accuracies from CSV.

    Args:
        csv_path: Path to ``data/learning_history.csv`` (301 rows: Epoch 0..300).

    Returns:
        Tuple ``(epochs, train_acc, val_acc)`` of 1D NumPy arrays.
    """
    epochs: list[int] = []
    train_acc: list[float] = []
    val_acc: list[float] = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            epochs.append(int(round(float(row["epoch"]))))
            train_acc.append(float(row["train_accuracy"]))
            val_acc.append(float(row["val_accuracy"]))
    return np.array(epochs), np.array(train_acc), np.array(val_acc)


def build_animation_frame_indices() -> list[int]:
    """Select 50 non-uniformly spaced epoch indices for smooth GIF playback.

    Early epochs (0..20) are sampled densely because linear decision boundaries
    rotate rapidly during initial gradient steps; later epochs are sampled more
    sparsely, ending with a brief hold on Epoch 300.
    """
    early = list(range(0, 21, 1))       # Epochs 0..20 (every epoch)
    mid = list(range(25, 101, 5))       # Epochs 25..100 (every 5 epochs)
    late = list(range(120, 301, 20))    # Epochs 120..300 (every 20 epochs)
    return early + mid + late + [300, 300, 300]  # Brief pause on final state


def main() -> None:
    """Run all Task #4 extension visualizations and save outputs to disk."""
    ap = argparse.ArgumentParser(description="Generate Task #4 extension figures and GIF.")
    ap.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory.")
    ap.add_argument("--data", type=Path, default=Path("data"), help="Saved states directory.")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    iris = load_iris()

    # -----------------------------------------------------------------------
    # Part 1: 3D combined boundary + probability overlay and 2D x2 slices
    # Fit the exact same binary raw-cm logistic regression used in main.py.
    # -----------------------------------------------------------------------
    mask = iris.target > 0
    X3 = iris.data[mask][:, [1, 2, 3]]  # [x2 sepal width, x3 petal length, x4 petal width]
    y3 = iris.target[mask]              # {1: versicolor, 2: virginica}
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)

    fig = plt.figure(figsize=(8.4, 6.2))
    ax3d = fig.add_subplot(projection="3d")
    plot_boundary_and_probability_3d(ax3d, model3, X3, y3)
    out_3d = args.out / "ext_boundary_probability_3d.png"
    fig.savefig(out_3d, dpi=160)
    plt.close(fig)
    print("SAVED", out_3d)

    fig, axes_slices = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    plot_probability_slices_3d(axes_slices, model3, X3, y3, x2_values=(2.4, 3.0, 3.6), band=0.25)
    out_slices = args.out / "ext_probability_slices_3d.png"
    fig.savefig(out_slices, dpi=160)
    plt.close(fig)
    print("SAVED", out_slices)

    # -----------------------------------------------------------------------
    # Part 2: Saved-state learning replay (strictly reusing main.py split/scaler)
    # -----------------------------------------------------------------------
    X2, y2 = iris.data[:, 2:4], iris.target
    train, _ = train_test_split(np.arange(len(y2)), test_size=0.3, stratify=y2, random_state=42)
    scaler = StandardScaler().fit(X2[train])  # Fitted ONLY on 105 training rows
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid_scaled = scaler.transform(np.c_[xx.ravel(), yy.ravel()])

    # Load 301 saved (W, b) parameter pairs and corresponding accuracy metrics
    states = np.load(args.data / "learning_states.npz")
    weights: np.ndarray = states["weights"]  # shape (301, 2, 3)
    biases: np.ndarray = states["biases"]    # shape (301, 3)
    epochs, train_acc, val_acc = load_learning_history(args.data / "learning_history.csv")

    # 2a) Side-by-side comparison snapshots at Epoch 0, 15, and 300
    snapshot_epochs = (0, 15, 300)
    fig, axes_snap = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
    for ax_s, ep in zip(axes_snap, snapshot_epochs):
        state = {
            "W": weights[ep],
            "b": biases[ep],
            "epoch": ep,
            "train_acc": train_acc[ep],
            "val_acc": val_acc[ep],
            "xx": xx,
            "yy": yy,
        }
        draw_frame(ax_s, state, grid_scaled, xx.shape, X2, y2)
        if ep != snapshot_epochs[0]:
            ax_s.legend().remove()  # Keep legend once on the left panel
    out_states = args.out / "ext_learning_states.png"
    fig.savefig(out_states, dpi=160)
    plt.close(fig)
    print("SAVED", out_states)

    # 2b) Training vs. validation accuracy curve across all 301 saved epochs
    fig, ax_hist = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    plot_learning_history(ax_hist, epochs, train_acc, val_acc, highlight_epochs=(0, 15, 300))
    out_hist = args.out / "ext_learning_history.png"
    fig.savefig(out_hist, dpi=160)
    plt.close(fig)
    print("SAVED", out_hist)

    # 2c) Animated GIF replaying how linear decision regions evolve over epochs
    frame_indices = build_animation_frame_indices()
    fig, ax_anim = plt.subplots(figsize=(6.8, 4.8), layout="constrained")

    def update(ep: int) -> None:
        ax_anim.clear()
        state = {
            "W": weights[ep],
            "b": biases[ep],
            "epoch": ep,
            "train_acc": train_acc[ep],
            "val_acc": val_acc[ep],
            "xx": xx,
            "yy": yy,
        }
        draw_frame(ax_anim, state, grid_scaled, xx.shape, X2, y2)

    anim = FuncAnimation(fig, update, frames=frame_indices, interval=240)
    out_gif = args.out / "ext_learning_replay.gif"
    anim.save(out_gif, writer=PillowWriter(fps=4), dpi=120)
    plt.close(fig)
    print("SAVED", out_gif)


if __name__ == "__main__":
    main()
