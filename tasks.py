"""Classifier visualization functions for Project 2 (Iris dataset).

Design principle:
    Keep all plotting logic strictly decoupled from data splitting and model
    fitting (handled in ``main.py`` and ``extension.py``). Every function in
    this module accepts pre-fitted models or pre-computed prediction arrays and
    renders them onto caller-supplied Matplotlib axes.

Tasks implemented:
    - Task #1: ``plot_regions`` (2D decision regions) and ``plot_probabilities``
      (three-class 2D probability heatmaps on a fixed 0..1 scale).
    - Task #2: ``plot_boundary_3d`` (3D binary decision plane P(virginica)=0.5).
    - Task #3: ``plot_probability_3d`` (3D probe grid of P(virginica)).
    - Task #4 (Student Extensions): ``draw_frame`` (saved-state replay without
      retraining), ``plot_boundary_and_probability_3d`` (3D overlay),
      ``plot_probability_slices_3d`` (2D cross-sections at fixed sepal width),
      and ``plot_learning_history`` (train/validation accuracy trajectory).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.axes3d import Axes3D
from sklearn.base import ClassifierMixin

# ---------------------------------------------------------------------------
# Shared visual encoding constants (consistent across all 2D & 3D figures)
# ---------------------------------------------------------------------------
SPECIES_NAMES: tuple[str, str, str] = ("setosa", "versicolor", "virginica")
# High-contrast, colorblind-friendly palette for observed scatter points
POINT_COLORS: tuple[str, str, str] = ("#1d6fa5", "#c85a17", "#148f63")
# Soft pastel fills for predicted 2D class regions so foreground points pop
REGION_COLORS: tuple[str, str, str] = ("#d6e8f8", "#fbe3cc", "#cdebe0")
REGION_CMAP: ListedColormap = ListedColormap(REGION_COLORS)
# Lock integer class IDs {0, 1, 2} to fixed color indices regardless of subset
CLASS_NORM: BoundaryNorm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], ncolors=len(REGION_COLORS))
# Shared 10-band probability contour thresholds and colorbar ticks on [0, 1]
PROB_LEVELS: np.ndarray = np.linspace(0.0, 1.0, 11)
PROB_TICKS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def _feature_bounds_3d(
    X: np.ndarray,
    pad: tuple[float, float, float] = (0.12, 0.18, 0.12),
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Compute slightly padded display bounds around observed 3D samples.

    Args:
        X: Feature array of shape ``(n_samples, 3)`` ordered as ``[x2, x3, x4]``.
        pad: Margin added below min and above max for each axis (in cm).

    Returns:
        Three ``(low, high)`` tuples for ``x2``, ``x3``, and ``x4``.
    """
    bounds = tuple(
        (float(X[:, i].min() - pad[i]), float(X[:, i].max() + pad[i]))
        for i in range(3)
    )
    return bounds[0], bounds[1], bounds[2]


def _decision_plane_grid(
    model: ClassifierMixin,
    x2_lim: tuple[float, float],
    x3_lim: tuple[float, float],
    x4_lim: tuple[float, float],
    n: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a smooth quadrilateral mesh on the binary linear plane ``s = 0``.

    For a binary logistic regression fitted in raw centimeter units, the 0.5
    decision boundary satisfies ``w2 * x2 + w3 * x3 + w4 * x4 + b = 0``.
    Parameterizing over ``(x2, x4)`` and solving for ``x3`` ensures the plane
    spans cleanly from the bottom ``x4`` face to the top ``x4`` face without
    stretching the vertical axis or producing jagged NaN-clipped edges.

    Args:
        model: Fitted binary linear classifier exposing ``coef_`` and ``intercept_``.
        x2_lim: Display limits ``(min, max)`` for sepal width ``x2`` (cm).
        x3_lim: Display limits ``(min, max)`` for petal length ``x3`` (cm).
        x4_lim: Display limits ``(min, max)`` for petal width ``x4`` (cm).
        n: Grid resolution along each parameterized axis.

    Returns:
        Tuple ``(x2_grid, x3_grid, x4_grid)`` of shape ``(n, n)`` arrays.
    """
    w2, w3, w4 = (float(c) for c in model.coef_[0])
    b = float(model.intercept_[0])

    x2_grid, x4_grid = np.meshgrid(
        np.linspace(x2_lim[0], x2_lim[1], n),
        np.linspace(x4_lim[0], x4_lim[1], n),
    )
    x3_grid = -(w2 * x2_grid + w4 * x4_grid + b) / w3

    # Mask any vertices outside the x3 display box for general model safety
    out_of_box = (x3_grid < x3_lim[0]) | (x3_grid > x3_lim[1])
    if np.any(out_of_box):
        x3_grid = np.where(out_of_box, np.nan, x3_grid)
    return x2_grid, x3_grid, x4_grid


def _virginica_prob_index(model: ClassifierMixin) -> int:
    """Locate the probability column for virginica (class ID 2) via ``model.classes_``.

    In the 3-class model ``classes_`` is ``[0, 1, 2]`` (column 2), whereas in
    the non-setosa binary model ``classes_`` is ``[1, 2]`` (column 1). Reading
    ``model.classes_`` dynamically prevents column-order mistakes.

    Args:
        model: Fitted scikit-learn classifier with a ``classes_`` attribute.

    Returns:
        Zero-based column index corresponding to class ID ``2`` (virginica).
    """
    matches = np.where(model.classes_ == 2)[0]
    if len(matches) != 1:
        raise ValueError(f"Expected class 2 (virginica) in model.classes_, got {model.classes_}")
    return int(matches[0])


def _style_3d_axes(
    ax: Axes3D,
    x2_lim: tuple[float, float],
    x3_lim: tuple[float, float],
    x4_lim: tuple[float, float],
    title: str,
    elev: float = 22.0,
    azim: float = -122.0,
) -> None:
    """Apply consistent axis limits, physical units, and camera angle to 3D plots."""
    ax.set_xlim(*x2_lim)
    ax.set_ylim(*x3_lim)
    ax.set_zlim(*x4_lim)
    ax.set_xlabel(r"Sepal width $x_2$ (cm)", labelpad=9)
    ax.set_ylabel(r"Petal length $x_3$ (cm)", labelpad=9)
    ax.set_zlabel(r"Petal width $x_4$ (cm)", labelpad=8)
    ax.set_title(title, pad=12)
    ax.view_init(elev=elev, azim=azim)


# ---------------------------------------------------------------------------
# Task #1, slides 43–46 — 2D decision regions
# ---------------------------------------------------------------------------
def plot_regions(
    ax: Axes,
    xx: np.ndarray,
    yy: np.ndarray,
    region: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
) -> None:
    """Draw 2D predicted decision regions beneath observed Iris flower points.

    Args:
        ax: Target 2D Matplotlib Axes.
        xx: 2D meshgrid of petal lengths ``x3`` (cm), shape ``(H, W)``.
        yy: 2D meshgrid of petal widths ``x4`` (cm), shape ``(H, W)``.
        region: Predicted integer class IDs on the grid, shape ``(H, W)``.
        X: Observed petal measurements ``[x3, x4]`` (cm), shape ``(N, 2)``.
        y: Observed integer species labels ``{0, 1, 2}``, shape ``(N,)``.
    """
    # Step 1: Fill predicted class regions using half-integer thresholds so
    # discrete labels {0, 1, 2} sit cleanly inside their own color bins.
    ax.contourf(
        xx,
        yy,
        region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=REGION_CMAP,
        norm=CLASS_NORM,
        antialiased=True,
    )

    # Step 2: Overlay observed flowers per species with crisp white outlines so
    # misclassified points stand out clearly against mismatched backgrounds.
    for class_id, (name, color) in enumerate(zip(SPECIES_NAMES, POINT_COLORS)):
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            color=color,
            edgecolors="white",
            linewidths=0.55,
            s=30,
            label=name,
            zorder=3,
        )

    # Step 3: Lock axis bounds to the shared probe grid and label units in cm.
    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    ax.set_xlabel(r"Petal length $x_3$ (cm)")
    ax.set_ylabel(r"Petal width $x_4$ (cm)")
    ax.set_title("Predicted decision regions and observed species")
    ax.legend(title="Observed species", loc="upper left", frameon=True, framealpha=0.92)


# ---------------------------------------------------------------------------
# Task #1, slides 47–49 — probability maps for each classifier
# ---------------------------------------------------------------------------
def plot_probabilities(
    axes: Sequence[Axes],
    xx: np.ndarray,
    yy: np.ndarray,
    probabilities: np.ndarray,
    class_names: Sequence[str],
) -> None:
    """Draw one 2D probability heatmap per species on a unified 0..1 color scale.

    Args:
        axes: Sequence of three Matplotlib Axes (one panel per species).
        xx: 2D meshgrid of petal lengths ``x3`` (cm), shape ``(H, W)``.
        yy: 2D meshgrid of petal widths ``x4`` (cm), shape ``(H, W)``.
        probabilities: Predicted class probabilities of shape ``(H, W, 3)``
            ordered to match ``class_names``.
        class_names: Species names corresponding to the last axis of ``probabilities``.
    """
    fig = axes[0].figure
    for idx, (ax, name) in enumerate(zip(axes, class_names)):
        # Extract the 2D probability sheet for species `idx`
        prob_layer = probabilities[..., idx]
        cf = ax.contourf(
            xx,
            yy,
            prob_layer,
            levels=PROB_LEVELS,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )

        # Draw a dashed white iso-contour at P = 0.5 when present in the panel
        if float(prob_layer.min()) < 0.5 < float(prob_layer.max()):
            ax.contour(
                xx,
                yy,
                prob_layer,
                levels=[0.5],
                colors="white",
                linestyles="--",
                linewidths=1.0,
                alpha=0.85,
            )

        ax.set_xlim(float(xx.min()), float(xx.max()))
        ax.set_ylim(float(yy.min()), float(yy.max()))
        ax.set_xlabel(r"Petal length $x_3$ (cm)")
        ax.set_ylabel(r"Petal width $x_4$ (cm)")
        ax.set_title(f"P({name})")
        cbar = fig.colorbar(cf, ax=ax, ticks=PROB_TICKS)
        cbar.set_label("Predicted probability")


# ---------------------------------------------------------------------------
# Task #2, slides 50–52 — binary decision plane
# ---------------------------------------------------------------------------
def plot_boundary_3d(
    ax: Axes3D,
    model: ClassifierMixin,
    X: np.ndarray,
    y: np.ndarray,
) -> None:
    """Plot observed non-setosa flowers and the 3D ``P(virginica) = 0.5`` plane.

    Args:
        ax: Target 3D Matplotlib Axes (``projection="3d"``).
        model: Binary logistic classifier fitted in raw cm units on ``[x2, x3, x4]``.
        X: Observed 3-feature measurements of shape ``(100, 3)`` in raw cm.
        y: Binary species labels ``{1 (versicolor), 2 (virginica)}``, shape ``(100,)``.
    """
    x2_lim, x3_lim, x4_lim = _feature_bounds_3d(X)
    x2_grid, x3_grid, x4_grid = _decision_plane_grid(model, x2_lim, x3_lim, x4_lim)

    # Render the translucent gray decision surface where linear score s = 0
    ax.plot_surface(
        x2_grid,
        x3_grid,
        x4_grid,
        color="#94a3b8",
        alpha=0.38,
        edgecolor="#475569",
        linewidth=0.25,
        shade=True,
    )

    # Plot observed versicolor and virginica flowers without depth darkening
    binary_specs = (
        (1, "versicolor (observed)", POINT_COLORS[1]),
        (2, "virginica (observed)", POINT_COLORS[2]),
    )
    for class_id, label, color in binary_specs:
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            color=color,
            edgecolors="white",
            linewidths=0.5,
            s=34,
            depthshade=False,
            label=label,
        )

    # Surface artists do not auto-register legend handles; append a proxy Patch
    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        Patch(facecolor="#94a3b8", edgecolor="#475569", alpha=0.45, label="P(virginica) = 0.5 plane")
    )
    labels.append("P(virginica) = 0.5 plane")
    ax.legend(handles=handles, labels=labels, loc="upper left", frameon=True, framealpha=0.92)

    _style_3d_axes(ax, x2_lim, x3_lim, x4_lim, title="3D binary decision boundary: P(virginica) = 0.5")


# ---------------------------------------------------------------------------
# Task #3, slide 53 — probabilities in 3D
# ---------------------------------------------------------------------------
def plot_probability_3d(
    ax: Axes3D,
    model: ClassifierMixin,
    X: np.ndarray,
    y: np.ndarray,
) -> None:
    """Visualize ``P(virginica)`` across a 3D ``11x15x11`` synthetic probe grid.

    Args:
        ax: Target 3D Matplotlib Axes (``projection="3d"``).
        model: Binary logistic classifier fitted in raw cm units on ``[x2, x3, x4]``.
        X: Observed 3-feature measurements of shape ``(100, 3)`` in raw cm.
        y: Binary species labels ``{1 (versicolor), 2 (virginica)}``, shape ``(100,)``.
    """
    x2_lim, x3_lim, x4_lim = _feature_bounds_3d(X)

    # Step 1: Build an 11x15x11 = 1,815 synthetic probe lattice across the 3D box
    g2, g3, g4 = np.meshgrid(
        np.linspace(x2_lim[0], x2_lim[1], 11),
        np.linspace(x3_lim[0], x3_lim[1], 15),
        np.linspace(x4_lim[0], x4_lim[1], 11),
        indexing="ij",
    )
    probes = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])

    # Step 2: Query P(virginica) using the class column verified via model.classes_
    virginica_idx = _virginica_prob_index(model)
    p_virginica = model.predict_proba(probes)[:, virginica_idx]

    # Step 3: Render translucent probability probes so interior samples stay visible
    ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=p_virginica,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=14,
        alpha=0.22,
        edgecolors="none",
        depthshade=False,
    )

    # Step 4: Overlay measured flowers as dark-outlined circles for high contrast
    binary_specs = (
        (1, "versicolor (observed)", POINT_COLORS[1]),
        (2, "virginica (observed)", POINT_COLORS[2]),
    )
    for class_id, label, color in binary_specs:
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            color=color,
            edgecolors="#111827",
            linewidths=0.75,
            s=36,
            depthshade=False,
            label=label,
        )

    # Step 5: Attach a full-opacity 0..1 colorbar using a dedicated ScalarMappable
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="viridis")
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, shrink=0.72, pad=0.10, ticks=PROB_TICKS)
    cbar.set_label(r"$P(\mathrm{virginica}\mid x_2, x_3, x_4)$")

    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    _style_3d_axes(ax, x2_lim, x3_lim, x4_lim, title="P(virginica) on an 11×15×11 3D probe grid")


# ---------------------------------------------------------------------------
# Task #4, slides 54–57 — saved-state learning replay hook
# ---------------------------------------------------------------------------
def draw_frame(
    ax: Axes,
    state: Mapping[str, Any] | Sequence[Any],
    grid: np.ndarray,
    shape: tuple[int, int],
    X: np.ndarray,
    y: np.ndarray,
) -> None:
    """Render one saved linear classifier state ``(W, b)`` without retraining.

    Args:
        ax: Target 2D Matplotlib Axes.
        state: Either a dictionary with keys ``"W"`` ``(2, 3)`` and ``"b"`` ``(3,)``
            (plus optional ``"epoch"``, ``"train_acc"``, ``"val_acc"``, ``"xx"``,
            ``"yy"``), or a sequence ``(W, b[, epoch])``.
        grid: Standardized probe coordinates of shape ``(H*W, 2)``.
        shape: Target 2D grid shape ``(H, W)`` matching ``(yy, xx)``.
        X: Observed raw petal features ``[x3, x4]`` (cm), shape ``(150, 2)``.
        y: Observed species labels ``{0, 1, 2}``, shape ``(150,)``.
    """
    if isinstance(state, Mapping):
        W: np.ndarray = state["W"]
        b: np.ndarray = state["b"]
        epoch = state.get("epoch")
        train_acc = state.get("train_acc")
        val_acc = state.get("val_acc")
        xx = state.get("xx")
        yy = state.get("yy")
    else:
        W, b = state[0], state[1]
        epoch = state[2] if len(state) > 2 else None
        train_acc = None
        val_acc = None
        xx = None
        yy = None

    if xx is None or yy is None:
        xx, yy = np.meshgrid(
            np.linspace(0.6, 7.3, shape[1]),
            np.linspace(-0.1, 2.8, shape[0]),
        )

    # Pure linear forward pass on standardized probe grid: argmax(logits) gives
    # the winning class directly without needing softmax normalization.
    logits = grid @ W + b
    region = logits.argmax(axis=1).reshape(shape)
    plot_regions(ax, xx, yy, region, X, y)

    if epoch is not None and train_acc is not None and val_acc is not None:
        ax.set_title(f"Epoch {int(epoch)} · Train {train_acc:.1%} · Val {val_acc:.1%}")
    elif epoch is not None:
        ax.set_title(f"Epoch {int(epoch)}")


# ---------------------------------------------------------------------------
# Task #4 extension — combined 3D boundary plane and probability field
# ---------------------------------------------------------------------------
def plot_boundary_and_probability_3d(
    ax: Axes3D,
    model: ClassifierMixin,
    X: np.ndarray,
    y: np.ndarray,
) -> None:
    """Overlay the 3D ``P(virginica) = 0.5`` plane with the 3D probability grid.

    Combines Task #2 and Task #3 in a single aligned camera view so readers can
    directly see how probability confidence rises symmetrically away from the
    decision plane.
    """
    x2_lim, x3_lim, x4_lim = _feature_bounds_3d(X)
    x2_grid, x3_grid, x4_grid = _decision_plane_grid(model, x2_lim, x3_lim, x4_lim)

    g2, g3, g4 = np.meshgrid(
        np.linspace(x2_lim[0], x2_lim[1], 11),
        np.linspace(x3_lim[0], x3_lim[1], 15),
        np.linspace(x4_lim[0], x4_lim[1], 11),
        indexing="ij",
    )
    probes = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])
    virginica_idx = _virginica_prob_index(model)
    p_virginica = model.predict_proba(probes)[:, virginica_idx]

    # Layer 1: Semi-transparent 3D probability probe cloud
    ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=p_virginica,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=13,
        alpha=0.20,
        edgecolors="none",
        depthshade=False,
    )
    # Layer 2: Translucent gray s = 0 decision plane
    ax.plot_surface(
        x2_grid,
        x3_grid,
        x4_grid,
        color="#64748b",
        alpha=0.35,
        edgecolor="#334155",
        linewidth=0.25,
        shade=True,
    )

    # Layer 3: High-contrast outlined observed flowers
    binary_specs = (
        (1, "versicolor (observed)", POINT_COLORS[1]),
        (2, "virginica (observed)", POINT_COLORS[2]),
    )
    for class_id, label, color in binary_specs:
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            color=color,
            edgecolors="#111827",
            linewidths=0.75,
            s=36,
            depthshade=False,
            label=label,
        )

    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="viridis")
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, shrink=0.72, pad=0.10, ticks=PROB_TICKS)
    cbar.set_label(r"$P(\mathrm{virginica}\mid x_2, x_3, x_4)$")

    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        Patch(facecolor="#64748b", edgecolor="#334155", alpha=0.45, label="P(virginica) = 0.5 plane")
    )
    labels.append("P(virginica) = 0.5 plane")
    ax.legend(handles=handles, labels=labels, loc="upper left", frameon=True, framealpha=0.92)

    _style_3d_axes(ax, x2_lim, x3_lim, x4_lim, title="3D P(virginica) probes with 0.5 decision plane")


# ---------------------------------------------------------------------------
# Task #4 extension — 2D cross-section slices of the 3D binary probability field
# ---------------------------------------------------------------------------
def plot_probability_slices_3d(
    axes: Sequence[Axes],
    model: ClassifierMixin,
    X: np.ndarray,
    y: np.ndarray,
    x2_values: Sequence[float] = (2.4, 3.0, 3.6),
    band: float = 0.25,
) -> None:
    """Draw 2D ``(x3, x4)`` probability cross-sections at fixed sepal widths ``x2``.

    Each slice intersects the 3D plane ``w2*x2 + w3*x3 + w4*x4 + b = 0`` along a
    parallel line in ``(x3, x4)``, making the negative coefficient ``w2`` directly
    readable as an upward-right shift of the dashed white ``P = 0.5`` boundary.

    Args:
        axes: Sequence of 2D Matplotlib Axes matching ``len(x2_values)``.
        model: Binary logistic classifier fitted on ``[x2, x3, x4]``.
        X: Observed 3D features of shape ``(100, 3)`` in raw cm.
        y: Observed binary species labels ``{1, 2}``.
        x2_values: Fixed sepal width values (cm) at which to slice the volume.
        band: Half-width (cm) around each ``x2_val`` for overlaying nearby flowers.
    """
    fig = axes[0].figure
    _, x3_lim, x4_lim = _feature_bounds_3d(X)
    x3_g, x4_g = np.meshgrid(
        np.linspace(x3_lim[0], x3_lim[1], 120),
        np.linspace(x4_lim[0], x4_lim[1], 100),
    )
    virginica_idx = _virginica_prob_index(model)
    w2, w3, w4 = (float(c) for c in model.coef_[0])
    b = float(model.intercept_[0])
    x3_line = np.linspace(x3_lim[0], x3_lim[1], 200)

    for ax, x2_val in zip(axes, x2_values):
        # Evaluate the 3D model on a 2D slice with constant x2 = x2_val
        probes = np.column_stack([np.full(x3_g.size, x2_val), x3_g.ravel(), x4_g.ravel()])
        prob = model.predict_proba(probes)[:, virginica_idx].reshape(x3_g.shape)

        cf = ax.contourf(x3_g, x4_g, prob, levels=PROB_LEVELS, cmap="viridis", vmin=0.0, vmax=1.0)
        # Analytical intersection of the 3D decision plane with x2 = x2_val
        x4_line = -(w2 * x2_val + w3 * x3_line + b) / w4
        ax.plot(x3_line, x4_line, color="white", linestyle="--", linewidth=1.6, label="P = 0.5 line")

        # Overlay observed flowers whose sepal width falls within ±band of the slice
        near = np.abs(X[:, 0] - x2_val) <= band
        for class_id, label, color in ((1, "versicolor", POINT_COLORS[1]), (2, "virginica", POINT_COLORS[2])):
            mask = near & (y == class_id)
            ax.scatter(
                X[mask, 1],
                X[mask, 2],
                color=color,
                edgecolors="white",
                linewidths=0.7,
                s=34,
                label=label,
                zorder=4,
            )

        ax.set_xlim(*x3_lim)
        ax.set_ylim(*x4_lim)
        ax.set_xlabel(r"Petal length $x_3$ (cm)")
        ax.set_ylabel(r"Petal width $x_4$ (cm)")
        ax.set_title(rf"Slice $x_2 = {x2_val:.1f}$ cm ($\pm {band:.2f}$ cm flowers)")
        cbar = fig.colorbar(cf, ax=ax, ticks=PROB_TICKS)
        cbar.set_label("P(virginica)")

    axes[0].legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8)


# ---------------------------------------------------------------------------
# Task #4 extension — training and validation accuracy history across epochs
# ---------------------------------------------------------------------------
def plot_learning_history(
    ax: Axes,
    epochs: np.ndarray,
    train_acc: np.ndarray,
    val_acc: np.ndarray,
    highlight_epochs: Sequence[int] = (0, 15, 300),
) -> None:
    """Plot training and validation accuracy across 301 saved classifier states.

    Args:
        ax: Target 2D Matplotlib Axes.
        epochs: 1D array of integer epoch indices ``0..300``.
        train_acc: 1D array of training accuracies on the 105 training flowers.
        val_acc: 1D array of validation accuracies on the 45 held-out flowers.
        highlight_epochs: Specific epoch numbers annotated with callout boxes.
    """
    ax.plot(epochs, train_acc, color="#1d6fa5", linewidth=2.0, label="Training examples (105)")
    ax.plot(epochs, val_acc, color="#c85a17", linewidth=2.0, linestyle="--", label="Validation examples (45)")

    # Hand-tuned callout box positions placed in open whitespace to avoid curve overlap
    annotation_positions: dict[int, tuple[float, float]] = {
        0: (14, 0.34),
        15: (36, 0.52),
        300: (212, 0.76),
    }
    for ep in highlight_epochs:
        idx = int(np.where(epochs == ep)[0][0])
        ax.scatter([epochs[idx]], [train_acc[idx]], color="#1d6fa5", s=38, zorder=4)
        ax.scatter([epochs[idx]], [val_acc[idx]], color="#c85a17", s=38, zorder=4)
        text_x, text_y = annotation_positions.get(
            ep, (float(epochs[idx]) + 8.0, float(np.clip(val_acc[idx] - 0.12, 0.08, 0.88)))
        )
        ax.annotate(
            f"Epoch {ep}\nTrain {train_acc[idx]:.1%}, Val {val_acc[idx]:.1%}",
            xy=(float(epochs[idx]), float(val_acc[idx])),
            xytext=(text_x, text_y),
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#94a3b8", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
        )

    ax.set_xlim(-5, float(epochs.max()) + 5)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Epoch (one pass through training examples)")
    ax.set_ylabel("Classification accuracy")
    ax.set_title("Accuracy across 301 saved classifier states")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
