#!/usr/bin/env python3
"""V3 revision of Seed 42 size-weighted quadrants and the paper figure.

Reuses completed V2 statistics. Does not retrain, extract features, rescore
combinations, rerun enumeration, or rerun leave-one-out.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from size_weighted_contribution import (  # noqa: E402
    GROUPS,
    N_LAYERS,
    log,
    now,
    read_csv,
    sha256_file,
    sign_label,
    spearman_pair,
    write_csv,
    write_json,
)

QUADRANTS = {
    "core": "Core discriminative layers",
    "complementary": "Complementary candidates",
    "negative": "Negative contributors",
    "disruptive": "Potentially disruptive layers",
    "zero_boundary": "zero_boundary",
}
QUAD_FACE = {
    "core": "#E8F5EE",
    "complementary": "#EAF3FB",
    "negative": "#F0F1F4",
    "disruptive": "#FDF2E5",
}
QUAD_TITLE = {
    "core": "#216749",
    "complementary": "#275888",
    "negative": "#555E70",
    "disruptive": "#925A1E",
}
QUAD_CN = {
    "core": "核心判别层",
    "complementary": "潜在互补层",
    "negative": "负贡献层",
    "disruptive": "潜在干扰型层",
    "zero_boundary": "零贡献边界层",
}
X_DATA = [7.55, 8.10, 8.70, 9.35, 10.00, 12.00, 16.00, 37.50]
X_DISPLAY = [1.000, 0.825, 0.720, 0.545, 0.490, 0.350, 0.270, 0.000]
Y_DATA = [-0.225, -0.05, 0.0, 0.09, 0.17, 0.32]
Y_DISPLAY = [0.000, 0.195, 0.350, 0.490, 0.700, 1.000]
PLOT_BOUNDARY_DISPLAY = 0.450
ZERO_DISPLAY = 0.350
SCATTER_DIAMETER_PT = 11.7
LABEL_FONTSIZE = 11.3
LABEL_GAP_MIN_PT = 3.0
LABEL_GAP_MAX_PT = 5.0
LABEL_GAP_TARGET_PT = 4.0
PREFERRED_LABEL_ANGLES = {
    0: 0, 1: 180, 2: 200, 3: 15, 4: 90, 5: 90, 6: 90, 7: 315,
    8: 10, 9: 200, 10: 315, 11: 270, 12: 145, 13: 350, 14: 90,
    15: 0, 16: 40, 17: 90, 18: 315, 19: 180, 20: 50, 21: 225,
    22: 90, 23: 35, 24: 330,
}
LOCKED_LABEL_ANGLES = {
    7: [315, 300, 270, 285, 330],
    10: [315, 300, 330, 270, 285],
    14: [90, 80, 100, 70, 110],
    17: [90, 80, 100, 70, 110],
    18: [315, 300, 270, 330, 285],
    19: [180, 170, 190, 160, 200],
    21: [225, 240, 210, 255, 200],
}
COLOR_A_STOPS = [
    (0.00, "#A4D7EF"),
    (0.18, "#64BCE0"),
    (0.38, "#30AE9D"),
    (0.55, "#1287A0"),
    (0.78, "#304FAA"),
    (1.00, "#391460"),
]
COLOR_A_NORM_POS = [0.00, 0.18, 0.38, 0.55, 0.78, 1.00]
COLOR_A_MID_WEIGHTS = [0.0250, 0.0400, 0.0450, 0.0500]
COLOR_B_STOPS = [
    (0.00, "#B9D9F2"),
    (0.12, "#91C3E6"),
    (0.28, "#66A9DB"),
    (0.48, "#3788C8"),
    (0.73, "#135BA5"),
    (1.00, "#062B61"),
]
COLOR_B_NORM_POS = [0.00, 0.12, 0.28, 0.48, 0.73, 1.00]
COLOR_B_MID_WEIGHTS = [0.0250, 0.0400, 0.0450, 0.0500]
AXIS_LABEL_FONTSIZE = 10.0
AXIS_LABEL_FONTSIZE_COLOR_A = 11.0
PREVIEW_COLOR_SCHEMES = {"color_a", "color_b"}


def configure_x_mapping(plot_boundary: float) -> None:
    global X_DATA, X_DISPLAY
    if not (10.0 < float(plot_boundary) < 12.0):
        raise ValueError(f"Plot boundary {plot_boundary} is outside the expected knot interval")
    X_DATA = [7.55, 8.10, 8.70, 9.35, 10.00, float(plot_boundary), 12.00, 16.00, 37.50]
    X_DISPLAY = [1.000, 0.825, 0.720, 0.545, 0.490, PLOT_BOUNDARY_DISPLAY, 0.350, 0.270, 0.000]


def transform_x(x):
    return np.interp(x, X_DATA, X_DISPLAY)


def transform_y(y):
    return np.interp(y, Y_DATA, Y_DISPLAY)


def color_weight_knots(weights, mid_weights, norm_pos):
    w_min = float(np.min(weights))
    w_max = float(np.max(weights))
    knots_w = [w_min, *mid_weights, w_max]
    if not all(knots_w[i] < knots_w[i + 1] for i in range(len(knots_w) - 1)):
        raise ValueError(f"Color normalization knots are not strictly increasing: {knots_w}")
    return knots_w, list(norm_pos)


def make_piecewise_norm(weights, mid_weights, norm_pos):
    knots_w, knots_c = color_weight_knots(weights, mid_weights, norm_pos)

    def forward(values):
        return np.interp(values, knots_w, knots_c)

    def inverse(values):
        return np.interp(values, knots_c, knots_w)

    return FuncNorm((forward, inverse), vmin=knots_w[0], vmax=knots_w[-1]), knots_w, knots_c


def color_a_weight_knots(weights):
    return color_weight_knots(weights, COLOR_A_MID_WEIGHTS, COLOR_A_NORM_POS)


def make_color_a_norm(weights):
    return make_piecewise_norm(weights, COLOR_A_MID_WEIGHTS, COLOR_A_NORM_POS)


def make_color_a_cmap():
    return LinearSegmentedColormap.from_list("reliability_color_a", COLOR_A_STOPS, N=256)


def color_b_weight_knots(weights):
    return color_weight_knots(weights, COLOR_B_MID_WEIGHTS, COLOR_B_NORM_POS)


def make_color_b_norm(weights):
    return make_piecewise_norm(weights, COLOR_B_MID_WEIGHTS, COLOR_B_NORM_POS)


def make_color_b_cmap():
    return LinearSegmentedColormap.from_list("FS_LPRF_Blue", COLOR_B_STOPS, N=512)


def plot_x_boundary(single):
    order = np.argsort(single, kind="mergesort")
    rank13 = int(order[12])
    rank14 = int(order[13])
    boundary = 0.5 * (float(single[rank13]) + float(single[rank14]))
    return boundary, rank13, rank14


def classify_v3(single, contrib):
    med_x = float(np.median(single))
    labels = []
    for x, y in zip(single, contrib, strict=True):
        if y == 0.0:
            labels.append("zero_boundary")
        elif x <= med_x and y > 0.0:
            labels.append("core")
        elif x > med_x and y > 0.0:
            labels.append("complementary")
        elif x > med_x and y < 0.0:
            labels.append("negative")
        elif x <= med_x and y < 0.0:
            labels.append("disruptive")
        else:
            raise ValueError(f"Unclassified point x={x} y={y}")
    return med_x, labels


def layer_join(indices) -> str:
    names = [f"L{i}" if isinstance(i, (int, np.integer)) else str(i) for i in indices]
    return "、".join(names) if names else "无"


def fmt_rho(item) -> str:
    if item["rho"] is None:
        return "undefined"
    return f"ρ = {item['rho']:+.4f}, two-sided p = {item['p_value_two_sided']:.4g}"


def default_plot_cfg(med_x: float, plot_boundary: float) -> dict:
    diameter = SCATTER_DIAMETER_PT
    return {
        "figure_stem": "layer_size_weighted_quadrant",
        "x_axis": "Single-layer Macro EER (%)",
        "y_axis": "Size-weighted mean marginal contribution (pp)",
        "color": "Mean reliability weight per layer",
        "invert_xaxis": False,
        "x_mapping_includes_reversal": True,
        "scatter_diameter_pt": diameter,
        "scatter_size": float(np.pi * (diameter / 2.0) ** 2),
        "scatter_edgecolor": "white",
        "scatter_linewidth_pt": 0.6,
        "scatter_alpha": 1.0,
        "axis_label_fontsize": AXIS_LABEL_FONTSIZE_COLOR_A,
        "color_scheme": "color_B_piecewise_blue",
        "color_stops": [{"position": pos, "color": color} for pos, color in COLOR_B_STOPS],
        "color_norm_positions": list(COLOR_B_NORM_POS),
        "equal_weight_reference": 0.04,
        "label_fontsize": LABEL_FONTSIZE,
        "label_gap_min_pt": LABEL_GAP_MIN_PT,
        "label_gap_max_pt": LABEL_GAP_MAX_PT,
        "label_gap_target_pt": LABEL_GAP_TARGET_PT,
        "title_fontsize": 11.0,
        "title_weight": "bold",
        "figsize_in": [11.4, 6.35],
        "axes_rect": [0.075, 0.115, 0.805, 0.845],
        "cbar_rect": [0.905, 0.115, 0.018, 0.845],
        "median_single_eer_pct": med_x,
        "plot_x_boundary_eer_pct": plot_boundary,
        "plot_x_boundary_rule": "midpoint_between_rank13_and_rank14_single_layer_eer",
        "classification_x_split": "median_single_layer_eer_inclusive_right",
        "y_split_pp": 0.0,
        "plot_boundary_display": PLOT_BOUNDARY_DISPLAY,
        "zero_display": ZERO_DISPLAY,
        "left_region_width_target": 0.45,
        "right_region_width_target": 0.55,
        "bottom_region_height_target": 0.35,
        "top_region_height_target": 0.65,
        "scale": "piecewise_linear_monotonic",
        "x_data_knots": X_DATA,
        "x_display_knots": X_DISPLAY,
        "y_data_knots": Y_DATA,
        "y_display_knots": Y_DISPLAY,
        "x_ticks": [35, 30, 25, 20, 15, 12, 11, 10, 9.5, 9, 8.5, 8],
        "x_tick_labels": ["35", "30", "25", "20", "15", "12", "11", "10", "9.5", "9", "8.5", "8"],
        "x_tick_use_median_for_9_77": False,
        "y_ticks": [-0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
        "title_margin_axes": 0.018,
        "quadrant_colors": QUAD_FACE,
        "quadrant_title_colors": QUAD_TITLE,
        "preferred_label_angles_deg": {f"L{i}": PREFERRED_LABEL_ANGLES[i] for i in range(N_LAYERS)},
        "no_median_lines": True,
        "no_zero_line": True,
        "no_label_leaders": True,
        "no_figure_title": True,
        "png_dpi": 400,
        "caption_scale_note": (
            "Both axes use continuous strictly monotonic piecewise-linear scales. "
            "The plotted left/right background split is the midpoint between the rank-13 and rank-14 single-layer Macro EER values. "
            "The vertical split is 0 pp. "
            "Point colour encodes the original mean reliability weight per layer. "
            "Colour uses piecewise-linear normalisation and a continuous blue gradient to improve discrimination in the dense high-weight range. "
            "The value 0.04 is the reference weight of 25-layer equal-weight fusion. "
            "Full mapping parameters are stored in the plot configuration file."
        ),
    }


def px_to_pt(fig, value_px: float) -> float:
    return float(value_px) * 72.0 / float(fig.dpi)


def pt_to_px(fig, value_pt: float) -> float:
    return float(value_pt) * float(fig.dpi) / 72.0


def text_bbox(text, renderer) -> np.ndarray:
    bbox = text.get_window_extent(renderer)
    return np.array([bbox.x0, bbox.y0, bbox.x1, bbox.y1], dtype=np.float64)


def boxes_overlap(a, b, pad_px: float = 0.0) -> bool:
    return not (
        a[2] + pad_px <= b[0]
        or b[2] + pad_px <= a[0]
        or a[3] + pad_px <= b[1]
        or b[3] + pad_px <= a[1]
    )


def circle_rect_gap_px(bbox, center, radius_px: float) -> float:
    inside = bbox[0] <= center[0] <= bbox[2] and bbox[1] <= center[1] <= bbox[3]
    if inside:
        return -float(radius_px)
    closest_x = min(max(center[0], bbox[0]), bbox[2])
    closest_y = min(max(center[1], bbox[1]), bbox[3])
    return math.hypot(closest_x - center[0], closest_y - center[1]) - float(radius_px)


def angle_candidates(preferred_deg: float, index: int | None = None) -> list[float]:
    if index is not None and index in LOCKED_LABEL_ANGLES:
        ordered = list(LOCKED_LABEL_ANGLES[index])
    else:
        ordered = [preferred_deg]
        for delta in (20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 150, -150, 180):
            ordered.append((preferred_deg + delta) % 360.0)
        for angle in range(0, 360, 15):
            ordered.append(float(angle))
    unique = []
    seen = set()
    for angle in ordered:
        key = round(angle, 3)
        if key not in seen:
            seen.add(key)
            unique.append(float(angle))
    return unique


def neighbor_counts(points, radius_px: float) -> np.ndarray:
    counts = np.zeros(len(points), dtype=np.int64)
    for i, p in enumerate(points):
        for j, q in enumerate(points):
            if i != j and math.hypot(*(p - q)) < 4.2 * radius_px:
                counts[i] += 1
    return counts


def place_label_at_angle(ax, text, index, angle_deg, points, radius_px, plot_cfg):
    fig = ax.figure
    theta = math.radians(angle_deg)
    ux, uy = math.cos(theta), math.sin(theta)
    target = float(plot_cfg["label_gap_target_pt"])
    radius_pt = px_to_pt(fig, radius_px)
    dx = (radius_pt + target + 7.0) * ux
    dy = (radius_pt + target + 7.0) * uy
    gap_pt = None
    bbox = None
    for _ in range(8):
        text.set_position((dx, dy))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox = text_bbox(text, renderer)
        gap_pt = px_to_pt(fig, circle_rect_gap_px(bbox, points[index], radius_px))
        if abs(gap_pt - target) <= 0.12:
            break
        dx += (target - gap_pt) * ux
        dy += (target - gap_pt) * uy
    return dx, dy, gap_pt, bbox


def collect_axis_boxes(ax, renderer):
    boxes = []
    artists = list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + [ax.xaxis.label, ax.yaxis.label]
    for artist in artists:
        if artist.get_text():
            boxes.append(text_bbox(artist, renderer))
    return boxes


def label_in_own_quadrant(bbox, point, bound_px, zero_px, pad_px=2.0) -> bool:
    right = point[0] >= bound_px
    top = point[1] >= zero_px
    if right and bbox[0] < bound_px + pad_px:
        return False
    if (not right) and bbox[2] > bound_px - pad_px:
        return False
    if top and bbox[1] < zero_px + pad_px:
        return False
    if (not top) and bbox[3] > zero_px - pad_px:
        return False
    return True


def label_is_valid(index, bbox, gap_pt, boxes, points, radius_px, title_boxes, axis_boxes, axes_bounds, plot_cfg, placed_mask, bound_px, zero_px):
    if gap_pt is None or bbox is None:
        return False, "missing"
    if gap_pt < plot_cfg["label_gap_min_pt"] - 1e-6 or gap_pt > plot_cfg["label_gap_max_pt"] + 1e-6:
        return False, "gap"
    if (
        bbox[0] < axes_bounds.x0 + 1
        or bbox[1] < axes_bounds.y0 + 1
        or bbox[2] > axes_bounds.x1 - 1
        or bbox[3] > axes_bounds.y1 - 1
    ):
        return False, "clipped"
    for j, other in enumerate(boxes):
        if j == index or other is None or not placed_mask[j]:
            continue
        if boxes_overlap(bbox, other, pad_px=1.0):
            return False, f"label-L{j}"
    for j, point in enumerate(points):
        if j == index:
            continue
        if circle_rect_gap_px(bbox, point, radius_px) < 0.6:
            return False, f"point-L{j}"
    for title_box in title_boxes:
        if boxes_overlap(bbox, title_box, pad_px=1.0):
            return False, "title"
    for axis_box in axis_boxes:
        if boxes_overlap(bbox, axis_box, pad_px=1.0):
            return False, "axis"
    if not label_in_own_quadrant(bbox, points[index], bound_px, zero_px):
        return False, "quadrant"
    return True, ""


def apply_gap_labels(ax, xs, ys, plot_cfg, title_texts, bound_u, zero_v):
    font = FontProperties(size=plot_cfg["label_fontsize"])
    fig = ax.figure
    texts = []
    for i in range(N_LAYERS):
        texts.append(ax.annotate(
            f"L{i}",
            (xs[i], ys[i]),
            xytext=(0.0, 18.0),
            textcoords="offset points",
            ha="center",
            va="center",
            zorder=5,
            fontproperties=font,
            color="#19242c",
            annotation_clip=False,
        ))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points = ax.transData.transform(np.column_stack([xs, ys]))
    radius_px = 0.5 * float(plot_cfg["scatter_diameter_pt"]) * float(fig.dpi) / 72.0
    title_boxes = [text_bbox(text, renderer) for text in title_texts]
    axis_boxes = collect_axis_boxes(ax, renderer)
    axes_bounds = ax.get_window_extent(renderer)
    bound_px, zero_px = ax.transData.transform((bound_u, zero_v))
    order = list(np.argsort(-neighbor_counts(points, radius_px)))
    boxes = [None] * N_LAYERS
    offsets = [(0.0, 0.0)] * N_LAYERS
    gaps = [None] * N_LAYERS
    angles = [None] * N_LAYERS
    placed = np.zeros(N_LAYERS, dtype=bool)
    preferred = plot_cfg["preferred_label_angles_deg"]
    for index in order:
        accepted = False
        for angle in angle_candidates(float(preferred[f"L{index}"]), index):
            dx, dy, gap_pt, bbox = place_label_at_angle(
                ax, texts[index], index, angle, points, radius_px, plot_cfg
            )
            ok, _reason = label_is_valid(
                index, bbox, gap_pt, boxes, points, radius_px, title_boxes, axis_boxes,
                axes_bounds, plot_cfg, placed, bound_px, zero_px,
            )
            if ok:
                boxes[index] = bbox
                offsets[index] = (float(dx), float(dy))
                gaps[index] = float(gap_pt)
                angles[index] = float(angle)
                placed[index] = True
                accepted = True
                break
        if not accepted:
            raise RuntimeError(f"Unable to place label L{index} with a {plot_cfg['label_gap_min_pt']}-{plot_cfg['label_gap_max_pt']} pt gap")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points = ax.transData.transform(np.column_stack([xs, ys]))
    title_boxes = [text_bbox(text, renderer) for text in title_texts]
    axis_boxes = collect_axis_boxes(ax, renderer)
    axes_bounds = ax.get_window_extent(renderer)
    bound_px, zero_px = ax.transData.transform((bound_u, zero_v))
    collisions = []
    gap_report = {}
    boxes = [text_bbox(text, renderer) for text in texts]
    for i, bbox in enumerate(boxes):
        gap_pt = px_to_pt(fig, circle_rect_gap_px(bbox, points[i], radius_px))
        gaps[i] = float(gap_pt)
        gap_report[f"L{i}"] = {
            "gap_pt": float(gap_pt),
            "offset_pt": [float(offsets[i][0]), float(offsets[i][1])],
            "angle_deg": angles[i],
            "in_own_quadrant": bool(label_in_own_quadrant(bbox, points[i], bound_px, zero_px)),
        }
        ok, reason = label_is_valid(
            i, bbox, gap_pt, boxes, points, radius_px, title_boxes, axis_boxes,
            axes_bounds, plot_cfg, np.ones(N_LAYERS, dtype=bool), bound_px, zero_px,
        )
        if not ok:
            collisions.append((i, reason))
    for i, box in enumerate(title_boxes):
        for other in title_boxes[i + 1:]:
            if boxes_overlap(box, other):
                collisions.append((0, "title-title"))
        for j, point in enumerate(points):
            if circle_rect_gap_px(box, point, radius_px) < 0.0:
                collisions.append((j, "title-point"))
    return {
        "offsets": offsets,
        "gaps": gaps,
        "gap_report": gap_report,
        "collisions": collisions,
        "min_gap_pt": float(min(gaps)),
        "max_gap_pt": float(max(gaps)),
        "mean_gap_pt": float(np.mean(gaps)),
    }


def plot_figure(out_dir: Path, stem: str, single, weighted, weights, med_x, plot_boundary, plot_cfg, color_scheme: str = "color_b"):
    if np.any(single < X_DATA[0]) or np.any(single > X_DATA[-1]):
        raise ValueError("Single-layer EER falls outside the x mapping range")
    if np.any(weighted < Y_DATA[0]) or np.any(weighted > Y_DATA[-1]):
        raise ValueError("Weighted contribution falls outside the y mapping range")
    xs = transform_x(single)
    ys = transform_y(weighted)
    bound_u = float(transform_x(plot_boundary))
    med_u = float(transform_x(med_x))
    zero_v = float(transform_y(0.0))
    fig = plt.figure(figsize=tuple(plot_cfg["figsize_in"]), dpi=120)
    ax = fig.add_axes(plot_cfg["axes_rect"])
    cax = fig.add_axes(plot_cfg["cbar_rect"])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.add_patch(Rectangle((bound_u, zero_v), 1.0 - bound_u, 1.0 - zero_v, facecolor=QUAD_FACE["core"], edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((0.0, zero_v), bound_u, 1.0 - zero_v, facecolor=QUAD_FACE["complementary"], edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((0.0, 0.0), bound_u, zero_v, facecolor=QUAD_FACE["negative"], edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((bound_u, 0.0), 1.0 - bound_u, zero_v, facecolor=QUAD_FACE["disruptive"], edgecolor="none", zorder=0))
    lo, hi = float(weights.min()), float(weights.max())
    if color_scheme == "color_a":
        cmap = make_color_a_cmap()
        norm, knots_w, knots_c = make_color_a_norm(weights)
        cbar_ticks = knots_w
    else:
        cmap = make_color_b_cmap()
        norm, knots_w, knots_c = make_color_b_norm(weights)
        cbar_ticks = knots_w
    scatter = ax.scatter(
        xs, ys, c=weights, norm=norm, cmap=cmap, s=plot_cfg["scatter_size"],
        edgecolors=plot_cfg["scatter_edgecolor"], linewidths=plot_cfg["scatter_linewidth_pt"],
        alpha=1.0, zorder=3,
    )
    cbar = fig.colorbar(scatter, cax=cax)
    cbar.set_label("Mean reliability weight per layer")
    cbar.set_ticks(cbar_ticks)
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    xticks = []
    xlabels = []
    for tick, label in zip(plot_cfg["x_ticks"], plot_cfg["x_tick_labels"], strict=True):
        xticks.append(float(transform_x(tick)))
        xlabels.append(label)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels)
    ax.set_yticks(transform_y(plot_cfg["y_ticks"]))
    ax.set_yticklabels([f"{tick:g}" for tick in plot_cfg["y_ticks"]])
    axis_label_size = float(plot_cfg.get("axis_label_fontsize", AXIS_LABEL_FONTSIZE_COLOR_A))
    ax.set_xlabel("Single-layer Macro EER (%)", fontsize=axis_label_size)
    ax.set_ylabel("Size-weighted mean marginal contribution (pp)", fontsize=axis_label_size)
    ax.spines[["top", "right"]].set_visible(False)
    margin = plot_cfg["title_margin_axes"]
    title_font = FontProperties(size=plot_cfg["title_fontsize"], weight=plot_cfg["title_weight"])
    title_specs = [
        ("complementary", margin, 1.0 - margin),
        ("core", bound_u + margin, 1.0 - margin),
        ("negative", margin, zero_v - margin),
        ("disruptive", bound_u + margin, zero_v - margin),
    ]
    title_texts = []
    for key, tx, ty in title_specs:
        title_texts.append(ax.text(
            tx, ty, QUADRANTS[key], ha="left", va="top", color=QUAD_TITLE[key],
            fontproperties=title_font, zorder=2,
        ))
    label_qa = apply_gap_labels(ax, xs, ys, plot_cfg, title_texts, bound_u, zero_v)
    collisions = label_qa["collisions"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=plot_cfg["png_dpi"], facecolor="white")
    if plot_cfg.get("save_pdf", color_scheme not in PREVIEW_COLOR_SCHEMES):
        fig.savefig(out_dir / f"{stem}.pdf", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", facecolor="white")
    plt.close(fig)
    plot_w = plot_cfg["axes_rect"][2] * plot_cfg["figsize_in"][0]
    plot_h = plot_cfg["axes_rect"][3] * plot_cfg["figsize_in"][1]
    l20_display = float(transform_x(single[20]))
    return {
        "n_label_collisions": len(collisions),
        "collision_layers": [f"L{item[0]}:{item[1]}" for item in collisions],
        "label_offsets_pt": {f"L{i}": [label_qa["offsets"][i][0], label_qa["offsets"][i][1]] for i in range(N_LAYERS)},
        "label_gaps_pt": label_qa["gap_report"],
        "min_label_gap_pt": label_qa["min_gap_pt"],
        "max_label_gap_pt": label_qa["max_gap_pt"],
        "mean_label_gap_pt": label_qa["mean_gap_pt"],
        "zero_display": zero_v,
        "median_display": med_u,
        "plot_boundary_display": bound_u,
        "plot_x_boundary_eer_pct": float(plot_boundary),
        "l20_display_x": l20_display,
        "l20_inside_right_background": bool(l20_display > bound_u),
        "plot_aspect_ratio": plot_w / plot_h,
        "data_in_mapping_range": True,
        "scatter_diameter_pt": plot_cfg["scatter_diameter_pt"],
        "scatter_size": plot_cfg["scatter_size"],
        "left_region_width": bound_u,
        "right_region_width": 1.0 - bound_u,
        "bottom_region_height": zero_v,
        "top_region_height": 1.0 - zero_v,
        "labels_in_own_quadrant": all(item["in_own_quadrant"] for item in label_qa["gap_report"].values()),
        "color_scheme": color_scheme,
        "color_norm_weight_knots": [float(v) for v in knots_w],
        "color_norm_positions": [float(v) for v in knots_c],
        "colorbar_ticks": [float(v) for v in cbar_ticks],
        "axis_label_fontsize": axis_label_size,
        "mapped_weights": {f"L{i}": float(norm(weights[i])) for i in range(N_LAYERS)},
    }


def load_v2(cfg):
    rows = read_csv(Path(cfg["source_v2_layer_metrics"]))
    if len(rows) != N_LAYERS or [r["Layer"] for r in rows] != [f"L{i}" for i in range(N_LAYERS)]:
        raise ValueError("V2 layer_metrics.csv is incomplete or unordered")
    data = {
        "single": np.array([float(r["Single-layer Macro EER (%)"]) for r in rows], dtype=np.float64),
        "single_rank": np.array([int(r["Single-layer discriminability rank"]) for r in rows], dtype=np.int64),
        "weights": np.array([float(r["Original Mean Weight"]) for r in rows], dtype=np.float64),
        "weight_rank": np.array([int(r["Original Mean Weight rank"]) for r in rows], dtype=np.int64),
        "original": np.array([float(r["Original Mean Marginal Contribution (pp)"]) for r in rows], dtype=np.float64),
        "original_rank": np.array([int(r["Original contribution rank"]) for r in rows], dtype=np.int64),
        "weighted": np.array([float(r["Size-weighted Mean Marginal Contribution (pp)"]) for r in rows], dtype=np.float64),
        "weighted_rank": np.array([int(r["Size-weighted contribution rank"]) for r in rows], dtype=np.int64),
        "rank_change": np.array([int(r["Contribution rank change (original - weighted)"]) for r in rows], dtype=np.int64),
        "loo_eer": np.array([float(r["Leave-one-out Macro EER (%)"]) for r in rows], dtype=np.float64),
        "delta": np.array([float(r["Leave-one-out contribution D (pp)"]) for r in rows], dtype=np.float64),
        "v2_quadrant": [r["Quadrant"] for r in rows],
    }
    v2_corr = json.loads(Path(cfg["source_v2_correlations"]).read_text(encoding="utf-8"))
    v2_loo = json.loads(Path(cfg["source_v2_loo_json"]).read_text(encoding="utf-8"))
    v2_summary = json.loads(Path(cfg["source_v2_summary"]).read_text(encoding="utf-8"))
    corr = {
        "weight_vs_negative_single_eer": spearman_pair(data["weights"], -data["single"]),
        "weight_vs_original_contribution": spearman_pair(data["weights"], data["original"]),
        "weight_vs_weighted_contribution": spearman_pair(data["weights"], data["weighted"]),
        "negative_single_eer_vs_original_contribution": spearman_pair(-data["single"], data["original"]),
        "negative_single_eer_vs_weighted_contribution": spearman_pair(-data["single"], data["weighted"]),
        "original_vs_weighted_contribution": spearman_pair(data["original"], data["weighted"]),
    }
    loo_corr = {
        "negative_single_eer_vs_loo": spearman_pair(-data["single"], data["delta"]),
        "original_contribution_vs_loo": spearman_pair(data["original"], data["delta"]),
        "weighted_contribution_vs_loo": spearman_pair(data["weighted"], data["delta"]),
    }
    for key, item in corr.items():
        old = v2_corr["layer_level"][key]
        if item["rho"] != old["rho"] or item["p_value_two_sided"] != old["p_value_two_sided"]:
            raise ValueError(f"V2 correlation changed: {key}")
    for key, item in loo_corr.items():
        old = v2_loo["correlations"][key]
        if item["rho"] != old["rho"] or item["p_value_two_sided"] != old["p_value_two_sided"]:
            raise ValueError(f"V2 leave-one-out correlation changed: {key}")
    if v2_summary["highest_weighted_layer"] != "L17" or v2_summary["lowest_weighted_layer"] != "L4":
        raise ValueError("Unexpected V2 contribution extrema")
    return data, corr, loo_corr, v2_corr, v2_loo, v2_summary


def group_stats(indices, data, signs, quadrants):
    idx = np.asarray(indices, dtype=np.int64)
    quad_counts = {key: 0 for key in QUADRANTS}
    for i in idx:
        quad_counts[quadrants[i]] += 1
    n_neg = int(sum(signs[i] == "negative" for i in idx))
    n_pos = int(sum(signs[i] == "positive" for i in idx))
    return {
        "layers": [f"L{i}" for i in idx],
        "n_layers": int(len(idx)),
        "mean_single_eer_pct": float(data["single"][idx].mean()),
        "mean_weighted_contribution_pp": float(data["weighted"][idx].mean()),
        "mean_original_weight": float(data["weights"][idx].mean()),
        "sum_original_weight": float(data["weights"][idx].sum()),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_zero": int(sum(signs[i] == "zero" for i in idx)),
        "negative_ratio": float(n_neg / len(idx)),
        "mean_loo_delta_pp": float(data["delta"][idx].mean()),
        "n_loo_positive": int(np.sum(data["delta"][idx] > 0)),
        "n_loo_negative": int(np.sum(data["delta"][idx] < 0)),
        "quadrant_counts": quad_counts,
    }


def quadrant_loo_stats(quad_layers, delta, weighted):
    out = {}
    for key, idxs in quad_layers.items():
        if not idxs:
            out[key] = {
                "layers": [], "n_layers": 0, "mean_loo_delta_pp": None,
                "n_loo_positive": 0, "n_loo_negative": 0, "n_loo_zero": 0, "mean_weighted_pp": None,
            }
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        out[key] = {
            "layers": [f"L{i}" for i in idxs],
            "n_layers": len(idxs),
            "mean_loo_delta_pp": float(delta[arr].mean()),
            "n_loo_positive": int(np.sum(delta[arr] > 0)),
            "n_loo_negative": int(np.sum(delta[arr] < 0)),
            "n_loo_zero": int(np.sum(delta[arr] == 0)),
            "mean_weighted_pp": float(weighted[arr].mean()),
            "loo_delta_pp": {f"L{i}": float(delta[i]) for i in idxs},
        }
    return out


def render_report(result, plot_cfg) -> str:
    layers = result["layers"]
    corr = result["correlations"]
    groups = result["groups"]
    loo = result["loo"]
    weighted = np.array([row["weighted"] for row in layers])
    original = np.array([row["original"] for row in layers])
    single = np.array([row["single"] for row in layers])
    delta = np.array([row["loo_delta"] for row in layers])
    best_w = int(np.argmax(weighted))
    worst_w = int(np.argmin(weighted))
    neg = [i for i, row in enumerate(layers) if row["sign"] == "negative"]
    pos = [i for i, row in enumerate(layers) if row["sign"] == "positive"]
    improved = [i for i, row in enumerate(layers) if row["rank_change"] > 0]
    declined = [i for i, row in enumerate(layers) if row["rank_change"] < 0]
    unchanged = [i for i, row in enumerate(layers) if row["rank_change"] == 0]
    shallow, later = groups["shallow"], groups["later"]
    fig_rel = f"../figures/seed42_v3/{result['figure_stem']}.png"
    lines = [
        "# FS-LPRF Seed 42 规模加权平均边际贡献分析（四象限图 V3）",
        "",
        "## 1. 实验目的",
        "",
        "在已完成的 Seed 42 规模加权平均边际贡献 V3 结果上，保持贡献公式、数值、排名、相关性和四象限归属不变，正式采用连续蓝色渐变与分段线性颜色归一化绘制四象限图。本次不重新训练模型，不重新提取特征，不重新测试，也不重新穷举组合。",
        "",
        "## 2. 原统计方案及调整原因",
        "",
        "原方案对目标层 i 计算 C(i,k) = Mean[EER(S) − EER(S ∪ {i})]，其中 |S| = k，k = 1…24，再取 C_original(i) = Σ C(i,k) / 24。该平均对 24 种已有组合规模赋予相同权重。",
        "",
        "由于组合内部等权融合，新加入一层在融合分数中的权重为 1/(k+1)，已有组合越大，该层对融合分数的直接份额越小。同时，小规模组合上的边际贡献绝对值通常更大，等权平均会使小规模结果对最终贡献产生较强影响。因此规模加权方案提高较大规模组合的统计权重，用于观察大规模融合场景下的层级贡献。该加权是统计策略，并不宣称能够精确抵消 EER 的非线性变化。",
        "",
        "## 3. 规模加权公式与保持不变的统计量",
        "",
        "规模权重定义为 w(k) = (k+1) / Σ_{j=1}^{24} (j+1)。因为 2+3+…+25 = 324，所以 w(k) = (k+1)/324，权重和为 1。",
        "",
        "C_weighted(i) = Σ_{k=1}^{24} w(k) C(i,k) = [2 C(i,1) + 3 C(i,2) + … + 25 C(i,24)] / 324。",
        "",
        "k 表示加入目标层之前已有的层数；继续排除空组合，不包含 k = 0。不引入标准 Shapley 值，不以平均排名代替贡献数值，也不再按各规模的组合数量加权。贡献单位仍为百分点（pp）；正值表示加入该层后平均降低 Macro EER，负值表示平均提高 Macro EER。",
        "",
        "本次修订没有改动上述公式。全部 25 层的单层 Macro EER、原始可靠性权重、原方案贡献、规模加权贡献、贡献排名、原有 Spearman 相关以及 V3 四象限归属，均与修改前的 V3 结果逐项一致。此次修改仅涉及正式图表的颜色映射与描边。",
        "",
        "## 4. 数据来源及关键实验协议",
        "",
        "- 方法：FS-LPRF 手工可靠性权重主方法；checkpoint：`codec_offline_v1/step_4000.pt`。",
        "- Checkpoint SHA-256：`c6bd89d2b793998944bb110b25a3e1fcb3352ff93780026a174332075936248b`。",
        "- 数据与协议：ASVspoof5 Track 1 Eval，Attack-aware 10-shot，Seed 42，A17–A32，L0–L24。",
        "- 原始穷举：33,554,431 个非空组合；组合内部等权融合；指标为 Macro EER。",
        "- 本次直接复用 V2 已保存的逐层指标、分规模贡献、相关性和逐层移除一致性结果，未重新计算任何组合 EER。",
        "- 逐层移除结果来自同一实验目录体系中已完成的正式可靠性加权模型分析。本次未重新运行逐层移除。",
        "- 两次实验共享 Seed 42、同一 checkpoint、同一 Support/Query 清单和同一批测试样本；完整模型 Macro EER 均为 7.2613338832%。",
        "- 穷举组合内部使用等权融合，正式模型逐层移除使用原始可靠性权重并在移除后重新归一化。二者属于同一模型、同一批测试样本上的不同融合统计。",
        "- 本次为 Seed 42 单种子分析。规模加权贡献与主方法原始可靠性权重属于不同概念，该指标不属于标准 Shapley 值。",
        "",
        "## 5. 全部 25 层的指标与排名",
        "",
        "单层判别能力排名按 Macro EER 从低到高；贡献排名与可靠性权重排名按数值从高到低。排名变化 = 原方案贡献排名 − 新方案贡献排名，正值表示新方案中相对名次上升。四象限按本次 V3 规则划分。",
        "",
        "| Layer | 单层 Macro EER (%) | 单层排名 | 原始平均权重 | 权重排名 | 原方案贡献 (pp) | 原方案排名 | 规模加权贡献 (pp) | 新方案排名 | 排名变化 | 正负性 | 四象限 | 逐层移除贡献 D (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for row in layers:
        lines.append(
            f"| {row['layer']} | {row['single']:.4f} | {row['single_rank']} | {row['weight']:.5f} | "
            f"{row['weight_rank']} | {row['original']:+.4f} | {row['original_rank']} | "
            f"{row['weighted']:+.4f} | {row['weighted_rank']} | {row['rank_change']:+d} | "
            f"{row['sign']} | {row['quadrant']} | {row['loo_delta']:+.4f} |"
        )
    lines.extend([
        "",
        "完整精度见 [`layer_metrics.csv`](../results/seed42_v3/layer_metrics.csv)。展示值四舍五入，分类、排名和方向判断均按原始精度计算。",
        "",
        "## 6. 原方案与新方案结果对比",
        "",
        f"- 原方案贡献最高为 L{int(np.argmax(original))}（{original.max():+.4f} pp），最低为 L{int(np.argmin(original))}（{original.min():+.4f} pp）。",
        f"- 规模加权贡献最高为 L{best_w}（{weighted[best_w]:+.4f} pp），最低为 L{worst_w}（{weighted[worst_w]:+.4f} pp）。",
        f"- 原方案负贡献层：{layer_join([i for i, v in enumerate(original) if v < 0])}。",
        f"- 规模加权负贡献层：{layer_join(neg)}。",
        f"- 规模加权正贡献层：{layer_join(pos)}。",
        f"- 贡献排名上升的层：{layer_join(improved)}；下降的层：{layer_join(declined)}；不变的层：{layer_join(unchanged)}。",
        "- 规模加权后，各层贡献的绝对值整体小于原等权平均，因为较大规模上的边际贡献数值通常更接近 0。比较时应同时看符号、相对排名和与单层能力的关系，不宜直接对比新旧贡献的绝对幅度。",
        "",
        "## 7. 原有 Spearman 相关性分析",
        "",
        "单层能力使用 −EER，数值越大表示单层判别能力越强。下列系数与 V2 完全相同，只描述本实验中的层间排序关联，不解释为因果关系。",
        "",
        f"- 原始平均可靠性权重与单层判别能力：{fmt_rho(corr['weight_vs_negative_single_eer'])}。",
        f"- 原始平均可靠性权重与原方案平均边际贡献：{fmt_rho(corr['weight_vs_original_contribution'])}。",
        f"- 原始平均可靠性权重与规模加权贡献：{fmt_rho(corr['weight_vs_weighted_contribution'])}。",
        f"- 单层判别能力与原方案平均边际贡献：{fmt_rho(corr['negative_single_eer_vs_original_contribution'])}。",
        f"- 单层判别能力与规模加权贡献：{fmt_rho(corr['negative_single_eer_vs_weighted_contribution'])}。",
        f"- 原方案贡献与规模加权贡献：{fmt_rho(corr['original_vs_weighted_contribution'])}。",
        "",
        "## 8. 不同组合规模下的贡献变化",
        "",
        "单层判别能力与分规模边际贡献的 Spearman 系数从 k = 1 的 +0.9815 变化到 k = 24 的 +0.6923。完整序列见 [`size_rank_and_correlation.csv`](../results/seed42_v3/size_rank_and_correlation.csv)。",
        "",
        "- 小规模组合（k = 1…3）平均贡献较高的层：L17, L18, L16, L14, L13, L19, L10, L15。这些层在已有组合很少时，加入后对 Macro EER 的平均改善更明显。",
        "- 随组合规模增加、相对贡献排名上升较明显的层：L23 (k=1 rank 21 → k=24 rank 7), L0 (k=1 rank 22 → k=24 rank 13), L22 (k=1 rank 16 → k=24 rank 10), L1 (k=1 rank 23 → k=24 rank 17), L2 (k=1 rank 24 → k=24 rank 19), L20 (k=1 rank 13 → k=24 rank 9)。",
        "- 贡献由正转负的层：L4, L5, L6, L7, L21, L24。",
        "- L11 的分规模贡献排名从 k = 1 的第 9 名变为 k = 24 的第 16 名；原方案总排名第 12，规模加权方案第 13。",
        f"- L23 的分规模贡献排名从 k = 1 的第 21 名变为 k = 24 的第 7 名；原方案总排名第 18，规模加权方案第 15。L23 单层 Macro EER 为 {single[23]:.4f}%，单层能力弱，但在较大组合中的相对贡献排名高于小规模情形。",
        f"- L21 的原始平均可靠性权重为 {layers[21]['weight']:.5f}，权重排名第 {layers[21]['weight_rank']}；原方案贡献 {layers[21]['original']:+.4f} pp（排名第 {layers[21]['original_rank']}），规模加权贡献 {layers[21]['weighted']:+.4f} pp（排名第 {layers[21]['weighted_rank']}）。权重最高与联合贡献并不一致。",
        "",
        "## 9. 四象限划分依据及本次边界调整",
        "",
        "统计分类继续使用单层 Macro EER 中位数作为横轴分界，纵轴继续使用规模加权平均边际贡献 0 pp 作为分界。EER 等于中位数的层统一归入右侧，使 25 层都落入四个象限之一。若未来出现贡献恰好为零的层，则单独标记为零贡献边界层。分类使用完整精度，不依据四舍五入后的展示值，也不对任何单层编写特殊判断。",
        "",
        f"- 单层 Macro EER 中位数：{result['median_single_eer_pct']:.12f}%。该值等于按单层 EER 从低到高排序后的第 13 名。",
        f"- L20 的规模加权贡献为 {weighted[20]:+.4f} pp，按“单层 EER ≤ 中位数且贡献 > 0”归入第一象限。",
        "- 纵轴分界：0 pp。本次没有层的规模加权贡献恰好为 0。",
        f"- 绘图背景的左右分界值：{result['plot_x_boundary_eer_pct']:.12f}%。该值按完整精度计算为第 13 名与第 14 名单层 Macro EER 的中点，只用于散点图背景着色，不是统计中位数，也不改变任何层的真实坐标或分类结果。",
        "- 主绘图区左右宽度按约 45% 和 55% 分配，上下高度按约 65% 和 35% 分配。该比例通过同一套分段线性映射实现，散点、背景和刻度使用相同坐标。",
        "",
        "四个象限定义为：",
        "",
        "- 第一象限（右上）Core discriminative layers / 核心判别层：单层 EER ≤ 单层 EER 中位数，且规模加权贡献 > 0。",
        "- 第二象限（左上）Complementary candidates / 潜在互补层：单层 EER > 单层 EER 中位数，且规模加权贡献 > 0。这里只作为潜在互补候选，不宣称已经证实具体互补机制。",
        "- 第三象限（左下）Negative contributors / 负贡献层：单层 EER > 单层 EER 中位数，且规模加权贡献 < 0。",
        "- 第四象限（右下）Potentially disruptive layers / 潜在干扰型层：单层 EER ≤ 单层 EER 中位数，且规模加权贡献 < 0。不得直接解释为已经证实的信息冗余或特定干扰机制。",
        "",
        "## 10. 新四象限分类结果",
        "",
        f"- 第一象限 Core discriminative layers：{layer_join(result['quadrants']['core'])}，共 {len(result['quadrants']['core'])} 层。",
        f"- 第二象限 Complementary candidates：{layer_join(result['quadrants']['complementary'])}，共 {len(result['quadrants']['complementary'])} 层。",
        f"- 第三象限 Negative contributors：{layer_join(result['quadrants']['negative'])}，共 {len(result['quadrants']['negative'])} 层。",
        f"- 第四象限 Potentially disruptive layers：{layer_join(result['quadrants']['disruptive'])}，共 {len(result['quadrants']['disruptive'])} 层。",
        f"- 零贡献边界层：{layer_join(result['quadrants']['zero_boundary'])}，共 {len(result['quadrants']['zero_boundary'])} 层。",
        "",
        "相对 V2，唯一分类变化是 L20 由 boundary 归入第一象限。其余 24 层的象限归属保持不变。",
        "",
        "## 11. 新四象限散点图及图注",
        "",
        f"![Seed 42 规模加权贡献四象限图]({fig_rel})",
        "",
        "绘图说明：横纵轴均使用连续单调的分段线性尺度。横轴绘图背景分界值采用单层 EER 排名第 13 名和第 14 名的中点。纵轴以 0 pp 为正负贡献分界。散点颜色代表原始平均可靠性权重。颜色使用分段线性归一化和连续蓝色渐变，以提高权重密集区间的辨识度。0.04 为 25 层等权融合时的参考权重。完整坐标与颜色映射参数保存在绘图配置文件中。",
        "",
        "建议图注：Scatter plot of 25 layers for FS-LPRF Seed 42. The horizontal axis is single-layer Macro EER (%) and is mapped so that lower EER appears farther right. The vertical axis is the size-weighted mean marginal contribution (pp). Both axes use continuous strictly monotonic piecewise-linear scales. The plotted left/right background split is the midpoint between the rank-13 and rank-14 single-layer EER values. The vertical split is 0 pp. Point colour encodes the original mean reliability weight per layer. Colour uses piecewise-linear normalisation and a continuous blue gradient to improve discrimination in the dense weight range; darker blue indicates a higher weight. The value 0.04 is the reference weight of 25-layer equal-weight fusion. Statistical quadrants are classified by the median single-layer EER and by a size-weighted contribution of 0 pp; layers whose single-layer EER equals the median are assigned to the right-hand quadrants. Empty quadrants are retained.",
        "",
        "## 12. 各象限的结果统计与解释",
        "",
        f"第一象限包含 {layer_join(result['quadrants']['core'])}，共 {len(result['quadrants']['core'])} 层，均具有正向平均边际贡献。这些层的单层 Macro EER 不超过中位数，是当前统计下同时具备较强独立判别能力和正向平均融合贡献的主体。L20 的单层 EER 等于中位数，贡献为正，因此计入第一象限；图中其散点位于绘图背景分界右侧，完整落在第一象限背景内。",
        "",
        f"第二象限包含 {layer_join(result['quadrants']['complementary'])}。L0、L6、L22、L23 的单层 EER 高于中位数，但规模加权贡献为正。其中 L0 与 L23 的单层判别能力较弱，但仍具有正向平均边际贡献；L6 与 L22 更接近中位数附近。这些层只作为潜在互补候选，不能据此确认具体声学互补机制。",
        "",
        f"第三象限包含 {layer_join(result['quadrants']['negative'])}。这些层单层能力相对较弱，规模加权贡献为负。L1–L5、L7 属于浅层；L21、L24 属于高层。L21 的原始可靠性权重最高，但规模加权贡献为负，说明权重排序不能直接代替融合贡献。",
        "",
        "第四象限为空。这是当前实验的真实观察结果：没有出现“单层 EER 不超过中位数、同时规模加权贡献为负”的层。这一空象限只描述当前划分结果，不能外推为所有种子或所有融合规则下都不存在此类层。",
        "",
        "## 13. 与正式模型逐层移除实验的一致性分析",
        "",
        "正式模型逐层移除贡献定义为 D(i) = EER_without_i − EER_full，单位为 pp。D(i) > 0 表示移除该层后 EER 升高，该层在完整可靠性加权模型中具有正向作用；D(i) < 0 表示移除该层后 EER 降低。该符号方向与规模加权贡献保持一致。",
        "",
        "该分析属于同一模型、同一批测试样本下的内部一致性分析，不能作为独立泛化验证，也不能将逐层移除结果视为绝对真实的层重要性标签。此外，穷举贡献来自组合内部等权融合，逐层移除来自正式可靠性加权融合，二者回答的是相近但不完全相同的问题。",
        "",
        "- 完整模型 Macro EER：7.2613338832%。",
        f"- 单层判别能力（−EER）与逐层移除贡献：{fmt_rho(loo['correlations']['negative_single_eer_vs_loo'])}。",
        f"- 原方案平均边际贡献与逐层移除贡献：{fmt_rho(loo['correlations']['original_contribution_vs_loo'])}。",
        f"- 规模加权平均边际贡献与逐层移除贡献：{fmt_rho(loo['correlations']['weighted_contribution_vs_loo'])}。",
        "",
        "在本种子和本测试协议下，规模加权贡献与逐层移除贡献的排序相关高于原方案平均贡献，也高于单层判别能力。该结果说明规模加权统计与正式模型逐层移除的层间排序更为接近，但仍只是内部一致性，不是独立验证。",
        "",
        "## 14. 贡献方向一致率及不一致层",
        "",
        f"- 原方案平均贡献与逐层移除贡献的正负方向一致：{loo['original_agree_n']}/25（{loo['original_agree_n'] / 25:.0%}）。方向不一致的层：{layer_join(loo['original_mismatch'])}。",
        f"- 规模加权贡献与逐层移除贡献的正负方向一致：{loo['weighted_agree_n']}/25（{loo['weighted_agree_n'] / 25:.0%}）。方向不一致的层：{layer_join(loo['weighted_mismatch'])}。",
        f"- 规模加权贡献为负且移除后正式模型 EER 下降的层：{layer_join(loo['weighted_neg_and_loo_neg'])}。",
        f"- 规模加权贡献为正且移除后正式模型 EER 上升的层：{layer_join(loo['weighted_pos_and_loo_pos'])}。",
        "",
        f"8 个规模加权负贡献层 {layer_join(neg)} 的逐层移除贡献均为负，即移除这些层后正式模型 Macro EER 下降。该方向一致只说明两种统计在这些层上同号，不能直接推出删除它们一定能改善最终系统，也不能把逐层移除当作真实标签。",
        "",
        "规模加权贡献与逐层移除方向不一致的层为 L6、L9、L11、L12：",
        "",
        f"- L6：规模加权贡献 {weighted[6]:+.4f} pp，逐层移除贡献 {delta[6]:+.4f} pp。",
        f"- L9：规模加权贡献 {weighted[9]:+.4f} pp，逐层移除贡献 {delta[9]:+.4f} pp。",
        f"- L11：规模加权贡献 {weighted[11]:+.4f} pp，逐层移除贡献 {delta[11]:+.4f} pp。",
        f"- L12：规模加权贡献 {weighted[12]:+.4f} pp，逐层移除贡献 {delta[12]:+.4f} pp。",
        "",
        "各象限中正式模型逐层移除贡献的分布如下。",
        "",
        "| 象限 | 层 | 平均 D (pp) | D>0 层数 | D<0 层数 |",
        "|---|---|---:|---:|---:|",
    ])
    for key, title in (
        ("core", "第一象限 核心判别层"),
        ("complementary", "第二象限 潜在互补层"),
        ("negative", "第三象限 负贡献层"),
        ("disruptive", "第四象限 潜在干扰型层"),
        ("zero_boundary", "零贡献边界"),
    ):
        item = loo["quadrant_loo"][key]
        if key == "zero_boundary" and item["n_layers"] == 0:
            continue
        mean = "—" if item["mean_loo_delta_pp"] is None else f"{item['mean_loo_delta_pp']:+.4f}"
        lines.append(
            f"| {title} | {', '.join(item['layers']) if item['layers'] else '无'} | {mean} | "
            f"{item['n_loo_positive']} | {item['n_loo_negative']} |"
        )
    lines.extend([
        "",
        "第一象限中多数层的逐层移除贡献为正，但 L9、L11、L12 为负；L20 的逐层移除贡献为正。第二象限中 L0、L22、L23 的逐层移除贡献为正，L6 为负。第三象限 8 层的逐层移除贡献全部为负。第四象限为空。",
        "",
        "## 15. 浅层、中层、高层的分组对比",
        "",
        "分组为探索性分析。L0 是 post_features，并非 Transformer 层。本次不执行浅层移除，也不修改主方法。浅层 L0–L7 中有 6 层为负贡献、2 层为正贡献，不能将浅层全部描述为负贡献层。",
        "",
        "| 分组 | 层 | 平均单层 EER (%) | 平均规模加权贡献 (pp) | 平均原始权重 | 正贡献层数 | 负贡献层数 | 负贡献占比 | 平均逐层移除贡献 (pp) | 四象限分布 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for key, title in (("shallow", "浅层 L0–L7"), ("middle", "中层 L8–L16"), ("high", "高层 L17–L24"), ("later", "L8–L24")):
        g = groups[key]
        dist = ", ".join(f"{name} {count}" for name, count in g["quadrant_counts"].items() if count)
        lines.append(
            f"| {title} | {', '.join(g['layers'])} | {g['mean_single_eer_pct']:.4f} | "
            f"{g['mean_weighted_contribution_pp']:+.4f} | {g['mean_original_weight']:.5f} | "
            f"{g['n_positive']} | {g['n_negative']} | {g['negative_ratio']:.2%} | "
            f"{g['mean_loo_delta_pp']:+.4f} | {dist} |"
        )
    lines.extend([
        "",
        f"L0–L7 中负贡献层 {shallow['n_negative']} 个，正贡献层 {shallow['n_positive']} 个，负贡献占比 {shallow['negative_ratio']:.2%}；"
        f"L8–L24 中负贡献层 {later['n_negative']} 个，负贡献占比 {later['negative_ratio']:.2%}。"
        f"L0–L7 的平均单层 EER 为 {shallow['mean_single_eer_pct']:.4f}%，平均规模加权贡献为 {shallow['mean_weighted_contribution_pp']:+.4f} pp；"
        f"L8–L24 的平均单层 EER 为 {later['mean_single_eer_pct']:.4f}%，平均规模加权贡献为 {later['mean_weighted_contribution_pp']:+.4f} pp。"
        "浅层平均贡献为负，中高层平均贡献为正。",
        "",
        "## 16. 关键发现",
        "",
        f"1. 规模加权贡献数值与排名保持不变：最高为 L{best_w}，最低为 L{worst_w}；负贡献层为 {layer_join(neg)}。",
        f"2. 按本次边界规则，第一象限 {len(result['quadrants']['core'])} 层，第二象限 {len(result['quadrants']['complementary'])} 层，第三象限 {len(result['quadrants']['negative'])} 层，第四象限为空。",
        "3. L0、L6、L22、L23 仍为潜在互补层。L0 和 L23 的单层判别能力较弱，但仍具有正向平均边际贡献。",
        "4. L21 仍是原始可靠性权重最高的层，但规模加权贡献为负，且移除 L21 后正式模型 EER 下降。",
        f"5. 规模加权贡献与逐层移除贡献的 Spearman 相关为 {fmt_rho(loo['correlations']['weighted_contribution_vs_loo'])}，方向一致率为 {loo['weighted_agree_n']}/25。",
        "6. 浅层负贡献占比高于中高层，浅层平均贡献为负。该差异支持后续开展浅层移除消融，但不能直接证明删除浅层一定会改善主方法性能。",
        "",
        "## 17. 规模加权贡献指标的合理性、局限及后续浅层移除依据",
        "",
        "- 规模加权贡献继续使用已确定公式。本次只更新正式图表的颜色映射与描边，所有实际贡献数值和四象限归属均保持不变。",
        "- 零贡献分界能够区分正向平均贡献和负向平均贡献。统计分类仍将中位数上的层归入右侧；绘图背景分界取第 13 名与第 14 名单层 EER 的中点，使该层在图中完整位于右侧背景内。",
        "- 该指标来自组合内部等权融合的穷举统计，不是主方法的原始可靠性权重，也不是标准 Shapley 值。",
        "- 与逐层移除结果的相关和方向一致率，只说明同一模型、同一批测试样本上的内部一致性。逐层移除结果不是绝对真实的层重要性标签，也不能替代独立测试。",
        "- 结果来自 Seed 42 单一种子、同一测试协议，不能外推为跨种子或跨数据集结论。",
        "- 第二象限只表示潜在互补候选。第四象限为空，只说明当前划分下没有同时满足“单层较强、平均贡献为负”的层。",
        "- 浅层平均表现较弱、负贡献占比较高，并且 8 个规模加权负贡献层在正式模型中移除后 EER 均下降，这些结果为后续保留 L8–L24、移除 L0–L7 的消融实验提供了探索性依据。当前结果不能直接证明删除浅层能够改善正式模型性能；L0 与 L6 仍为正贡献，正式结论仍需独立消融实验。",
        "",
    ])
    return "\n".join(lines)


def package_results(cfg, out_dir: Path, members, replace_existing: bool = False):
    archive = Path(cfg["package_path"])
    if archive.exists() and not replace_existing:
        raise FileExistsError(f"Refusing to overwrite existing archive: {archive}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".size_weighted_v3_archive_", dir=archive.parent) as tmp:
        partial = Path(tmp) / archive.name
        subprocess.run(["tar", "-I", "zstd -T2 -3", "-cf", str(partial), "-C", str(out_dir), *members], check=True)
        subprocess.run(["zstd", "-q", "-t", str(partial)], check=True)
        listing = subprocess.check_output(["tar", "-I", "zstd", "-tf", str(partial)], text=True).splitlines()
        files = [name for name in listing if name and not name.endswith("/")]
        if sorted(files) != sorted(members):
            raise ValueError(f"Archive member list mismatch: {files}")
        extract_dir = Path(tmp) / "extract"
        extract_dir.mkdir()
        subprocess.run(["tar", "-I", "zstd", "-xf", str(partial), "-C", str(extract_dir)], check=True)
        report = extract_dir / "reports" / cfg["report_name"]
        figure = extract_dir / "figures" / "seed42_v3" / f"{cfg['figure_stem']}.png"
        if not report.is_file() or not figure.is_file():
            raise ValueError("Extracted archive is missing the report or figure")
        text = report.read_text(encoding="utf-8")
        rel = f"](../figures/seed42_v3/{cfg['figure_stem']}.png)"
        if rel not in text:
            raise ValueError("Report figure relative path is missing")
        required = [
            f"reports/{cfg['report_name']}",
            "results/seed42_v3/layer_metrics.csv",
            "results/seed42_v3/quadrant_classification.csv",
            "results/seed42_v3/contribution_by_size.csv",
            "results/seed42_v3/correlations.json",
            "results/seed42_v3/loo_consistency.csv",
            "results/seed42_v3/loo_consistency.json",
            "results/seed42_v3/quadrant_group_summary.json",
            "results/seed42_v3/plot_data.csv",
            "config/seed42_v3/plot_config.json",
            "config/seed42_v3/analysis_config.json",
            f"figures/seed42_v3/{cfg['figure_stem']}.png",
            f"figures/seed42_v3/{cfg['figure_stem']}.pdf",
            f"figures/seed42_v3/{cfg['figure_stem']}.svg",
            "scripts/size_weighted_contribution_v3.py",
            "scripts/size_weighted_contribution.py",
        ]
        for name in required:
            if not (extract_dir / name).is_file():
                raise ValueError(f"Missing required packaged file: {name}")
        if archive.exists() and replace_existing:
            archive.unlink()
        os.link(partial, archive)
    subprocess.run(["zstd", "-q", "-t", str(archive)], check=True)
    return {
        "path": str(archive),
        "bytes": archive.stat().st_size,
        "sha256": sha256_file(archive),
        "members": members,
        "zstd_test": "passed",
        "extract_verified": True,
        "report_figure_link_verified": True,
    }


def refuse_if_exists(paths):
    existing = [str(path) for path in paths if Path(path).exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing outputs: " + ", ".join(existing))


def run(cfg_path: Path, preview_dir: Path | None = None, update_existing: bool = False, skip_package: bool = False) -> dict:
    started = time.perf_counter()
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    results_dir = out_dir / cfg["results_subdir"]
    figures_dir = out_dir / cfg["figures_subdir"]
    reports_dir = out_dir / "reports"
    config_dir = out_dir / cfg["config_subdir"]
    logs_dir = out_dir / cfg["logs_subdir"]
    scripts_dir = out_dir / "scripts"
    report_path = reports_dir / cfg["report_name"]
    package_path = Path(cfg["package_path"])
    if preview_dir is None:
        if update_existing:
            missing = [str(path) for path in (results_dir, figures_dir, config_dir, logs_dir, report_path, package_path) if not Path(path).exists()]
            if missing:
                raise FileNotFoundError("V3 update requires existing outputs: " + ", ".join(missing))
        else:
            refuse_if_exists([
                results_dir, figures_dir, config_dir, logs_dir, report_path, package_path,
                scripts_dir / "size_weighted_contribution_v3.py",
            ])
        for folder in (results_dir, figures_dir, reports_dir, config_dir, logs_dir, scripts_dir):
            folder.mkdir(parents=True, exist_ok=True)
        status_path = logs_dir / "run_status.json"
        write_json(status_path, {"status": "running", "started_at": now(), "stage": "load"})
    else:
        preview_dir.mkdir(parents=True, exist_ok=True)
        status_path = preview_dir / "run_status.json"

    log("Loading V2 statistics and applying the V3 boundary rule")
    data, corr, loo_corr, v2_corr, v2_loo, v2_summary = load_v2(cfg)
    single, weighted, original, rel_weights, delta = (
        data["single"], data["weighted"], data["original"], data["weights"], data["delta"]
    )
    med_x, quadrants = classify_v3(single, weighted)
    signs = [sign_label(v) for v in weighted]
    layers = []
    for i in range(N_LAYERS):
        layers.append({
            "layer": f"L{i}",
            "single": float(single[i]),
            "single_rank": int(data["single_rank"][i]),
            "weight": float(rel_weights[i]),
            "weight_rank": int(data["weight_rank"][i]),
            "original": float(original[i]),
            "original_rank": int(data["original_rank"][i]),
            "weighted": float(weighted[i]),
            "weighted_rank": int(data["weighted_rank"][i]),
            "rank_change": int(data["rank_change"][i]),
            "sign": signs[i],
            "quadrant": quadrants[i],
            "loo_eer": float(data["loo_eer"][i]),
            "loo_delta": float(delta[i]),
        })
    quad_layers = {key: [i for i, label in enumerate(quadrants) if label == key] for key in QUADRANTS}
    groups = {name: group_stats(idx, data, signs, quadrants) for name, idx in GROUPS.items()}
    original_agree = [i for i in range(N_LAYERS) if sign_label(original[i]) == sign_label(delta[i])]
    weighted_agree = [i for i in range(N_LAYERS) if signs[i] == sign_label(delta[i])]
    loo = {
        "correlations": loo_corr,
        "original_agree_n": len(original_agree),
        "weighted_agree_n": len(weighted_agree),
        "original_mismatch": [i for i in range(N_LAYERS) if i not in original_agree],
        "weighted_mismatch": [i for i in range(N_LAYERS) if i not in weighted_agree],
        "weighted_neg_and_loo_neg": [i for i in range(N_LAYERS) if weighted[i] < 0 and delta[i] < 0],
        "weighted_pos_and_loo_pos": [i for i in range(N_LAYERS) if weighted[i] > 0 and delta[i] > 0],
        "quadrant_loo": quadrant_loo_stats(quad_layers, delta, weighted),
    }
    plot_boundary, rank13, rank14 = plot_x_boundary(single)
    configure_x_mapping(plot_boundary)
    plot_cfg = default_plot_cfg(med_x, plot_boundary)
    plot_cfg["figure_stem"] = cfg["figure_stem"]
    plot_cfg["plot_x_boundary_rank13_layer"] = f"L{rank13}"
    plot_cfg["plot_x_boundary_rank14_layer"] = f"L{rank14}"
    plot_cfg["plot_x_boundary_rank13_eer_pct"] = float(single[rank13])
    plot_cfg["plot_x_boundary_rank14_eer_pct"] = float(single[rank14])
    knots_w, knots_c = color_b_weight_knots(rel_weights)
    plot_cfg["color_norm_weight_knots"] = knots_w
    plot_cfg["color_norm_positions"] = knots_c
    plot_cfg["colorbar_ticks"] = knots_w
    plot_cfg["w_min"] = float(rel_weights.min())
    plot_cfg["w_max"] = float(rel_weights.max())
    plot_cfg["save_pdf"] = True
    result = {
        "layers": layers,
        "correlations": corr,
        "groups": groups,
        "quadrants": quad_layers,
        "median_single_eer_pct": med_x,
        "plot_x_boundary_eer_pct": plot_boundary,
        "plot_x_boundary_rank13_layer": f"L{rank13}",
        "plot_x_boundary_rank14_layer": f"L{rank14}",
        "figure_stem": cfg["figure_stem"],
        "loo": loo,
    }
    target_fig_dir = preview_dir if preview_dir is not None else figures_dir
    log("Drawing V3 four-quadrant figure")
    plot_qa = plot_figure(
        target_fig_dir, cfg["figure_stem"], single, weighted, rel_weights, med_x, plot_boundary, plot_cfg
    )
    if preview_dir is not None:
        write_json(preview_dir / "plot_qa.json", plot_qa)
        write_json(preview_dir / "preview_summary.json", {
            "quadrants": {key: [f"L{i}" for i in idxs] for key, idxs in quad_layers.items()},
            "plot_qa": plot_qa,
        })
        log(f"Preview written to {preview_dir}; collisions={plot_qa['n_label_collisions']}")
        return {"preview": True, "plot_qa": plot_qa, "quadrants": result["quadrants"]}

    write_json(status_path, {"status": "running", "started_at": now(), "stage": "write"})
    write_csv(
        results_dir / "layer_metrics.csv",
        (
            "Layer", "Single-layer Macro EER (%)", "Single-layer discriminability rank",
            "Original Mean Weight", "Original Mean Weight rank",
            "Original Mean Marginal Contribution (pp)", "Original contribution rank",
            "Size-weighted Mean Marginal Contribution (pp)", "Size-weighted contribution rank",
            "Contribution rank change (original - weighted)", "Weighted contribution sign", "Quadrant",
            "Leave-one-out Macro EER (%)", "Leave-one-out contribution D (pp)",
        ),
        [
            (
                row["layer"], row["single"], row["single_rank"], row["weight"], row["weight_rank"],
                row["original"], row["original_rank"], row["weighted"], row["weighted_rank"],
                row["rank_change"], row["sign"], row["quadrant"], row["loo_eer"], row["loo_delta"],
            )
            for row in layers
        ],
    )
    write_csv(
        results_dir / "quadrant_classification.csv",
        (
            "Layer", "Single-layer Macro EER (%)", "Median single-layer Macro EER (%)",
            "Size-weighted Mean Marginal Contribution (pp)", "Y split (pp)",
            "Quadrant", "Quadrant English", "Quadrant Chinese", "Boundary reason",
        ),
        [
            (
                row["layer"], row["single"], med_x, row["weighted"], 0.0, row["quadrant"],
                QUADRANTS[row["quadrant"]], QUAD_CN[row["quadrant"]],
                "zero_contribution" if row["weighted"] == 0.0 else (
                    "median_single_eer_assigned_right" if row["single"] == med_x else ""
                ),
            )
            for row in layers
        ],
    )
    shutil.copy2(cfg["source_v2_contribution_by_size"], results_dir / "contribution_by_size.csv")
    shutil.copy2(cfg["source_v2_size_rank"], results_dir / "size_rank_and_correlation.csv")
    write_csv(
        results_dir / "loo_consistency.csv",
        (
            "Layer", "Original Mean Marginal Contribution (pp)",
            "Size-weighted Mean Marginal Contribution (pp)",
            "Leave-one-out contribution D (pp)",
            "Original sign", "Weighted sign", "LOO sign",
            "Original vs LOO agree", "Weighted vs LOO agree", "Quadrant",
        ),
        [
            (
                row["layer"], row["original"], row["weighted"], row["loo_delta"],
                sign_label(row["original"]), row["sign"], sign_label(row["loo_delta"]),
                sign_label(row["original"]) == sign_label(row["loo_delta"]),
                row["sign"] == sign_label(row["loo_delta"]), row["quadrant"],
            )
            for row in layers
        ],
    )
    write_json(results_dir / "loo_consistency.json", {
        "definition": "D(i)=EER_without_i - EER_full",
        "unit": "pp",
        "full_macro_percent": 7.261333883178586,
        "correlations": loo_corr,
        "original_agree_n": loo["original_agree_n"],
        "weighted_agree_n": loo["weighted_agree_n"],
        "original_mismatch": [f"L{i}" for i in loo["original_mismatch"]],
        "weighted_mismatch": [f"L{i}" for i in loo["weighted_mismatch"]],
        "weighted_neg_and_loo_neg": [f"L{i}" for i in loo["weighted_neg_and_loo_neg"]],
        "weighted_pos_and_loo_pos": [f"L{i}" for i in loo["weighted_pos_and_loo_pos"]],
        "quadrant_loo": loo["quadrant_loo"],
        "internal_consistency_only": True,
        "not_independent_generalization": True,
        "loo_is_not_ground_truth_importance": True,
        "v2_correlations_identical": True,
    })
    write_json(results_dir / "correlations.json", {
        "layer_level": corr,
        "by_base_size": v2_corr["by_base_size"],
        "leave_one_out": loo_corr,
        "v2_layer_level_identical": True,
        "v2_leave_one_out_identical": True,
    })
    write_json(results_dir / "quadrant_group_summary.json", {
        "median_single_eer_pct": med_x,
        "plot_x_boundary_eer_pct": plot_boundary,
        "plot_x_boundary_rule": "midpoint_between_rank13_and_rank14_single_layer_eer",
        "y_split_pp": 0.0,
        "x_boundary_rule": "eer_equal_to_median_assigned_to_right",
        "quadrants": {key: [f"L{i}" for i in idxs] for key, idxs in quad_layers.items()},
        "groups": groups,
        "quadrant_loo": loo["quadrant_loo"],
        "v2_to_v3_changes": {"L20": {"from": "boundary", "to": "core"}},
    })
    write_csv(
        results_dir / "plot_data.csv",
        (
            "Layer", "Single-layer Macro EER (%)", "Size-weighted Mean Marginal Contribution (pp)",
            "Original Mean Weight", "Quadrant", "Display X", "Display Y",
        ),
        [
            (
                row["layer"], row["single"], row["weighted"], row["weight"], row["quadrant"],
                float(transform_x(row["single"])), float(transform_y(row["weighted"])),
            )
            for row in layers
        ],
    )
    write_json(config_dir / "plot_config.json", plot_cfg)
    shutil.copy2(cfg_path, config_dir / "analysis_config.json")
    write_json(logs_dir / "plot_qa.json", plot_qa)
    if plot_qa["n_label_collisions"]:
        write_json(status_path, {"status": "failed", "stage": "plot", "plot_qa": plot_qa, "finished_at": now()})
        raise ValueError(f"Figure labels still overlap or are clipped: {plot_qa['collision_layers']}")
    report_path.write_text(render_report(result, plot_cfg), encoding="utf-8")
    shutil.copy2(Path(__file__).resolve(), scripts_dir / "size_weighted_contribution_v3.py")
    shutil.copy2(SCRIPT_DIR / "size_weighted_contribution.py", scripts_dir / "size_weighted_contribution.py")
    summary = {
        "seed": 42,
        "revision": "quadrant_median_inclusive_right_and_figure_v3",
        "reused_v2_statistics": True,
        "reran_exhaustive_enumeration": False,
        "reran_leave_one_out": False,
        "contribution_values_unchanged": True,
        "original_correlations_unchanged": True,
        "highest_weighted_layer": "L17",
        "lowest_weighted_layer": "L4",
        "negative_weighted_layers": [f"L{i}" for i, s in enumerate(signs) if s == "negative"],
        "positive_weighted_layers": [f"L{i}" for i, s in enumerate(signs) if s == "positive"],
        "median_single_eer_pct": med_x,
        "plot_x_boundary_eer_pct": plot_boundary,
        "y_split_pp": 0.0,
        "quadrants": {key: [f"L{i}" for i in idxs] for key, idxs in quad_layers.items()},
        "v2_to_v3_changes": {"L20": {"from": "boundary", "to": "core"}},
        "correlations": corr,
        "loo_correlations": loo_corr,
        "groups": groups,
        "plot_qa": plot_qa,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(results_dir / "summary.json", summary)
    members = [
        f"reports/{cfg['report_name']}",
        "results/seed42_v3/layer_metrics.csv",
        "results/seed42_v3/quadrant_classification.csv",
        "results/seed42_v3/contribution_by_size.csv",
        "results/seed42_v3/size_rank_and_correlation.csv",
        "results/seed42_v3/correlations.json",
        "results/seed42_v3/loo_consistency.csv",
        "results/seed42_v3/loo_consistency.json",
        "results/seed42_v3/quadrant_group_summary.json",
        "results/seed42_v3/plot_data.csv",
        "results/seed42_v3/summary.json",
        "config/seed42_v3/plot_config.json",
        "config/seed42_v3/analysis_config.json",
        f"figures/seed42_v3/{cfg['figure_stem']}.png",
        f"figures/seed42_v3/{cfg['figure_stem']}.pdf",
        f"figures/seed42_v3/{cfg['figure_stem']}.svg",
        "scripts/size_weighted_contribution_v3.py",
        "scripts/size_weighted_contribution.py",
    ]
    summary["elapsed_seconds"] = time.perf_counter() - started
    if skip_package:
        write_json(results_dir / "summary.json", summary)
        write_json(status_path, {
            "status": "figures_ready",
            "finished_at": now(),
            "elapsed_seconds": summary["elapsed_seconds"],
            "output_dir": str(out_dir),
            "report": str(report_path),
            "package_skipped": True,
        })
        log(f"Figures and report written in {summary['elapsed_seconds']:.2f}s; packaging skipped")
        return summary
    write_json(status_path, {"status": "running", "started_at": now(), "stage": "package"})
    log("Packaging core v3 analysis archive")
    package = package_results(cfg, out_dir, members, replace_existing=update_existing)
    summary["package"] = package
    summary["elapsed_seconds"] = time.perf_counter() - started
    write_json(results_dir / "summary.json", summary)
    write_json(status_path, {
        "status": "complete",
        "finished_at": now(),
        "elapsed_seconds": summary["elapsed_seconds"],
        "output_dir": str(out_dir),
        "report": str(report_path),
        "package": package["path"],
    })
    log(f"Complete in {summary['elapsed_seconds']:.2f}s; package={package['path']} bytes={package['bytes']}")
    return summary


def preview_color_a(cfg_path: Path, preview_dir: Path) -> dict:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    preview_dir = Path(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    data, _corr, _loo_corr, _v2_corr, _v2_loo, _v2_summary = load_v2(cfg)
    single, weighted, rel_weights = data["single"], data["weighted"], data["weights"]
    med_x, quadrants = classify_v3(single, weighted)
    plot_boundary, rank13, rank14 = plot_x_boundary(single)
    configure_x_mapping(plot_boundary)
    plot_cfg = default_plot_cfg(med_x, plot_boundary)
    plot_cfg["figure_stem"] = "layer_size_weighted_quadrant_color_A"
    plot_cfg["color_scheme"] = "color_A_piecewise_multicolor"
    plot_cfg["color_stops"] = [{"position": pos, "color": color} for pos, color in COLOR_A_STOPS]
    plot_cfg["preferred_label_angles_deg"]["L10"] = 315
    plot_cfg["axis_label_fontsize"] = AXIS_LABEL_FONTSIZE_COLOR_A
    plot_cfg["png_dpi"] = 400
    plot_cfg["save_pdf"] = False
    LOCKED_LABEL_ANGLES[10] = [315, 300, 330, 270, 285]
    log("Drawing color A preview without replacing official V3 figures")
    plot_qa = plot_figure(
        preview_dir,
        plot_cfg["figure_stem"],
        single,
        weighted,
        rel_weights,
        med_x,
        plot_boundary,
        plot_cfg,
        color_scheme="color_a",
    )
    knots_w, knots_c = color_a_weight_knots(rel_weights)
    plot_cfg["color_norm_weight_knots"] = knots_w
    plot_cfg["color_norm_positions"] = knots_c
    plot_cfg["colorbar_ticks"] = knots_w
    plot_cfg["w_min"] = float(rel_weights.min())
    plot_cfg["w_max"] = float(rel_weights.max())
    plot_cfg["plot_x_boundary_rank13_layer"] = f"L{rank13}"
    plot_cfg["plot_x_boundary_rank14_layer"] = f"L{rank14}"
    write_json(preview_dir / "plot_config_color_A.json", plot_cfg)
    write_json(preview_dir / "plot_qa.json", {
        "quadrants": {key: [f"L{i}" for i, label in enumerate(quadrants) if label == key] for key in QUADRANTS},
        "plot_qa": plot_qa,
        "check_layers": {
            f"L{i}": {
                "weight": float(rel_weights[i]),
                "weight_rank": int(data["weight_rank"][i]),
                "normalized_color_position": float(plot_qa["mapped_weights"][f"L{i}"]),
            }
            for i in (0, 23, 14, 17, 18, 21)
        },
    })
    log(f"Color A preview written to {preview_dir}; collisions={plot_qa['n_label_collisions']}")
    return plot_qa


def preview_color_b(cfg_path: Path, preview_dir: Path) -> dict:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    preview_dir = Path(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    data, _corr, _loo_corr, _v2_corr, _v2_loo, _v2_summary = load_v2(cfg)
    single, weighted, rel_weights = data["single"], data["weighted"], data["weights"]
    med_x, quadrants = classify_v3(single, weighted)
    plot_boundary, rank13, rank14 = plot_x_boundary(single)
    configure_x_mapping(plot_boundary)
    plot_cfg = default_plot_cfg(med_x, plot_boundary)
    plot_cfg["figure_stem"] = "layer_size_weighted_quadrant_color_B"
    plot_cfg["color_scheme"] = "color_B_piecewise_blue"
    plot_cfg["color_stops"] = [{"position": pos, "color": color} for pos, color in COLOR_B_STOPS]
    plot_cfg["preferred_label_angles_deg"]["L10"] = 315
    plot_cfg["axis_label_fontsize"] = AXIS_LABEL_FONTSIZE_COLOR_A
    plot_cfg["scatter_edgecolor"] = "white"
    plot_cfg["scatter_linewidth_pt"] = 0.6
    plot_cfg["scatter_alpha"] = 1.0
    plot_cfg["png_dpi"] = 400
    plot_cfg["save_pdf"] = False
    LOCKED_LABEL_ANGLES[10] = [315, 300, 330, 270, 285]
    log("Drawing color B preview without replacing official V3 figures")
    plot_qa = plot_figure(
        preview_dir,
        plot_cfg["figure_stem"],
        single,
        weighted,
        rel_weights,
        med_x,
        plot_boundary,
        plot_cfg,
        color_scheme="color_b",
    )
    knots_w, knots_c = color_b_weight_knots(rel_weights)
    plot_cfg["color_norm_weight_knots"] = knots_w
    plot_cfg["color_norm_positions"] = knots_c
    plot_cfg["colorbar_ticks"] = knots_w
    plot_cfg["w_min"] = float(rel_weights.min())
    plot_cfg["w_max"] = float(rel_weights.max())
    plot_cfg["plot_x_boundary_rank13_layer"] = f"L{rank13}"
    plot_cfg["plot_x_boundary_rank14_layer"] = f"L{rank14}"
    write_json(preview_dir / "plot_config_color_B.json", plot_cfg)
    write_json(preview_dir / "plot_qa.json", {
        "quadrants": {key: [f"L{i}" for i, label in enumerate(quadrants) if label == key] for key in QUADRANTS},
        "plot_qa": plot_qa,
        "check_layers": {
            f"L{i}": {
                "weight": float(rel_weights[i]),
                "weight_rank": int(data["weight_rank"][i]),
                "normalized_color_position": float(plot_qa["mapped_weights"][f"L{i}"]),
            }
            for i in (0, 23, 4, 6, 14, 17, 18, 21)
        },
    })
    log(f"Color B preview written to {preview_dir}; collisions={plot_qa['n_label_collisions']}")
    return plot_qa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--preview-dir")
    parser.add_argument("--preview-color-a")
    parser.add_argument("--preview-color-b")
    parser.add_argument("--update-existing", action="store_true")
    parser.add_argument("--skip-package", action="store_true")
    parser.add_argument("--package-only", action="store_true")
    args = parser.parse_args()
    if args.preview_color_a:
        preview_color_a(Path(args.config), Path(args.preview_color_a))
        return
    if args.preview_color_b:
        preview_color_b(Path(args.config), Path(args.preview_color_b))
        return
    if args.package_only:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        out_dir = Path(cfg["output_dir"])
        members = [
            f"reports/{cfg['report_name']}",
            "results/seed42_v3/layer_metrics.csv",
            "results/seed42_v3/quadrant_classification.csv",
            "results/seed42_v3/contribution_by_size.csv",
            "results/seed42_v3/size_rank_and_correlation.csv",
            "results/seed42_v3/correlations.json",
            "results/seed42_v3/loo_consistency.csv",
            "results/seed42_v3/loo_consistency.json",
            "results/seed42_v3/quadrant_group_summary.json",
            "results/seed42_v3/plot_data.csv",
            "results/seed42_v3/summary.json",
            "config/seed42_v3/plot_config.json",
            "config/seed42_v3/analysis_config.json",
            f"figures/seed42_v3/{cfg['figure_stem']}.png",
            f"figures/seed42_v3/{cfg['figure_stem']}.pdf",
            f"figures/seed42_v3/{cfg['figure_stem']}.svg",
            "scripts/size_weighted_contribution_v3.py",
            "scripts/size_weighted_contribution.py",
        ]
        package = package_results(cfg, out_dir, members, replace_existing=True)
        print(json.dumps(package, ensure_ascii=False, indent=2))
        return
    run(
        Path(args.config),
        Path(args.preview_dir) if args.preview_dir else None,
        update_existing=args.update_existing,
        skip_package=args.skip_package,
    )


if __name__ == "__main__":
    main()
