#!/usr/bin/env python3
"""Revise Seed 42 size-weighted quadrants and compare them with leave-one-out.

This script reuses completed v1 contribution tables and the formal reliability-
weighted leave-one-out results. It does not retrain, extract features, rescore
combinations, rerun enumeration, or rerun leave-one-out.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from size_weighted_contribution import (  # noqa: E402
    GROUPS,
    K_MAX,
    N_LAYERS,
    PiecewiseLinear,
    first_sign_flip,
    load_sources,
    log,
    now,
    ranks_asc,
    ranks_desc,
    read_csv,
    sha256_file,
    sign_label,
    size_weights,
    spearman_pair,
    write_csv,
    write_json,
)

QUADRANTS = {
    "core": "Core discriminative layers",
    "complementary": "Complementary candidates",
    "negative": "Negative contributors",
    "disruptive": "Potentially disruptive layers",
    "boundary": "boundary",
}
QUAD_FACE = {
    "core": "#e7f6ea",
    "complementary": "#e6f1fb",
    "negative": "#f1f1f1",
    "disruptive": "#fbeee3",
}
QUAD_CN = {
    "core": "核心判别层",
    "complementary": "潜在互补层",
    "negative": "负贡献层",
    "disruptive": "潜在干扰型层",
    "boundary": "边界层",
}


def classify_zero_split(single, contrib):
    med_x = float(np.median(single))
    labels = []
    for x, y in zip(single, contrib, strict=True):
        if x == med_x or y == 0.0:
            labels.append("boundary")
        elif x < med_x and y > 0.0:
            labels.append("core")
        elif x > med_x and y > 0.0:
            labels.append("complementary")
        elif x > med_x and y < 0.0:
            labels.append("negative")
        elif x < med_x and y < 0.0:
            labels.append("disruptive")
        else:
            raise ValueError(f"Unclassified point x={x} y={y}")
    return med_x, labels


def sign_agree(a, b):
    agree = []
    mismatch = []
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        sx = 0 if x == 0 else (1 if x > 0 else -1)
        sy = 0 if y == 0 else (1 if y > 0 else -1)
        if sx == sy:
            agree.append(i)
        else:
            mismatch.append(i)
    return agree, mismatch


def layer_join(indices) -> str:
    names = [f"L{i}" if isinstance(i, (int, np.integer)) else str(i) for i in indices]
    return "、".join(names) if names else "无"


def fmt_rho(item) -> str:
    if item["rho"] is None:
        return "undefined"
    return f"ρ = {item['rho']:+.4f}, two-sided p = {item['p_value_two_sided']:.4g}"


def default_plot_cfg(med_x: float) -> dict:
    return {
        "figure_stem": "layer_size_weighted_quadrant",
        "x_axis": "Single-layer Macro EER (%)",
        "y_axis": "Size-weighted mean marginal contribution (pp)",
        "color": "Original mean reliability weight",
        "invert_xaxis": True,
        "scatter_size": 112,
        "label_fontsize": 10.6,
        "title_fontsize": 11.2,
        "title_weight": "bold",
        "figsize_in": [9.15, 6.55],
        "median_single_eer_pct": med_x,
        "y_split_pp": 0.0,
        "scale": "piecewise_linear_monotonic",
        "x_data_knots": [7.45, 8.05, 8.70, 9.90, 12.40, 22.00, 36.30],
        "x_display_knots": [0.00, 0.14, 0.28, 0.46, 0.62, 0.82, 1.00],
        "y_data_knots": [-0.230, -0.120, -0.040, 0.000, 0.055, 0.130, 0.210, 0.300],
        "y_display_knots": [0.000, 0.095, 0.195, 0.335, 0.455, 0.590, 0.760, 1.000],
        "x_ticks": [35, 30, 25, 20, 15, 12, 11, 10, 9, 8],
        "y_ticks": [-0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25],
        "quadrant_title_display": {
            "core": [0.30, 0.945],
            "complementary": [0.78, 0.935],
            "negative": [0.56, 0.125],
            "disruptive": [0.22, 0.075],
        },
        "label_offsets_pt": {
            "L0": [13, 2], "L1": [-12, 1], "L2": [-12, -9], "L3": [13, 2], "L4": [0, 13],
            "L5": [12, 10], "L6": [0, 14], "L7": [14, 8], "L8": [14, -3], "L9": [-14, 3],
            "L10": [-15, 8], "L11": [13, -15], "L12": [-15, 8], "L13": [15, -4], "L14": [-15, 10],
            "L15": [14, 1], "L16": [-15, 8], "L17": [0, 14], "L18": [16, -6], "L19": [-15, 3],
            "L20": [0, 15], "L21": [-14, -12], "L22": [0, 15], "L23": [14, 9], "L24": [0, -15],
        },
        "quadrant_colors": QUAD_FACE,
        "no_median_lines": True,
        "no_zero_line": True,
        "no_label_leaders": True,
        "no_figure_title": True,
        "caption_scale_note": (
            "Both axes use continuous monotonic piecewise-linear scales so that dense regions are expanded "
            "and sparse regions are compressed; tick labels remain the original EER and contribution values. "
            "X knots (EER %) = [7.45, 8.05, 8.70, 9.90, 12.40, 22.00, 36.30] mapped to display "
            "[0.00, 0.14, 0.28, 0.46, 0.62, 0.82, 1.00]. Y knots (pp) = "
            "[-0.230, -0.120, -0.040, 0.000, 0.055, 0.130, 0.210, 0.300] mapped to display "
            "[0.000, 0.095, 0.195, 0.335, 0.455, 0.590, 0.760, 1.000]. "
            "The vertical split is the median single-layer Macro EER; the horizontal split is 0 pp."
        ),
    }


def apply_manual_labels(ax, xs, ys, offsets, fontsize, scatter_size):
    font = FontProperties(size=fontsize)
    placements = []
    fig = ax.figure
    texts = []
    for i, (dx, dy) in enumerate(offsets):
        texts.append(ax.annotate(
            f"L{i}",
            (xs[i], ys[i]),
            xytext=(dx, dy),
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
    for i, (dx, dy) in enumerate(offsets):
        bbox = texts[i].get_window_extent(renderer).expanded(1.02, 1.12)
        placements.append((i, dx, dy, np.array([bbox.x0, bbox.y0, bbox.x1, bbox.y1]), 0.0))
    collisions = []
    boxes = [item[3] for item in placements]
    points = ax.transData.transform(np.column_stack([xs, ys]))
    radius = max(7.5, 0.42 * np.sqrt(scatter_size))
    point_boxes = [np.r_[p - radius, p + radius] for p in points]
    bounds = ax.get_window_extent(renderer)
    for i, box in enumerate(boxes):
        if box[0] < bounds.x0 - 1 or box[1] < bounds.y0 - 1 or box[2] > bounds.x1 + 1 or box[3] > bounds.y1 + 1:
            collisions.append((i, "clipped"))
        for j in range(i + 1, len(boxes)):
            low = np.maximum(box[:2], boxes[j][:2])
            high = np.minimum(box[2:], boxes[j][2:])
            if np.all(high > low):
                collisions.append((i, f"label-L{j}"))
        for j, pbox in enumerate(point_boxes):
            if i == j:
                continue
            low = np.maximum(box[:2], pbox[:2])
            high = np.minimum(box[2:], pbox[2:])
            if np.all(high > low):
                collisions.append((i, f"point-L{j}"))
    return placements, collisions, renderer


def plot_figure(out_dir: Path, stem: str, single, weighted, weights, med_x, plot_cfg):
    x_scale = PiecewiseLinear(plot_cfg["x_data_knots"], plot_cfg["x_display_knots"])
    y_scale = PiecewiseLinear(plot_cfg["y_data_knots"], plot_cfg["y_display_knots"])
    xs = x_scale.forward(single)
    ys = y_scale.forward(weighted)
    med_u = float(x_scale.forward(med_x))
    zero_v = float(y_scale.forward(0.0))
    fig, ax = plt.subplots(figsize=tuple(plot_cfg["figsize_in"]), dpi=120)
    fig.subplots_adjust(left=0.105, right=0.865, bottom=0.115, top=0.965)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.invert_xaxis()
    ax.add_patch(Rectangle((0.0, zero_v), med_u, 1.0 - zero_v, facecolor=QUAD_FACE["core"], edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((med_u, zero_v), 1.0 - med_u, 1.0 - zero_v, facecolor=QUAD_FACE["complementary"], edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((med_u, 0.0), 1.0 - med_u, zero_v, facecolor=QUAD_FACE["negative"], edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((0.0, 0.0), med_u, zero_v, facecolor=QUAD_FACE["disruptive"], edgecolor="none", zorder=0))
    cmap = LinearSegmentedColormap.from_list("reliability", plt.colormaps["Blues"](np.linspace(0.28, 0.96, 256)))
    lo, hi = float(weights.min()), float(weights.max())
    scatter = ax.scatter(
        xs, ys, c=weights, norm=Normalize(lo, hi), cmap=cmap, s=plot_cfg["scatter_size"],
        edgecolors="#254352", linewidths=0.55, zorder=3,
    )
    cbar = fig.colorbar(scatter, ax=ax, pad=0.018, fraction=0.046)
    cbar.set_label("Original mean reliability weight")
    cbar.set_ticks(np.linspace(lo, hi, 5))
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.set_xticks(x_scale.forward(plot_cfg["x_ticks"]))
    ax.set_xticklabels([f"{tick:g}" for tick in plot_cfg["x_ticks"]])
    ax.set_yticks(y_scale.forward(plot_cfg["y_ticks"]))
    ax.set_yticklabels([f"{tick:g}" for tick in plot_cfg["y_ticks"]])
    ax.set_xlabel("Single-layer Macro EER (%)")
    ax.set_ylabel("Size-weighted mean marginal contribution (pp)")
    ax.spines[["top", "right"]].set_visible(False)
    title_font = FontProperties(size=plot_cfg["title_fontsize"], weight=plot_cfg["title_weight"])
    title_texts = []
    for key, (tx, ty) in plot_cfg["quadrant_title_display"].items():
        title_texts.append(ax.text(
            tx, ty, QUADRANTS[key], ha="center", va="center", color="#4d5961",
            fontproperties=title_font, zorder=2,
        ))
    offsets = [tuple(plot_cfg["label_offsets_pt"][f"L{i}"]) for i in range(N_LAYERS)]
    placements, collisions, renderer = apply_manual_labels(
        ax, xs, ys, offsets, plot_cfg["label_fontsize"], plot_cfg["scatter_size"]
    )
    title_boxes = []
    for text in title_texts:
        bbox = text.get_window_extent(renderer).expanded(1.04, 1.18)
        title_boxes.append(np.array([bbox.x0, bbox.y0, bbox.x1, bbox.y1]))
    for box in title_boxes:
        for i, item in enumerate(placements):
            low = np.maximum(box[:2], item[3][:2])
            high = np.minimum(box[2:], item[3][2:])
            if np.all(high > low):
                collisions.append((i, "title"))
        points = ax.transData.transform(np.column_stack([xs, ys]))
        radius = max(7.5, 0.42 * np.sqrt(plot_cfg["scatter_size"]))
        for i, p in enumerate(points):
            pbox = np.r_[p - radius, p + radius]
            low = np.maximum(box[:2], pbox[:2])
            high = np.minimum(box[2:], pbox[2:])
            if np.all(high > low):
                collisions.append((i, "title-point"))
    for i, box in enumerate(title_boxes):
        for other in title_boxes[i + 1:]:
            low = np.maximum(box[:2], other[:2])
            high = np.minimum(box[2:], other[2:])
            if np.all(high > low):
                collisions.append((0, "title-title"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=320, facecolor="white")
    plt.close(fig)
    return {
        "n_label_collisions": len(collisions),
        "collision_layers": [f"L{item[0]}:{item[1]}" for item in collisions],
        "label_offsets_pt": {f"L{item[0]}": [item[1], item[2]] for item in placements},
        "zero_display": zero_v,
        "median_display": med_u,
    }


def verify_protocol(cfg) -> dict:
    proto = json.loads(Path(cfg["source_protocol"]).read_text(encoding="utf-8"))
    identity = json.loads(Path(cfg["source_exhaustive_identity"]).read_text(encoding="utf-8"))["identity"]
    ready = json.loads(Path(cfg["source_ready"]).read_text(encoding="utf-8"))
    verification = json.loads(Path(cfg["source_full_verification"]).read_text(encoding="utf-8"))
    loo_summary = json.loads(Path(cfg["source_layer_importance_summary"]).read_text(encoding="utf-8"))
    ckpt_sha = sha256_file(Path(cfg["checkpoint"]))
    inputs_sha = sha256_file(Path(proto["episode_manifest"]).parent / "inputs.csv")
    manifest_sha = sha256_file(Path(proto["episode_manifest"]))
    checks = {
        "checkpoint_sha256_match": ckpt_sha == cfg["checkpoint_sha256"] == proto["checkpoint_sha256"] == identity["checkpoint_sha256"],
        "seed_match": proto["seed"] == identity["config"]["seed"] == ready["seed"] == cfg["seed"] == 42,
        "protocol_match": proto["protocol"] == identity["config"]["protocol"] == cfg["protocol"] == "attack_aware_10shot",
        "shot_match": proto["shot"] == 10,
        "attacks_match": proto["attacks"] == cfg["attacks"] == ready["attacks"],
        "manifest_sha256_match": manifest_sha == proto["episode_manifest_sha256"] == identity["manifest_sha256"],
        "inputs_csv_sha256_match": inputs_sha == proto["inputs_sha256"],
        "query_counts_match": proto["query_counts"] == ready["query_counts"],
        "full_macro_eer_match": (
            proto["original_macro_eer"]
            == identity["weighted_macro_eer"]
            == loo_summary["full_macro_eer"]
            == verification["expected_macro_eer"]
        ),
        "n_task_query_rows_match": identity["n_task_query_rows"] == verification["compared_rows"] == 2760774,
        "full_model_verification_passed": bool(verification["passed"]),
        "ready_complete": ready["status"] == "complete",
    }
    if not all(checks.values()):
        failed = [name for name, ok in checks.items() if not ok]
        raise ValueError(f"Leave-one-out and exhaustive protocols are not comparable: {failed}")
    return {
        "checks": checks,
        "checkpoint_sha256": ckpt_sha,
        "episode_manifest_sha256": manifest_sha,
        "inputs_csv_sha256": inputs_sha,
        "exhaustive_input_sha256": identity["input_sha256"],
        "exhaustive_input_sha256_note": (
            "The exhaustive run_identity input_sha256 is a composite digest of metrics.py, "
            "the episode manifest and cached layer scores. It is not the inputs.csv hash. "
            "Comparability is established by the shared checkpoint, Seed 42 manifest, query counts, "
            "full-model Macro EER and task-query row count."
        ),
        "full_macro_eer": loo_summary["full_macro_eer"],
        "full_macro_percent": loo_summary["full_macro_percent"],
        "n_task_query_rows": identity["n_task_query_rows"],
        "exhaustive_internal_fusion": "equal_weight",
        "leave_one_out_fusion": "formal_reliability_weights_renormalized",
        "same_checkpoint_and_test_samples": True,
        "same_internal_fusion_rule": False,
    }


def load_loo(cfg, single) -> dict:
    summary = json.loads(Path(cfg["source_layer_importance_summary"]).read_text(encoding="utf-8"))
    loo_rows = read_csv(Path(cfg["source_loo_macro"]))
    single_rows = read_csv(Path(cfg["source_single_macro"]))
    if len(loo_rows) != N_LAYERS or len(single_rows) != N_LAYERS:
        raise ValueError("Leave-one-out or single-layer table does not contain 25 layers")
    full_pct = float(summary["full_macro_percent"])
    loo_pct = np.array([float(summary["loo_percent"][f"L{i}"]) for i in range(N_LAYERS)], dtype=np.float64)
    delta = np.array([float(summary["delta_pp"][f"L{i}"]) for i in range(N_LAYERS)], dtype=np.float64)
    recomputed = loo_pct - full_pct
    if not np.allclose(recomputed, delta, rtol=0.0, atol=1e-12):
        raise ValueError("Leave-one-out delta does not equal EER_without_i - EER_full")
    csv_loo = np.array([float(r["EER After Removal"]) for r in loo_rows], dtype=np.float64)
    csv_delta = np.array([float(r["Delta EER (pp)"]) for r in loo_rows], dtype=np.float64)
    if not np.allclose(csv_loo, loo_pct, rtol=0.0, atol=5e-10):
        raise ValueError("leave_one_out/macro_eer.csv does not match summary.json")
    if not np.allclose(csv_delta, delta, rtol=0.0, atol=5e-12):
        raise ValueError("leave_one_out delta column does not match summary.json")
    single_loo = np.array([float(summary["single_macro_percent"][f"L{i}"]) for i in range(N_LAYERS)], dtype=np.float64)
    csv_single = np.array([float(r["Macro EER"]) for r in single_rows], dtype=np.float64)
    if not np.array_equal(single_loo, single):
        raise ValueError("Single-layer EER differs between exhaustive and leave-one-out experiments")
    if not np.allclose(csv_single, single, rtol=0.0, atol=5e-9):
        raise ValueError("single_layer/macro_eer.csv does not match exhaustive single-layer EER")
    return {
        "full_macro_percent": full_pct,
        "loo_percent": loo_pct,
        "delta_pp": delta,
        "summary": summary,
    }


def verify_v1_unchanged(cfg, single, original, weighted, rel_weights, corr) -> dict:
    v1_rows = read_csv(Path(cfg["source_v1_layer_metrics"]))
    v1_corr = json.loads(Path(cfg["source_v1_correlations"]).read_text(encoding="utf-8"))
    if len(v1_rows) != N_LAYERS:
        raise ValueError("v1 layer_metrics.csv does not contain 25 layers")
    v1_single = np.array([float(r["Single-layer Macro EER (%)"]) for r in v1_rows], dtype=np.float64)
    v1_original = np.array([float(r["Original Mean Marginal Contribution (pp)"]) for r in v1_rows], dtype=np.float64)
    v1_weighted = np.array([float(r["Size-weighted Mean Marginal Contribution (pp)"]) for r in v1_rows], dtype=np.float64)
    v1_weights = np.array([float(r["Original Mean Weight"]) for r in v1_rows], dtype=np.float64)
    if not (np.array_equal(v1_single, single) and np.array_equal(v1_original, original)
            and np.array_equal(v1_weighted, weighted) and np.array_equal(v1_weights, rel_weights)):
        raise ValueError("Recomputed contribution values differ from the completed v1 results")
    for key, item in corr.items():
        old = v1_corr["layer_level"][key]
        if item["rho"] != old["rho"] or item["p_value_two_sided"] != old["p_value_two_sided"]:
            raise ValueError(f"Original correlation changed: {key}")
    return {
        "v1_metrics_identical": True,
        "v1_correlations_identical": True,
        "highest_weighted_layer": f"L{int(np.argmax(weighted))}",
        "lowest_weighted_layer": f"L{int(np.argmin(weighted))}",
    }


def group_stats(indices, single, weighted, weights, signs, quadrants, delta):
    idx = np.asarray(indices, dtype=np.int64)
    quad_counts = {key: 0 for key in QUADRANTS}
    for i in idx:
        quad_counts[quadrants[i]] += 1
    n_neg = int(sum(signs[i] == "negative" for i in idx))
    n_pos = int(sum(signs[i] == "positive" for i in idx))
    return {
        "layers": [f"L{i}" for i in idx],
        "n_layers": int(len(idx)),
        "mean_single_eer_pct": float(single[idx].mean()),
        "mean_weighted_contribution_pp": float(weighted[idx].mean()),
        "mean_original_weight": float(weights[idx].mean()),
        "sum_original_weight": float(weights[idx].sum()),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_zero": int(sum(signs[i] == "zero" for i in idx)),
        "negative_ratio": float(n_neg / len(idx)),
        "mean_loo_delta_pp": float(delta[idx].mean()),
        "n_loo_positive": int(np.sum(delta[idx] > 0)),
        "n_loo_negative": int(np.sum(delta[idx] < 0)),
        "quadrant_counts": quad_counts,
    }


def quadrant_loo_stats(quad_layers, delta, weighted):
    out = {}
    for key, idxs in quad_layers.items():
        if not idxs:
            out[key] = {
                "layers": [],
                "n_layers": 0,
                "mean_loo_delta_pp": None,
                "n_loo_positive": 0,
                "n_loo_negative": 0,
                "n_loo_zero": 0,
                "mean_weighted_pp": None,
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
    size_corr = result["size_correlations"]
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
    rho_start = size_corr[0]["rho"]
    rho_end = size_corr[-1]["rho"]
    fig_rel = f"../figures/seed42_v2/{result['figure_stem']}.png"
    lines = [
        "# FS-LPRF Seed 42 规模加权平均边际贡献分析（四象限修订版）",
        "",
        "## 1. 实验目的",
        "",
        "在已完成的 Seed 42 规模加权平均边际贡献结果上，保持贡献公式、数值、排名和原有相关性不变，将四象限纵轴分界由规模加权贡献中位数改为 0 pp，重新给出全部 25 层的象限归属，并补充与正式可靠性加权模型逐层移除实验的内部一致性分析。本次属于已有实验的分析完善，不重新训练模型，不重新提取特征，不重新测试，也不重新穷举组合。",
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
        "k 表示加入目标层之前已有的层数；继续排除空组合，不包含 k = 0。不引入标准 Shapley 值，不以平均排名代替贡献数值，也不再按各规模的组合数量加权。贡献单位仍为百分点（pp）；正值表示加入该层后平均降低 Macro EER。",
        "",
        "本次修订没有改动上述公式。全部 25 层的单层 Macro EER、原始可靠性权重、原方案贡献、规模加权贡献、贡献排名以及原有 Spearman 相关，均与 v1 结果逐项一致。",
        "",
        "## 4. 数据来源及关键实验协议",
        "",
        "- 方法：FS-LPRF 手工可靠性权重主方法；checkpoint：`codec_offline_v1/step_4000.pt`。",
        f"- Checkpoint SHA-256：`{result['protocol']['checkpoint_sha256']}`。",
        "- 数据与协议：ASVspoof5 Track 1 Eval，Attack-aware 10-shot，Seed 42，A17–A32，L0–L24。",
        "- 原始穷举：33,554,431 个非空组合；组合内部等权融合；指标为 Macro EER。",
        "- 规模加权贡献直接复用 v1 已保存的分规模贡献表，未重新计算任何组合 EER。",
        "- 逐层移除结果来自同一实验目录体系中已完成的正式可靠性加权模型分析：`layer_discriminability/results/leave_one_out/macro_eer.csv`。本次未重新运行逐层移除。",
        f"- 两次实验共享 Seed 42、同一 checkpoint、同一 Support/Query 清单和同一批测试样本；完整模型 Macro EER 均为 {result['protocol']['full_macro_percent']:.10f}%。",
        "- 需要同时说明：穷举组合内部使用等权融合，正式模型逐层移除使用原始可靠性权重并在移除后重新归一化。二者属于同一模型、同一批测试样本上的不同融合统计，不是完全相同的融合规则。",
        "- 本次为 Seed 42 单种子分析。规模加权贡献与主方法原始可靠性权重属于不同概念，该指标不属于标准 Shapley 值。",
        "",
        "## 5. 全部 25 层的指标与排名",
        "",
        "单层判别能力排名按 Macro EER 从低到高；贡献排名与可靠性权重排名按数值从高到低。排名变化 = 原方案贡献排名 − 新方案贡献排名，正值表示新方案中相对名次上升。四象限按本次修订后的规则划分。",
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
        "完整精度见 [`layer_metrics.csv`](../results/seed42_v2/layer_metrics.csv)。展示值四舍五入，分类、排名和方向判断均按原始精度计算。",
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
        "单层能力使用 −EER，数值越大表示单层判别能力越强。下列系数与 v1 完全相同，只描述本实验中的层间排序关联，不解释为因果关系。",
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
        f"单层判别能力与分规模边际贡献的 Spearman 系数从 k = 1 的 {rho_start:+.4f} 变化到 k = 24 的 {rho_end:+.4f}。完整序列见 [`size_rank_and_correlation.csv`](../results/seed42_v2/size_rank_and_correlation.csv)。",
        "",
        f"- 小规模组合（k = 1…3）平均贡献较高的层：{', '.join(result['small_size_leaders'])}。这些层在已有组合很少时，加入后对 Macro EER 的平均改善更明显。",
        f"- 随组合规模增加、相对贡献排名上升较明显的层：{', '.join(result['rank_rise_with_size'])}。",
        f"- 贡献由正转负的层：{', '.join(result['flip_positive_to_negative']) if result['flip_positive_to_negative'] else '无'}。",
        f"- L11 的分规模贡献排名从 k = 1 的第 {result['focus']['L11']['rank_k1']} 名变为 k = 24 的第 {result['focus']['L11']['rank_k24']} 名；原方案总排名第 {result['focus']['L11']['original_rank']}，规模加权方案第 {result['focus']['L11']['weighted_rank']}。",
        f"- L23 的分规模贡献排名从 k = 1 的第 {result['focus']['L23']['rank_k1']} 名变为 k = 24 的第 {result['focus']['L23']['rank_k24']} 名；原方案总排名第 {result['focus']['L23']['original_rank']}，规模加权方案第 {result['focus']['L23']['weighted_rank']}。L23 单层 Macro EER 为 {single[23]:.4f}%，单层能力弱，但在较大组合中的相对贡献排名高于小规模情形。",
        f"- L21 的原始平均可靠性权重为 {layers[21]['weight']:.5f}，权重排名第 {layers[21]['weight_rank']}；原方案贡献 {layers[21]['original']:+.4f} pp（排名第 {layers[21]['original_rank']}），规模加权贡献 {layers[21]['weighted']:+.4f} pp（排名第 {layers[21]['weighted_rank']}）。权重最高与联合贡献并不一致。",
        "",
        "## 9. 四象限划分依据及修改动机",
        "",
        "v1 使用单层 Macro EER 中位数与规模加权贡献中位数划分四象限。该规则会把一部分贡献为正、但幅度低于中位数的层划入相对低贡献区域，从而把“正向但幅度较小”和“平均负向贡献”混在同一侧。",
        "",
        "本次横轴分界仍为单层 Macro EER 中位数，纵轴分界改为规模加权平均边际贡献 0 pp。零贡献具有明确统计含义：正值表示加入该层后平均降低 Macro EER，负值表示加入该层后平均升高 Macro EER。横轴继续反向排列，EER 越低越靠右。恰好位于单层 EER 中位数，或贡献值恰好为 0 的层，单独标记为 boundary。分类使用完整精度，不依据四舍五入后的展示值。允许部分象限为空，不人为调整分界线。",
        "",
        f"- 单层 Macro EER 中位数：{result['median_single_eer_pct']:.12f}%。该值等于 L20 的单层 EER，因此 L20 为 boundary。",
        "- 纵轴分界：0 pp。本次没有层的规模加权贡献恰好为 0。",
        "",
        "四个象限定义为：",
        "",
        "- 第一象限（右上）Core discriminative layers / 核心判别层：单层 EER 低于中位数，且规模加权贡献大于 0。表示独立判别能力较强，同时具有正向平均贡献。",
        "- 第二象限（左上）Complementary candidates / 潜在互补层：单层 EER 高于中位数，且规模加权贡献大于 0。表示独立判别能力相对较弱，但加入其他层组合后能够平均改善检测性能。这里只作为潜在互补候选，不宣称已经证实具体互补机制。",
        "- 第三象限（左下）Negative contributors / 负贡献层：单层 EER 高于中位数，且规模加权贡献小于 0。表示独立判别能力相对较弱，且在当前组合统计协议下平均产生负向贡献。",
        "- 第四象限（右下）Potentially disruptive layers / 潜在干扰型层：单层 EER 低于中位数，且规模加权贡献小于 0。表示独立判别能力相对较强，但在融合过程中平均产生负向贡献。不得直接解释为已经证实的信息冗余或特定干扰机制。",
        "",
        "## 10. 新四象限分类结果",
        "",
        f"- 第一象限 Core discriminative layers：{layer_join(result['quadrants']['core'])}，共 {len(result['quadrants']['core'])} 层。",
        f"- 第二象限 Complementary candidates：{layer_join(result['quadrants']['complementary'])}，共 {len(result['quadrants']['complementary'])} 层。",
        f"- 第三象限 Negative contributors：{layer_join(result['quadrants']['negative'])}，共 {len(result['quadrants']['negative'])} 层。",
        f"- 第四象限 Potentially disruptive layers：{layer_join(result['quadrants']['disruptive'])}，共 {len(result['quadrants']['disruptive'])} 层。",
        f"- 边界 boundary：{layer_join(result['quadrants']['boundary'])}，共 {len(result['quadrants']['boundary'])} 层。",
        "",
        "相对 v1，L0、L6、L23 因规模加权贡献为正而进入第二象限；L9、L11 因单层 EER 低于中位数且贡献为正而进入第一象限；L11 不再因为落在贡献中位数上而被标为边界。L20 仍因单层 EER 恰好等于中位数而保留为 boundary。",
        "",
        "## 11. 新四象限散点图及图注",
        "",
        f"![Seed 42 规模加权贡献四象限图]({fig_rel})",
        "",
        "建议图注：Scatter plot of 25 layers for FS-LPRF Seed 42. The horizontal axis is single-layer Macro EER (%) and is reversed so that lower EER appears farther right. The vertical axis is the size-weighted mean marginal contribution (pp). Point colour encodes the original mean reliability weight; darker blue indicates a higher original reliability weight. Quadrants are split by the median single-layer EER and by a size-weighted contribution of 0 pp. Layers lying exactly on the median EER or on zero contribution are marked as boundary. Empty quadrants are retained. "
        + plot_cfg["caption_scale_note"],
        "",
        "## 12. 各象限的结果统计与解释",
        "",
        f"第一象限包含 {layer_join(result['quadrants']['core'])}。这些层的单层 Macro EER 均低于中位数，规模加权贡献均为正，是当前统计下同时具备较强独立判别能力和正向平均融合贡献的主体。",
        "",
        f"第二象限包含 {layer_join(result['quadrants']['complementary'])}。L0、L6、L22、L23 的单层 EER 高于中位数，但规模加权贡献为正，说明它们在当前组合协议下平均仍能改善检测性能。其中 L0 与 L23 的单层 EER 很高，正贡献幅度也相对有限；L6 与 L22 更接近中位数附近。这些层只作为潜在互补候选，不能据此确认具体声学互补机制。",
        "",
        f"第三象限包含 {layer_join(result['quadrants']['negative'])}。这些层单层能力相对较弱，规模加权贡献为负。L1–L5、L7 属于浅层；L21、L24 属于高层。L21 的原始可靠性权重最高，但规模加权贡献为负，说明权重排序不能直接代替融合贡献。",
        "",
        "第四象限为空。在本次 Seed 42 结果中，没有出现“单层 EER 低于中位数、同时规模加权贡献为负”的层。也就是说，独立判别能力较强的层在当前规模加权统计下没有落入平均负贡献区域。这一空象限只描述当前划分结果，不能外推为所有种子或所有融合规则下都不存在此类层。",
        "",
        f"L20 位于单层 EER 中位数上，规模加权贡献为 {weighted[20]:+.4f} pp，因此单独记为 boundary。它的贡献为正，单层能力处于 25 层的中间位置。",
        "",
        "## 13. 与正式模型逐层移除实验的一致性分析",
        "",
        "正式模型逐层移除贡献定义为 D(i) = EER_without_i − EER_full，单位为 pp。D(i) > 0 表示移除该层后 EER 升高，该层在完整可靠性加权模型中具有正向作用；D(i) < 0 表示移除该层后 EER 降低，该层在完整模型中具有负向作用。该符号方向与规模加权贡献保持一致。",
        "",
        "该分析属于同一模型、同一批测试样本下的内部一致性分析，不能作为独立泛化验证，也不能将逐层移除结果视为绝对真实的层重要性标签。此外，穷举贡献来自组合内部等权融合，逐层移除来自正式可靠性加权融合，二者回答的是相近但不完全相同的问题。",
        "",
        f"- 完整模型 Macro EER：{result['protocol']['full_macro_percent']:.10f}%。",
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
        f"- L6：规模加权贡献 {weighted[6]:+.4f} pp，逐层移除贡献 {delta[6]:+.4f} pp。组合统计中平均为正，但在正式可靠性加权模型中移除后 EER 下降。",
        f"- L9：规模加权贡献 {weighted[9]:+.4f} pp，逐层移除贡献 {delta[9]:+.4f} pp。单层 EER 低于中位数且组合贡献为正，但正式模型移除后 EER 略降。",
        f"- L11：规模加权贡献 {weighted[11]:+.4f} pp，逐层移除贡献 {delta[11]:+.4f} pp。",
        f"- L12：规模加权贡献 {weighted[12]:+.4f} pp，逐层移除贡献 {delta[12]:+.4f} pp。",
        "",
        "这 4 层的不一致幅度都不大，且 L9、L11、L12 的逐层移除变化接近 0。它们提示：等权组合平均贡献与正式加权模型的单层移除，并不会在每一层上给出相同符号。原方案中方向不一致的层还包括 L5、L7、L21，这三层在规模加权后与逐层移除方向转为一致。",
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
        ("boundary", "边界"),
    ):
        item = loo["quadrant_loo"][key]
        mean = "—" if item["mean_loo_delta_pp"] is None else f"{item['mean_loo_delta_pp']:+.4f}"
        lines.append(
            f"| {title} | {', '.join(item['layers']) if item['layers'] else '无'} | {mean} | "
            f"{item['n_loo_positive']} | {item['n_loo_negative']} |"
        )
    lines.extend([
        "",
        "第一象限中多数层的逐层移除贡献为正，但 L9、L11、L12 为负。第二象限中 L0、L22、L23 的逐层移除贡献为正，L6 为负。第三象限 8 层的逐层移除贡献全部为负。第四象限为空。边界层 L20 的逐层移除贡献为正。",
        "",
        "## 15. 浅层、中层、高层的分组对比",
        "",
        "分组为探索性分析。L0 是 post_features，并非 Transformer 层。本次不执行浅层移除，也不修改主方法。不得将浅层全部描述为负贡献层：L0 与 L6 的规模加权贡献为正。",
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
        f"L0–L7 中负贡献层 {shallow['n_negative']} 个，负贡献占比 {shallow['negative_ratio']:.2%}；"
        f"L8–L24 中负贡献层 {later['n_negative']} 个，负贡献占比 {later['negative_ratio']:.2%}。"
        f"L0–L7 的平均单层 EER 为 {shallow['mean_single_eer_pct']:.4f}%，平均规模加权贡献为 {shallow['mean_weighted_contribution_pp']:+.4f} pp；"
        f"L8–L24 的平均单层 EER 为 {later['mean_single_eer_pct']:.4f}%，平均规模加权贡献为 {later['mean_weighted_contribution_pp']:+.4f} pp。"
        "浅层平均贡献为负，中高层平均贡献为正。",
        "",
        "## 16. 关键发现",
        "",
        f"1. 规模加权贡献数值与排名保持不变：最高为 L{best_w}，最低为 L{worst_w}；负贡献层为 {layer_join(neg)}。",
        f"2. 按零贡献分界后，第一象限 {len(result['quadrants']['core'])} 层，第二象限 {len(result['quadrants']['complementary'])} 层，第三象限 {len(result['quadrants']['negative'])} 层，第四象限为空，边界为 {layer_join(result['quadrants']['boundary'])}。",
        f"3. L0、L6、L22、L23 进入潜在互补层。它们的单层能力相对较弱，但规模加权贡献为正；其中 L6 与正式模型逐层移除方向不一致。",
        f"4. L21 仍是原始可靠性权重最高的层，但规模加权贡献为负，且移除 L21 后正式模型 EER 下降。",
        f"5. 规模加权贡献与逐层移除贡献的 Spearman 相关为 {fmt_rho(loo['correlations']['weighted_contribution_vs_loo'])}，方向一致率为 {loo['weighted_agree_n']}/25。",
        f"6. 浅层负贡献占比高于中高层，浅层平均贡献为负。该差异支持把 L0–L7 作为后续消融对象，保留 L8–L24 进行单独检验，但不能直接推出删除浅层会改善正式模型性能。",
        "",
        "## 17. 规模加权贡献指标的合理性、局限及后续浅层移除依据",
        "",
        "- 规模加权贡献继续使用已确定公式，本次只修改四象限纵轴分界，并增加与逐层移除结果的对照。",
        "- 零贡献分界能够区分正向平均贡献和负向平均贡献，避免把低幅度正贡献层与负贡献层混在同一象限。",
        "- 该指标来自组合内部等权融合的穷举统计，不是主方法的原始可靠性权重，也不是标准 Shapley 值。",
        "- 与逐层移除结果的相关和方向一致率，只说明同一模型、同一批测试样本上的内部一致性。逐层移除结果不是绝对真实的层重要性标签，也不能替代独立测试。",
        "- 结果来自 Seed 42 单一种子、同一测试协议，不能外推为跨种子或跨数据集结论。",
        "- 第二象限只表示潜在互补候选。第四象限为空，只说明当前划分下没有同时满足“单层较强、平均贡献为负”的层。",
        "- 浅层平均表现较弱、负贡献占比较高，并且 8 个规模加权负贡献层在正式模型中移除后 EER 均下降，这些结果为后续保留 L8–L24、移除 L0–L7 的消融实验提供了探索性依据。当前结果不能直接证明删除浅层能够改善正式模型性能；L0 与 L6 仍为正贡献，正式结论仍需独立消融实验。",
        "",
    ])
    return "\n".join(lines)


def package_results(cfg, out_dir: Path, members):
    archive = Path(cfg["package_path"])
    if archive.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {archive}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".size_weighted_v2_archive_", dir=archive.parent) as tmp:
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
        figure = extract_dir / "figures" / "seed42_v2" / f"{cfg['figure_stem']}.png"
        if not report.is_file() or not figure.is_file():
            raise ValueError("Extracted archive is missing the report or figure")
        text = report.read_text(encoding="utf-8")
        rel = f"](../figures/seed42_v2/{cfg['figure_stem']}.png)"
        if rel not in text:
            raise ValueError("Report figure relative path is missing")
        required = [
            f"reports/{cfg['report_name']}",
            "results/seed42_v2/layer_metrics.csv",
            "results/seed42_v2/quadrant_classification.csv",
            "results/seed42_v2/contribution_by_size.csv",
            "results/seed42_v2/correlations.json",
            "results/seed42_v2/loo_consistency.csv",
            "results/seed42_v2/loo_consistency.json",
            "results/seed42_v2/quadrant_group_summary.json",
            "results/seed42_v2/plot_data.csv",
            "config/seed42_v2/plot_config.json",
            "config/seed42_v2/analysis_config.json",
            f"figures/seed42_v2/{cfg['figure_stem']}.png",
            f"figures/seed42_v2/{cfg['figure_stem']}.pdf",
            f"figures/seed42_v2/{cfg['figure_stem']}.svg",
            "scripts/size_weighted_contribution_revision.py",
            "scripts/size_weighted_contribution.py",
        ]
        for name in required:
            if not (extract_dir / name).is_file():
                raise ValueError(f"Missing required packaged file: {name}")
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


def run(cfg_path: Path, preview_dir: Path | None = None) -> dict:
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
        refuse_if_exists([
            results_dir, figures_dir, config_dir, logs_dir, report_path, package_path,
            scripts_dir / "size_weighted_contribution_revision.py",
        ])
        for folder in (results_dir, figures_dir, reports_dir, config_dir, logs_dir, scripts_dir):
            folder.mkdir(parents=True, exist_ok=True)
        status_path = logs_dir / "run_status.json"
        write_json(status_path, {"status": "running", "started_at": now(), "stage": "load"})
    else:
        preview_dir.mkdir(parents=True, exist_ok=True)
        status_path = preview_dir / "run_status.json"

    log("Validating protocol comparability and loading completed summaries")
    protocol = verify_protocol(cfg)
    src = load_sources(cfg)
    weights_k = size_weights()
    weighted = (src["contrib"] * weights_k).sum(axis=1)
    original = src["original"]
    single = src["single"]
    rel_weights = src["weights"]
    corr = {
        "weight_vs_negative_single_eer": spearman_pair(rel_weights, -single),
        "weight_vs_original_contribution": spearman_pair(rel_weights, original),
        "weight_vs_weighted_contribution": spearman_pair(rel_weights, weighted),
        "negative_single_eer_vs_original_contribution": spearman_pair(-single, original),
        "negative_single_eer_vs_weighted_contribution": spearman_pair(-single, weighted),
        "original_vs_weighted_contribution": spearman_pair(original, weighted),
    }
    unchanged = verify_v1_unchanged(cfg, single, original, weighted, rel_weights, corr)
    loo_src = load_loo(cfg, single)
    delta = loo_src["delta_pp"]
    med_x, quadrants = classify_zero_split(single, weighted)
    signs = [sign_label(v) for v in weighted]
    single_rank = ranks_asc(single)
    weight_rank = ranks_desc(rel_weights)
    original_rank = ranks_desc(original)
    weighted_rank = ranks_desc(weighted)
    size_ranks = np.vstack([ranks_desc(src["contrib"][:, k]) for k in range(K_MAX)]).T
    size_corr = []
    for k in range(K_MAX):
        item = spearman_pair(-single, src["contrib"][:, k])
        item["base_size"] = k + 1
        item["weight"] = float(weights_k[k])
        size_corr.append(item)
    loo_corr = {
        "negative_single_eer_vs_loo": spearman_pair(-single, delta),
        "original_contribution_vs_loo": spearman_pair(original, delta),
        "weighted_contribution_vs_loo": spearman_pair(weighted, delta),
    }
    original_agree, original_mismatch = sign_agree(original, delta)
    weighted_agree, weighted_mismatch = sign_agree(weighted, delta)
    layers = []
    for i in range(N_LAYERS):
        layers.append({
            "layer": f"L{i}",
            "single": float(single[i]),
            "single_rank": int(single_rank[i]),
            "weight": float(rel_weights[i]),
            "weight_rank": int(weight_rank[i]),
            "original": float(original[i]),
            "original_rank": int(original_rank[i]),
            "weighted": float(weighted[i]),
            "weighted_rank": int(weighted_rank[i]),
            "rank_change": int(original_rank[i] - weighted_rank[i]),
            "sign": signs[i],
            "quadrant": quadrants[i],
            "loo_eer": float(loo_src["loo_percent"][i]),
            "loo_delta": float(delta[i]),
            "original_loo_agree": i in original_agree,
            "weighted_loo_agree": i in weighted_agree,
        })
    quad_layers = {key: [i for i, label in enumerate(quadrants) if label == key] for key in QUADRANTS}
    groups = {
        name: group_stats(idx, single, weighted, rel_weights, signs, quadrants, delta)
        for name, idx in GROUPS.items()
    }
    flips = []
    flip_pos_to_neg = []
    for i in range(N_LAYERS):
        flip = first_sign_flip(src["contrib"][i])
        if flip:
            flips.append({"layer": f"L{i}", **flip})
            if src["contrib"][i, 0] > 0 and np.any(src["contrib"][i] < 0):
                flip_pos_to_neg.append(f"L{i}")
    small_mean = src["contrib"][:, :3].mean(axis=1)
    small_leaders = [f"L{i}" for i in np.argsort(-small_mean)[:8]]
    rank_rise = []
    for i in range(N_LAYERS):
        rise = int(size_ranks[i, 0] - size_ranks[i, -1])
        if rise >= 3:
            rank_rise.append((rise, f"L{i} (k=1 rank {int(size_ranks[i, 0])} → k=24 rank {int(size_ranks[i, -1])})"))
    rank_rise.sort(reverse=True)
    focus = {}
    for name, idx in (("L11", 11), ("L23", 23), ("L21", 21)):
        focus[name] = {
            "rank_k1": int(size_ranks[idx, 0]),
            "rank_k24": int(size_ranks[idx, -1]),
            "original_rank": int(original_rank[idx]),
            "weighted_rank": int(weighted_rank[idx]),
            "weight_rank": int(weight_rank[idx]),
            "weighted": float(weighted[idx]),
            "original": float(original[idx]),
            "weight": float(rel_weights[idx]),
        }
    plot_cfg = default_plot_cfg(med_x)
    plot_cfg["figure_stem"] = cfg["figure_stem"]
    loo = {
        "full_macro_percent": loo_src["full_macro_percent"],
        "correlations": loo_corr,
        "original_agree_n": len(original_agree),
        "weighted_agree_n": len(weighted_agree),
        "original_agree": [f"L{i}" for i in original_agree],
        "weighted_agree": [f"L{i}" for i in weighted_agree],
        "original_mismatch": original_mismatch,
        "weighted_mismatch": weighted_mismatch,
        "weighted_neg_and_loo_neg": [i for i in range(N_LAYERS) if weighted[i] < 0 and delta[i] < 0],
        "weighted_pos_and_loo_pos": [i for i in range(N_LAYERS) if weighted[i] > 0 and delta[i] > 0],
        "quadrant_loo": quadrant_loo_stats(quad_layers, delta, weighted),
        "negative_weighted_all_loo_negative": all(delta[i] < 0 for i, s in enumerate(signs) if s == "negative"),
    }
    result = {
        "layers": layers,
        "correlations": corr,
        "groups": groups,
        "size_correlations": size_corr,
        "quadrants": quad_layers,
        "median_single_eer_pct": med_x,
        "flip_positive_to_negative": flip_pos_to_neg,
        "small_size_leaders": small_leaders,
        "rank_rise_with_size": [text for _, text in rank_rise],
        "focus": focus,
        "figure_stem": cfg["figure_stem"],
        "protocol": protocol,
        "loo": loo,
        "unchanged": unchanged,
    }

    target_fig_dir = preview_dir if preview_dir is not None else figures_dir
    log("Drawing revised four-quadrant figure")
    plot_qa = plot_figure(target_fig_dir, cfg["figure_stem"], single, weighted, rel_weights, med_x, plot_cfg)
    if preview_dir is not None:
        write_json(preview_dir / "plot_qa.json", plot_qa)
        write_json(preview_dir / "preview_summary.json", {
            "quadrants": {key: [f"L{i}" for i in idxs] for key, idxs in quad_layers.items()},
            "loo_correlations": loo_corr,
            "weighted_agree_n": loo["weighted_agree_n"],
            "original_agree_n": loo["original_agree_n"],
            "plot_qa": plot_qa,
        })
        log(f"Preview written to {preview_dir}; collisions={plot_qa['n_label_collisions']}")
        return {"preview": True, "plot_qa": plot_qa, "quadrants": result["quadrants"], "loo": loo}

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
                "median_single_eer" if row["single"] == med_x else ("zero_contribution" if row["weighted"] == 0.0 else ""),
            )
            for row in layers
        ],
    )
    shutil.copy2(cfg["source_v1_contribution_by_size"], results_dir / "contribution_by_size.csv")
    shutil.copy2(cfg["source_v1_size_rank"], results_dir / "size_rank_and_correlation.csv")
    write_json(results_dir / "correlations.json", {
        "layer_level": corr,
        "by_base_size": size_corr,
        "leave_one_out": loo_corr,
        "v1_layer_level_identical": True,
    })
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
                row["original_loo_agree"], row["weighted_loo_agree"], row["quadrant"],
            )
            for row in layers
        ],
    )
    write_json(results_dir / "loo_consistency.json", {
        "definition": "D(i)=EER_without_i - EER_full",
        "unit": "pp",
        "full_macro_percent": loo_src["full_macro_percent"],
        "protocol": protocol,
        "correlations": loo_corr,
        "original_agree_n": loo["original_agree_n"],
        "weighted_agree_n": loo["weighted_agree_n"],
        "original_mismatch": [f"L{i}" for i in original_mismatch],
        "weighted_mismatch": [f"L{i}" for i in weighted_mismatch],
        "weighted_neg_and_loo_neg": [f"L{i}" for i in loo["weighted_neg_and_loo_neg"]],
        "weighted_pos_and_loo_pos": [f"L{i}" for i in loo["weighted_pos_and_loo_pos"]],
        "negative_weighted_all_loo_negative": loo["negative_weighted_all_loo_negative"],
        "quadrant_loo": loo["quadrant_loo"],
        "internal_consistency_only": True,
        "not_independent_generalization": True,
        "loo_is_not_ground_truth_importance": True,
    })
    write_json(results_dir / "quadrant_group_summary.json", {
        "median_single_eer_pct": med_x,
        "y_split_pp": 0.0,
        "quadrants": {key: [f"L{i}" for i in idxs] for key, idxs in quad_layers.items()},
        "groups": groups,
        "sign_flips": flips,
        "quadrant_loo": loo["quadrant_loo"],
    })
    write_csv(
        results_dir / "plot_data.csv",
        (
            "Layer", "Single-layer Macro EER (%)", "Size-weighted Mean Marginal Contribution (pp)",
            "Original Mean Weight", "Quadrant", "Leave-one-out contribution D (pp)",
        ),
        [(row["layer"], row["single"], row["weighted"], row["weight"], row["quadrant"], row["loo_delta"]) for row in layers],
    )
    write_json(config_dir / "plot_config.json", plot_cfg)
    shutil.copy2(cfg_path, config_dir / "analysis_config.json")
    write_json(logs_dir / "plot_qa.json", plot_qa)
    write_json(logs_dir / "protocol_check.json", protocol)
    if plot_qa["n_label_collisions"]:
        write_json(status_path, {"status": "failed", "stage": "plot", "plot_qa": plot_qa, "finished_at": now()})
        raise ValueError(f"Figure labels still overlap or are clipped: {plot_qa['collision_layers']}")
    report_path.write_text(render_report(result, plot_cfg), encoding="utf-8")
    shutil.copy2(Path(__file__).resolve(), scripts_dir / "size_weighted_contribution_revision.py")
    shutil.copy2(SCRIPT_DIR / "size_weighted_contribution.py", scripts_dir / "size_weighted_contribution.py")
    summary = {
        "seed": 42,
        "revision": "quadrant_zero_split_and_loo_consistency",
        "reused_contribution_by_size": True,
        "reran_exhaustive_enumeration": False,
        "reran_leave_one_out": False,
        "contribution_values_unchanged": True,
        "original_correlations_unchanged": True,
        "source_array_sha256": src["array_sha256"],
        "highest_weighted_layer": f"L{int(np.argmax(weighted))}",
        "highest_weighted_pp": float(weighted.max()),
        "lowest_weighted_layer": f"L{int(np.argmin(weighted))}",
        "lowest_weighted_pp": float(weighted.min()),
        "negative_weighted_layers": [f"L{i}" for i, s in enumerate(signs) if s == "negative"],
        "positive_weighted_layers": [f"L{i}" for i, s in enumerate(signs) if s == "positive"],
        "median_single_eer_pct": med_x,
        "y_split_pp": 0.0,
        "quadrants": {key: [f"L{i}" for i in idxs] for key, idxs in quad_layers.items()},
        "correlations": corr,
        "loo_correlations": loo_corr,
        "original_loo_agree_n": loo["original_agree_n"],
        "weighted_loo_agree_n": loo["weighted_agree_n"],
        "weighted_loo_mismatch": [f"L{i}" for i in weighted_mismatch],
        "groups": groups,
        "plot_qa": plot_qa,
        "protocol": protocol,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(results_dir / "summary.json", summary)
    members = [
        f"reports/{cfg['report_name']}",
        "results/seed42_v2/layer_metrics.csv",
        "results/seed42_v2/quadrant_classification.csv",
        "results/seed42_v2/contribution_by_size.csv",
        "results/seed42_v2/size_rank_and_correlation.csv",
        "results/seed42_v2/correlations.json",
        "results/seed42_v2/loo_consistency.csv",
        "results/seed42_v2/loo_consistency.json",
        "results/seed42_v2/quadrant_group_summary.json",
        "results/seed42_v2/plot_data.csv",
        "results/seed42_v2/summary.json",
        "config/seed42_v2/plot_config.json",
        "config/seed42_v2/analysis_config.json",
        f"figures/seed42_v2/{cfg['figure_stem']}.png",
        f"figures/seed42_v2/{cfg['figure_stem']}.pdf",
        f"figures/seed42_v2/{cfg['figure_stem']}.svg",
        "scripts/size_weighted_contribution_revision.py",
        "scripts/size_weighted_contribution.py",
    ]
    write_json(status_path, {"status": "running", "started_at": now(), "stage": "package"})
    log("Packaging core v2 analysis archive")
    package = package_results(cfg, out_dir, members)
    summary["package"] = package
    summary["elapsed_seconds"] = time.perf_counter() - started
    write_json(results_dir / "summary.json", summary)
    write_json(
        status_path,
        {
            "status": "complete",
            "finished_at": now(),
            "elapsed_seconds": summary["elapsed_seconds"],
            "output_dir": str(out_dir),
            "report": str(report_path),
            "package": package["path"],
        },
    )
    log(f"Complete in {summary['elapsed_seconds']:.2f}s; package={package['path']} bytes={package['bytes']}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--preview-dir")
    args = parser.parse_args()
    run(Path(args.config), Path(args.preview_dir) if args.preview_dir else None)


if __name__ == "__main__":
    main()
