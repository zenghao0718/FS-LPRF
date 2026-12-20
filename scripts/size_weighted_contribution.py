#!/usr/bin/env python3
"""Recompute Seed 42 layer contributions with size-weighted marginal averages.

This script reuses the completed exhaustive contribution_by_size.csv. It does
not retrain, extract features, rescore combinations, or rerun enumeration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from scipy.stats import spearmanr

N_LAYERS = 25
K_MIN, K_MAX = 1, 24
WEIGHT_DENOM = 324
QUADRANTS = {
    "core": "Core discriminative layers",
    "complementary": "Complementary candidates",
    "low_value": "Low-value layers",
    "low_marginal": "Low marginal contribution layers",
    "median_boundary": "median_boundary",
}
QUAD_FACE = {
    "core": "#e7f6ea",
    "complementary": "#e6f1fb",
    "low_value": "#f1f1f1",
    "low_marginal": "#fbeee3",
}
GROUPS = {
    "shallow": list(range(0, 8)),
    "middle": list(range(8, 17)),
    "high": list(range(17, 25)),
    "later": list(range(8, 25)),
}


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def read_csv(path: Path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def ranks_desc(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def ranks_asc(values: np.ndarray) -> np.ndarray:
    return ranks_desc(-np.asarray(values, dtype=np.float64))


def spearman_pair(x, y) -> dict:
    coeff = spearmanr(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    rho = float(coeff.statistic) if np.isfinite(coeff.statistic) else None
    pval = float(coeff.pvalue) if np.isfinite(coeff.pvalue) else None
    return {"rho": rho, "p_value_two_sided": pval, "n_layers": int(len(x))}


def size_weights() -> np.ndarray:
    raw = np.arange(K_MIN, K_MAX + 1, dtype=np.float64) + 1.0
    if int(raw.sum()) != WEIGHT_DENOM:
        raise ValueError("Size-weight denominator is not 324")
    weights = raw / float(WEIGHT_DENOM)
    if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-15):
        raise ValueError("Size weights do not sum to 1")
    return weights


class PiecewiseLinear:
    def __init__(self, data_knots, display_knots):
        self.data = np.asarray(data_knots, dtype=np.float64)
        self.display = np.asarray(display_knots, dtype=np.float64)
        if self.data.ndim != 1 or len(self.data) < 2:
            raise ValueError("Need at least two scale knots")
        if not (np.all(np.diff(self.data) > 0) and np.all(np.diff(self.display) > 0)):
            raise ValueError("Scale knots must be strictly increasing")

    def forward(self, values):
        return np.interp(np.asarray(values, dtype=np.float64), self.data, self.display)

    def inverse(self, values):
        return np.interp(np.asarray(values, dtype=np.float64), self.display, self.data)


def load_sources(cfg):
    contrib_rows = read_csv(Path(cfg["source_contribution_by_size"]))
    summary_rows = read_csv(Path(cfg["source_layer_summary"]))
    weight_rows = read_csv(Path(cfg["source_original_weights"]))
    size_rows = read_csv(Path(cfg["source_combination_size_summary"]))
    summary = json.loads(Path(cfg["source_summary"]).read_text(encoding="utf-8"))
    if len(contrib_rows) != 600:
        raise ValueError(f"Expected 600 contribution rows, got {len(contrib_rows)}")
    if len(summary_rows) != N_LAYERS or len(weight_rows) != 16 or len(size_rows) != N_LAYERS:
        raise ValueError("Unexpected source table sizes")
    contrib = np.full((N_LAYERS, K_MAX), np.nan, dtype=np.float64)
    pairs = np.zeros((N_LAYERS, K_MAX), dtype=np.int64)
    seen = set()
    for row in contrib_rows:
        layer = int(row["Layer"][1:])
        size = int(row["Base size"])
        key = (layer, size)
        if key in seen or not (0 <= layer < N_LAYERS and K_MIN <= size <= K_MAX):
            raise ValueError(f"Invalid contribution row: {row}")
        expected = math.comb(N_LAYERS - 1, size)
        got = int(row["Paired masks"])
        if got != expected:
            raise ValueError(f"Paired mask count mismatch for L{layer} k={size}: {got} != {expected}")
        contrib[layer, size - 1] = float(row["Mean Marginal Contribution (pp)"])
        pairs[layer, size - 1] = got
        seen.add(key)
    if len(seen) != 600 or not np.isfinite(contrib).all():
        raise ValueError("Incomplete or non-finite contribution_by_size table")
    single = np.array([float(r["Single-layer Macro EER (%)"]) for r in summary_rows], dtype=np.float64)
    original_joint = np.array([float(r["Joint Contribution (pp)"]) for r in summary_rows], dtype=np.float64)
    weights = np.array([float(r["Original Mean Weight"]) for r in summary_rows], dtype=np.float64)
    names = [r["Layer"] for r in summary_rows]
    if names != [f"L{i}" for i in range(N_LAYERS)]:
        raise ValueError("layer_summary.csv is not ordered L0-L24")
    attack_weights = np.array(
        [[float(r[f"L{i}"]) for i in range(N_LAYERS)] for r in weight_rows], dtype=np.float64
    )
    if not np.allclose(attack_weights.mean(axis=0), weights, rtol=0.0, atol=0.0):
        raise ValueError("Original mean weights do not match original_weights_by_attack.csv")
    for row in size_rows:
        size = int(row["Size"])
        if int(row["Combinations"]) != math.comb(N_LAYERS, size):
            raise ValueError(f"Combination count mismatch at size {size}")
    original = contrib.mean(axis=1)
    if not np.array_equal(original, original_joint):
        max_diff = float(np.max(np.abs(original - original_joint)))
        raise ValueError(f"Original equal-weight contributions were not reproduced: max diff {max_diff}")
    array_path = Path(cfg["source_array"])
    array_sha = sha256_file(array_path)
    if array_sha != cfg["expected_array_sha256"]:
        raise ValueError("macro_eer_by_mask.npy SHA-256 does not match the original experiment")
    eer = np.load(array_path, mmap_mode="r", allow_pickle=False)
    if eer.shape != ((1 << N_LAYERS),) or eer.dtype != np.dtype("<f8") or not np.isnan(eer[0]):
        raise ValueError("Unexpected mask-indexed EER array")
    recovered = np.array([eer[1 << i] * 100.0 for i in range(N_LAYERS)], dtype=np.float64)
    if not np.array_equal(recovered, single):
        raise ValueError("Single-layer EER does not match the original mask array")
    if summary["evaluated_nonempty_masks"] != cfg["expected_nonempty_masks"]:
        raise ValueError("Original summary does not cover every nonempty mask")
    return {
        "contrib": contrib,
        "pairs": pairs,
        "single": single,
        "original": original,
        "weights": weights,
        "summary": summary,
        "array_sha256": array_sha,
        "contrib_rows": contrib_rows,
    }


def classify(single, contrib):
    med_x = float(np.median(single))
    med_y = float(np.median(contrib))
    labels = []
    for x, y in zip(single, contrib, strict=True):
        if x == med_x or y == med_y:
            labels.append("median_boundary")
        elif x < med_x:
            labels.append("core" if y > med_y else "low_marginal")
        else:
            labels.append("complementary" if y > med_y else "low_value")
    return med_x, med_y, labels


def sign_label(value: float) -> str:
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "zero"


def first_sign_flip(series: np.ndarray):
    for k in range(1, len(series)):
        if series[k - 1] > 0 and series[k] < 0:
            return {"from_k": k, "to_k": k + 1, "from_value": float(series[k - 1]), "to_value": float(series[k])}
        if series[k - 1] < 0 and series[k] > 0:
            return {"from_k": k, "to_k": k + 1, "from_value": float(series[k - 1]), "to_value": float(series[k])}
    return None


def group_stats(indices, single, weighted, weights, signs, quadrants):
    idx = np.asarray(indices, dtype=np.int64)
    quad_counts = {key: 0 for key in QUADRANTS}
    for i in idx:
        quad_counts[quadrants[i]] += 1
    return {
        "layers": [f"L{i}" for i in idx],
        "n_layers": int(len(idx)),
        "mean_single_eer_pct": float(single[idx].mean()),
        "mean_weighted_contribution_pp": float(weighted[idx].mean()),
        "mean_original_weight": float(weights[idx].mean()),
        "sum_original_weight": float(weights[idx].sum()),
        "n_positive": int(sum(signs[i] == "positive" for i in idx)),
        "n_negative": int(sum(signs[i] == "negative" for i in idx)),
        "n_zero": int(sum(signs[i] == "zero" for i in idx)),
        "quadrant_counts": quad_counts,
    }


def place_labels(ax, xs, ys, occupied_boxes):
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points = ax.transData.transform(np.column_stack([xs, ys]))
    bounds = ax.get_window_extent(renderer)
    scale = fig.dpi / 72.0
    font = FontProperties(size=8.2)
    point_boxes = np.column_stack([points - 6.0, points + 6.0])
    occupied = [np.asarray(box, dtype=np.float64) for box in occupied_boxes]
    occupied.extend(point_boxes)
    diff = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    np.fill_diagonal(diff, np.inf)
    order = np.argsort(diff.min(axis=1), kind="stable")
    angles = np.deg2rad([90, 270, 0, 180, 45, 135, 315, 225, 60, 120, 240, 300, 20, 160, 200, 340])
    vectors = np.column_stack([np.cos(angles), np.sin(angles)])
    placements = []

    def overlap(box, others):
        total = 0.0
        for other in others:
            low = np.maximum(box[:2], other[:2])
            high = np.minimum(box[2:], other[2:])
            total += float(np.maximum(0.0, high - low).prod())
        return total

    for i in order:
        label = f"L{i}"
        width, height, descent = renderer.get_text_width_height_descent(label, font, ismath=False)
        radius = np.array([width / 2.0 + 2.0, (height + descent) / 2.0 + 2.0])
        best = None
        for radius_pt in (11, 15, 19, 24, 30, 37, 45, 54):
            for dx, dy in vectors * radius_pt * scale:
                loc = points[i] + (dx, dy)
                box = np.r_[loc - radius, loc + radius]
                outside = (
                    box[0] < bounds.x0 + 2
                    or box[1] < bounds.y0 + 2
                    or box[2] > bounds.x1 - 2
                    or box[3] > bounds.y1 - 2
                )
                penalty = (1e6 if outside else 0.0) + 800.0 * overlap(box, occupied) + radius_pt
                if best is None or penalty < best[0]:
                    best = (penalty, box, dx, dy)
            if best[0] < 20:
                break
        _, box, dx, dy = best
        occupied.append(box)
        placements.append((i, dx / scale, dy / scale, box, best[0]))
        ax.annotate(
            label,
            (xs[i], ys[i]),
            xytext=(dx / scale, dy / scale),
            textcoords="offset points",
            ha="center",
            va="center",
            zorder=5,
            fontproperties=font,
            color="#19242c",
            annotation_clip=False,
        )
    collisions = [item for item in placements if item[4] >= 800]
    return placements, collisions


def apply_manual_labels(ax, xs, ys, offsets):
    font = FontProperties(size=8.2)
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
    point_boxes = [np.r_[p - 6.5, p + 6.5] for p in points]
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
    return placements, collisions


def plot_figure(out_dir: Path, stem: str, single, weighted, weights, med_x, med_y, plot_cfg):
    x_scale = PiecewiseLinear(plot_cfg["x_data_knots"], plot_cfg["x_display_knots"])
    y_scale = PiecewiseLinear(plot_cfg["y_data_knots"], plot_cfg["y_display_knots"])
    xs = x_scale.forward(single)
    ys = y_scale.forward(weighted)
    med_u = float(x_scale.forward(med_x))
    med_v = float(y_scale.forward(med_y))
    fig, ax = plt.subplots(figsize=tuple(plot_cfg["figsize_in"]), dpi=120)
    fig.subplots_adjust(left=0.11, right=0.86, bottom=0.12, top=0.96)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.invert_xaxis()
    ax.add_patch(Rectangle((0.0, med_v), med_u, 1.0 - med_v, facecolor=QUAD_FACE["core"], edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((med_u, med_v), 1.0 - med_u, 1.0 - med_v, facecolor=QUAD_FACE["complementary"], edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((med_u, 0.0), 1.0 - med_u, med_v, facecolor=QUAD_FACE["low_value"], edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((0.0, 0.0), med_u, med_v, facecolor=QUAD_FACE["low_marginal"], edgecolor="none", zorder=0))
    cmap = LinearSegmentedColormap.from_list("reliability", plt.colormaps["Blues"](np.linspace(0.28, 0.96, 256)))
    lo, hi = float(weights.min()), float(weights.max())
    scatter = ax.scatter(
        xs, ys, c=weights, norm=Normalize(lo, hi), cmap=cmap, s=plot_cfg["scatter_size"],
        edgecolors="#254352", linewidths=0.5, zorder=3,
    )
    cbar = fig.colorbar(scatter, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("Original mean reliability weight")
    cbar.set_ticks(np.linspace(lo, hi, 5))
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    xticks = plot_cfg["x_ticks"]
    yticks = plot_cfg["y_ticks"]
    ax.set_xticks(x_scale.forward(xticks))
    ax.set_xticklabels([f"{tick:g}" for tick in xticks])
    ax.set_yticks(y_scale.forward(yticks))
    ax.set_yticklabels([f"{tick:g}" for tick in yticks])
    ax.set_xlabel("Single-layer Macro EER (%)")
    ax.set_ylabel("Size-weighted mean marginal contribution (pp)")
    ax.spines[["top", "right"]].set_visible(False)
    title_pos = plot_cfg["quadrant_title_display"]
    title_boxes = []
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    title_font = FontProperties(size=8.0)
    for key, (tx, ty) in title_pos.items():
        text = ax.text(tx, ty, QUADRANTS[key], ha="center", va="center", color="#5b666e",
                       fontproperties=title_font, zorder=2)
        bbox = text.get_window_extent(renderer).expanded(1.04, 1.18)
        title_boxes.append(np.array([bbox.x0, bbox.y0, bbox.x1, bbox.y1]))
    offsets = [tuple(plot_cfg["label_offsets_pt"][f"L{i}"]) for i in range(N_LAYERS)]
    placements, collisions = apply_manual_labels(ax, xs, ys, offsets)
    for box in title_boxes:
        for i, item in enumerate(placements):
            low = np.maximum(box[:2], item[3][:2])
            high = np.minimum(box[2:], item[3][2:])
            if np.all(high > low):
                collisions.append((i, "title"))
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=320, facecolor="white")
    plt.close(fig)
    return {
        "n_label_collisions": len(collisions),
        "collision_layers": [f"L{item[0]}" for item in collisions],
        "label_offsets_pt": {f"L{item[0]}": [item[1], item[2]] for item in placements},
    }


def fmt_rho(item) -> str:
    if item["rho"] is None:
        return "undefined"
    return f"ρ = {item['rho']:+.4f}, two-sided p = {item['p_value_two_sided']:.4g}"


def layer_join(indices) -> str:
    return "、".join(f"L{i}" for i in indices) if len(indices) else "无"


def render_report(result, plot_cfg) -> str:
    layers = result["layers"]
    corr = result["correlations"]
    groups = result["groups"]
    size_corr = result["size_correlations"]
    weighted = np.array([row["weighted"] for row in layers])
    original = np.array([row["original"] for row in layers])
    single = np.array([row["single"] for row in layers])
    best_w = int(np.argmax(weighted))
    worst_w = int(np.argmin(weighted))
    neg = [i for i, row in enumerate(layers) if row["sign"] == "negative"]
    pos = [i for i, row in enumerate(layers) if row["sign"] == "positive"]
    improved = [i for i, row in enumerate(layers) if row["rank_change"] > 0]
    declined = [i for i, row in enumerate(layers) if row["rank_change"] < 0]
    unchanged = [i for i, row in enumerate(layers) if row["rank_change"] == 0]
    flip_pos_to_neg = result["flip_positive_to_negative"]
    small = result["small_size_leaders"]
    rho_start = size_corr[0]["rho"]
    rho_end = size_corr[-1]["rho"]
    shallow, later = groups["shallow"], groups["later"]
    lines = [
        "# FS-LPRF Seed 42 规模加权平均边际贡献分析",
        "",
        "## 1. 实验目的",
        "",
        "在已完成的 Seed 42 全组合穷举结果上，仅调整不同组合规模之间的统计权重，重新计算各层平均边际贡献、排名、相关性与四象限分类。组合内部仍为等权分数融合，原始可靠性权重和全部组合 Macro EER 保持不变。",
        "",
        "## 2. 原统计方案及调整原因",
        "",
        "原方案对目标层 i 计算 C(i,k) = Mean[EER(S) − EER(S ∪ {i})]，其中 |S| = k，k = 1…24，再取 C_original(i) = Σ C(i,k) / 24。该平均对 24 种已有组合规模赋予相同权重。",
        "",
        "由于组合内部等权融合，新加入一层在融合分数中的权重为 1/(k+1)，已有组合越大，该层对融合分数的直接份额越小。同时，小规模组合上的边际贡献绝对值通常更大，等权平均会使小规模结果对最终贡献产生较强影响。因此本次提高较大规模组合的统计权重，用于观察大规模融合场景下的层级贡献。该加权是统计策略，并不宣称能够精确抵消 EER 的非线性变化。",
        "",
        "## 3. 新统计公式与权重设计依据",
        "",
        "规模权重定义为 w(k) = (k+1) / Σ_{j=1}^{24} (j+1)。因为 2+3+…+25 = 324，所以 w(k) = (k+1)/324，权重和为 1。",
        "",
        "C_weighted(i) = Σ_{k=1}^{24} w(k) C(i,k) = [2 C(i,1) + 3 C(i,2) + … + 25 C(i,24)] / 324。",
        "",
        "k 表示加入目标层之前已有的层数；继续排除空组合，不包含 k = 0。不引入标准 Shapley 值，不以平均排名代替贡献数值，也不再按各规模的组合数量加权。贡献单位仍为百分点（pp）；正值表示加入该层后平均降低 Macro EER。",
        "",
        "## 4. 数据来源及关键实验协议",
        "",
        "- 方法：FS-LPRF 手工可靠性权重主方法；checkpoint：`codec_offline_v1/step_4000.pt`。",
        "- 数据与协议：ASVspoof5 Track 1 Eval，Attack-aware 10-shot，Seed 42，A17–A32，L0–L24。",
        "- 原始穷举：33,554,431 个非空组合；组合内部等权融合；指标为 Macro EER。",
        "- 本次直接复用原始实验 [`contribution_by_size.csv`](../../layer_discriminability/results/combination_exhaustive/seed42_v1/analysis/contribution_by_size.csv) 中已计算的 25×24 分规模贡献，未重新训练、提取特征、测试模型或重跑穷举。本实验目录中的同名文件是该表的分析副本。",
        "- 本次为 Seed 42 单种子分析。规模加权贡献与主方法原始可靠性权重属于不同概念，该指标不属于标准 Shapley 值。",
        "",
        "## 5. 全部 25 层的指标与排名",
        "",
        "单层判别能力排名按 Macro EER 从低到高；贡献排名与可靠性权重排名按数值从高到低。排名变化 = 原方案贡献排名 − 新方案贡献排名，正值表示新方案中相对名次上升。",
        "",
        "| Layer | 单层 Macro EER (%) | 单层排名 | 原始平均权重 | 权重排名 | 原方案贡献 (pp) | 原方案排名 | 规模加权贡献 (pp) | 新方案排名 | 排名变化 | 正负性 | 四象限 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in layers:
        lines.append(
            f"| {row['layer']} | {row['single']:.4f} | {row['single_rank']} | {row['weight']:.5f} | "
            f"{row['weight_rank']} | {row['original']:+.4f} | {row['original_rank']} | "
            f"{row['weighted']:+.4f} | {row['weighted_rank']} | {row['rank_change']:+d} | "
            f"{row['sign']} | {row['quadrant']} |"
        )
    lines.extend([
        "",
        "完整精度见 [`layer_metrics.csv`](../results/seed42_v1/layer_metrics.csv)。展示值四舍五入，分类与排名均按原始精度计算。",
        "",
        "## 6. 原方案与新方案结果对比",
        "",
        f"- 原方案贡献最高为 L{int(np.argmax(original))}（{original.max():+.4f} pp），最低为 L{int(np.argmin(original))}（{original.min():+.4f} pp）。",
        f"- 新方案贡献最高为 L{best_w}（{weighted[best_w]:+.4f} pp），最低为 L{worst_w}（{weighted[worst_w]:+.4f} pp）。",
        f"- 原方案负贡献层：{layer_join([i for i, v in enumerate(original) if v < 0])}。",
        f"- 新方案负贡献层：{layer_join(neg)}。",
        f"- 新方案正贡献层：{layer_join(pos)}。",
        f"- 贡献排名上升的层：{layer_join(improved)}；下降的层：{layer_join(declined)}；不变的层：{layer_join(unchanged)}。",
        "- 规模加权后，各层贡献的绝对值整体小于原等权平均，因为较大规模上的边际贡献数值通常更接近 0。比较时应同时看符号、相对排名和与单层能力的关系，不宜直接对比新旧贡献的绝对幅度。",
        "",
        "## 7. Spearman 相关性分析",
        "",
        "单层能力使用 −EER，数值越大表示单层判别能力越强。下列系数只描述本实验中的层间排序关联，不解释为因果关系。",
        "",
        f"- 原始平均可靠性权重与单层判别能力：{fmt_rho(corr['weight_vs_negative_single_eer'])}。",
        f"- 原始平均可靠性权重与原方案平均边际贡献：{fmt_rho(corr['weight_vs_original_contribution'])}。",
        f"- 原始平均可靠性权重与新方案规模加权贡献：{fmt_rho(corr['weight_vs_weighted_contribution'])}。",
        f"- 单层判别能力与原方案平均边际贡献：{fmt_rho(corr['negative_single_eer_vs_original_contribution'])}。",
        f"- 单层判别能力与新方案规模加权贡献：{fmt_rho(corr['negative_single_eer_vs_weighted_contribution'])}。",
        f"- 原方案贡献与新方案贡献：{fmt_rho(corr['original_vs_weighted_contribution'])}。",
        "",
        "## 8. 不同组合规模下的贡献变化",
        "",
        f"单层判别能力与分规模边际贡献的 Spearman 系数从 k = 1 的 {rho_start:+.4f} 变化到 k = 24 的 {rho_end:+.4f}。完整序列见 [`size_rank_and_correlation.csv`](../results/seed42_v1/size_rank_and_correlation.csv)。",
        "",
        f"- 小规模组合（k = 1…3）平均贡献较高的层：{', '.join(small)}。这些层在已有组合很少时，加入后对 Macro EER 的平均改善更明显。",
        f"- 随组合规模增加、相对贡献排名上升较明显的层：{', '.join(result['rank_rise_with_size'])}。",
        f"- 贡献由正转负的层：{', '.join(flip_pos_to_neg) if flip_pos_to_neg else '无'}。",
        f"- L11 的分规模贡献排名从 k = 1 的第 {result['focus']['L11']['rank_k1']} 名变为 k = 24 的第 {result['focus']['L11']['rank_k24']} 名；原方案总排名第 {result['focus']['L11']['original_rank']}，新方案第 {result['focus']['L11']['weighted_rank']}。",
        f"- L23 的分规模贡献排名从 k = 1 的第 {result['focus']['L23']['rank_k1']} 名变为 k = 24 的第 {result['focus']['L23']['rank_k24']} 名；原方案总排名第 {result['focus']['L23']['original_rank']}，新方案第 {result['focus']['L23']['weighted_rank']}。L23 单层 Macro EER 为 {single[23]:.4f}%，单层能力弱，但在较大组合中的相对贡献排名高于小规模情形。",
        f"- L21 的原始平均可靠性权重为 {layers[21]['weight']:.5f}，权重排名第 {layers[21]['weight_rank']}；原方案贡献 {layers[21]['original']:+.4f} pp（排名第 {layers[21]['original_rank']}），新方案贡献 {layers[21]['weighted']:+.4f} pp（排名第 {layers[21]['weighted_rank']}）。权重最高与联合贡献并不一致。",
        "",
        "## 9. 四象限散点图及其解读",
        "",
        f"横轴为单层 Macro EER (%)，纵轴为规模加权平均边际贡献 (pp)，颜色为原始平均可靠性权重。划分使用两个指标各自的中位数：单层 EER 中位数 {result['median_single_eer_pct']:.6f}%，规模加权贡献中位数 {result['median_weighted_pp']:.6f} pp。恰好落在中位数上的层标记为 median_boundary，不强行划入某一象限。第三象限表示相对贡献较低，不等于负贡献；第二象限只表示潜在互补候选，不直接证明具体声学互补机制。",
        "",
        f"- 第一象限 Core discriminative layers：{layer_join(result['quadrants']['core'])}。",
        f"- 第二象限 Complementary candidates：{layer_join(result['quadrants']['complementary'])}。",
        f"- 第三象限 Low-value layers：{layer_join(result['quadrants']['low_value'])}。",
        f"- 第四象限 Low marginal contribution layers：{layer_join(result['quadrants']['low_marginal'])}。",
        f"- 位于中位数边界：{layer_join(result['quadrants']['median_boundary'])}。",
        "",
        f"![Seed 42 规模加权贡献四象限图](../figures/seed42_v1/{result['figure_stem']}.png)",
        "",
        "建议图注：Scatter plot of 25 layers for FS-LPRF Seed 42. The horizontal axis is single-layer Macro EER (%) and is reversed so that lower EER appears farther right. The vertical axis is the size-weighted mean marginal contribution (pp). Point colour encodes the original mean reliability weight. Quadrants are split by the median single-layer EER and the median size-weighted contribution; layers lying exactly on a median are marked as median_boundary. "
        + plot_cfg["caption_scale_note"],
        "",
        "## 10. 浅层、中层、高层的分组对比",
        "",
        "分组为探索性分析。L0 是 post_features，并非 Transformer 层。本次不执行浅层移除，也不修改主方法。",
        "",
        "| 分组 | 层 | 平均单层 EER (%) | 平均规模加权贡献 (pp) | 平均原始权重 | 权重总和 | 正贡献层数 | 负贡献层数 | 四象限分布 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for key, title in (("shallow", "浅层 L0–L7"), ("middle", "中层 L8–L16"), ("high", "高层 L17–L24"), ("later", "L8–L24")):
        g = groups[key]
        dist = ", ".join(f"{name} {count}" for name, count in g["quadrant_counts"].items() if count)
        lines.append(
            f"| {title} | {', '.join(g['layers'])} | {g['mean_single_eer_pct']:.4f} | "
            f"{g['mean_weighted_contribution_pp']:+.4f} | {g['mean_original_weight']:.5f} | "
            f"{g['sum_original_weight']:.5f} | {g['n_positive']} | {g['n_negative']} | {dist} |"
        )
    lines.extend([
        "",
        f"L0–L7 的平均单层 EER 为 {shallow['mean_single_eer_pct']:.4f}%，L8–L24 为 {later['mean_single_eer_pct']:.4f}%。"
        f"L0–L7 的平均规模加权贡献为 {shallow['mean_weighted_contribution_pp']:+.4f} pp，L8–L24 为 {later['mean_weighted_contribution_pp']:+.4f} pp。"
        f"L0–L7 中负贡献层 {shallow['n_negative']} 个、正贡献层 {shallow['n_positive']} 个；L8–L24 中负贡献层 {later['n_negative']} 个、正贡献层 {later['n_positive']} 个。",
        "",
        "## 11. 关键发现",
        "",
        f"1. 在规模加权统计下，贡献最高的层是 L{best_w}，最低的层是 L{worst_w}；负贡献层为 {layer_join(neg)}。",
        f"2. 原方案与新方案的贡献排序相关为 {fmt_rho(corr['original_vs_weighted_contribution'])}，说明加权改变了部分层次序，但没有彻底重排全部 25 层。",
        f"3. 原始可靠性权重与新方案贡献的相关为 {fmt_rho(corr['weight_vs_weighted_contribution'])}；L21 仍是权重最高层，但其规模加权贡献为负。",
        f"4. L23 单层能力弱，但随着组合规模增大，其相对贡献排名上升；L11 的相对贡献排名随规模增大而下降。",
        f"5. 浅层整体单层 EER 更高、平均规模加权贡献更低，且集中了更多负贡献层。该差异支持把浅层作为后续消融对象进行单独检验，但不能直接推出删除浅层会改善正式模型性能。",
        "",
        "## 12. 实验局限及后续浅层移除消融依据",
        "",
        "- 本次仅调整已有穷举结果在不同组合规模之间的统计权重，没有重新计算任何组合的 EER。",
        "- 结果来自 Seed 42 单一种子、同一测试协议，不能外推为跨种子或跨数据集结论。",
        "- 组合内部始终等权融合；规模加权贡献不是主方法的原始可靠性权重，也不是标准 Shapley 值。",
        "- 四象限是相对中位数划分。相对低贡献不等于负贡献；互补候选也不等于已经证实的互补机制。",
        "- 浅层平均表现较弱，为后续浅层移除消融提供了探索性依据。当前结果不能直接证明删除浅层能够改善正式模型性能，正式结论仍需独立消融实验。",
        "",
    ])
    return "\n".join(lines)


def package_results(cfg, out_dir: Path, members):
    archive = Path(cfg["package_path"])
    if archive.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {archive}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".size_weighted_archive_", dir=archive.parent) as tmp:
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
        figure = extract_dir / "figures" / "seed42_v1" / f"{cfg['figure_stem']}.png"
        if not report.is_file() or not figure.is_file():
            raise ValueError("Extracted archive is missing the report or figure")
        text = report.read_text(encoding="utf-8")
        if f"](../figures/seed42_v1/{cfg['figure_stem']}.png)" not in text:
            raise ValueError("Report figure relative path is missing")
        required = [
            f"reports/{cfg['report_name']}",
            "results/seed42_v1/layer_metrics.csv",
            "results/seed42_v1/contribution_by_size.csv",
            "results/seed42_v1/correlations.json",
            "results/seed42_v1/quadrant_group_summary.json",
            "results/seed42_v1/plot_data.csv",
            "config/seed42_v1/plot_config.json",
            "config/seed42_v1/analysis_config.json",
            f"figures/seed42_v1/{cfg['figure_stem']}.png",
            f"figures/seed42_v1/{cfg['figure_stem']}.pdf",
            f"figures/seed42_v1/{cfg['figure_stem']}.svg",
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
    }


def run(cfg_path: Path) -> dict:
    started = time.perf_counter()
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    package_path = Path(cfg["package_path"])
    if package_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {package_path}")
    results_dir = out_dir / cfg.get("results_subdir", "results/seed42_v1")
    figures_dir = out_dir / cfg.get("figures_subdir", "figures/seed42_v1")
    reports_dir = out_dir / "reports"
    config_dir = out_dir / cfg.get("config_subdir", "config/seed42_v1")
    logs_dir = out_dir / cfg.get("logs_subdir", "logs/seed42_v1")
    scripts_dir = out_dir / "scripts"
    for folder in (results_dir, figures_dir, reports_dir, config_dir, logs_dir, scripts_dir):
        folder.mkdir(parents=True, exist_ok=False)
    status_path = logs_dir / "run_status.json"
    write_json(status_path, {"status": "running", "started_at": now(), "stage": "load"})
    log("Loading and validating original exhaustive summaries")
    src = load_sources(cfg)
    weights_k = size_weights()
    weighted = (src["contrib"] * weights_k).sum(axis=1)
    original = src["original"]
    single = src["single"]
    rel_weights = src["weights"]
    if not np.isclose(weights_k[0], 2.0 / 324.0) or not np.isclose(weights_k[-1], 25.0 / 324.0):
        raise ValueError("Endpoint size weights are incorrect")
    write_json(status_path, {"status": "running", "started_at": now(), "stage": "statistics"})
    single_rank = ranks_asc(single)
    weight_rank = ranks_desc(rel_weights)
    original_rank = ranks_desc(original)
    weighted_rank = ranks_desc(weighted)
    med_x, med_y, quadrants = classify(single, weighted)
    signs = [sign_label(v) for v in weighted]
    size_ranks = np.vstack([ranks_desc(src["contrib"][:, k]) for k in range(K_MAX)]).T
    size_corr = []
    for k in range(K_MAX):
        item = spearman_pair(-single, src["contrib"][:, k])
        item["base_size"] = k + 1
        item["weight"] = float(weights_k[k])
        size_corr.append(item)
    corr = {
        "weight_vs_negative_single_eer": spearman_pair(rel_weights, -single),
        "weight_vs_original_contribution": spearman_pair(rel_weights, original),
        "weight_vs_weighted_contribution": spearman_pair(rel_weights, weighted),
        "negative_single_eer_vs_original_contribution": spearman_pair(-single, original),
        "negative_single_eer_vs_weighted_contribution": spearman_pair(-single, weighted),
        "original_vs_weighted_contribution": spearman_pair(original, weighted),
    }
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
        })
    groups = {name: group_stats(idx, single, weighted, rel_weights, signs, quadrants) for name, idx in GROUPS.items()}
    quad_layers = {key: [i for i, label in enumerate(quadrants) if label == key] for key in QUADRANTS}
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
    plot_cfg = {
        "figure_stem": cfg["figure_stem"],
        "x_axis": "Single-layer Macro EER (%)",
        "y_axis": "Size-weighted mean marginal contribution (pp)",
        "color": "Original mean reliability weight",
        "invert_xaxis": True,
        "scatter_size": 86,
        "figsize_in": [8.8, 6.3],
        "median_single_eer_pct": med_x,
        "median_weighted_pp": med_y,
        "scale": "piecewise_linear_monotonic",
        "x_data_knots": [7.45, 8.05, 8.70, 9.90, 12.40, 22.00, 36.30],
        "x_display_knots": [0.00, 0.14, 0.28, 0.46, 0.62, 0.82, 1.00],
        "y_data_knots": [-0.230, -0.150, -0.050, 0.040, 0.095, 0.145, 0.210, 0.290],
        "y_display_knots": [0.000, 0.130, 0.250, 0.360, 0.470, 0.620, 0.820, 1.000],
        "x_ticks": [35, 30, 25, 20, 15, 12, 11, 10, 9, 8],
        "y_ticks": [-0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25],
        "quadrant_title_display": {
            "core": [0.30, 0.90],
            "complementary": [0.80, 0.93],
            "low_value": [0.58, 0.055],
            "low_marginal": [0.22, 0.08],
        },
        "label_offsets_pt": {
            "L0": [12, 0], "L1": [-11, 0], "L2": [-11, -8], "L3": [-11, 0], "L4": [-13, 10],
            "L5": [0, -12], "L6": [0, 12], "L7": [13, 7], "L8": [13, -2], "L9": [-13, 2],
            "L10": [13, -2], "L11": [12, -14], "L12": [-14, 7], "L13": [13, -6], "L14": [-14, 9],
            "L15": [13, 0], "L16": [14, 8], "L17": [0, 13], "L18": [14, -4], "L19": [-14, 2],
            "L20": [0, 13], "L21": [-13, -10], "L22": [0, 13], "L23": [13, 8], "L24": [0, -13],
        },
        "quadrant_colors": QUAD_FACE,
        "no_median_lines": True,
        "no_zero_line": True,
        "no_label_leaders": True,
        "caption_scale_note": (
            "Both axes use continuous monotonic piecewise-linear scales so that dense regions are expanded "
            "and sparse regions are compressed; tick labels remain the original EER and contribution values. "
            "X knots (EER %) = [7.45, 8.05, 8.70, 9.90, 12.40, 22.00, 36.30] mapped to display "
            "[0.00, 0.14, 0.28, 0.46, 0.62, 0.82, 1.00]. Y knots (pp) = [-0.230, -0.150, -0.050, 0.040, 0.095, 0.145, 0.210, 0.290] "
            "mapped to display [0.000, 0.130, 0.250, 0.360, 0.470, 0.620, 0.820, 1.000]."
        ),
    }
    analysis = results_dir
    write_csv(
        analysis / "layer_metrics.csv",
        (
            "Layer", "Single-layer Macro EER (%)", "Single-layer discriminability rank",
            "Original Mean Weight", "Original Mean Weight rank",
            "Original Mean Marginal Contribution (pp)", "Original contribution rank",
            "Size-weighted Mean Marginal Contribution (pp)", "Size-weighted contribution rank",
            "Contribution rank change (original - weighted)", "Weighted contribution sign", "Quadrant",
        ),
        [
            (
                row["layer"], row["single"], row["single_rank"], row["weight"], row["weight_rank"],
                row["original"], row["original_rank"], row["weighted"], row["weighted_rank"],
                row["rank_change"], row["sign"], row["quadrant"],
            )
            for row in layers
        ],
    )
    shutil.copy2(cfg["source_contribution_by_size"], analysis / "contribution_by_size.csv")
    write_csv(
        analysis / "size_rank_and_correlation.csv",
        (
            "Base size", "Size weight", "Spearman rho (-EER vs contribution)", "Two-sided p-value",
            *(f"L{i} contribution (pp)" for i in range(N_LAYERS)),
            *(f"L{i} rank" for i in range(N_LAYERS)),
        ),
        [
            (
                k + 1, float(weights_k[k]), size_corr[k]["rho"], size_corr[k]["p_value_two_sided"],
                *[float(src["contrib"][i, k]) for i in range(N_LAYERS)],
                *[int(size_ranks[i, k]) for i in range(N_LAYERS)],
            )
            for k in range(K_MAX)
        ],
    )
    write_json(analysis / "correlations.json", {"layer_level": corr, "by_base_size": size_corr})
    write_json(
        analysis / "quadrant_group_summary.json",
        {
            "median_single_eer_pct": med_x,
            "median_weighted_pp": med_y,
            "quadrants": {key: [f"L{i}" for i in idxs] for key, idxs in quad_layers.items()},
            "groups": groups,
            "sign_flips": flips,
        },
    )
    write_csv(
        analysis / "plot_data.csv",
        (
            "Layer", "Single-layer Macro EER (%)", "Size-weighted Mean Marginal Contribution (pp)",
            "Original Mean Weight", "Quadrant",
        ),
        [(row["layer"], row["single"], row["weighted"], row["weight"], row["quadrant"]) for row in layers],
    )
    write_json(config_dir / "plot_config.json", plot_cfg)
    shutil.copy2(cfg_path, config_dir / "analysis_config.json")
    write_json(status_path, {"status": "running", "started_at": now(), "stage": "plot"})
    log("Drawing four-quadrant figure")
    plot_qa = plot_figure(figures_dir, cfg["figure_stem"], single, weighted, rel_weights, med_x, med_y, plot_cfg)
    write_json(logs_dir / "plot_qa.json", plot_qa)
    if plot_qa["n_label_collisions"]:
        raise ValueError(f"Figure labels still overlap or are clipped: {plot_qa['collision_layers']}")
    result = {
        "layers": layers,
        "correlations": corr,
        "groups": groups,
        "size_correlations": size_corr,
        "quadrants": quad_layers,
        "median_single_eer_pct": med_x,
        "median_weighted_pp": med_y,
        "flip_positive_to_negative": flip_pos_to_neg,
        "small_size_leaders": small_leaders,
        "rank_rise_with_size": [text for _, text in rank_rise],
        "focus": focus,
        "figure_stem": cfg["figure_stem"],
    }
    report_path = reports_dir / cfg["report_name"]
    report_path.write_text(render_report(result, plot_cfg), encoding="utf-8")
    script_src = Path(__file__).resolve()
    shutil.copy2(script_src, scripts_dir / "size_weighted_contribution.py")
    summary = {
        "seed": 42,
        "reused_contribution_by_size": True,
        "reran_exhaustive_enumeration": False,
        "source_array_sha256": src["array_sha256"],
        "weight_sum": float(weights_k.sum()),
        "original_reproduced_exactly": True,
        "highest_weighted_layer": f"L{int(np.argmax(weighted))}",
        "highest_weighted_pp": float(weighted.max()),
        "lowest_weighted_layer": f"L{int(np.argmin(weighted))}",
        "lowest_weighted_pp": float(weighted.min()),
        "negative_weighted_layers": [f"L{i}" for i, s in enumerate(signs) if s == "negative"],
        "positive_weighted_layers": [f"L{i}" for i, s in enumerate(signs) if s == "positive"],
        "median_single_eer_pct": med_x,
        "median_weighted_pp": med_y,
        "quadrants": {key: [f"L{i}" for i in idxs] for key, idxs in quad_layers.items()},
        "correlations": corr,
        "groups": groups,
        "plot_qa": plot_qa,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(analysis / "summary.json", summary)
    members = [
        f"reports/{cfg['report_name']}",
        "results/seed42_v1/layer_metrics.csv",
        "results/seed42_v1/contribution_by_size.csv",
        "results/seed42_v1/size_rank_and_correlation.csv",
        "results/seed42_v1/correlations.json",
        "results/seed42_v1/quadrant_group_summary.json",
        "results/seed42_v1/plot_data.csv",
        "results/seed42_v1/summary.json",
        "config/seed42_v1/plot_config.json",
        "config/seed42_v1/analysis_config.json",
        f"figures/seed42_v1/{cfg['figure_stem']}.png",
        f"figures/seed42_v1/{cfg['figure_stem']}.pdf",
        f"figures/seed42_v1/{cfg['figure_stem']}.svg",
        "scripts/size_weighted_contribution.py",
    ]
    write_json(status_path, {"status": "running", "started_at": now(), "stage": "package"})
    log("Packaging core analysis archive")
    package = package_results(cfg, out_dir, members)
    summary["package"] = package
    summary["elapsed_seconds"] = time.perf_counter() - started
    write_json(analysis / "summary.json", summary)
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
    args = parser.parse_args()
    run(Path(args.config))


if __name__ == "__main__":
    main()
