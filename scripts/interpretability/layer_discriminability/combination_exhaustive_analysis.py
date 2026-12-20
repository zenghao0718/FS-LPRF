"""Verify every mask, aggregate exact conditional marginals and publish deliverables."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from scipy.stats import spearmanr

from common import N_LAYERS, RESULT_DIR, ROOT, sha256_file, write_json

ARRAY = "macro_eer_by_mask.npy"
PACKAGE_DIR = ROOT.parent.parent / "analysis_packages" / "interpretability" / ROOT.name
FIGURE = "layer_contribution_scatter"
REPORT = "FS_LPRF_Seed42_Exhaustive_Contributions.md"
FILES = (
    "layer_summary.csv", "contribution_by_size.csv", "combination_size_summary.csv",
    "correlations.json", "original_weights_by_attack.csv", "summary.json", REPORT,
    *(f"{FIGURE}.{ext}" for ext in ("png", "pdf", "svg")),
)
QUADRANTS = {
    "core": "核心判别层",
    "complementary": "互补型层",
    "low_value": "相对低价值层",
    "low_marginal": "相对低边际贡献层",
    "median_boundary": "位于中位线",
}


def accumulate(eer, n=N_LAYERS, chunk=1 << 19):
    """Pair masks by clearing/setting one bit; accumulate only nonempty base sets."""
    full = (1 << n) - 1
    if eer.ndim != 1 or len(eer) != full + 1 or eer.dtype != np.dtype("<f8") or not np.isnan(eer[0]):
        raise ValueError("Invalid mask-indexed result array or empty-mask sentinel")
    if n < 2 or n > 25 or chunk < 1:
        raise ValueError("Unsupported dimensions for exact enumeration")
    lut = np.array([x.bit_count() for x in range(1 << 16)], dtype=np.uint8)
    sum_by_size = np.zeros(n + 1, dtype=np.float64)
    count_by_size = np.zeros(n + 1, dtype=np.int64)
    min_by_size = np.full(n + 1, np.inf)
    best_mask = np.zeros(n + 1, dtype=np.int32)
    tied = np.zeros(n + 1, dtype=np.int64)
    sums = np.zeros((n, n), dtype=np.float64)
    counts = np.zeros((n, n), dtype=np.int64)

    for lo in range(1, full + 1, chunk):
        hi = min(full + 1, lo + chunk)
        ids = np.arange(lo, hi, dtype=np.int32)
        val = eer[lo:hi]
        if not ((val >= 0) & (val <= 1)).all():
            raise ValueError(f"Missing, non-finite, or invalid EER within mask range [{lo},{hi})")
        pop = lut[ids & 65535] + lut[ids >> 16]
        count_by_size += np.bincount(pop, minlength=n + 1)
        sum_by_size += np.bincount(pop, weights=val, minlength=n + 1)
        for k in np.unique(pop):
            slot = np.flatnonzero(pop == k)
            local = val[slot]
            i = int(np.argmin(local))
            minimum = local[i]
            if minimum <= min_by_size[k]:
                nties = int(np.count_nonzero(local == minimum))
                if minimum < min_by_size[k]:
                    min_by_size[k], best_mask[k], tied[k] = minimum, ids[slot[i]], nties
                else:
                    tied[k] += nties  # First mask is smallest because blocks/slots are ascending.
        for i in range(n):
            bit = 1 << i
            select = (ids & bit) == 0
            base_sizes = pop[select]
            delta = val[select] - eer[ids[select] | bit]
            counts[i] += np.bincount(base_sizes, minlength=n)
            sums[i] += np.bincount(base_sizes, weights=delta, minlength=n)

    expected_sizes = np.array([0] + [math.comb(n, k) for k in range(1, n + 1)])
    expected_pairs = np.array([0] + [math.comb(n - 1, k) for k in range(1, n)])
    np.testing.assert_array_equal(count_by_size, expected_sizes)
    np.testing.assert_array_equal(counts, np.broadcast_to(expected_pairs, (n, n)))
    size_means = sum_by_size[1:] / count_by_size[1:]
    contributions = (sums[:, 1:] / counts[:, 1:]) * 100
    # Independent combinatorial identity across layers and adjacent subset sizes.
    np.testing.assert_allclose(contributions.sum(axis=0), -n * 100 * np.diff(size_means), rtol=0, atol=1e-8)
    singletons = np.asarray(eer[1 << np.arange(n)]).copy() * 100
    return {
        "single": singletons, "contribution_by_size_pp": contributions,
        "joint": contributions.mean(axis=1), "mean_eer_percent_by_size": size_means * 100,
        "min_eer_percent_by_size": min_by_size[1:] * 100, "best_mask_by_size": best_mask[1:],
        "combinations_by_size": count_by_size[1:], "ties_by_size": tied[1:],
        "pairs_by_size": counts[:, 1:],
    }


def correlations(single, joint, weight):
    out = {}
    for name, vec in (("weight_vs_negative_single_eer", -single), ("weight_vs_joint_contribution", joint)):
        coeff = spearmanr(weight, vec)
        out[name] = {"rho": float(coeff.statistic) if np.isfinite(coeff.statistic) else None,
                     "p_value_two_sided": float(coeff.pvalue) if np.isfinite(coeff.pvalue) else None,
                     "n_layers": len(vec)}
    return out


def classify(single, joint):
    med_x, med_y = float(np.median(single)), float(np.median(joint))
    labels = []
    for x, y in zip(single, joint, strict=True):
        if x == med_x or y == med_y:
            group = "median_boundary"
        elif x < med_x:
            group = "core" if y > med_y else "low_marginal"
        else:
            group = "complementary" if y > med_y else "low_value"
        labels.append(group)
    return med_x, med_y, labels


def place_labels(ax, x, y):
    """Deterministic nearest-first label placement in display coordinates."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    p = ax.transData.transform(np.column_stack([x, y]))
    bounds = ax.get_window_extent(renderer)
    fixed = np.column_stack([p - 4.5, p + 4.5])
    diff = np.linalg.norm(p[:, None] - p[None, :], axis=2)
    np.fill_diagonal(diff, np.inf)
    order = np.argsort(diff.min(axis=1), kind="stable")
    angles = np.deg2rad([45, 135, 315, 225, 0, 180, 90, 270, 25, 155, 205, 335])
    vectors = np.column_stack([np.cos(angles), np.sin(angles)])
    font = FontProperties(size=8.5)
    rectangles = []
    scale = fig.dpi / 72

    def intersection(box, other):
        low = np.maximum(box[:2], other[:, :2])
        high = np.minimum(box[2:], other[:, 2:])
        return np.maximum(0, high - low).prod(axis=1).sum()

    for i in order:
        label = f"L{i}"
        w, h, d = renderer.get_text_width_height_descent(label, font, ismath=False)
        radius = np.array([w / 2 + 2.5, (h + d) / 2 + 2.5])
        occupied = np.vstack([fixed, *rectangles])
        best = None
        for rad in (14, 20, 27, 35, 44, 56, 70):
            for dx, dy in vectors * rad * scale:
                loc = p[i] + (dx, dy)
                box = np.r_[loc - radius, loc + radius]
                outside = (box[0] < bounds.x0 or box[1] < bounds.y0
                           or box[2] > bounds.x1 or box[3] > bounds.y1)
                penalty = 1e5 * outside + 500 * intersection(box, occupied) + rad
                if best is None or penalty < best[0]:
                    best = (penalty, box, dx, dy, rad)
            if best[0] == rad:
                break
        _, box, dx, dy, rad = best
        rectangles.append(box)
        ax.annotate(label, (x[i], y[i]), xytext=(dx / scale, dy / scale),
                    textcoords="offset points", ha="center", va="center", zorder=4, fontproperties=font,
                    color="#19242c", arrowprops=({"arrowstyle": "-", "color": "#707982", "lw": 0.6,
                                                  "shrinkA": 1.7, "shrinkB": 4} if rad > 14 else None))


def plot(out, single, joint, weights, med_x, med_y):
    fig, ax = plt.subplots(figsize=(7.4, 5.2), dpi=120, layout="constrained")
    cmap = LinearSegmentedColormap.from_list(
        "reliability", plt.colormaps["Blues"](np.linspace(0.25, 0.95, 256)))
    lo, hi = float(weights.min()), float(weights.max())
    scatter = ax.scatter(single, joint, c=weights, norm=Normalize(lo, hi), cmap=cmap,
                         s=44, edgecolors="#254352", linewidths=0.45, zorder=3)
    cbar = fig.colorbar(scatter, ax=ax, pad=0.025, fraction=0.06)
    cbar.set_label("Original mean reliability weight")
    cbar.set_ticks(np.linspace(lo, hi, 5) if hi > lo else [lo])
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.margins(x=0.12, y=0.15)
    ax.invert_xaxis()
    ax.axvline(med_x, linestyle=(0, (5, 3)), linewidth=0.82, color="#6d777e")
    ax.axhline(med_y, linestyle=(0, (5, 3)), linewidth=0.82, color="#6d777e")
    if joint.min() < 0 < joint.max():
        ax.axhline(0, linestyle=(0, (1.2, 2)), color="#353c41", linewidth=1.0, label="Zero contribution")
        ax.legend(loc="best", frameon=False, fontsize=8)
    ax.set_xlabel("Single-layer Macro EER (%)")
    ax.set_ylabel("Conditional mean marginal contribution (pp)")
    ax.spines[["top", "right"]].set_visible(False)
    # Freeze layout so the label placement remains valid between PNG and vector formats.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    place_labels(ax, single, joint)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{FIGURE}.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def layer_list(mask, n=N_LAYERS):
    return [f"L{i}" for i in range(n) if mask & (1 << i)]


def write_analysis(output, eer, cfg, identity, progress, attacks, alpha, array_hash):
    start = time.perf_counter()
    stat = accumulate(eer)
    single, joint = stat["single"], stat["joint"]
    with (RESULT_DIR / "single_layer" / "macro_eer.csv").open(newline="", encoding="utf-8") as stream:
        prior = {r["Layer"]: float(r["Macro EER"]) for r in csv.DictReader(stream)}
    previous_error = float(np.max(np.abs(single - [prior[f"L{i}"] for i in range(N_LAYERS)])))
    if previous_error > 1e-7:
        raise ValueError("Historical single-layer EER reproduction failed")
    if alpha.shape != (16, N_LAYERS) or not np.isfinite(alpha).all() or len(set(attacks)) != 16:
        raise ValueError("Expected 16 per-task reliability vectors")
    weights = alpha.mean(axis=0, dtype=np.float64)
    med_x, med_y, groups = classify(single, joint)
    corr = correlations(single, joint, weights)
    write_json(output / "correlations.json", corr)
    write_csv(output / "layer_summary.csv",
              ("Layer", "Single-layer Macro EER (%)", "Joint Contribution (pp)", "Original Mean Weight", "Quadrant"),
              [(f"L{i}", single[i], joint[i], weights[i], groups[i]) for i in range(N_LAYERS)])
    write_csv(output / "original_weights_by_attack.csv", ("Attack", *(f"L{i}" for i in range(N_LAYERS))),
              ((name, *[float(w) for w in vector]) for name, vector in zip(attacks, alpha, strict=True)))
    write_csv(output / "contribution_by_size.csv",
              ("Layer", "Base size", "Paired masks", "Mean Marginal Contribution (pp)"),
              ((f"L{i}", k, stat["pairs_by_size"][i, k - 1], stat["contribution_by_size_pp"][i, k - 1])
               for i in range(N_LAYERS) for k in range(1, N_LAYERS)))
    minimums, means, masks = (stat[key] for key in ("min_eer_percent_by_size", "mean_eer_percent_by_size",
                                                   "best_mask_by_size"))
    write_csv(output / "combination_size_summary.csv",
              ("Size", "Combinations", "Mean Macro EER (%)", "Min Macro EER (%)", "Best bitmask",
               "Best layers", "Masks tied for minimum"),
              ((k + 1, stat["combinations_by_size"][k], means[k], minimums[k], int(masks[k]),
                " ".join(layer_list(int(masks[k]))), stat["ties_by_size"][k]) for k in range(N_LAYERS)))
    plot(output, single, joint, weights, med_x, med_y)
    med_w = float(np.median(weights))
    quadrants = {}
    for key in QUADRANTS:
        idx = [i for i, group in enumerate(groups) if group == key]
        quadrants[key] = {"layers": [f"L{i}" for i in idx],
                          "mean_weight": float(weights[idx].mean()) if idx else None,
                          "above_global_weight_median": sum(bool(weights[i] > med_w) for i in idx),
                          "below_global_weight_median": sum(bool(weights[i] < med_w) for i in idx)}
    best = int(np.argmin(minimums))
    summary = {
        "seed": 42, "evaluated_nonempty_masks": int(sum(stat["combinations_by_size"])),
        "macro_eer_array_sha256": array_hash, "enumeration_elapsed_seconds": progress["enumeration_elapsed_seconds"],
        "analysis_seconds": time.perf_counter() - start,
        "throughput_masks_per_second": progress["elapsed_mean_masks_per_second"],
        "reused_preflight_masks": progress["preflight_reused_masks"],
        "single_layer_max_previous_diff_pp": previous_error,
        "best_single_layer": f"L{np.argmin(single)}", "best_single_eer_pct": float(single.min()),
        "highest_joint_layer": f"L{np.argmax(joint)}", "highest_joint_pp": float(joint.max()),
        "lowest_joint_layer": f"L{np.argmin(joint)}", "lowest_joint_pp": float(joint.min()),
        "negative_joint_layers": [f"L{i}" for i in np.flatnonzero(joint < 0)],
        "positive_joint_layers": [f"L{i}" for i in np.flatnonzero(joint > 0)],
        "highest_weight_layer": f"L{np.argmax(weights)}",
        "median_single_eer_pct": med_x, "median_joint_pp": med_y, "median_original_weight": med_w,
        "original_weight_range": [float(weights.min()), float(weights.max())],
        "correlations": corr, "quadrants": quadrants, "full_equal_eer_pct": float(eer[-1] * 100),
        "original_weighted_eer_pct": identity["weighted_macro_eer"] * 100,
        "test_set_minimum": {"size": best + 1, "mask": int(masks[best]), "layers": layer_list(int(masks[best])),
                             "eer_pct": float(minimums[best]), "ties_at_this_size": int(stat["ties_by_size"][best])},
    }
    write_json(output / "summary.json", summary)
    (output / REPORT).write_text(render_report(summary, cfg), encoding="utf-8")


def render_report(s, cfg):
    c1 = s["correlations"]["weight_vs_negative_single_eer"]
    c2 = s["correlations"]["weight_vs_joint_contribution"]

    def r_text(result):
        if result["rho"] is None:
            return "未定义（变量无可用秩差）"
        return f"ρ = {result['rho']:+.4f}，双侧 p = {result['p_value_two_sided']:.4g}"

    lines = [
        "# FS-LPRF 层级判别贡献与原始权重：Seed 42 精确穷举", "",
        f"完整评估 **{s['evaluated_nonempty_masks']:,}** 个非空组合（复用同协议预检 {s['reused_preflight_masks']:,} 个）；"
        f"穷举累计运行 {s['enumeration_elapsed_seconds'] / 3600:.3f} 小时，"
        f"实际计算吞吐 {s['throughput_masks_per_second']:.2f} 组合/秒。", "",
        "## 主要结果",
        f"- 独立能力最强：**{s['best_single_layer']}**，Macro EER **{s['best_single_eer_pct']:.4f}%**；"
        f"25 层与既存单层实验的最大差为 {s['single_layer_max_previous_diff_pp']:.2g} 个百分点。",
        f"- 联合贡献最高：**{s['highest_joint_layer']}**（**{s['highest_joint_pp']:+.4f}** 个百分点）；"
        f"最低：**{s['lowest_joint_layer']}**（**{s['lowest_joint_pp']:+.4f}** 个百分点）。"
        f"联合贡献为负的层：{'、'.join(s['negative_joint_layers']) or '无'}。负值表示在指定等权融合与规模权重下，平均加入后 EER 上升。",
        f"- 平均原始权重与独立能力（−EER）：**{r_text(c1)}**；与联合贡献：**{r_text(c2)}**。"
        "这两项描述同一模型、同一协议内的层间排序关系，不证明因果关系或跨数据集的一致性。",
        f"- 原始权重最高为 **{s['highest_weight_layer']}**；全 25 层原始加权 Macro EER "
        f"{s['original_weighted_eer_pct']:.4f}%，等权 {s['full_equal_eer_pct']:.4f}%。",
        "", "## 中位数分组",
        f"划分线：单层 Macro EER {s['median_single_eer_pct']:.4f}%，联合贡献 {s['median_joint_pp']:+.4f} 个百分点；"
        f"全局权重中位数 {s['median_original_weight']:.5f}。严格高于或低于中位数才进入相应象限，落在线上的层单列。",
    ]
    for key, name in QUADRANTS.items():
        group = s["quadrants"][key]
        if not group["layers"]:
            lines.append(f"- {name}：无。")
            continue
        layers = "、".join(group["layers"])
        lines.append(f"- {name}：{layers}；平均权重 {group['mean_weight']:.5f}，"
                     f"严格高于/低于全局权重中位数各 {group['above_global_weight_median']}/"
                     f"{group['below_global_weight_median']} 层。")
    core, low = s["quadrants"]["core"], s["quadrants"]["low_value"]
    n_core, n_low = len(core["layers"]), len(low["layers"])
    if n_core and n_low:
        a = core["above_global_weight_median"]
        b = low["below_global_weight_median"]
        relation = "高于" if core["mean_weight"] > low["mean_weight"] else (
            "低于" if core["mean_weight"] < low["mean_weight"] else "等于")
        lines.append(f"- 核心层组的平均权重{relation}相对低价值层组；核心层有 {a}/{n_core} 层权重高于中位数，"
                     f"相对低价值层有 {b}/{n_low} 层低于中位数。分组是相对比较，低边际贡献本身不表示负向作用。")
    best = s["test_set_minimum"]
    lines.extend(["", "## 协议与解释边界",
                  "- ASVspoof5 Track 1 Eval、历史单 Seed 42 attack-aware 10-shot、A17–A32。"
                  "复用主方法 `codec_offline_v1/step_4000.pt` 的 25 层分数；等权组合逐任务计算原始 EER 再宏平均。"
                  "未重新训练、提取特征或重建原型，未混用五种子协议。",
                  "- 条件平均联合边际贡献：对于每个目标层，先按已有 1–24 层分别平均 "
                  "`EER(S)−EER(S∪{i})`，再对 24 种规模等权平均。排除空组合；这不是标准 Shapley 值。",
                  f"- 本测试集内最低 Macro EER 为 {best['eer_pct']:.4f}%（{best['size']} 层："
                  f"{'、'.join(best['layers'])}）。这是同一测试集上的事后极值，不作为泛化性能结论。",
                  "", f"![25 层独立能力、联合贡献和权重](./{FIGURE}.png)", "",
                  f"绘图编码参考 [Figure 2]({cfg['reference_figure']})，仅借鉴用颜色表示第三个指标的方式。"
                  f"颜色越深权重越大，实际范围 {s['original_weight_range'][0]:.5f}–"
                  f"{s['original_weight_range'][1]:.5f}；点大小恒定，虚线为中位数。", "",
                  "数据：[25 层综合表](layer_summary.csv) · [各规模贡献](contribution_by_size.csv) · "
                  "[各规模最优和均值](combination_size_summary.csv) · [原始权重](original_weights_by_attack.csv) · "
                  "[Spearman](correlations.json) · [完整 bitmask 数组](../macro_eer_by_mask.npy) · "
                  f"[PDF]({FIGURE}.pdf) · [SVG]({FIGURE}.svg)。", ""])
    return "\n".join(lines)


def check_analysis(out, full):
    analysis = out / "analysis"
    if any(not (analysis / name).is_file() or (analysis / name).stat().st_size == 0 for name in FILES):
        raise ValueError("Missing or empty final analysis deliverables")
    for name, total in (("layer_summary.csv", 25), ("contribution_by_size.csv", 600),
                        ("combination_size_summary.csv", 25), ("original_weights_by_attack.csv", 16)):
        with (analysis / name).open(newline="", encoding="utf-8") as stream:
            if sum(1 for _ in csv.DictReader(stream)) != total:
                raise ValueError(f"Unexpected row count for {name}")
    s = json.loads((analysis / "summary.json").read_text(encoding="utf-8"))
    if s["evaluated_nonempty_masks"] != full:
        raise ValueError("Analysis does not cover every mask")
    return s


def archive_members(out):
    parent = out.relative_to(ROOT)
    return [str(parent / name) for name in (ARRAY, "run_identity.json", *(f"analysis/{f}" for f in FILES))] + [
        "config/protocol.json", "config/combination_exhaustive_seed42.json", "scripts/common.py",
        "scripts/combination_preflight.py", "scripts/run_combination_exhaustive.py",
        "scripts/combination_exhaustive_analysis.py", "scripts/test_combination_exhaustive.py",
        "scripts/run_combination_exhaustive.sh",
    ]


def verify_archive(archive, out, paths):
    subprocess.run(["zstd", "-q", "-t", str(archive)], check=True)
    listing = subprocess.check_output(["tar", "-I", "zstd", "-tf", str(archive)], text=True).splitlines()
    if sorted(listing) != sorted(paths):
        raise ValueError("Unexpected archive member list")
    bound_path = str(out.relative_to(ROOT) / "run_identity.json")
    embedded = subprocess.check_output(["tar", "-I", "zstd", "-xOf", str(archive), bound_path])
    if embedded != (out / "run_identity.json").read_bytes():
        raise ValueError("Archive was made for a different run")


def finalize(out, cfg, identity, progress, attacks, alpha):
    t0 = time.perf_counter()
    full = (1 << N_LAYERS) - 1
    array_path = out / ARRAY
    digest = sha256_file(array_path)
    analysis = out / "analysis"
    if not analysis.exists():
        with tempfile.TemporaryDirectory(prefix=".analysis_", dir=out) as folder:
            staging = Path(folder)
            eer = np.load(array_path, mmap_mode="r", allow_pickle=False)
            write_analysis(staging, eer, cfg, identity, progress, attacks, alpha, digest)
            staging.rename(analysis)
    s = check_analysis(out, full)
    if s["macro_eer_array_sha256"] != digest:
        raise ValueError("Analysis does not match the final EER array")
    archive = PACKAGE_DIR / cfg["archive"]
    archive.parent.mkdir(parents=True, exist_ok=True)
    members = archive_members(out)
    if not archive.exists():
        with tempfile.TemporaryDirectory(prefix=".archive_", dir=archive.parent) as tmp:
            partial = Path(tmp) / archive.name
            subprocess.run(["tar", "-I", "zstd -T2 -3", "-cf", str(partial), "-C", str(ROOT), *members], check=True)
            verify_archive(partial, out, members)
            with partial.open("rb") as stream:
                os.fsync(stream.fileno())
            os.link(partial, archive)  # Never overwrite a historical archive.
    else:
        verify_archive(archive, out, members)
    return {
        "results": str(out), "report": str(analysis / REPORT), "figure_png": str(analysis / f"{FIGURE}.png"),
        "analysis_summary": str(analysis / "summary.json"), "archive": str(archive),
        "archive_bytes": archive.stat().st_size, "archive_sha256": sha256_file(archive),
        "array_sha256": digest, "archive_validated": True, "finalization_seconds": time.perf_counter() - t0,
    }


def verify_delivery(out, cfg, delivery):
    s = check_analysis(out, (1 << N_LAYERS) - 1)
    archive = PACKAGE_DIR / cfg["archive"]
    if (not delivery["archive_validated"] or archive.stat().st_size != delivery["archive_bytes"]
            or s["macro_eer_array_sha256"] != delivery["array_sha256"]
            or sha256_file(archive) != delivery["archive_sha256"]
            or sha256_file(out / ARRAY) != delivery["array_sha256"]):
        raise ValueError("Delivery integrity check failed")
