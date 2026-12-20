"""Offline single-layer and leave-one-layer-out EER from saved FS-LPRF scores."""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    EXPECTED_EER,
    FIGURE_DIR,
    LOG_DIR,
    N_LAYERS,
    ORIGINAL_EVAL,
    RAW_DIR,
    REPORT_DIR,
    RESULT_DIR,
    SEED,
    WORKTREE,
    layer_name,
    read_json,
    write_json,
)

F32 = np.dtype("<f4")
UID_DTYPE = np.dtype("S16")
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "figure.dpi": 200,
})


def use_handcrafted_code() -> None:
    worktree = str(WORKTREE)
    sys.path.insert(0, worktree)


def decode_ids(array) -> list[str]:
    return [bytes(value).rstrip(b"\x00").decode("ascii") for value in array]


def memmap(path: Path, shape: tuple, dtype):
    array = np.memmap(path, mode="r", dtype=dtype, shape=shape)
    if array.shape != shape:
        raise RuntimeError(f"Unexpected shape {path}: {array.shape}")
    return array


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_cell(row[key]) for key in fields})


def format_cell(value):
    if isinstance(value, float):
        return f"{value:.10g}"
    return value


def percent(value):
    scaled = np.asarray(value, dtype=np.float64) * 100.0
    if scaled.shape == ():
        return float(scaled)
    return scaled


def fuse(layers: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Refusion used for every reported EER, in float32 on the scoring device."""
    import torch

    values = torch.as_tensor(np.ascontiguousarray(layers), dtype=torch.float32)
    weights = torch.as_tensor(np.ascontiguousarray(alpha), dtype=torch.float32)
    if torch.cuda.is_available():
        values = values.cuda(non_blocking=True)
        weights = weights.cuda(non_blocking=True)
    fused = (values * weights).sum(dim=-1)
    return fused.detach().cpu().numpy().astype(np.float32, copy=False)


def leave_one_out_alpha(alpha: np.ndarray, drop: int) -> np.ndarray:
    weights = np.array(alpha, dtype=np.float32, copy=True)
    weights[drop] = np.float32(0)
    total = weights.sum(dtype=np.float32)
    if not np.isfinite(total) or float(total) <= 0:
        raise RuntimeError("Cannot renormalize an empty layer subset")
    return weights / total


def rank_low_is_best(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.int64)
    rank = 1
    for position, index in enumerate(order):
        if position > 0 and values[index] != values[order[position - 1]]:
            rank = position + 1
        ranks[index] = rank
    return ranks


def load_attack(name: str, real_count: int, fake_count: int):
    folder = RAW_DIR / name
    real_layers = np.array(memmap(folder / "real_layers.f32", (real_count, N_LAYERS), F32), copy=True)
    fake_layers = np.array(memmap(folder / "fake_layers.f32", (fake_count, N_LAYERS), F32), copy=True)
    real_fused = np.array(memmap(folder / "real_fused.f32", (real_count,), F32), copy=True)
    fake_fused = np.array(memmap(folder / "fake_fused.f32", (fake_count,), F32), copy=True)
    real_ids = decode_ids(memmap(RAW_DIR / "real_uttids.s16", (real_count,), UID_DTYPE))
    fake_ids = decode_ids(memmap(folder / "fake_uttids.s16", (fake_count,), UID_DTYPE))
    alpha = np.load(RAW_DIR / "alpha" / f"{name}.npy").astype(np.float32, copy=False)
    return real_ids, fake_ids, real_layers, fake_layers, real_fused, fake_fused, alpha


def verify_against_predictions(attacks, stored, manifest) -> dict:
    path = ORIGINAL_EVAL / "external_predictions.csv"
    seen = {name: {0: 0, 1: 0} for name in attacks}
    max_diff = 0.0
    compared = 0
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["fake_class"]
            label = int(row["label"])
            if name not in seen or label not in (0, 1) or int(row["seed"]) != SEED:
                raise RuntimeError(f"Unexpected prediction row: {row['uttid']} {name} {row['label']}")
            index = seen[name][label]
            ids, fused = stored[name]["ids"][label], stored[name]["fused"][label]
            if index >= len(ids) or ids[index] != row["uttid"]:
                raise RuntimeError(
                    f"Utterance alignment failed for {name} label={label} index={index}: "
                    f"saved={ids[index] if index < len(ids) else None} csv={row['uttid']}"
                )
            diff = abs(float(np.float32(fused[index])) - float(np.float32(row["score"])))
            max_diff = max(max_diff, diff)
            seen[name][label] = index + 1
            compared += 1
    for name in attacks:
        if seen[name][0] != len(manifest["queries"]["real"]) or seen[name][1] != len(manifest["queries"][name]):
            raise RuntimeError(f"Prediction count mismatch for {name}: {seen[name]}")
    return {"compared_rows": compared, "max_abs_saved_fused_vs_csv": max_diff}


def evaluate() -> dict:
    use_handcrafted_code()
    from utils.metrics import binary_metrics, compute_eer

    started = time.perf_counter()
    ready = read_json(RAW_DIR / "READY.json")
    protocol = read_json(Path("/root/autodl-tmp/fs_lprf_runs/interpretability/layer_discriminability/config/protocol.json"))
    manifest = read_json(ORIGINAL_EVAL / "episode_manifest.json")
    attacks = protocol["attacks"]
    if ready.get("status") != "complete" or attacks != [f"A{index}" for index in range(17, 33)]:
        raise RuntimeError("Layer scores are not a complete A17-A32 extraction")
    original_per_class = list(csv.DictReader((ORIGINAL_EVAL / "external_per_class.csv").open(encoding="utf-8")))
    original_by_attack = {row["fake_class"]: row for row in original_per_class}

    stored = {}
    alpha_rows = []
    alpha_matrix = []
    refusion_diff = []
    full_rows = []
    full_binary = []
    for name in attacks:
        real_count = len(manifest["queries"]["real"])
        fake_count = len(manifest["queries"][name])
        real_ids, fake_ids, real_layers, fake_layers, real_fused, fake_fused, alpha = load_attack(name, real_count, fake_count)
        if real_ids != list(manifest["queries"]["real"]) or fake_ids != list(manifest["queries"][name]):
            raise RuntimeError(f"Saved utterance order does not match the episode manifest for {name}")
        if abs(float(alpha.sum()) - 1.0) > 1e-5:
            raise RuntimeError(f"Alpha for {name} does not sum to 1")
        recon_real = fuse(real_layers, alpha)
        recon_fake = fuse(fake_layers, alpha)
        refusion_diff.append(float(max(
            np.max(np.abs(recon_real.astype(np.float64) - real_fused.astype(np.float64))),
            np.max(np.abs(recon_fake.astype(np.float64) - fake_fused.astype(np.float64))),
        )))
        labels = np.concatenate([np.zeros(real_count, dtype=np.int64), np.ones(fake_count, dtype=np.int64)])
        metrics = binary_metrics(labels, np.concatenate([recon_real, recon_fake]).astype(np.float64))
        expected = original_by_attack[name]
        if int(expected["real_query_count"]) != real_count or int(expected["fake_query_count"]) != fake_count:
            raise RuntimeError(f"Query count mismatch for {name}")
        full_rows.append({
            "seed": SEED,
            "fake_class": name,
            "real_query_count": real_count,
            "fake_query_count": fake_count,
            "eer": metrics["eer"],
            "eer_percent": percent(metrics["eer"]),
            "original_eer": float(expected["eer"]),
            "eer_abs_diff": abs(metrics["eer"] - float(expected["eer"])),
            "auc": metrics["auc"],
            "original_auc": float(expected["auc"]),
            "ap": metrics["ap"],
            "acc": metrics["acc"],
        })
        full_binary.append(metrics)
        stored[name] = {
            "ids": {0: real_ids, 1: fake_ids},
            "fused": {0: real_fused, 1: fake_fused},
            "layers": {0: real_layers, 1: fake_layers},
            "alpha": alpha,
            "labels": labels,
        }
        alpha_matrix.append(alpha.astype(np.float64))
        alpha_rows.append({"attack": name, **{layer_name(i): float(alpha[i]) for i in range(N_LAYERS)}})
    alignment = verify_against_predictions(attacks, stored, manifest)
    macro = float(np.mean([row["eer"] for row in full_rows]))
    verification = {
        "expected_macro_eer": EXPECTED_EER,
        "refusion_macro_eer": macro,
        "refusion_macro_eer_percent": percent(macro),
        "formatted_percent": f"{percent(macro):.4f}",
        "max_per_class_eer_abs_diff": max(row["eer_abs_diff"] for row in full_rows),
        "max_abs_refusion_vs_saved_fused": max(refusion_diff),
        **alignment,
        "passed": False,
    }
    verification["passed"] = (
        verification["formatted_percent"] == "7.2613"
        and verification["max_per_class_eer_abs_diff"] <= 1e-4
        and verification["max_abs_saved_fused_vs_csv"] <= 1e-4
        and verification["max_abs_refusion_vs_saved_fused"] <= 1e-4
        and alignment["compared_rows"] > 0
    )
    write_json(RESULT_DIR / "full_model" / "verification.json", verification)
    write_csv(RESULT_DIR / "full_model" / "per_class.csv", full_rows, list(full_rows[0]))
    if not verification["passed"]:
        write_json(LOG_DIR / "run_status.json", {"status": "verification_failed", "verification": verification})
        raise SystemExit(f"Full-model reproduction failed: {json_brief(verification)}")

    single = np.zeros((N_LAYERS, len(attacks)), dtype=np.float64)
    removed = np.zeros((N_LAYERS, len(attacks)), dtype=np.float64)
    for attack_index, name in enumerate(attacks):
        item = stored[name]
        real_layers = item["layers"][0]
        fake_layers = item["layers"][1]
        labels = item["labels"]
        for layer in range(N_LAYERS):
            scores = np.concatenate([real_layers[:, layer], fake_layers[:, layer]]).astype(np.float64)
            single[layer, attack_index] = compute_eer(labels, scores)[0]
        for layer in range(N_LAYERS):
            weights = leave_one_out_alpha(item["alpha"], layer)
            scores = np.concatenate([fuse(real_layers, weights), fuse(fake_layers, weights)]).astype(np.float64)
            removed[layer, attack_index] = compute_eer(labels, scores)[0]
    full_vector = np.array([row["eer"] for row in full_rows], dtype=np.float64)
    single_macro = single.mean(axis=1)
    removed_macro = removed.mean(axis=1)
    delta = removed_macro - macro
    delta_attack = removed - full_vector[None, :]
    single_rank = rank_low_is_best(single_macro)
    positive_order = np.argsort(-delta, kind="mergesort")
    contribution_rank = np.empty(N_LAYERS, dtype=np.int64)
    contribution_rank[positive_order] = np.arange(1, N_LAYERS + 1)

    single_rows = []
    loo_rows = []
    attack_single_rows = []
    attack_loo_rows = []
    for layer in range(N_LAYERS):
        single_row = {
            "Layer": layer_name(layer),
            "Macro EER": percent(single_macro[layer]),
            "Rank": int(single_rank[layer]),
        }
        loo_row = {
            "Removed Layer": layer_name(layer),
            "EER After Removal": percent(removed_macro[layer]),
            "Delta EER (pp)": percent(delta[layer]),
        }
        for attack_index, name in enumerate(attacks):
            single_row[name] = percent(single[layer, attack_index])
            loo_row[f"{name} EER"] = percent(removed[layer, attack_index])
            loo_row[f"{name} Delta (pp)"] = percent(delta_attack[layer, attack_index])
            attack_single_rows.append({
                "attack": name, "layer": layer_name(layer), "eer_percent": percent(single[layer, attack_index]),
            })
            attack_loo_rows.append({
                "attack": name, "removed_layer": layer_name(layer),
                "eer_percent": percent(removed[layer, attack_index]),
                "delta_pp": percent(delta_attack[layer, attack_index]),
            })
        single_rows.append(single_row)
        loo_rows.append(loo_row)
    single_fields = ["Layer", "Macro EER", "Rank", *attacks]
    loo_fields = ["Removed Layer", "EER After Removal", "Delta EER (pp)",
                  *[field for name in attacks for field in (f"{name} EER", f"{name} Delta (pp)")]]
    write_csv(RESULT_DIR / "single_layer" / "macro_eer.csv", [
        {"Layer": row["Layer"], "Macro EER": row["Macro EER"], "Rank": row["Rank"]} for row in single_rows
    ], ["Layer", "Macro EER", "Rank"])
    write_csv(RESULT_DIR / "single_layer" / "eer_by_attack.csv", single_rows, single_fields)
    write_csv(RESULT_DIR / "leave_one_out" / "macro_eer.csv", [
        {"Removed Layer": row["Removed Layer"], "EER After Removal": row["EER After Removal"],
         "Delta EER (pp)": row["Delta EER (pp)"]} for row in loo_rows
    ], ["Removed Layer", "EER After Removal", "Delta EER (pp)"])
    write_csv(RESULT_DIR / "leave_one_out" / "eer_by_attack.csv", loo_rows, loo_fields)
    write_csv(RESULT_DIR / "per_attack" / "single_layer_eer.csv", attack_single_rows, ["attack", "layer", "eer_percent"])
    write_csv(RESULT_DIR / "per_attack" / "leave_one_out_eer.csv", attack_loo_rows,
              ["attack", "removed_layer", "eer_percent", "delta_pp"])
    alpha_fields = ["attack", *[layer_name(i) for i in range(N_LAYERS)]]
    write_csv(RESULT_DIR / "full_model" / "alpha_by_attack.csv", alpha_rows, alpha_fields)
    alpha_matrix = np.vstack(alpha_matrix)
    alpha_summary = []
    for layer in range(N_LAYERS):
        column = alpha_matrix[:, layer]
        alpha_summary.append({
            "Layer": layer_name(layer),
            "mean": float(column.mean()),
            "std": float(column.std(ddof=0)),
            "min": float(column.min()),
            "max": float(column.max()),
        })
    write_csv(RESULT_DIR / "full_model" / "alpha_summary.csv", alpha_summary, ["Layer", "mean", "std", "min", "max"])

    best_single = int(np.argmin(single_macro))
    attack_best = np.argmin(single, axis=0)
    fusion_wins = int(np.sum(full_vector < single.min(axis=0)))
    fusion_ties = int(np.sum(full_vector == single.min(axis=0)))
    pairwise = [float(spearmanr(single[:, i], single[:, j]).statistic)
                for i in range(len(attacks)) for j in range(i + 1, len(attacks))]
    summary = {
        "full_macro_eer": macro,
        "full_macro_percent": percent(macro),
        "full_per_class_percent": {row["fake_class"]: row["eer_percent"] for row in full_rows},
        "single_macro_percent": {layer_name(i): percent(single_macro[i]) for i in range(N_LAYERS)},
        "single_rank": {layer_name(i): int(single_rank[i]) for i in range(N_LAYERS)},
        "loo_percent": {layer_name(i): percent(removed_macro[i]) for i in range(N_LAYERS)},
        "delta_pp": {layer_name(i): percent(delta[i]) for i in range(N_LAYERS)},
        "best_single_layer": layer_name(best_single),
        "best_single_percent": percent(single_macro[best_single]),
        "fusion_advantage_pp": percent(single_macro[best_single] - macro),
        "attacks_fusion_better_than_best_layer": fusion_wins,
        "attacks_fusion_equal_best_layer": fusion_ties,
        "attack_count": len(attacks),
        "attack_best_layer": {name: layer_name(int(attack_best[index])) for index, name in enumerate(attacks)},
        "attack_best_single_percent": {
            name: percent(single[int(attack_best[index]), index]) for index, name in enumerate(attacks)
        },
        "attack_fusion_gain_pp": {
            name: percent(single[int(attack_best[index]), index] - full_vector[index])
            for index, name in enumerate(attacks)
        },
        "mean_pairwise_spearman_single": float(np.mean(pairwise)),
        "spearman_mean_alpha_vs_single_eer": float(spearmanr(alpha_matrix.mean(axis=0), single_macro).statistic),
        "spearman_mean_alpha_vs_delta": float(spearmanr(alpha_matrix.mean(axis=0), delta).statistic),
        "spearman_single_eer_vs_delta": float(spearmanr(single_macro, delta).statistic),
        "negative_delta_layers": [layer_name(i) for i in range(N_LAYERS) if delta[i] < 0],
        "near_zero_layers": [layer_name(i) for i in range(N_LAYERS) if abs(percent(delta[i])) <= 0.05],
        "alpha_mean": {layer_name(i): float(alpha_matrix[:, i].mean()) for i in range(N_LAYERS)},
        "band_single_percent": band_means(single_macro),
        "band_delta_pp": band_means(delta, scale=100.0),
        "verification": verification,
        "timing": ready,
        "protocol": {
            "checkpoint": protocol["checkpoint"],
            "checkpoint_sha256": protocol["checkpoint_sha256"],
            "commit": protocol["worktree_commit"],
            "gpu": protocol["environment"]["gpu"],
            "python": protocol["environment"]["python"].split()[0],
            "torch": protocol["environment"]["torch"],
        },
        "elapsed_analysis_seconds": time.perf_counter() - started,
    }
    write_json(RESULT_DIR / "summary.json", summary)
    make_figures(attacks, single, single_macro, delta, delta_attack, alpha_matrix, macro)
    report = render_report(summary, attacks, single, delta_attack, full_vector)
    report_path = REPORT_DIR / "FS_LPRF_Layer_Importance_Report.md"
    report_path.write_text(report, encoding="utf-8")
    write_json(LOG_DIR / "run_status.json", {
        "status": "analysis_complete",
        "full_macro_percent": percent(macro),
        "verification_passed": True,
        "analysis_seconds": summary["elapsed_analysis_seconds"],
    })
    print(f"analysis complete macro={percent(macro):.4f}% report={report_path}", flush=True)
    return summary


def band_means(values: np.ndarray, scale: float = 100.0) -> dict:
    groups = {"L0": [0], "L1-L8": list(range(1, 9)), "L9-L16": list(range(9, 17)), "L17-L24": list(range(17, 25))}
    return {name: float(np.mean(values[indexes]) * scale) for name, indexes in groups.items()}


def json_brief(verification: dict) -> str:
    keys = ("formatted_percent", "max_per_class_eer_abs_diff", "max_abs_saved_fused_vs_csv",
            "max_abs_refusion_vs_saved_fused", "compared_rows")
    return ", ".join(f"{key}={verification[key]}" for key in keys)


def save_figure(figure, name: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        figure.savefig(FIGURE_DIR / f"{name}.{suffix}", bbox_inches="tight")
    plt.close(figure)


def make_figures(attacks, single, single_macro, delta, delta_attack, alpha_matrix, full_eer) -> None:
    layers = np.arange(N_LAYERS)
    labels = [layer_name(i) for i in layers]

    figure, axis = plt.subplots(figsize=(11, 4.8))
    axis.plot(layers, percent(single_macro), marker="o", color="#1f4e79", label="Single-layer macro EER")
    axis.axhline(percent(full_eer), color="#b22222", linestyle="--", label=f"Full 25-layer fusion ({percent(full_eer):.4f}%)")
    axis.set_xticks(layers, labels, rotation=90)
    axis.set_xlim(-0.5, 24.5)
    axis.set_ylim(0, max(percent(single_macro)) * 1.08)
    axis.set_xlabel("Layer (L0 = XLS-R post_features; L1-L24 = Transformer layers)")
    axis.set_ylabel("Macro EER (%)")
    axis.set_title("ASVspoof5 A17-A32 single-layer detection")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend()
    save_figure(figure, "single_layer_macro_eer")

    figure, axis = plt.subplots(figsize=(11, 4.8))
    delta_pp = percent(delta)
    colors = ["#b22222" if value > 0 else "#2a6f97" for value in delta_pp]
    axis.bar(layers, delta_pp, color=colors)
    axis.axhline(0, color="black", linewidth=0.8)
    span = max(np.max(np.abs(delta_pp)), 1e-6) * 1.15
    axis.set_ylim(-span, span)
    axis.set_xticks(layers, labels, rotation=90)
    axis.set_xlabel("Removed layer (L0 = XLS-R post_features; L1-L24 = Transformer layers)")
    axis.set_ylabel("Delta macro EER (percentage points)")
    axis.set_title("Leave-one-layer-out change after renormalizing the remaining weights")
    axis.grid(True, axis="y", alpha=0.3)
    save_figure(figure, "leave_one_out_delta_eer")

    figure, axis = plt.subplots(figsize=(11, 4.8))
    axis.boxplot([alpha_matrix[:, i] for i in layers], positions=layers, widths=0.6, showfliers=True,
                 medianprops={"color": "#9a3412"})
    axis.plot(layers, alpha_matrix.mean(axis=0), color="#9a3412", marker="o", label="Mean across A17-A32")
    axis.set_xticks(layers, labels, rotation=90)
    axis.set_xlabel("Layer (L0 = XLS-R post_features; L1-L24 = Transformer layers)")
    axis.set_ylabel("Reliability weight")
    axis.set_title("Support reliability weights across 16 attack tasks")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend()
    save_figure(figure, "alpha_distribution")

    draw_heatmap("single_layer_eer_heatmap", percent(single), attacks,
                 "Single-layer EER by attack (%)", "EER (%)", diverging=False)
    draw_heatmap("leave_one_out_delta_heatmap", percent(delta_attack), attacks,
                 "Leave-one-layer-out delta EER by attack (pp)", "Delta EER (pp)", diverging=True)


def draw_heatmap(name, values, attacks, title, colorbar, *, diverging: bool) -> None:
    figure, axis = plt.subplots(figsize=(12, 6.2))
    if diverging:
        limit = max(float(np.max(np.abs(values))), 1e-6)
        image = axis.imshow(values.T, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    else:
        image = axis.imshow(values.T, aspect="auto", cmap="viridis", vmin=float(values.min()), vmax=float(values.max()))
    axis.set_xticks(np.arange(N_LAYERS), [layer_name(i) for i in range(N_LAYERS)], rotation=90)
    axis.set_yticks(np.arange(len(attacks)), attacks)
    axis.set_xlabel("Layer (L0 = XLS-R post_features; L1-L24 = Transformer layers)")
    axis.set_ylabel("Attack")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label=colorbar)
    save_figure(figure, name)


def top_names(mapping: dict, count: int, *, reverse: bool) -> list[str]:
    return [name for name, _value in sorted(mapping.items(), key=lambda item: item[1], reverse=reverse)[:count]]


def render_report(summary, attacks, single, delta_attack, full_vector) -> str:
    protocol = summary["protocol"]
    timing = summary["timing"]
    active = float(timing.get("active_seconds", 0.0))
    lines = [
        "# FS-LPRF 手工权重模型的 25 层判别能力与逐层移除分析",
        "",
        "## 1. 实验基本情况",
        "",
        "- 模型：FS-LPRF 手工可靠性权重版本，XLS-R-300M 冻结，25 组层表示各自做 Attention Pooling，随后进入共享 Bottleneck。",
        f"- Checkpoint：`{protocol['checkpoint']}`，Step 4000。",
        f"- Checkpoint SHA-256：`{protocol['checkpoint_sha256']}`。",
        f"- 代码：独立 worktree，提交 `{protocol['commit']}`，与取得 7.2613% 的外部评估为同一次提交。当前可学习权重分支未被用于加载或推理。",
        "- 数据与协议：ASVspoof5 Eval，A17–A32，attack-aware 10-shot，Seed 42。复用正式评估的 `inputs.csv`、`episode_manifest.json`、裁剪与原型构建实现。",
        "- 分数方向：`S_fake - S_real`。单层实验使用该层原始分数，不乘可靠性权重。逐层移除将剩余 24 个原始权重重新归一化。",
        f"- 硬件：{protocol['gpu']}。Python {protocol['python']}，PyTorch {protocol['torch']}。",
        f"- 逐层分数提取耗时：{format_duration(active)}（进程有效计时 {active:.1f} 秒）。",
        f"- 离线统计耗时：{format_duration(summary['elapsed_analysis_seconds'])}。",
        "- 输出目录：`/root/autodl-tmp/fs_lprf_runs/interpretability/layer_discriminability/`。",
        f"- 完整模型复现：保存的 25 层分数与对应任务的 α 重新融合后，宏平均 EER 为 **{summary['full_macro_percent']:.4f}%**，四位小数结果为 {summary['verification']['formatted_percent']}%。",
        f"- 与原始正式结果逐类 EER 的最大绝对差为 {summary['verification']['max_per_class_eer_abs_diff']:.3e}；保存融合分数与原始预测文件的最大绝对差为 {summary['verification']['max_abs_saved_fused_vs_csv']:.3e}。",
        "",
        "L0 是 XLS-R 的 `post_features`，L1–L24 是随后的 24 个 Transformer 层。下文把 L1–L8、L9–L16、L17–L24 仅作为层号分组，不把它事先解释成特定声学阶段。",
        "",
        "## 2. 单层检测结果",
        "",
        "下表是 A17–A32 的宏平均 EER，单位为百分比。Rank 1 表示 EER 最低。",
        "",
        "| Layer | Macro EER (%) | Rank |",
        "|---|---:|---:|",
    ]
    for layer, value in summary["single_macro_percent"].items():
        lines.append(f"| {layer} | {value:.4f} | {summary['single_rank'][layer]} |")
    best = top_names(summary["single_macro_percent"], 5, reverse=False)
    worst = top_names(summary["single_macro_percent"], 5, reverse=True)
    lines.extend([
        "",
        f"- EER 最低的 5 层：{format_named(summary['single_macro_percent'], best)}。",
        f"- EER 最高的 5 层：{format_named(summary['single_macro_percent'], worst)}。",
        f"- 分组平均：L0 为 {summary['band_single_percent']['L0']:.4f}%，L1–L8 为 {summary['band_single_percent']['L1-L8']:.4f}%，L9–L16 为 {summary['band_single_percent']['L9-L16']:.4f}%，L17–L24 为 {summary['band_single_percent']['L17-L24']:.4f}%。",
        f"- 16 个攻击上的单层 EER 排序，两两 Spearman 相关平均为 {summary['mean_pairwise_spearman_single']:.4f}。数值高表示层级优劣在不同攻击之间较一致，数值低表示排序随攻击变化。",
        "",
        "各攻击的最好单层并不完全相同：",
        "",
        "| Attack | Full EER (%) | Best layer | Best single EER (%) | Fusion gain (pp) |",
        "|---|---:|---|---:|---:|",
    ])
    for index, name in enumerate(attacks):
        lines.append(
            f"| {name} | {summary['full_per_class_percent'][name]:.4f} | {summary['attack_best_layer'][name]} | "
            f"{summary['attack_best_single_percent'][name]:.4f} | {summary['attack_fusion_gain_pp'][name]:.4f} |"
        )
    lines.extend([
        "",
        "完整的 16 类单层 EER 见 `results/single_layer/eer_by_attack.csv`。",
        "",
        "## 3. 逐层移除结果",
        "",
        "Δ 的单位是百分点。正值表示移除后 EER 上升，该层在当前归一化融合中有正面边际贡献；负值表示移除后 EER 下降。",
        "",
        "| Removed Layer | EER After Removal (%) | Δ EER (pp) |",
        "|---|---:|---:|",
    ])
    for layer, value in summary["loo_percent"].items():
        lines.append(f"| {layer} | {value:.4f} | {summary['delta_pp'][layer]:+.4f} |")
    helpful = top_names(summary["delta_pp"], 5, reverse=True)
    harmful = top_names(summary["delta_pp"], 5, reverse=False)
    lines.extend([
        "",
        f"- 移除后宏平均 EER 上升最多的 5 层：{format_signed(summary['delta_pp'], helpful)}。",
        f"- 移除后宏平均 EER 下降最多的 5 层：{format_signed(summary['delta_pp'], harmful)}。",
        f"- 按 |Δ| ≤ 0.05 个百分点计，几乎没有影响的层：{('、'.join(summary['near_zero_layers']) if summary['near_zero_layers'] else '没有')}。",
        f"- Δ 为负的层：{('、'.join(summary['negative_delta_layers']) if summary['negative_delta_layers'] else '没有')}。",
        "",
        "这里的负 Δ 只说明，在其余层的原始权重被重新归一化之后，去掉该层的分数会降低当前融合误差。它不能直接解释成该层包含相反的声学属性，也不能排除层间冗余。逐类 Δ 见 `results/leave_one_out/eer_by_attack.csv`。",
        "",
        "## 4. 两类实验的对照",
        "",
        f"- 单独检测最好的层是 {summary['best_single_layer']}，宏平均 EER {summary['best_single_percent']:.4f}%。移除后影响最大的层是 {helpful[0]}，Δ 为 {summary['delta_pp'][helpful[0]]:+.4f} 个百分点。",
        f"- 最好的 5 个单层与移除后 EER 上升最多的 5 层，交集为：{format_overlap(best, helpful)}。",
        f"- 单层 EER 与移除 Δ 的 Spearman 相关为 {summary['spearman_single_eer_vs_delta']:.4f}。负相关表示单独更好的层，移除后也更倾向于升高融合 EER。",
        f"- 单层较差但对融合贡献较大的候选：{weak_but_useful(summary)}。",
        f"- 单层较好但移除影响较小的候选：{strong_but_redundant(summary)}。",
        f"- 25 层融合的宏平均 EER 为 {summary['full_macro_percent']:.4f}%，最好单层为 {summary['best_single_percent']:.4f}%。融合优势为 **{summary['fusion_advantage_pp']:.4f} 个百分点**。",
        f"- 在 {summary['attack_count']} 个攻击中，融合 EER 低于该攻击最好单层的有 {summary['attacks_fusion_better_than_best_layer']} 个，持平 {summary['attacks_fusion_equal_best_layer']} 个。",
        "",
        "## 5. 有意义的研究发现",
        "",
        "以下前半句是本次数据中的直接观察，后半句是尚未单独验证的可能解释。",
        "",
    ])
    lines.extend(findings(summary, attacks, single, delta_attack, full_vector))
    lines.extend([
        "",
        "## 6. 后续研究建议",
        "",
        "- 可以在不重新训练的前提下，用已经保存的逐层分数做层间相关和贪心子集选择，区分“单层判别强”和“提供互补信息”。",
        "- 可靠性权重与单层 EER、移除 Δ 的关系值得单独检验；本次没有改动手工公式，因此还不能判断公式是否最优。",
        "- 不同攻击的最优层并不完全一致。若后续研究层级声学信息，应按攻击或生成系统分层，而不是只看宏平均。",
        "- 本次只有 Seed 42 和 Codec Offline v1 的一个 Checkpoint。上述排序在其他种子或训练步上是否稳定，需要另行验证。",
        "",
        "## 复现实验所需的关键记录",
        "",
        "- 原始评估目录：`/root/autodl-tmp/fs_lprf_runs/main/codec_offline_v1/evaluation/asvspoof5/seed42_full_v1/`。",
        "- 逐层分数：`raw_scores/`，每个攻击目录保存 Real/Fake Query 的 25 维分数、融合分数和样本 ID。",
        "- α：`raw_scores/alpha/A17.npy` 至 `A32.npy`，每个向量只属于对应攻击的 Support 任务。",
        "- 正确性记录：`results/full_model/verification.json`。",
        "- 图：`figures/`，每种图同时有 PNG、PDF 和 SVG。",
        "",
    ])
    return "\n".join(lines)


def format_named(values, names) -> str:
    return "、".join(f"{name}（{values[name]:.4f}%）" for name in names)


def format_signed(values, names) -> str:
    return "、".join(f"{name}（{values[name]:+.4f} pp）" for name in names)


def format_overlap(left, right) -> str:
    shared = [name for name in left if name in right]
    return "、".join(shared) if shared else "没有交集"


def weak_but_useful(summary) -> str:
    median = float(np.median(list(summary["single_macro_percent"].values())))
    helpful = set(top_names(summary["delta_pp"], 5, reverse=True))
    names = [name for name, value in summary["single_macro_percent"].items() if value > median and name in helpful]
    if not names:
        return "按“单层 EER 高于中位数、同时移除 Δ 位于上升最多的 5 层”这一标准，没有这样的层"
    return "、".join(f"{name}（单层 {summary['single_macro_percent'][name]:.4f}%，Δ {summary['delta_pp'][name]:+.4f} pp）" for name in names)


def strong_but_redundant(summary) -> str:
    best = set(top_names(summary["single_macro_percent"], 5, reverse=False))
    small = sorted(best, key=lambda name: abs(summary["delta_pp"][name]))[:2]
    # Only call a layer redundant when its removal changes the macro result by no more than 0.10 pp.
    names = [name for name in small if abs(summary["delta_pp"][name]) <= 0.10]
    if not names:
        return "最好的 5 个单层在移除后都不再属于 |Δ| ≤ 0.10 个百分点的范围，因此没有观察到“单层好但几乎可删”的层"
    return "、".join(f"{name}（单层 {summary['single_macro_percent'][name]:.4f}%，Δ {summary['delta_pp'][name]:+.4f} pp）" for name in names)


def findings(summary, attacks, single, delta_attack, full_vector) -> list[str]:
    best_name = summary["best_single_layer"]
    worst_name = top_names(summary["single_macro_percent"], 1, reverse=True)[0]
    most_positive = top_names(summary["delta_pp"], 1, reverse=True)[0]
    most_negative = top_names(summary["delta_pp"], 1, reverse=False)[0]
    gain_name = max(summary["attack_fusion_gain_pp"], key=summary["attack_fusion_gain_pp"].get)
    inconsistent = sum(name != best_name for name in summary["attack_best_layer"].values())
    items = [
        f"1. 观察：单独检测并不由最深的一层垄断。宏平均最低的是 {best_name}（{summary['best_single_percent']:.4f}%），最高的是 {worst_name}（{summary['single_macro_percent'][worst_name]:.4f}%）。分组均值从 L0 的 {summary['band_single_percent']['L0']:.4f}% 到 L17–L24 的 {summary['band_single_percent']['L17-L24']:.4f}%。可能的解释是不同层保留了不同尺度的语音痕迹；本次没有做声学探针，不能把层号直接对应到音高、音素或声码器痕迹。",
        f"2. 观察：当前融合明显强于任何单独一层。25 层融合为 {summary['full_macro_percent']:.4f}%，优于最好单层 {summary['fusion_advantage_pp']:.4f} 个百分点，并且在 {summary['attacks_fusion_better_than_best_layer']}/{summary['attack_count']} 个攻击上优于该攻击自己的最好单层。增益最大的攻击是 {gain_name}（{summary['attack_fusion_gain_pp'][gain_name]:.4f} pp）。这支持“多层提供了互补分数”，但还没有计算层间相关或 Shapley 值。",
        f"3. 观察：单层强弱与移除贡献有关，但不是同一个排序。二者 Spearman 相关为 {summary['spearman_single_eer_vs_delta']:.4f}。移除后宏平均上升最多的是 {most_positive}（{summary['delta_pp'][most_positive]:+.4f} pp），下降最多的是 {most_negative}（{summary['delta_pp'][most_negative]:+.4f} pp）。因此不能用单层 EER 直接代替该层在融合中的边际作用。",
        f"4. 观察：16 个攻击的单层排序平均 Spearman 相关为 {summary['mean_pairwise_spearman_single']:.4f}；其中 {inconsistent} 个攻击的最优层不是宏平均最优层 {best_name}。层级表现有共同趋势，但也有攻击特异的部分。",
        f"5. 观察：16 个任务的平均 α 与单层 EER 的 Spearman 相关为 {summary['spearman_mean_alpha_vs_single_eer']:.4f}，与移除 Δ 的相关为 {summary['spearman_mean_alpha_vs_delta']:.4f}。这只描述当前 Support 权重和检测结果的共变，不是对可靠性公式的因果验证。",
    ]
    return items


def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}小时{minutes}分{secs}秒"


if __name__ == "__main__":
    evaluate()
