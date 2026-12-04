"""Assemble the official five-seed ASVspoof5 report from raw scores.

Metrics are recomputed from prediction rows. Summary files are not the source
of the published numbers. Population standard deviation (ddof=0) matches
utils.metrics.mean_std.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from data.evaluation_manifest import DEV_SEEDS
from utils.metrics import METRICS, binary_metrics, macro_metrics, mean_std
from utils.mindcf import pooled_mindcf

TRAIN = Path("/root/autodl-tmp/fs_lprf_runs/experiments/codec_offline_v1")
FIVE = TRAIN / "evaluation/asvspoof5/five_seed_v1"
HISTORICAL = TRAIN / "evaluation/asvspoof5/seed42_full_v1"
ZERO_A = Path("/root/autodl-tmp/fs_lprf_runs/experiments/zeroshot_codec_offline_v1_bd4src_seed17_20261122/full_eval/results/track1_seed42/zeroshot_predictions.csv")
ZERO_B = Path("/root/autodl-tmp/fs_lprf_runs/experiments/prototype_augmentation_ablation_codec_offline_v1_seed17_20261122/results/B/zeroshot_predictions.csv")
ZERO_C = Path("/root/autodl-tmp/fs_lprf_runs/experiments/prototype_augmentation_ablation_codec_offline_v1_seed17_20261122/results/C/zeroshot_predictions.csv")
BANKS = Path("/root/autodl-tmp/fs_lprf_resources/prototype_banks/codec_offline_v1")
PACKAGE_ROOT = TRAIN / "packages/five_seed_final"
STAGING_NAME = "FS_LPRF_Official_Five_Seed_Analysis_Core"
ARCHIVE_NAME = "FS_LPRF_Official_Five_Seed_Analysis_Core.tar.zst"
CHECKPOINT_SHA = "c6bd89d2b793998944bb110b25a3e1fcb3352ff93780026a174332075936248b"
HISTORICAL_MACRO = 0.07261333883178586
HISTORICAL_ZERO = {"A": 0.11020218649760305, "B": 0.11085536902451443, "C": 0.11335820421258813}
SETTING_10 = "FS-LPRF+CodecOfflineV1+handcrafted-reliability+10shot+step4000"
SETTING_ZERO = {
    "A": "FS-LPRF+CodecOfflineV1+zeroshot+A-clean+bank-seed17+query-view-seed42",
    "B": "FS-LPRF+CodecOfflineV1+zeroshot+B-codec+bank-seed17+query-view-seed42",
    "C": "FS-LPRF+CodecOfflineV1+zeroshot+C-codec-rir-rawboost+bank-seed17+query-view-seed42",
}
PROTOCOL = "asvspoof5-track1-attack-aware-seeds-17-42-71-100-123"
ATTACKS = [f"A{i}" for i in range(17, 33)]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest():
    path = FIVE / "protocol" / "episode_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["seeds"] != list(DEV_SEEDS) or manifest["shot"] != 10:
        raise SystemExit("Five-seed manifest is not the paper 10-shot protocol")
    if manifest["classes"] != ["real"] + ATTACKS:
        raise SystemExit("Unexpected attack inventory")
    return manifest, path


def protocol_sets(manifest):
    support, query = {}, {}
    for name in manifest["classes"]:
        union = set()
        for seed in DEV_SEEDS:
            rows = manifest["supports"][str(seed)][name]
            if len(rows) != 10 or len(set(rows)) != 10:
                raise SystemExit(f"Support count is not 10 for {name} seed {seed}")
            union.update(rows)
        query[name] = set(manifest["queries"][name])
        if union & query[name]:
            raise SystemExit(f"Support leaks into Query for {name}")
        support[name] = union
    return support, query


def prediction_label(text):
    if text in ("real", "0"):
        return "real"
    if text in ("fake", "1"):
        return "fake"
    raise ValueError(f"Unexpected prediction label {text!r}")


def consume_ten_shot(path, seed, query, support, writer):
    real = {name: [] for name in ATTACKS}
    fake = {name: [] for name in ATTACKS}
    seen_real = {name: set() for name in ATTACKS}
    seen_fake = {name: set() for name in ATTACKS}
    kept = skipped = 0
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["seed"]) != seed:
                raise SystemExit(f"{path} contains seed {row['seed']}")
            attack = row["fake_class"]
            if attack not in real:
                raise SystemExit(f"Unexpected attack {attack}")
            uid, label = row["uttid"], int(row["label"])
            score = float(row["score"])
            if label not in (0, 1) or not np.isfinite(score):
                raise SystemExit(f"Invalid score row {uid}")
            if prediction_label(row["prediction"]) != ("fake" if score >= 0 else "real"):
                raise SystemExit(f"Prediction does not follow the zero threshold: {uid}")
            allowed = query["real"] if label == 0 else query[attack]
            if uid not in allowed:
                skipped += 1
                continue
            if uid in support["real" if label == 0 else attack]:
                raise SystemExit(f"Support utterance scored as Query: {uid}")
            bucket, seen = (real, seen_real) if label == 0 else (fake, seen_fake)
            if uid in seen[attack]:
                raise SystemExit(f"Duplicate query {uid} for {attack}")
            seen[attack].add(uid)
            bucket[attack].append(score)
            kept += 1
            if writer is not None:
                writer.writerow(dict(seed=seed, attack=attack, uttid=uid, label=label, score=repr(score),
                                     setting=SETTING_10, protocol=PROTOCOL))
    for name in ATTACKS:
        if seen_real[name] != query["real"] or seen_fake[name] != query[name]:
            raise SystemExit(f"Seed {seed} {name} query coverage mismatch: "
                             f"real {len(seen_real[name])}/{len(query['real'])} "
                             f"fake {len(seen_fake[name])}/{len(query[name])}")
    return real, fake, dict(kept=kept, skipped=skipped)


def attack_table(real, fake):
    rows = []
    for name in ATTACKS:
        labels = np.r_[np.zeros(len(real[name])), np.ones(len(fake[name]))]
        scores = np.asarray(real[name] + fake[name], dtype=np.float64)
        metrics = binary_metrics(labels, scores)
        metrics["mindcf"] = pooled_mindcf(labels, scores)["mindcf"]
        metrics["attack"] = name
        metrics["real_count"] = len(real[name])
        metrics["fake_count"] = len(fake[name])
        rows.append(metrics)
    macro = macro_metrics(rows)
    macro["mindcf"] = float(np.mean([row["mindcf"] for row in rows]))
    return rows, macro


def summarize_seed(real, fake):
    rows, macro = attack_table(real, fake)
    return dict(per_attack=rows, macro=macro)


def ten_shot_sources():
    return {
        17: FIVE / "seed_17" / "external_predictions.csv",
        42: HISTORICAL / "external_predictions.csv",
        71: FIVE / "seed_71" / "external_predictions.csv",
        100: FIVE / "seed_100" / "external_predictions.csv",
        123: FIVE / "seed_123" / "external_predictions.csv",
    }


def require_new_seeds():
    missing = []
    for seed in (17, 71, 100, 123):
        status_path = FIVE / f"seed_{seed}" / "seed_status.json"
        predictions = FIVE / f"seed_{seed}" / "external_predictions.csv"
        prototypes = FIVE / f"seed_{seed}" / "prototypes.pt"
        if not status_path.is_file() or not predictions.is_file() or not prototypes.is_file():
            missing.append(seed)
            continue
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") != "complete" or status.get("checkpoint_sha256") != CHECKPOINT_SHA:
            missing.append(seed)
    if missing:
        raise SystemExit(f"Seeds still incomplete: {missing}")
    if not (FIVE / "seed_42" / "prototypes.pt").is_file():
        raise SystemExit("Seed 42 prototypes.pt is missing; run --stage prototypes42 first")


def collect_ten_shot(query, support, prediction_dir):
    prediction_dir.mkdir(parents=True, exist_ok=True)
    per_seed = []
    coverage = {}
    historical_macro = None
    for seed, path in ten_shot_sources().items():
        out = prediction_dir / f"seed_{seed}.csv"
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["seed", "attack", "uttid", "label", "score", "setting", "protocol"])
            writer.writeheader()
            real, fake, coverage[seed] = consume_ten_shot(path, seed, query, support, writer)
        summary = summarize_seed(real, fake)
        summary["seed"] = seed
        summary["source"] = str(path)
        summary["coverage"] = coverage[seed]
        if seed != 42 and coverage[seed]["skipped"] != 0:
            raise SystemExit(f"Seed {seed} predictions are not exactly the five-seed Query")
        per_seed.append(summary)
        if seed == 42:
            # Identity of the historical single-seed file: score every original row once.
            historical_macro = historical_identity(path)
    macros = [dict(seed=item["seed"], **item["macro"]) for item in per_seed]
    stats = mean_std([{name: row[name] for name in METRICS} for row in macros])
    attack_stats = {}
    for name in ATTACKS:
        attack_rows = []
        for item in per_seed:
            found = next(row for row in item["per_attack"] if row["attack"] == name)
            attack_rows.append({metric: found[metric] for metric in (*METRICS, "mindcf")})
        attack_stats[name] = mean_std(attack_rows)
        attack_stats[name]["mindcf"] = dict(
            mean=float(np.mean([row["mindcf"] for row in attack_rows])),
            std=float(np.std([row["mindcf"] for row in attack_rows], ddof=0)))
    if historical_macro is None or abs(historical_macro - HISTORICAL_MACRO) > 1e-12:
        raise SystemExit(f"Historical Seed 42 macro recomputation failed: {historical_macro}")
    return dict(per_seed=per_seed, stats=stats, attack_stats=attack_stats,
                historical_single_seed_macro_eer=historical_macro, coverage=coverage)


def historical_identity(path):
    grouped = {name: ([], []) for name in ATTACKS}
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            grouped[row["fake_class"]][int(row["label"])].append(float(row["score"]))
    rows = []
    for name in ATTACKS:
        real, fake = grouped[name]
        labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
        rows.append(binary_metrics(labels, np.asarray(real + fake, dtype=np.float64)))
    return macro_metrics(rows)["eer"]


def collect_zero(query, banks_dir, prediction_dir):
    allowed = set(query["real"])
    for name in ATTACKS:
        allowed.update(query[name])
    prediction_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for key, path in (("A", ZERO_A), ("B", ZERO_B), ("C", ZERO_C)):
        full_real, full_fake = [], {name: [] for name in ATTACKS}
        keep_real, keep_fake = [], {name: [] for name in ATTACKS}
        seen = set()
        with Path(path).open(encoding="utf-8", newline="") as handle, \
                (prediction_dir / f"{key}.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=["uttid", "label", "attack", "score", "setting", "protocol"])
            writer.writeheader()
            for row in csv.DictReader(handle):
                uid, label = row["uttid"], int(row["label"])
                score = float(row["score"])
                if uid in seen or label not in (0, 1) or not np.isfinite(score):
                    raise SystemExit(f"Invalid zero-shot row {uid} in {path}")
                seen.add(uid)
                if prediction_label(str(row["prediction"])) != ("fake" if score >= 0 else "real"):
                    raise SystemExit(f"Zero-shot threshold mismatch {uid}")
                if label == 0:
                    full_real.append(score)
                    if uid in allowed:
                        keep_real.append(score)
                else:
                    attack = row["attack_id"]
                    if attack not in full_fake:
                        raise SystemExit(f"Unexpected zero-shot attack {attack}")
                    full_fake[attack].append(score)
                    if uid in allowed:
                        keep_fake[attack].append(score)
                writer.writerow(dict(uttid=uid, label=label, attack=row["attack_id"], score=repr(score),
                                     setting=SETTING_ZERO[key], protocol="asvspoof5-track1-all-eval"))
        full_real_map = {name: full_real for name in ATTACKS}
        keep_real_map = {name: keep_real for name in ATTACKS}
        full_rows, full_macro = attack_table(full_real_map, full_fake)
        keep_rows, keep_macro = attack_table(keep_real_map, keep_fake)
        full_labels, full_scores = stack_scores(full_real, full_fake)
        keep_labels, keep_scores = stack_scores(keep_real, keep_fake)
        if abs(full_macro["eer"] - HISTORICAL_ZERO[key]) > 1e-12:
            raise SystemExit(f"Zero-shot {key} full-set macro changed: {full_macro['eer']}")
        results[key] = dict(
            source=str(path), setting=SETTING_ZERO[key],
            full=pack_zero(full_rows, full_macro, full_labels, full_scores),
            unified_query=pack_zero(keep_rows, keep_macro, keep_labels, keep_scores),
            utterances=len(seen), unified_utterances=len(keep_real) + sum(len(v) for v in keep_fake.values()))
        del full_rows
    copy_banks(banks_dir)
    return results


def stack_scores(real, fake):
    parts = [np.asarray(real, dtype=np.float64)]
    labels = [np.zeros(len(real), dtype=np.int64)]
    for name in ATTACKS:
        parts.append(np.asarray(fake[name], dtype=np.float64))
        labels.append(np.ones(len(fake[name]), dtype=np.int64))
    return np.concatenate(labels), np.concatenate(parts)


def pack_zero(rows, macro, labels, scores):
    pooled = binary_metrics(labels, scores)
    mindcf = pooled_mindcf(labels, scores)
    return dict(macro=macro, per_attack=rows, pooled={name: pooled[name] for name in METRICS},
                pooled_mindcf=mindcf["mindcf"], mindcf=mindcf,
                real_count=int((labels == 0).sum()), fake_count=int((labels == 1).sum()))


def copy_banks(destination):
    destination.mkdir(parents=True, exist_ok=True)
    mapping = {
        "A_clean_seed17": BANKS / "A_clean_seed17",
        "B_codec50_seed17": BANKS / "B_codec50_seed17",
        "C_fullaug_seed17": BANKS / "C_fullaug_seed17",
    }
    for name, source in mapping.items():
        target = destination / name
        if target.exists():
            continue
        shutil.copytree(source, target)


def pct(value):
    return value * 100.0


def fmt(value):
    return f"{pct(value):.4f}"


def pm(stats):
    return f"{fmt(stats['mean'])} ± {fmt(stats['std'])}"


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def render_report(ten, zero, audit):
    eer = ten["stats"]["eer"]
    zero_official = zero["A"]["unified_query"]
    zero_full = zero["A"]["full"]
    best = min(ten["per_seed"], key=lambda item: item["macro"]["eer"])
    worst = max(ten["per_seed"], key=lambda item: item["macro"]["eer"])
    delta = zero_official["macro"]["eer"] - eer["mean"]
    relative = delta / zero_official["macro"]["eer"]
    sensitive = sorted(ATTACKS, key=lambda name: ten["attack_stats"][name]["eer"]["std"], reverse=True)
    mindcf_stats = macro_mindcf_stats(ten)
    lines = [
        "# FS-LPRF 正式五随机种子实验结果",
        "",
        "## 1. 核心实验结论",
        "",
        f"- 10-shot 五个评估种子的 Macro EER 为 **{pm(eer)}%**（总体标准差，ddof=0）。",
        f"- 0-shot 正式结果是 A Clean 原型库在统一 Query 上的一次确定性评分，Macro EER 为 **{fmt(zero_official['macro']['eer'])}%**，Pooled minDCF 为 **{zero_official['pooled_mindcf']:.6f}**。",
        f"- 10-shot 相对该 0-shot 结果，Macro EER 绝对下降 **{pct(delta):.4f}** 个百分点，相对下降 **{relative * 100:.2f}%**。",
        f"- 10-shot Macro AUC 为 {pm(ten['stats']['auc'])}%，Macro AP 为 {pm(ten['stats']['ap'])}%，Macro ACC 为 {pm(ten['stats']['acc'])}%。",
        f"- 10-shot 逐攻击 minDCF 的宏平均为 **{mindcf_stats['mean']:.6f} ± {mindcf_stats['std']:.6f}**。该数值按每个攻击单独计算 minDCF 后再等权平均。同一条 Real Query 在 16 个攻击下分数不同，因此不把它们拼成一次 Pooled minDCF。",
        f"- 最好评估种子是 {best['seed']}（Macro EER {fmt(best['macro']['eer'])}%），最差评估种子是 {worst['seed']}（Macro EER {fmt(worst['macro']['eer'])}%）。",
        "- 五个种子的 10-shot 与正式 0-shot 均已完成，指标由原始分数独立重算。",
        "",
        "## 2. 实验配置",
        "",
        f"- 正式 checkpoint：`{TRAIN / 'checkpoints/step_4000.pt'}`。",
        f"- SHA256：`{CHECKPOINT_SHA}`。",
        "- 方法：FS-LPRF + Codec Offline v1。层权重由 Support 上的手工可靠性公式计算，checkpoint `method_version` 为 2.4，不含可学习层权重。",
        "- 训练：SpeechFake-BD，冻结 XLS-R 300M，Step 4000。本次没有重新训练。",
        "- 测试：ASVspoof5 Track 1 Eval，攻击 A17–A32。",
        "- 评估种子：17、42、71、100、123。这是固定 checkpoint 上的 Support 抽样与音频裁剪种子，不是五次独立训练。",
        "- 10-shot：每个攻击 10 条 Real Support 与 10 条该攻击 Fake Support。各攻击单独建立原型和可靠性权重。",
        "- 0-shot：SpeechFake-BD 源域原型库，Real 与 32 个 Fake 类各 1024 条。原型库抽样种子 17。Query 波形视图种子 42。不使用 ASVspoof5 标签更新原型或可靠性。",
        "- 正式 0-shot 主设置为 A Clean：构建原型时不再额外做 Codec、RIR 或 RawBoost。使用的仍是 Codec Offline v1 训练得到的 checkpoint。",
        "- 分数为 `S_fake - S_real`。ACC 使用固定零阈值。EER 阈值只用于报告 EER。",
        "- Macro EER 先对 16 个攻击等权平均，再对五个种子的 Macro EER 做统计。标准差是总体标准差，`ddof=0`，与 `utils.metrics.mean_std` 一致。",
        f"- 10-shot 评分代码提交：历史 Seed 42 为 `20ce4d11d9a40c9dc561ce41ab884922a6f772e6`；本次补齐种子的运行提交见各 `seed_status.json`。当前汇总代码提交为 `{audit['commit']}`。",
        f"- 0-shot 原始评分提交：`40115fe5e27aede1e1561a1355ed22ab2449a3f3`。",
        f"- 硬件：{audit['hardware']}。",
        "",
        "## 3. 五种子完整结果",
        "",
        "### 3.1 10-shot Macro EER（%）",
        "",
        "| Setting | Seed 17 | Seed 42 | Seed 71 | Seed 100 | Seed 123 | Mean | Std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        macro_row("10-shot Macro EER", ten, "eer"),
        "",
        "同一批种子的其他宏指标：",
        "",
        "| Metric | Seed 17 | Seed 42 | Seed 71 | Seed 100 | Seed 123 | Mean | Std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        macro_row("Macro AUC (%)", ten, "auc"),
        macro_row("Macro AP (%)", ten, "ap"),
        macro_row("Macro ACC (%)", ten, "acc"),
        macro_row("Macro minDCF", ten, "mindcf", scale=1),
        "",
        "### 3.2 0-shot",
        "",
        "0-shot 在固定原型库和固定 Query 波形种子下是确定性计算。五个评估种子不会产生五个独立的 0-shot 结果，因此这里报告一次实验，而不是五次重复实验的均值。",
        "",
        "与 10-shot 对比时使用同一正式 Query：排除五个种子全部 Support 并集之后的样本。历史全量 Eval 的结果另行保留。",
        "",
        "| Query | Macro EER (%) | Pooled minDCF | Pooled EER (%) | Macro AUC (%) | Macro AP (%) | Macro ACC (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        zero_row("统一正式 Query", zero_official),
        zero_row("历史全量 Eval", zero_full),
        "",
        "### 3.3 10-shot 逐攻击 EER（%）",
        "",
        "| Attack | Seed 17 | Seed 42 | Seed 71 | Seed 100 | Seed 123 | Mean | Std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *attack_rows(ten),
        "",
        f"逐攻击 EER 标准差最大的三个攻击是 {sensitive[0]}、{sensitive[1]}、{sensitive[2]}。它们对 Support 抽样更敏感。",
        "",
        "### 3.4 0-shot 与 10-shot",
        "",
        "| Method | Training Dataset | Test Dataset | Setting | Seeds | Macro EER ↓ | Pooled minDCF ↓ |",
        "|---|---|---|---|---|---|---|",
        f"| FS-LPRF | SpeechFake-BD | ASVspoof5 | 0-shot A Clean | 1，确定性 | {fmt(zero_official['macro']['eer'])}% | {zero_official['pooled_mindcf']:.6f} |",
        f"| FS-LPRF | SpeechFake-BD | ASVspoof5 | 10-shot | 5 | {pm(eer)}% | 见下方说明 |",
        "",
        "Pooled minDCF 的既有实现要求每条语音只有一个分数。0-shot 满足这个条件。10-shot 中，同一条 Real Query 会在 16 个攻击各自的原型和可靠性权重下得到不同分数。把这些行直接拼接会把 Real 重复计数 16 次，项目里没有这条聚合规则，因此 10-shot 不报告该 Pooled minDCF。逐攻击 minDCF 的宏平均已列在第 3.1 节，原始分数保留在分析包中。",
        "",
        f"统一 Query 上，10-shot 五个种子 Macro EER 均值相对 0-shot 下降 {pct(delta):.4f} 个百分点，相对降幅 {relative * 100:.2f}%。",
        "",
        "各攻击上，10-shot 均值相对统一 Query 的 0-shot：",
        "",
        "| Attack | 0-shot EER (%) | 10-shot Mean (%) | 绝对下降（百分点） |",
        "|---|---:|---:|---:|",
        *delta_rows(ten, zero_official),
        "",
        "## 4. 0-shot 原型增强消融",
        "",
        "A Clean 是正式主结果。B 与 C 是已完成的原型构建消融，本次没有扩大它们的实验规模。两组数字使用各自的 Query 范围，不跨范围混在一起求平均。",
        "",
        "历史全量 Eval，每种设置 1 次确定性实验。A 构建原型时不做额外增强，B 加入 Codec，C 加入 Codec、RIR 和 RawBoost。",
        "",
        "| 设置 | Macro EER (%) | Pooled minDCF | Pooled EER (%) |",
        "|---|---:|---:|---:|",
        ablation_row("A Clean，正式主设置", zero["A"]["full"], with_condition=False),
        ablation_row("B Codec", zero["B"]["full"], with_condition=False),
        ablation_row("C Codec + RIR + RawBoost", zero["C"]["full"], with_condition=False),
        "",
        "统一正式 Query，同一次分数重新筛选：",
        "",
        "| 设置 | Macro EER (%) | Pooled minDCF | Pooled EER (%) |",
        "|---|---:|---:|---:|",
        ablation_row("A Clean", zero["A"]["unified_query"], with_condition=False),
        ablation_row("B Codec", zero["B"]["unified_query"], with_condition=False),
        ablation_row("C Codec + RIR + RawBoost", zero["C"]["unified_query"], with_condition=False),
        "",
        comparison_sentence(zero),
        "",
        "## 5. 历史结果整合",
        "",
        "- Seed 42 的 10-shot 分数来自 2026-11-11 的单种子正式外测。Support 与五种子协议中的 Seed 42 Support 完全相同。当前代码对 64 条 Query 重新打分，与历史分数的最大绝对差为 0。",
        "- 五种子 Query 额外排除了其他四个种子的 Support。每个类别的 Support 并集都是 50 条，因此每个类别比旧 Query 少 40 条，共 680 条语音。旧结果没有直接并进五种子均值。本次按统一 Query 筛选历史分数后重新计算 Seed 42。",
        f"- 旧单种子协议上的 Seed 42 Macro EER 仍是 {fmt(HISTORICAL_MACRO)}%。统一 Query 上的 Seed 42 Macro EER 是 {fmt(next(item['macro']['eer'] for item in ten['per_seed'] if item['seed'] == 42))}%。",
        "- Seed 17、71、100、123 是本次用同一 checkpoint 和统一 Query 新跑的 10-shot。",
        "- 0-shot A/B/C 没有重新提取特征。A 的全量 Macro EER 重算后仍是 11.0202%。正式对比使用统一 Query 上的 A。",
        "- 本机没有找到对比方法导出的 `asvspoof5_tasks_five_seed.csv`（记录中的 SHA256 `8548da643ef81c13420b282783d44a75e1ec1468f9b355ba22f50cd32664060b`）。本次协议由 FS-LPRF 的 `load_or_create_manifest` 按种子 17、42、71、100、123 生成，并与本仓库的 Seed 42 历史 Support 对齐。",
        "",
        "## 6. 运行效率",
        "",
        audit["runtime_paragraph"],
        "",
        "特征复用结论：",
        "",
        "- 同一评估种子内，正式评估器对每条语音只做一次池化投影。Real 特征再分别与 16 个攻击的原型计算分数。",
        "- 跨种子缓存池化特征不安全。裁剪种子包含评估种子，同一条语音在不同种子下的 4 秒片段可以不同。本次没有跨种子复用特征。",
        "- Seed 42 的 10-shot 与全部 0-shot 都复用了已有逐样本分数。新的特征提取是 Seed 17、71、100、123 四次完整外测。",
        f"- 特征缓存文件大小：0。没有新增 XLS-R 或池化特征缓存。",
        "",
        "## 7. 完整性审计与局限",
        "",
        "- 五个 10-shot 种子使用同一个 Step 4000 checkpoint，SHA256 相同。",
        "- 16 个攻击的 Query 覆盖与协议清单一致，Support 与 Query 没有重叠。",
        "- 0-shot 没有用 ASVspoof5 标签适应原型或可靠性权重。",
        "- 预测分数均为有限值，ACC 预测与零阈值一致。",
        "- 发布的 Macro EER 由原始分数重算，不读取旧的 summary 作为最终数字。历史全量指标只用于身份核对。",
        "- 五种子差异来自评估阶段的 Support 抽样和对应的确定性裁剪，不是五次重新训练。",
        "- 0-shot 的随机性只存在于已经固定的原型库种子 17 和 Query 视图种子 42。它不是五个评估种子的重复实验。",
        "- 与其他对比方法的 CSV 协议文件未能在本机逐条核对。FS-LPRF 自身的正式抽样代码和 Seed 42 历史 Support 已核对。",
        "- 10-shot 没有把重复 Real Query 折成一个 Pooled minDCF。",
        "",
    ]
    return "\n".join(lines) + "\n"


def macro_mindcf_stats(ten):
    values = [item["macro"]["mindcf"] for item in ten["per_seed"]]
    return dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=0)))


def macro_row(label, ten, metric, scale=100):
    by_seed = {item["seed"]: item["macro"][metric] for item in ten["per_seed"]}
    if metric == "mindcf":
        stats = macro_mindcf_stats(ten)
        cells = [f"{by_seed[seed]:.6f}" for seed in DEV_SEEDS]
        return f"| {label} | " + " | ".join(cells) + f" | {stats['mean']:.6f} | {stats['std']:.6f} |"
    stats = ten["stats"][metric]
    cells = [f"{pct(by_seed[seed]):.4f}" for seed in DEV_SEEDS]
    return f"| {label} | " + " | ".join(cells) + f" | {pct(stats['mean']):.4f} | {pct(stats['std']):.4f} |"


def attack_rows(ten):
    rows = []
    for name in ATTACKS:
        by_seed = {}
        for item in ten["per_seed"]:
            found = next(row for row in item["per_attack"] if row["attack"] == name)
            by_seed[item["seed"]] = found["eer"]
        stats = ten["attack_stats"][name]["eer"]
        cells = [f"{pct(by_seed[seed]):.4f}" for seed in DEV_SEEDS]
        rows.append(f"| {name} | " + " | ".join(cells) + f" | {pct(stats['mean']):.4f} | {pct(stats['std']):.4f} |")
    return rows


def zero_row(name, block):
    macro, pooled = block["macro"], block["pooled"]
    return (f"| {name} | {fmt(macro['eer'])} | {block['pooled_mindcf']:.6f} | {fmt(pooled['eer'])} | "
            f"{fmt(macro['auc'])} | {fmt(macro['ap'])} | {fmt(macro['acc'])} |")


def delta_rows(ten, zero_block):
    rows = []
    for item in zero_block["per_attack"]:
        name = item["attack"]
        mean = ten["attack_stats"][name]["eer"]["mean"]
        rows.append(f"| {name} | {fmt(item['eer'])} | {fmt(mean)} | {pct(item['eer'] - mean):.4f} |")
    return rows


def comparison_sentence(zero):
    sentences = []
    for scope, title in (("full", "全量 Eval"), ("unified_query", "统一 Query")):
        a, b, c = zero["A"][scope], zero["B"][scope], zero["C"][scope]
        sentences.append(
            f"{title}：B 相对 A 的 Macro EER 变化为 {pct(b['macro']['eer'] - a['macro']['eer']):+.4f} 个百分点，"
            f"Pooled minDCF 变化为 {b['pooled_mindcf'] - a['pooled_mindcf']:+.6f}；"
            f"C 相对 B 的 Macro EER 变化为 {pct(c['macro']['eer'] - b['macro']['eer']):+.4f} 个百分点，"
            f"Pooled minDCF 变化为 {c['pooled_mindcf'] - b['pooled_mindcf']:+.6f}。")
    return "- " + " ".join(sentences)


def ablation_row(name, block, with_condition=False):
    return f"| {name} | {fmt(block['macro']['eer'])} | {block['pooled_mindcf']:.6f} | {fmt(block['pooled']['eer'])} |"


def hardware_text():
    snapshot = FIVE / "gpu_snapshot.json"
    gpu = json.loads(snapshot.read_text(encoding="utf-8"))["nvidia_smi"] if snapshot.is_file() else "unavailable"
    return f"{gpu}；Python {platform.python_version()}；torch 见运行环境 JSON；CPU {os.cpu_count()} 线程"


def runtime_paragraph(ten):
    parts = []
    total = 0.0
    for seed in (17, 71, 100, 123):
        status = json.loads((FIVE / f"seed_{seed}" / "seed_status.json").read_text(encoding="utf-8"))
        elapsed = float(status["elapsed_seconds"])
        total += elapsed
        parts.append(f"Seed {seed} {elapsed / 60:.1f} 分钟")
    historical = json.loads((HISTORICAL / "external_run.json").read_text(encoding="utf-8"))["elapsed_seconds"]
    zero = json.loads(Path("/root/autodl-tmp/fs_lprf_runs/experiments/zeroshot_codec_offline_v1_bd4src_seed17_20261122/full_eval/results/track1_seed42/zeroshot_run.json").read_text())
    return ("本次新跑四个 10-shot 种子，耗时 " + "，".join(parts) +
            f"，合计 {total / 3600:.2f} 小时。历史 Seed 42 全量单种子外测耗时 {historical / 60:.1f} 分钟，"
            f"历史 0-shot 特征提取耗时 {zero['elapsed_seconds'] / 60:.1f} 分钟；这两次都没有重跑。"
            "外测期间 GPU 显存占用约 4877 MiB，利用率 100%。")


def git_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd="/root/autodl-tmp/FS-LPRF", text=True).strip()


def write_tables(result_dir, ten, zero):
    result_dir.mkdir(parents=True, exist_ok=True)
    macro_rows = []
    for item in ten["per_seed"]:
        row = dict(seed=item["seed"], source=item["source"], **{name: item["macro"][name] for name in (*METRICS, "mindcf")})
        macro_rows.append(row)
    write_csv(result_dir / "ten_shot_macro_by_seed.csv", macro_rows, ["seed", *METRICS, "mindcf", "source"])
    attack_rows_out = []
    for name in ATTACKS:
        row = dict(attack=name)
        for item in ten["per_seed"]:
            found = next(record for record in item["per_attack"] if record["attack"] == name)
            for metric in (*METRICS, "mindcf"):
                row[f"seed_{item['seed']}_{metric}"] = found[metric]
        for metric in (*METRICS, "mindcf"):
            row[f"{metric}_mean"] = ten["attack_stats"][name][metric]["mean"]
            row[f"{metric}_std"] = ten["attack_stats"][name][metric]["std"]
        attack_rows_out.append(row)
    fields = ["attack"]
    for seed in DEV_SEEDS:
        fields.extend([f"seed_{seed}_{metric}" for metric in (*METRICS, "mindcf")])
    fields.extend([f"{metric}_{stat}" for metric in (*METRICS, "mindcf") for stat in ("mean", "std")])
    write_csv(result_dir / "ten_shot_per_attack.csv", attack_rows_out, fields)
    zero_rows = []
    for key in ("A", "B", "C"):
        for scope in ("full", "unified_query"):
            block = zero[key][scope]
            zero_rows.append(dict(condition=key, query=scope, macro_eer=block["macro"]["eer"],
                                  pooled_mindcf=block["pooled_mindcf"], pooled_eer=block["pooled"]["eer"],
                                  macro_auc=block["macro"]["auc"], macro_ap=block["macro"]["ap"],
                                  macro_acc=block["macro"]["acc"]))
    write_csv(result_dir / "zero_shot_ablation.csv", zero_rows,
              ["condition", "query", "macro_eer", "pooled_mindcf", "pooled_eer", "macro_auc", "macro_ap", "macro_acc"])


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def copy_support_files(staging):
    protocol = staging / "protocol"
    protocol.mkdir(parents=True, exist_ok=True)
    for name in ("episode_manifest.json", "protocol_audit.json", "seed42_score_verification.json"):
        shutil.copy2(FIVE / "protocol" / name, protocol / name)
    prototypes = staging / "prototypes" / "ten_shot"
    prototypes.mkdir(parents=True, exist_ok=True)
    for seed in DEV_SEEDS:
        source = FIVE / f"seed_{seed}" / "prototypes.pt"
        shutil.copy2(source, prototypes / f"seed_{seed}.pt")
    logs = staging / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIVE / "eval.log", logs / "five_seed_eval.log")
    shutil.copy2(HISTORICAL / "external_run.json", logs / "historical_seed42_external_run.json")
    shutil.copy2(HISTORICAL / "seed42_full_v1.log", logs / "historical_seed42.log")
    for seed in (17, 71, 100, 123):
        shutil.copy2(FIVE / f"seed_{seed}" / "seed_status.json", logs / f"seed_{seed}_status.json")
    zero_run = Path("/root/autodl-tmp/fs_lprf_runs/experiments/zeroshot_codec_offline_v1_bd4src_seed17_20261122/full_eval/results/track1_seed42/zeroshot_run.json")
    shutil.copy2(zero_run, logs / "zeroshot_A_run.json")
    code = staging / "code"
    code.mkdir(parents=True, exist_ok=True)
    repo = Path("/root/autodl-tmp/FS-LPRF")
    archive = code / "fs_lprf_source.tar"
    with archive.open("wb") as handle:
        subprocess.check_call(["git", "archive", "--format=tar", "HEAD"], cwd=repo, stdout=handle)
    for relative in ("scripts/run_asvspoof5_five_seed.py", "scripts/aggregate_five_seed_results.py",
                     "utils/metrics.py", "utils/mindcf.py", "methods/reliability.py", "methods/inference.py",
                     "engine/evaluator.py", "data/evaluation_manifest.py"):
        target = code / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / relative, target)
    (code / "COMMIT.txt").write_text(git_commit() + "\n", encoding="utf-8")


def write_manifests(staging):
    rows = []
    for path in sorted(staging.rglob("*")):
        if path.is_file() and path.name not in ("PACKAGE_MANIFEST.json", "SHA256SUMS.txt"):
            rows.append(dict(path=path.relative_to(staging).as_posix(), bytes=path.stat().st_size, sha256=sha256_file(path)))
    (staging / "PACKAGE_MANIFEST.json").write_text(json.dumps(dict(files=rows), indent=2) + "\n", encoding="utf-8")
    lines = [f"{row['sha256']}  {row['path']}" for row in rows]
    (staging / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_log():
    text = (FIVE / "eval.log").read_text(encoding="utf-8", errors="replace")
    if "Traceback" in text or "eval_exit_code=" not in text or not text.strip().endswith("eval_exit_code=0"):
        raise SystemExit("Evaluation log is missing a zero exit code or contains a traceback")


def build(staging):
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    manifest, manifest_path = load_manifest()
    support, query = protocol_sets(manifest)
    prediction_dir = staging / "predictions" / "ten_shot"
    ten = collect_ten_shot(query, support, prediction_dir)
    zero = collect_zero(query, staging / "prototypes" / "zero_shot", staging / "predictions" / "zero_shot")
    audit = dict(commit=git_commit(), hardware=hardware_text(), runtime_paragraph=runtime_paragraph(ten),
                 manifest_sha256=sha256_file(manifest_path), checkpoint_sha256=CHECKPOINT_SHA)
    report = render_report(ten, zero, audit)
    for path in (staging / "FS_LPRF_FIVE_SEED_EXPERIMENT_RESULTS.md",
                 FIVE / "FS_LPRF_FIVE_SEED_EXPERIMENT_RESULTS.md",
                 PACKAGE_ROOT / "FS_LPRF_FIVE_SEED_EXPERIMENT_RESULTS.md"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report, encoding="utf-8")
    result_dir = staging / "results"
    write_tables(result_dir, ten, zero)
    (result_dir / "ten_shot_summary.json").write_text(json.dumps(json_ready(dict(
        stats=ten["stats"], attack_stats=ten["attack_stats"],
        per_seed=[{key: item[key] for key in ("seed", "macro", "coverage", "source")} | {"per_attack": item["per_attack"]}
                  for item in ten["per_seed"]],
        historical_single_seed_macro_eer=ten["historical_single_seed_macro_eer"],
        std_definition="population ddof=0")), indent=2) + "\n", encoding="utf-8")
    (result_dir / "zero_shot_summary.json").write_text(json.dumps(json_ready(zero), indent=2) + "\n", encoding="utf-8")
    (result_dir / "integrity_audit.json").write_text(json.dumps(dict(
        checkpoint_sha256=CHECKPOINT_SHA, seeds=list(DEV_SEEDS), attacks=ATTACKS,
        support_query_overlap=0, historical_seed42_macro_eer=ten["historical_single_seed_macro_eer"],
        zero_shot_full_macro_eer={key: zero[key]["full"]["macro"]["eer"] for key in "ABC"},
        coverage=ten["coverage"]), indent=2) + "\n", encoding="utf-8")
    (result_dir / "runtime_and_reuse.json").write_text(json.dumps(dict(
        runtime_paragraph=audit["runtime_paragraph"], gpu_snapshot=json.loads((FIVE / "gpu_snapshot.json").read_text()),
        feature_cache_bytes=0, cross_seed_feature_reuse=False,
        reused_seed42_scores=True, reused_zero_shot_scores=True), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    copy_support_files(staging)
    readme = staging / "README.md"
    readme.write_text("\n".join([
        "# FS-LPRF 正式五种子分析包",
        "",
        "先读 `FS_LPRF_FIVE_SEED_EXPERIMENT_RESULTS.md`。",
        "",
        "- `predictions/ten_shot/seed_*.csv` 是统一 Query 上的 10-shot 融合分数。Seed 42 由历史分数筛选得到。",
        "- `results/` 中的指标由这些分数重算。",
        "- `prototypes/ten_shot` 保存每个种子、每个攻击的原型和可靠性权重。",
        "- `prototypes/zero_shot` 保存 A/B/C 原型库。A Clean 是正式 0-shot。",
        "- `protocol/episode_manifest.json` 是正式五种子 Support 与 Query。",
        "- 本包不含 XLS-R 权重、训练 checkpoint、原始音频和逐帧隐藏状态。",
        "",
    ]), encoding="utf-8")
    check_published(staging, ten, zero)
    write_manifests(staging)
    return ten, zero


def check_published(staging, ten, zero):
    recomputed = []
    for seed in DEV_SEEDS:
        path = staging / "predictions" / "ten_shot" / f"seed_{seed}.csv"
        grouped = {name: ([], []) for name in ATTACKS}
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                grouped[row["attack"]][int(row["label"])].append(float(row["score"]))
        rows = []
        for name in ATTACKS:
            real, fake = grouped[name]
            labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
            rows.append(binary_metrics(labels, np.asarray(real + fake)))
        eer = macro_metrics(rows)["eer"]
        expected = next(item["macro"]["eer"] for item in ten["per_seed"] if item["seed"] == seed)
        if abs(eer - expected) > 1e-12:
            raise SystemExit(f"Packaged Seed {seed} macro EER does not match")
        recomputed.append(eer)
    published = json.loads((staging / "results" / "zero_shot_summary.json").read_text())
    if abs(published["A"]["unified_query"]["macro"]["eer"] - zero["A"]["unified_query"]["macro"]["eer"]) > 1e-12:
        raise SystemExit("Packaged zero-shot summary drifted")
    print(json.dumps(dict(event="package_metrics_checked", ten_shot_macro_eer=recomputed), ensure_ascii=False), flush=True)


def make_archive(staging):
    archive = PACKAGE_ROOT / ARCHIVE_NAME
    if archive.exists():
        archive.unlink()
    subprocess.check_call(["tar", "-I", "zstd -T0 -10", "-cf", str(archive), "-C", str(staging.parent), staging.name])
    listing = subprocess.check_output(["tar", "-I", "zstd", "-tf", str(archive)], text=True)
    required = ["FS_LPRF_FIVE_SEED_EXPERIMENT_RESULTS.md",                 "predictions/ten_shot/seed_42.csv", "predictions/ten_shot/seed_17.csv",
                "predictions/zero_shot/A.csv", "protocol/episode_manifest.json", "prototypes/ten_shot/seed_42.pt"]
    for name in required:
        if f"{STAGING_NAME}/{name}" not in listing.splitlines():
            raise SystemExit(f"Archive missing {name}")
    if any(token in listing for token in ("step_4000.pt", "xlsr2_300m", ".flac", ".wav")):
        raise SystemExit("Archive contains model weights or audio")
    digest = sha256_file(archive)
    (PACKAGE_ROOT / "ARCHIVE_SHA256.txt").write_text(f"{digest}  {archive.name}\n{archive.stat().st_size} bytes\n", encoding="utf-8")
    print(json.dumps(dict(archive=str(archive), bytes=archive.stat().st_size, sha256=digest), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    check_log()
    require_new_seeds()
    PACKAGE_ROOT.mkdir(parents=True, exist_ok=True)
    staging = PACKAGE_ROOT / STAGING_NAME
    ten, zero = build(staging)
    print(json.dumps(dict(ten_shot_mean_eer=ten["stats"]["eer"]["mean"], ten_shot_std_eer=ten["stats"]["eer"]["std"],
                          zero_shot_unified_eer=zero["A"]["unified_query"]["macro"]["eer"],
                          zero_shot_pooled_mindcf=zero["A"]["unified_query"]["pooled_mindcf"]), ensure_ascii=False), flush=True)
    if args.package:
        make_archive(staging)


if __name__ == "__main__":
    main()
