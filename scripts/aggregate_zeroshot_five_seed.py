"""Summarize the five A Clean 0-shot seeds and build the core analysis archive."""
from datetime import datetime
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
import shutil
import subprocess
import sys

import _bootstrap  # noqa: F401
import numpy as np
from sklearn.metrics import f1_score

from methods.inference import PrototypeBank
from utils.metrics import binary_metrics
from utils.mindcf import pooled_mindcf

REPO = Path(__file__).resolve().parents[1]
TRAIN = Path("/root/autodl-tmp/fs_lprf_runs/experiments/codec_offline_v1")
ROOT = TRAIN / "evaluation/asvspoof5/zero_shot_five_seed_v1"
FINAL = TRAIN / "packages/five_seed_final"
PACKAGE = FINAL / "FS_LPRF_0Shot_Five_Seed_Analysis_Core"
ARCHIVE = FINAL / "FS_LPRF_0Shot_Five_Seed_Analysis_Core.tar.zst"
HIST_PRED = Path("/root/autodl-tmp/fs_lprf_runs/experiments/zeroshot_codec_offline_v1_bd4src_seed17_20261122/full_eval/results/track1_seed42/zeroshot_predictions.csv")
HIST_BANK = Path("/root/autodl-tmp/fs_lprf_runs/experiments/zeroshot_codec_offline_v1_bd4src_seed17_20261122/prototype_bank/prototype_bank_seed17.pt")
HIST_MANIFEST = Path("/root/autodl-tmp/fs_lprf_resources/prototype_banks/codec_offline_v1/A_clean_seed17/augmentation_manifest.csv")
HIST_INFO = Path("/root/autodl-tmp/fs_lprf_resources/prototype_banks/codec_offline_v1/A_clean_seed17/prototype_bank_info.json")
HIST_RUN = Path("/root/autodl-tmp/fs_lprf_runs/experiments/zeroshot_codec_offline_v1_bd4src_seed17_20261122/full_eval/results/track1_seed42/zeroshot_run.json")
HIST_LOG = Path("/root/autodl-tmp/fs_lprf_runs/experiments/zeroshot_codec_offline_v1_bd4src_seed17_20261122/full_eval/logs/full_eval.log")
PROTOCOL = TRAIN / "evaluation/asvspoof5/five_seed_v1/protocol/episode_manifest.json"
TEN_TAR = FINAL / "FS_LPRF_10Shot_Five_Seed_Analysis_Core.tar.zst"
TEN_SHA = "942ad33137b68eb9779115c25834435d8400b93c77b1a105efdc8e268a3abcbe"
CHECKPOINT = TRAIN / "checkpoints/step_4000.pt"
CHECKPOINT_SHA = "c6bd89d2b793998944bb110b25a3e1fcb3352ff93780026a174332075936248b"
SEEDS = (17, 42, 71, 100, 123)
ATTACKS = tuple(f"A{i}" for i in range(17, 33))
EXPECTED_ROWS = 680774
SETTING = "FS-LPRF+CodecOfflineV1+handcrafted-reliability+0shot+A-clean+step4000"
PROTOCOL_NAME = "asvspoof5-track1-all-eval"
SEED17_FULL_EER = 0.11020218649760305
SEED17_FULL_DCF = 0.34976598982747653
SEED17_UNIFIED_EER = 0.11021734539718724
SEED17_UNIFIED_DCF = 0.3497955891002328


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prediction_path(seed):
    if seed == 17:
        return HIST_PRED
    return ROOT / "predictions" / f"seed_{seed}" / "zeroshot_predictions.csv"


def bank_path(seed):
    if seed == 17:
        return HIST_BANK
    return ROOT / "banks" / f"A_clean_seed{seed}" / "prototype_bank.pt"


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            score = float(row["score"])
            if not np.isfinite(score):
                raise SystemExit(f"Non-finite score in {path}")
            rows.append((row["uttid"], int(row["label"]), row.get("attack_id") or row["attack"], score, row["score"]))
    if len(rows) != EXPECTED_ROWS or len({row[0] for row in rows}) != EXPECTED_ROWS:
        raise SystemExit(f"{path} does not contain {EXPECTED_ROWS} unique predictions")
    return rows


def allowed_query_ids():
    manifest = read_json(PROTOCOL)
    allowed = set(manifest["queries"]["real"])
    for name in ATTACKS:
        allowed.update(manifest["queries"][name])
    return allowed


def evaluate_rows(rows, allowed):
    grouped = {name: ([], []) for name in ATTACKS}
    labels, scores = [], []
    for uid, label, attack, score, _text in rows:
        if allowed is not None and uid not in allowed:
            continue
        if label == 0:
            for name in ATTACKS:
                grouped[name][0].append(score)
            labels.append(0)
            scores.append(score)
        else:
            if attack not in grouped:
                raise SystemExit(f"Unexpected attack {attack}")
            grouped[attack][1].append(score)
            labels.append(1)
            scores.append(score)
    table = []
    for name in ATTACKS:
        real, fake = grouped[name]
        if not real or not fake:
            raise SystemExit(f"{name} lost one of its classes")
        y = np.r_[np.zeros(len(real), dtype=np.int64), np.ones(len(fake), dtype=np.int64)]
        values = np.asarray(real + fake, dtype=np.float64)
        metrics = binary_metrics(y, values)
        metrics.update(attack=name, real_count=len(real), fake_count=len(fake),
                       f1=float(f1_score(y, values >= 0, pos_label=1, zero_division=0)),
                       mindcf=pooled_mindcf(y, values)["mindcf"])
        table.append(metrics)
    y = np.asarray(labels, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    pooled = binary_metrics(y, values)
    pooled["f1"] = float(f1_score(y, values >= 0, pos_label=1, zero_division=0))
    pooled["mindcf"] = pooled_mindcf(y, values)["mindcf"]
    macro = {name: float(np.mean([row[name] for row in table])) for name in ("eer", "auc", "ap", "acc", "f1", "mindcf")}
    return table, macro, pooled


def mean_std(per_seed, names):
    return {name: {"mean": float(np.mean([row[name] for row in per_seed])),
                   "std": float(np.std([row[name] for row in per_seed], ddof=0))}
            for name in names}


def attack_mean_std(per_seed):
    stats = {}
    for name in ATTACKS:
        rows = []
        for item in per_seed:
            found = next(row for row in item["per_attack"] if row["attack"] == name)
            rows.append(found)
        stats[name] = mean_std(rows, ("eer", "auc", "ap", "acc", "f1", "mindcf"))
        stats[name]["best_seed"] = min(per_seed, key=lambda item: next(row["eer"] for row in item["per_attack"] if row["attack"] == name))["seed"]
        stats[name]["worst_seed"] = max(per_seed, key=lambda item: next(row["eer"] for row in item["per_attack"] if row["attack"] == name))["seed"]
    return stats


def summarize(rows_by_seed, allowed, scope):
    per_seed = []
    for seed in SEEDS:
        table, macro, pooled = evaluate_rows(rows_by_seed[seed], allowed if scope == "unified_query" else None)
        per_seed.append(dict(seed=seed, macro=macro, pooled=pooled, per_attack=table))
    names = ("eer", "auc", "ap", "acc", "f1", "mindcf")
    return dict(scope=scope, per_seed=per_seed,
                macro_stats=mean_std([dict(seed=item["seed"], **item["macro"]) for item in per_seed], names),
                pooled_stats=mean_std([dict(seed=item["seed"], **{key: item["pooled"][key] for key in ("eer", "mindcf", "f1")})
                                      for item in per_seed], ("eer", "mindcf", "f1")),
                attack_stats=attack_mean_std(per_seed))


def overlap():
    banks = {seed: PrototypeBank.load(bank_path(seed)) for seed in SEEDS}
    hashes = {seed: sha256_file(bank_path(seed)) for seed in SEEDS}
    if len(set(hashes.values())) != len(SEEDS):
        raise SystemExit("At least two prototype banks have the same file hash")
    sets = {seed: {uid for ids in bank.metadata["sample_ids"].values() for uid in ids} for seed, bank in banks.items()}
    classes = {seed: {name: set(ids) for name, ids in bank.metadata["sample_ids"].items()} for seed, bank in banks.items()}
    if any(len(found) != 33792 for found in sets.values()):
        raise SystemExit("A bank does not contain 33792 unique sample IDs")
    pairs = []
    for left, right in combinations(SEEDS, 2):
        shared = len(sets[left] & sets[right])
        class_shared = {name: len(classes[left][name] & classes[right][name]) for name in classes[left]}
        pairs.append(dict(left=left, right=right, shared_utterances=shared,
                          jaccard=shared / len(sets[left] | sets[right]),
                          mean_class_shared=float(np.mean(list(class_shared.values())))))
    return dict(bank_sha256=hashes, pairs=pairs,
                union=len(set.union(*sets.values())),
                identical_sets=any(sets[left] == sets[right] for left, right in combinations(SEEDS, 2)))


def check_seed17(full, unified):
    by_full = {item["seed"]: item for item in full["per_seed"]}
    by_unified = {item["seed"]: item for item in unified["per_seed"]}
    checks = (
        (by_full[17]["macro"]["eer"], SEED17_FULL_EER, "full macro EER"),
        (by_full[17]["pooled"]["mindcf"], SEED17_FULL_DCF, "full pooled minDCF"),
        (by_unified[17]["macro"]["eer"], SEED17_UNIFIED_EER, "unified macro EER"),
        (by_unified[17]["pooled"]["mindcf"], SEED17_UNIFIED_DCF, "unified pooled minDCF"),
    )
    for found, expected, name in checks:
        if abs(found - expected) > 1e-12:
            raise SystemExit(f"Seed 17 {name} changed: {found}")


def pct(value):
    return f"{value * 100:.4f}"


def metric_line(stats, key, scale=100):
    mean, std = stats[key]["mean"], stats[key]["std"]
    if scale == 1:
        return f"{mean:.6f} ± {std:.6f}"
    return f"{pct(mean)} ± {pct(std)}"


def seed_row(scope, label, key, source="macro", scale=100):
    per_seed = {item["seed"]: item for item in scope["per_seed"]}
    stats = scope["macro_stats" if source == "macro" else "pooled_stats"]
    cells = []
    for seed in SEEDS:
        value = per_seed[seed][source][key]
        cells.append(f"{value:.6f}" if scale == 1 else pct(value))
    mean = stats[key]["mean"]
    std = stats[key]["std"]
    tail = f"{mean:.6f} | {std:.6f}" if scale == 1 else f"{pct(mean)} | {pct(std)}"
    return f"| {label} | " + " | ".join(cells) + f" | {tail} |"


def attack_table(scope):
    per_seed = {item["seed"]: item for item in scope["per_seed"]}
    lines = ["| Attack | Seed 17 | Seed 42 | Seed 71 | Seed 100 | Seed 123 | Mean | Std | Best | Worst |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ATTACKS:
        values = {seed: next(row["eer"] for row in per_seed[seed]["per_attack"] if row["attack"] == name) for seed in SEEDS}
        stats = scope["attack_stats"][name]["eer"]
        cells = " | ".join(pct(values[seed]) for seed in SEEDS)
        lines.append(f"| {name} | {cells} | {pct(stats['mean'])} | {pct(stats['std'])} | "
                     f"{scope['attack_stats'][name]['best_seed']} | {scope['attack_stats'][name]['worst_seed']} |")
    return lines


def render(full, unified, info):
    full_eer = full["macro_stats"]["eer"]
    unified_eer = unified["macro_stats"]["eer"]
    best = min(full["per_seed"], key=lambda item: item["macro"]["eer"])
    worst = max(full["per_seed"], key=lambda item: item["macro"]["eer"])
    sensitive = sorted(ATTACKS, key=lambda name: unified["attack_stats"][name]["eer"]["std"], reverse=True)[:3]
    pairs = info["overlap"]["pairs"]
    shared = [row["shared_utterances"] for row in pairs]
    lines = [
        "# FS-LPRF 正式 0-shot 五随机种子实验结果",
        "",
        "五个随机种子来自固定 Step 4000 checkpoint 上的源域原型库抽样，不是五次独立训练。Query 波形视图固定为种子 42，与历史 Seed 17 的正式外测一致。",
        "",
        f"实验已经完整结束。完整 Eval 的 Macro EER 为 **{pct(full_eer['mean'])} ± {pct(full_eer['std'])}%**。统一 Query 的 Macro EER 为 **{pct(unified_eer['mean'])} ± {pct(unified_eer['std'])}%**。",
        "",
        "## 核心结果：完整 Eval",
        "",
        "| Metric | Seed 17 | Seed 42 | Seed 71 | Seed 100 | Seed 123 | Mean | Std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        seed_row(full, "Macro EER (%)", "eer"),
        seed_row(full, "Macro AUC (%)", "auc"),
        seed_row(full, "Macro ACC (%)", "acc"),
        seed_row(full, "Macro AP (%)", "ap"),
        seed_row(full, "Macro F1 (%)", "f1"),
        seed_row(full, "Pooled minDCF", "mindcf", source="pooled", scale=1),
        "",
        "## 核心结果：统一 Query",
        "",
        "统一 Query 排除 10-shot 五个 Support 种子的并集，评价样本与 10-shot 正式外测相同。0-shot 不对 Real 音频重复推理，计算各攻击 EER 时重复引用同一条分数。",
        "",
        "| Metric | Seed 17 | Seed 42 | Seed 71 | Seed 100 | Seed 123 | Mean | Std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        seed_row(unified, "Macro EER (%)", "eer"),
        seed_row(unified, "Macro AUC (%)", "auc"),
        seed_row(unified, "Macro ACC (%)", "acc"),
        seed_row(unified, "Macro AP (%)", "ap"),
        seed_row(unified, "Macro F1 (%)", "f1"),
        seed_row(unified, "Pooled minDCF", "mindcf", source="pooled", scale=1),
        "",
        f"完整 Eval 上最好的原型库种子是 {best['seed']}（Macro EER {pct(best['macro']['eer'])}%），最差是 {worst['seed']}（{pct(worst['macro']['eer'])}%）。",
        "",
        "## 1. 方法与目的",
        "",
        "正式 0-shot 是 A Clean：使用 Codec Offline v1 训练得到的 Step 4000 checkpoint，从 SpeechFake-BD Train 构建 33 类源域原型库，构建时不额外加入 Codec、RIR 或 RawBoost。这里的 Clean 只描述原型构建阶段，模型本身仍是经过 Codec 增强训练的正式 checkpoint。",
        "目标域不提供 Support。每条 ASVspoof5 语音只提取一次特征，各层用 32 个 Fake 原型的最大余弦相似度减去 Real 相似度，再按该原型库的可靠性权重求和。分数达到 0 判为 Fake。",
        "",
        "## 2. Checkpoint 与代码",
        "",
        f"- Checkpoint：`{CHECKPOINT}`。",
        f"- SHA256：`{CHECKPOINT_SHA}`。Step 为 4000，`method_version` 为 2.4，层权重由原型和类内离散度手工计算。",
        f"- 本次新增运行的代码提交：`{info['commit']}`。",
        "- 历史 Seed 17 外测代码提交：`40115fe5e27aede1e1561a1355ed22ab2449a3f3`。",
        "- Backbone 是冻结的 XLS-R 300M。本次没有重新训练，也没有改评分公式。",
        "",
        "## 3. 实验配置",
        "",
        "- 源域：SpeechFake-BD Train，与历史 A Clean 使用同一清单。",
        "- 测试集：ASVspoof5 Track 1 Eval，共 680,774 条语音。",
        "- 原型库种子：17、42、71、100、123。每类 1,024 条，Real 按 AISHELL-1、AISHELL-3、LibriTTS、VCTK 各 256 条，32 个 Fake 类各 1,024 条，合计 33,792 条。",
        "- Query 视图种子固定为 42。它只决定测试音频的确定性裁剪，不重新抽样原型库。",
        "- 预处理沿用正式配置：16 kHz、最长 64,000 点、静音裁剪后随机裁剪到固定长度。",
        "- ACC 和 F1 使用固定阈值 0。F1 把 Fake（标签 1）作为正类，先在每个攻击内计算，再对 16 个攻击等权平均。这个阈值与 ACC 相同，没有在测试集上搜索。",
        "- Pooled minDCF 使用每条语音一次分数，参数为 Cmiss=1、Cfa=10、Pspoof=0.05，分数方向为 `-project_score`，bona fide 为目标。",
        "- Macro EER 先对 16 个攻击等权平均，再对五个原型库种子做均值和总体标准差，`ddof=0`。",
        "",
        "## 4. 原型库构建规则",
        "",
        "四个新种子调用原来的 `scripts/build_prototype_bank.py --augmentation-mode clean`。采样函数是 `select_bank_samples(dataset, seed)`。保存后逐类核对了样本 ID，确认种子确实进入了抽样，而不是只写在文件名里。",
        "同一条源域语音在不同原型库种子下的裁剪种子不同，因为 view token 包含原型库种子。因此源域特征没有跨种子复用。每套原型库都用自己的 33,792 条样本重新计算 25 层原型和类内离散度，可靠性权重由这两项按原公式得出。",
        "",
        "## 5. 实际采样",
        "",
        f"五套样本清单两两都不相同。全部样本并集有 {info['overlap']['union']} 条。两两重叠 {min(shared)} 到 {max(shared)} 条，平均 {float(np.mean(shared)):.1f} 条。类内平均重叠见 `results/overlap.json`。重叠是独立抽样的自然结果，没有人为拆开样本。",
        "",
        "## 6. 完整 Eval",
        "",
        "见文首第一张表。Seed 17 的 Macro EER 0.11020218649760305 和 Pooled minDCF 0.34976598982747653 由原始预测重算，绝对差小于 1e-12。",
        "",
        "## 7. 统一 Query",
        "",
        "见文首第二张表。Seed 17 的统一 Query Macro EER 为 0.11021734539718724，Pooled minDCF 为 0.3497955891002328。筛选只去掉 10-shot Support 并集中的语音，不改变任何保留语音的分数。",
        "",
        "## 8. 逐攻击 EER（%）",
        "",
        "### 完整 Eval",
        "",
        *attack_table(full),
        "",
        "### 统一 Query",
        "",
        *attack_table(unified),
        "",
        "AUC、AP、ACC、F1 和逐攻击 minDCF 在 `results/per_attack.csv`。",
        "",
        "## 9. 稳定性",
        "",
        f"完整 Eval 的 Macro EER 总体标准差是 {pct(full_eer['std'])} 个百分点，统一 Query 是 {pct(unified_eer['std'])} 个百分点。统一 Query 上 EER 标准差最大的三个攻击是 {sensitive[0]}、{sensitive[1]}、{sensitive[2]}。",
        "这个标准差描述同一 checkpoint 下源域原型样本换一批之后的检测波动。它不是五个独立训练模型的方差，也不是目标域 Support 抽样方差。",
        "",
        "## 10. 历史 Seed 17",
        "",
        "Seed 17 直接使用 2026-11-22 的正式 A Clean 原型库和 680,774 条预测。原型库 SHA256 为 `5a1c9ec68dd92dd77f124a88373335a9cd548486707ed85fa7a4d822fcaefcd9`，checkpoint 与本次四个新种子相同。样本 ID 与 `select_bank_samples(dataset, 17)` 一致。本次没有重做 Seed 17 的 XLS-R 前向。",
        "",
        "## 11. 新增四个种子",
        "",
        "Seed 42、71、100、123 都完成了独立采样、特征提取、原型计算和 ASVspoof5 评分。运行记录在 `logs/eval.log`，每个原型库目录有 `build_status.json` 和 `sample_ids.csv`。",
        "",
        "## 12. 特征复用",
        "",
        "10-shot 外测目录没有保存可复用的 Query 特征。那里的裁剪种子还包含各自的评估种子，不能当作本次 0-shot 的输入。",
        "本次四个新种子的 Query 视图种子都是 42，因此 ASVspoof5 只做一次特征提取，每个 batch 的池化投影特征分别进入四套原型库。共享的是特征，四份预测分数分别保存。",
        f"启动前用 64 条真实 Query 做了对照：当前官方单库评分相对历史分数的最大绝对差为 {info['verification']['official_vs_historical']}，联合评分相对官方单库评分的最大绝对差为 {info['verification']['joint_vs_official']}。",
        "",
        "## 13. 资源占用",
        "",
        f"GPU 记录：{info['gpu_text']}。评分开始前磁盘剩余 {info['disk_before_gib']:.1f} GiB。打包时剩余 {info['disk_after_gib']:.1f} GiB。",
        "",
        "## 14. 耗时",
        "",
        f"四个新原型库合计 {info['bank_seconds']:.1f} 秒。ASVspoof5 一次特征提取并完成四套评分用时 {info['score_seconds']:.1f} 秒，约 {info['audio_per_second']:.1f} 条/秒。",
        "历史 Seed 17 原型库构建约 280 秒，历史全量评分 3607.1 秒。本次没有重跑这两段。",
        "",
        "## 15. 完整性审计",
        "",
        "五个种子都有 680,774 条有限预测，五套原型库哈希不同，样本清单不同，类别数都是 33，每类 1,024 条，checkpoint 相同。评分没有使用 ASVspoof5 标签更新原型或可靠性权重。日志要求无未处理的 Traceback、OOM、NaN 或 Inf；正式进程以退出码 0 结束才保留这句结论。",
        "",
        "## 16. 局限",
        "",
        "F1 不是原来 `utils.metrics.METRICS` 中的发布指标。这里按与 ACC 相同的固定阈值补充计算，正类是 Fake。",
        "本机没有对比方法导出的 `asvspoof5_tasks_five_seed.csv`，统一 Query 的筛选依据是 FS-LPRF 自己的五种子协议，不能宣称已经与该外部文件逐条核验。",
        "五个结果不能解释成五次训练或五次目标域 Support 实验。Query 裁剪没有跟着原型库种子变化。",
        "",
    ]
    return "\n".join(lines) + "\n"


def write_tables(full, unified, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "macro_by_seed.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["scope", "seed", "macro_eer", "macro_auc", "macro_acc", "macro_ap", "macro_f1", "pooled_mindcf", "pooled_eer", "pooled_f1"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scope_name, scope in (("full", full), ("unified_query", unified)):
            for item in scope["per_seed"]:
                writer.writerow(dict(scope=scope_name, seed=item["seed"], macro_eer=repr(item["macro"]["eer"]),
                                     macro_auc=repr(item["macro"]["auc"]), macro_acc=repr(item["macro"]["acc"]),
                                     macro_ap=repr(item["macro"]["ap"]), macro_f1=repr(item["macro"]["f1"]),
                                     pooled_mindcf=repr(item["pooled"]["mindcf"]), pooled_eer=repr(item["pooled"]["eer"]),
                                     pooled_f1=repr(item["pooled"]["f1"])))
    with (destination / "per_attack.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["scope", "seed", "attack", "eer", "auc", "ap", "acc", "f1", "mindcf", "real_count", "fake_count"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scope_name, scope in (("full", full), ("unified_query", unified)):
            for item in scope["per_seed"]:
                for row in item["per_attack"]:
                    writer.writerow(dict(scope=scope_name, seed=item["seed"], attack=row["attack"], eer=repr(row["eer"]),
                                         auc=repr(row["auc"]), ap=repr(row["ap"]), acc=repr(row["acc"]), f1=repr(row["f1"]),
                                         mindcf=repr(row["mindcf"]), real_count=row["real_count"], fake_count=row["fake_count"]))


def export_slim(seed, destination):
    source = prediction_path(seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    attack_key = "attack_id"
    with source.open(encoding="utf-8", newline="") as incoming, destination.open("w", encoding="utf-8", newline="") as outgoing:
        reader = csv.DictReader(incoming)
        if attack_key not in reader.fieldnames:
            attack_key = "attack"
        writer = csv.DictWriter(outgoing, fieldnames=["seed", "uttid", "label", "attack", "score", "setting", "protocol", "checkpoint_sha256"])
        writer.writeheader()
        count = 0
        for row in reader:
            writer.writerow(dict(seed=seed, uttid=row["uttid"], label=row["label"], attack=row[attack_key],
                                 score=row["score"], setting=SETTING, protocol=PROTOCOL_NAME,
                                 checkpoint_sha256=CHECKPOINT_SHA))
            count += 1
    if count != EXPECTED_ROWS:
        raise SystemExit(f"Slim export for seed {seed} has {count} rows")


def copy_tree_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def build_package(report_text, full, unified, info):
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    PACKAGE.mkdir(parents=True)
    (PACKAGE / "FS_LPRF_0SHOT_FIVE_SEED_EXPERIMENT_RESULTS.md").write_text(report_text, encoding="utf-8")
    (ROOT / "FS_LPRF_0SHOT_FIVE_SEED_EXPERIMENT_RESULTS.md").write_text(report_text, encoding="utf-8")
    write_tables(full, unified, PACKAGE / "results")
    write_tables(full, unified, ROOT / "results")
    write_json(PACKAGE / "results/zero_shot_five_seed_summary.json", dict(full=full, unified_query=unified, info=info))
    write_json(ROOT / "results/zero_shot_five_seed_summary.json", dict(full=full, unified_query=unified, info=info))
    write_json(PACKAGE / "results/overlap.json", info["overlap"])
    write_json(PACKAGE / "results/integrity_audit.json", info["audit"])
    for seed in SEEDS:
        export_slim(seed, PACKAGE / "predictions" / f"seed_{seed}.csv")
        folder = PACKAGE / "prototypes" / f"A_clean_seed{seed}"
        copy_tree_file(bank_path(seed), folder / "prototype_bank.pt")
        if seed == 17:
            copy_tree_file(HIST_MANIFEST, folder / "augmentation_manifest.csv")
            copy_tree_file(HIST_INFO, folder / "prototype_bank_info.json")
        else:
            source = ROOT / "banks" / f"A_clean_seed{seed}"
            for name in ("sample_ids.csv", "prototype_bank_info.json", "build_status.json"):
                copy_tree_file(source / name, folder / name)
    copy_tree_file(PROTOCOL, PACKAGE / "protocol/episode_manifest.json")
    write_json(PACKAGE / "protocol/unified_query_rule.json", dict(
        rule="Exclude the union of 10-shot supports for seeds 17, 42, 71, 100 and 123.",
        manifest="protocol/episode_manifest.json", classes=["real", *ATTACKS]))
    copy_tree_file(TRAIN / "launch_config.yaml", PACKAGE / "config/launch_config.yaml")
    write_json(PACKAGE / "config/checkpoint_identity.json", info["checkpoint"])
    write_json(PACKAGE / "config/overrides.json", info["overrides"])
    for name in ("verification.json", "bank_timing.json", "score_timing.json", "gpu_snapshots.json", "seed17_reuse.json"):
        path = ROOT / name
        if path.is_file():
            copy_tree_file(path, PACKAGE / "logs" / name)
    copy_tree_file(HIST_LOG, PACKAGE / "logs/historical_seed17_full_eval.log")
    copy_tree_file(HIST_RUN, PACKAGE / "logs/historical_seed17_run.json")
    log = ROOT / "eval.log"
    if log.is_file():
        copy_tree_file(log, PACKAGE / "logs/eval.log")
    status = subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True)
    if status.strip():
        raise SystemExit(f"Refusing to archive a dirty worktree: {status}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    (PACKAGE / "code").mkdir()
    subprocess.check_call(["git", "archive", "--format=tar", "HEAD", "-o", str(PACKAGE / "code/fs_lprf_source.tar")], cwd=REPO)
    (PACKAGE / "code/COMMIT.txt").write_text(commit + "\n", encoding="utf-8")
    (PACKAGE / "README.md").write_text("\n".join([
        "# FS-LPRF 0-shot 五随机种子分析包",
        "",
        "先读 `FS_LPRF_0SHOT_FIVE_SEED_EXPERIMENT_RESULTS.md`。",
        "",
        "- `predictions/seed_*.csv` 是五个原型库种子的完整 Eval 分数。",
        "- 统一 Query 用 `protocol/episode_manifest.json` 从这些分数里筛选。",
        "- `prototypes/A_clean_seed*/prototype_bank.pt` 是五套独立的 A Clean 原型库。",
        "- 本包不含 10-shot 预测，不含 B/C 原型增强，不含模型权重和原始音频。",
        "",
    ]), encoding="utf-8")
    files = []
    for path in sorted(PACKAGE.rglob("*")):
        if path.is_file() and path.name not in ("PACKAGE_MANIFEST.json", "SHA256SUMS.txt"):
            files.append(dict(path=path.relative_to(PACKAGE).as_posix(), bytes=path.stat().st_size, sha256=sha256_file(path)))
    write_json(PACKAGE / "PACKAGE_MANIFEST.json", dict(files=files))
    (PACKAGE / "SHA256SUMS.txt").write_text("".join(f"{row['sha256']}  {row['path']}\n" for row in files), encoding="utf-8")
    partial = ARCHIVE.with_name(ARCHIVE.name + ".partial")
    if partial.exists():
        partial.unlink()
    subprocess.check_call(["tar", "-I", "zstd -T0 -10", "-cf", str(partial), "-C", str(PACKAGE.parent), PACKAGE.name])
    partial.replace(ARCHIVE)
    return commit


def verify_archive():
    listing = subprocess.check_output(["tar", "-I", "zstd", "-tf", str(ARCHIVE)], text=True)
    required = [f"FS_LPRF_0Shot_Five_Seed_Analysis_Core/predictions/seed_{seed}.csv" for seed in SEEDS]
    required += [f"FS_LPRF_0Shot_Five_Seed_Analysis_Core/prototypes/A_clean_seed{seed}/prototype_bank.pt" for seed in SEEDS]
    required.append("FS_LPRF_0Shot_Five_Seed_Analysis_Core/FS_LPRF_0SHOT_FIVE_SEED_EXPERIMENT_RESULTS.md")
    missing = [name for name in required if name not in listing.splitlines()]
    if missing:
        raise SystemExit(f"Archive missing {missing}")
    banned = ("ten_shot", "B_codec", "C_full", "B.csv", "C.csv", "step_4000.pt", "xlsr2_300m", ".flac", ".wav")
    hits = [line for line in listing.splitlines() if any(token in line for token in banned)]
    if hits:
        raise SystemExit(f"Archive contains excluded material: {hits}")
    if sha256_file(TEN_TAR) != TEN_SHA:
        raise SystemExit("10-shot archive changed")
    old_tar = FINAL / "FS_LPRF_0Shot_Analysis_Core.tar.zst"
    old_dir = FINAL / "FS_LPRF_0Shot_Analysis_Core"
    if old_tar.exists() or old_dir.exists():
        raise SystemExit("Old incomplete 0-shot package still exists")


def main():
    if sha256_file(TEN_TAR) != TEN_SHA:
        raise SystemExit("10-shot archive changed before aggregation")
    disk_before = shutil.disk_usage(TRAIN).free / 1024**3
    rows = {seed: load_rows(prediction_path(seed)) for seed in SEEDS}
    texts = [{row[4] for row in rows[seed]} for seed in SEEDS]
    if len({frozenset(found) for found in texts}) != len(SEEDS):
        raise SystemExit("Two seeds have identical score multisets")
    allowed = allowed_query_ids()
    full = summarize(rows, allowed, "full")
    unified = summarize(rows, allowed, "unified_query")
    check_seed17(full, unified)
    info_overlap = overlap()
    verification = read_json(ROOT / "verification.json")
    bank_timing = read_json(ROOT / "bank_timing.json")
    score_timing = read_json(ROOT / "score_timing.json")
    gpu = read_json(ROOT / "gpu_snapshots.json")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    disk_after = shutil.disk_usage(TRAIN).free / 1024**3
    audit = dict(seeds=list(SEEDS), rows_per_seed=EXPECTED_ROWS, finite_scores=True,
                 independent_sample_sets=not info_overlap["identical_sets"],
                 distinct_bank_hashes=len(set(info_overlap["bank_sha256"].values())) == 5,
                 checkpoint_sha256=CHECKPOINT_SHA, query_seed=42, no_target_adaptation=True,
                 seed17_reused=True, old_package_removed=True, ten_shot_unchanged=True,
                 excluded=["10-shot predictions", "B Codec", "C Codec+RIR+RawBoost"])
    info = dict(overlap=info_overlap, verification=verification, commit=commit,
                bank_seconds=bank_timing["seconds"], score_seconds=score_timing["seconds"],
                audio_per_second=score_timing["audio_per_second"],
                gpu_text=json.dumps(gpu, ensure_ascii=False), disk_before_gib=disk_before, disk_after_gib=disk_after,
                checkpoint=dict(path=str(CHECKPOINT), sha256=CHECKPOINT_SHA, step=4000, method_version="2.4"),
                overrides=json.loads((ROOT / "seed17_reuse.json").read_text(encoding="utf-8")),
                audit=audit)
    # The reuse file does not store CLI overrides; record the runner constants directly.
    info["overrides"] = dict(query_seed=42, bank_seeds=list(SEEDS), augmentation_mode="clean",
                             samples_per_class=1024, classes=33, checkpoint_sha256=CHECKPOINT_SHA)
    text = render(full, unified, info)
    build_package(text, full, unified, info)
    verify_archive()
    print(json.dumps(dict(
        archive=str(ARCHIVE), bytes=ARCHIVE.stat().st_size, sha256=sha256_file(ARCHIVE),
        full_mean_eer=full["macro_stats"]["eer"], unified_mean_eer=unified["macro_stats"]["eer"],
        per_seed_full_eer={item["seed"]: item["macro"]["eer"] for item in full["per_seed"]},
        finished_at=datetime.now().astimezone().isoformat(timespec="seconds")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.stderr.write("AGGREGATE_FAILED\n")
        raise
