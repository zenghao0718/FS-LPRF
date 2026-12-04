"""Build four independent A Clean banks and score ASVspoof5 once against all of them.

Seed 17 is the historical bank and prediction file. Query waveforms stay on view
seed 42, matching that run. Source crops include the bank seed, so source
features are not reused across banks.
"""
from contextlib import closing
from dataclasses import replace
from datetime import datetime
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import _bootstrap  # noqa: F401
import torch

from data.external_dataset import ExternalDataset
from data.external_manifest import load_input_mapping, read_manifest, resolve_input_mapping
from data.randomness import sample_seed
from data.speechfake_dataset import SpeechFakeDataset
from engine.checkpoint import checkpoint_sha256, load_checkpoint, resolve_checkpoint
from engine.evaluator import feature_batches, set_feature_progress
from methods.inference import PrototypeBank, predict, zeroshot_scores
from methods.prototype_bank import select_bank_samples
from models.fs_lprf_model import FSLPRF
from scripts.evaluate_zeroshot import score_queries, validate_bank
from utils.config import load_config
from utils.seed import seed_all

REPO = Path(__file__).resolve().parents[1]
TRAIN = Path("/root/autodl-tmp/fs_lprf_runs/experiments/codec_offline_v1")
ROOT = TRAIN / "evaluation/asvspoof5/zero_shot_five_seed_v1"
CONFIG = TRAIN / "launch_config.yaml"
CHECKPOINT = TRAIN / "checkpoints/step_4000.pt"
EXPECTED_SHA = "c6bd89d2b793998944bb110b25a3e1fcb3352ff93780026a174332075936248b"
HIST_BANK = Path("/root/autodl-tmp/fs_lprf_runs/experiments/zeroshot_codec_offline_v1_bd4src_seed17_20261122/prototype_bank/prototype_bank_seed17.pt")
RESOURCE_BANK = Path("/root/autodl-tmp/fs_lprf_resources/prototype_banks/codec_offline_v1/A_clean_seed17/prototype_bank.pt")
HIST_PRED = Path("/root/autodl-tmp/fs_lprf_runs/experiments/zeroshot_codec_offline_v1_bd4src_seed17_20261122/full_eval/results/track1_seed42/zeroshot_predictions.csv")
HIST_SHA = "5a1c9ec68dd92dd77f124a88373335a9cd548486707ed85fa7a4d822fcaefcd9"
MANIFEST = Path("/root/autodl-tmp/datasets/ASVspoof5_extracted/ASVspoof5.eval.track_1.tsv")
MAPPING = REPO / "configs/external/asvspoof5.yaml"
RESOURCES = Path("/root/autodl-tmp/fs_lprf_resources/prototype_banks/codec_offline_v1")
OLD_DIR = TRAIN / "packages/five_seed_final/FS_LPRF_0Shot_Analysis_Core"
OLD_TAR = TRAIN / "packages/five_seed_final/FS_LPRF_0Shot_Analysis_Core.tar.zst"
TEN_TAR = TRAIN / "packages/five_seed_final/FS_LPRF_10Shot_Five_Seed_Analysis_Core.tar.zst"
NEW_SEEDS = (42, 71, 100, 123)
QUERY_SEED = 42
EXPECTED_ROWS = 680774
OVERRIDES = [
    f"runtime.output_dir={TRAIN}",
    "data.data_path=/root/autodl-tmp/datasets/SpeechFake_Processed/manifests",
    "cache.root=/root/autodl-tmp/datasets/SpeechFake_Processed",
    "model.frontend_path=/root/autodl-tmp/datasets/pretrained/xlsr2_300m.pt",
    "runtime.eval_num_workers=8",
    "runtime.persistent_eval_workers=true",
    "runtime.prefetch_factor=2",
    "runtime.pin_memory=true",
    "runtime.worker_torch_num_threads=1",
    "train.audio_microbatch_size=32",
    "data.codec_augment.offline_cache_root=/root/autodl-tmp/fs_lprf_runs/data_preparation/codec_cache_build_v1/cache",
]
KEEP = [
    HIST_BANK, RESOURCE_BANK, HIST_PRED, CHECKPOINT, TEN_TAR,
    Path("/root/autodl-tmp/fs_lprf_runs/experiments/prototype_augmentation_ablation_codec_offline_v1_seed17_20261122/results/B/zeroshot_predictions.csv"),
    Path("/root/autodl-tmp/fs_lprf_runs/experiments/prototype_augmentation_ablation_codec_offline_v1_seed17_20261122/results/C/zeroshot_predictions.csv"),
    Path("/root/autodl-tmp/fs_lprf_resources/prototype_banks/codec_offline_v1/B_codec50_seed17/prototype_bank.pt"),
    Path("/root/autodl-tmp/fs_lprf_resources/prototype_banks/codec_offline_v1/C_fullaug_seed17/prototype_bank.pt"),
]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_cfg():
    return load_config(CONFIG, OVERRIDES)


def bank_dir(seed):
    return ROOT / "banks" / f"A_clean_seed{seed}"


def bank_file(seed):
    return bank_dir(seed) / "prototype_bank.pt"


def prediction_dir(seed):
    return ROOT / "predictions" / f"seed_{seed}"


def require_kept():
    missing = [str(path) for path in KEEP if not path.is_file()]
    if missing:
        raise SystemExit(f"Refusing to continue; required original data is missing: {missing}")
    if checkpoint_sha256(CHECKPOINT) != EXPECTED_SHA:
        raise SystemExit("Official checkpoint SHA256 changed")
    if checkpoint_sha256(HIST_BANK) != HIST_SHA or checkpoint_sha256(RESOURCE_BANK) != HIST_SHA:
        raise SystemExit("Historical Seed 17 bank hash does not match the validated bank")


def delete_incomplete_package():
    require_kept()
    if OLD_TAR.is_file():
        OLD_TAR.unlink()
    if OLD_DIR.exists():
        shutil.rmtree(OLD_DIR)
    if OLD_TAR.exists() or OLD_DIR.exists():
        raise SystemExit("Old incomplete 0-shot package was not removed")
    print(f"REMOVED_OLD_PACKAGE at={now()}", flush=True)


def confirm_checkpoint(cfg):
    explicit = resolve_checkpoint(str(CHECKPOINT), cfg["runtime"]["output_dir"])
    best = resolve_checkpoint("best", cfg["runtime"]["output_dir"])
    if explicit != best or explicit != CHECKPOINT.resolve():
        raise SystemExit(f"Checkpoint is not the resolved best node: {explicit} vs {best}")


def check_bank(bank, seed, checkpoint_hash):
    validate_bank(bank, checkpoint_hash)
    if bank.metadata.get("seed") != seed:
        raise ValueError(f"Bank seed field is {bank.metadata.get('seed')}, expected {seed}")
    if bank.metadata.get("augmentation_mode") not in (None, "clean"):
        raise ValueError(f"Seed {seed} bank is not A Clean")
    if bank.metadata.get("method_version") != "2.4":
        raise ValueError("Bank is not the handcrafted reliability version 2.4")
    return bank


def open_source_dataset(cfg):
    dataset = SpeechFakeDataset(cfg["data"], "train", train_mode=False)
    if dataset.do_augment or dataset.do_codec_augment:
        raise SystemExit("A Clean source dataset unexpectedly has augmentation enabled")
    return dataset


def write_sample_list(dataset, bank, seed, destination):
    rows = []
    for name, ids in bank.metadata["sample_ids"].items():
        for uid in ids:
            info = dataset.uttid2info[uid]
            rows.append(dict(uttid=uid, class_name=name, origin_ds=info["origin_ds"], bank_seed=seed,
                             augmentation_mode="clean",
                             view_sample_seed=sample_seed("view", dataset.split, "full", seed, uid)))
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ensure_bank(dataset, cfg, seed):
    path = bank_file(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            bank = check_bank(PrototypeBank.load(path), seed, EXPECTED_SHA)
            if bank.metadata["sample_ids"] != select_bank_samples(dataset, seed):
                raise ValueError("Existing bank IDs were not produced by this seed")
            if not (path.parent / "sample_ids.csv").is_file():
                write_sample_list(dataset, bank, seed, path.parent / "sample_ids.csv")
            write_json(path.parent / "build_status.json", dict(seed=seed, reused=True, sha256=checkpoint_sha256(path)))
            print(f"BANK_REUSED seed={seed} path={path}", flush=True)
            return bank
        except Exception as error:
            quarantined = path.with_name(path.name + ".incomplete")
            path.replace(quarantined)
            print(f"BANK_QUARANTINED seed={seed} error={error}", flush=True)
    started = time.perf_counter()
    command = [sys.executable, "-u", "scripts/build_prototype_bank.py", "--config", str(CONFIG),
               "--checkpoint", str(CHECKPOINT), "--seed", str(seed), "--output", str(path),
               "--augmentation-mode", "clean", "--expect-checkpoint-sha256", EXPECTED_SHA]
    for item in OVERRIDES:
        command.extend(["--set", item])
    print(f"BANK_START seed={seed} at={now()}", flush=True)
    subprocess.check_call(command, cwd=REPO)
    bank = check_bank(PrototypeBank.load(path), seed, EXPECTED_SHA)
    if bank.metadata["sample_ids"] != select_bank_samples(dataset, seed):
        raise SystemExit(f"Seed {seed} bank IDs do not match select_bank_samples")
    write_sample_list(dataset, bank, seed, path.parent / "sample_ids.csv")
    alpha = bank.alpha
    write_json(path.parent / "prototype_bank_info.json", dict(
        path=str(path.resolve()), sha256=checkpoint_sha256(path), seed=seed, classes=bank.classes,
        prototype_shape=list(bank.prototypes.shape), dispersion_shape=list(bank.dispersion.shape),
        layer_weights=alpha.tolist(), checkpoint_sha256=EXPECTED_SHA,
        sample_ids=bank.metadata["sample_ids"], real_quotas=bank.metadata["real_quotas"]))
    resource = RESOURCES / f"A_clean_seed{seed}" / "prototype_bank.pt"
    resource.parent.mkdir(parents=True, exist_ok=True)
    if resource.exists() and checkpoint_sha256(resource) != checkpoint_sha256(path):
        raise SystemExit(f"Resource bank already exists with different contents: {resource}")
    if not resource.exists():
        shutil.copy2(path, resource)
    elapsed = time.perf_counter() - started
    write_json(path.parent / "build_status.json", dict(seed=seed, reused=False, seconds=elapsed,
                                                       sha256=checkpoint_sha256(path), finished_at=now()))
    print(f"BANK_DONE seed={seed} seconds={elapsed:.1f} sha256={checkpoint_sha256(path)}", flush=True)
    return bank


def load_model(cfg):
    seed_all(QUERY_SEED)
    model = FSLPRF(cfg)
    step = load_checkpoint(CHECKPOINT, model).get("step")
    if step != 4000:
        raise SystemExit(f"Expected step 4000, got {step}")
    model.requires_grad_(False).eval()
    return model


def read_records(cfg):
    del cfg
    options = resolve_input_mapping(MANIFEST, None, input_mapping=load_input_mapping(MAPPING))
    records = read_manifest(MANIFEST, input_mapping=options)
    for row in records:
        del row["metadata"]
    if len(records) != EXPECTED_ROWS:
        raise SystemExit(f"ASVspoof5 manifest has {len(records)} rows, expected {EXPECTED_ROWS}")
    return records


def historical_scores(wanted):
    found = {}
    with HIST_PRED.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["uttid"] in wanted:
                found[row["uttid"]] = float(row["score"])
                if len(found) == len(wanted):
                    break
    if len(found) != len(wanted):
        raise SystemExit("Historical predictions do not cover the verification queries")
    return found


def max_diff(left, right):
    return max(abs(left[uid] - right[uid]) for uid in left)


def score_queries_multi(model, records, banks, cfg, seed):
    dataset = ExternalDataset([dict(uttid=row["uttid"], audio_path=row["audio_path"], label=None) for row in records])
    prepared = [(name, replace(bank, prototypes=bank.prototypes.to(model.device)), alpha.to(model.device))
                for name, bank, alpha in banks]
    scores = {name: {} for name, _, _ in prepared}
    done = 0
    started = time.perf_counter()

    def progress(finished, total, elapsed):
        del elapsed
        rate = finished / max(time.perf_counter() - started, 1e-9)
        print(f"PROGRESS stage=query_features audio={finished}/{total} rate={rate:.2f}/s", flush=True)

    set_feature_progress(progress)
    try:
        with closing(feature_batches(model, dataset, dataset.uttids, cfg, seed)) as batches:
            for ids, features in batches:
                if features.shape != (len(ids), 25, 256):
                    raise ValueError("Expected one [25,256] feature per query")
                values_by_bank = []
                feats = features.float()
                for name, bank, alpha in prepared:
                    values = zeroshot_scores(feats, bank, alpha=alpha)
                    if not torch.isfinite(values).all():
                        raise ValueError(f"Non-finite scores for {name}")
                    values_by_bank.append((name, values, predict(values)))
                for name, values, predictions in values_by_bank:
                    for uid, score, prediction in zip(ids, values.detach().cpu().tolist(), predictions.detach().cpu().tolist()):
                        if uid in scores[name]:
                            raise ValueError(f"Repeated query {uid}")
                        scores[name][uid] = (score, prediction)
                done += len(ids)
    finally:
        set_feature_progress(None)
    for name, table in scores.items():
        if len(table) != len(records):
            raise ValueError(f"{name} scored {len(table)} of {len(records)}")
    return scores


def verify_equivalence(model, records, cfg, dataset):
    bank = check_bank(PrototypeBank.load(HIST_BANK), 17, EXPECTED_SHA)
    if bank.metadata["sample_ids"] != select_bank_samples(dataset, 17):
        raise SystemExit("Historical Seed 17 IDs were not produced by select_bank_samples(seed=17)")
    sample = records[:64]
    wanted = {row["uttid"] for row in sample}
    alpha = validate_bank(bank, EXPECTED_SHA)
    seed_all(QUERY_SEED)
    official = score_queries(model, sample, bank, alpha, cfg, QUERY_SEED)
    seed_all(QUERY_SEED)
    joint = score_queries_multi(model, sample, [("seed17", bank, alpha)], cfg, QUERY_SEED)["seed17"]
    historical = historical_scores(wanted)
    official_scores = {uid: official[uid][0] for uid in wanted}
    joint_scores = {uid: joint[uid][0] for uid in wanted}
    report = dict(compared=64, official_vs_historical=max_diff(official_scores, historical),
                  joint_vs_official=max_diff(joint_scores, official_scores), query_seed=QUERY_SEED,
                  source_feature_reuse="disabled", reason="view token includes the bank seed")
    if report["official_vs_historical"] != 0.0 or report["joint_vs_official"] != 0.0:
        raise SystemExit(f"Joint scoring is not equivalent to the historical path: {report}")
    write_json(ROOT / "verification.json", report)
    print("VERIFY_PASS " + json.dumps(report), flush=True)
    return report


def prediction_is_complete(seed):
    destination = prediction_dir(seed)
    marker = destination / "complete.json"
    csv_path = destination / "zeroshot_predictions.csv"
    if not marker.is_file() or not csv_path.is_file():
        return False
    payload = json.loads(marker.read_text(encoding="utf-8"))
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = sum(1 for _ in handle) - 1
    return rows == EXPECTED_ROWS and payload.get("bank_sha256") == checkpoint_sha256(bank_file(seed))


def write_predictions(seed, bank_path, records, scores):
    destination = prediction_dir(seed)
    if prediction_is_complete(seed):
        print(f"SCORE_REUSED seed={seed}", flush=True)
        return
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    fields = ("uttid", "audio_path", "label", "raw_label", "attack_id", "score", "prediction")
    with (destination / "zeroshot_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            score, prediction = scores[row["uttid"]]
            writer.writerow(dict(uttid=row["uttid"], audio_path=row["audio_path"], label=row["label"],
                                 raw_label=row["raw_label"], attack_id=row["attack_id"],
                                 score=score, prediction=prediction))
    write_json(destination / "complete.json", dict(
        seed=seed, rows=EXPECTED_ROWS, bank_sha256=checkpoint_sha256(bank_path),
        checkpoint_sha256=EXPECTED_SHA, query_seed=QUERY_SEED, finished_at=now()))
    print(f"SCORE_DONE seed={seed}", flush=True)


def score_new_banks(model, records, cfg, banks):
    pending = []
    for seed, bank in banks:
        if prediction_is_complete(seed):
            print(f"SCORE_REUSED seed={seed}", flush=True)
            continue
        pending.append((seed, bank, validate_bank(bank, EXPECTED_SHA)))
    if not pending:
        return
    started = time.perf_counter()
    seed_all(QUERY_SEED)
    tables = score_queries_multi(model, records, [(f"seed{seed}", bank, alpha) for seed, bank, alpha in pending], cfg, QUERY_SEED)
    for seed, _, _ in pending:
        write_predictions(seed, bank_file(seed), records, tables[f"seed{seed}"])
    elapsed = time.perf_counter() - started
    write_json(ROOT / "score_timing.json", dict(seconds=elapsed, seeds=[seed for seed, _, _ in pending],
                                                rows=EXPECTED_ROWS, audio_per_second=EXPECTED_ROWS / elapsed,
                                                finished_at=now()))
    print(f"SCORE_ALL_DONE seconds={elapsed:.1f}", flush=True)


def gpu_snapshot(name):
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        text = str(error)
    print(f"GPU {name} {text}", flush=True)
    path = ROOT / "gpu_snapshots.json"
    rows = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    rows.append(dict(name=name, text=text, at=now()))
    write_json(path, rows)
    return text


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ROOT.mkdir(parents=True, exist_ok=True)
    print(f"START at={now()} pid={os.getpid()} screen={os.environ.get('STY', '')}", flush=True)
    delete_incomplete_package()
    cfg = load_cfg()
    confirm_checkpoint(cfg)
    dataset = open_source_dataset(cfg)
    check_bank(PrototypeBank.load(HIST_BANK), 17, EXPECTED_SHA)
    write_json(ROOT / "seed17_reuse.json", dict(
        reused=True, bank=str(HIST_BANK), bank_sha256=HIST_SHA, predictions=str(HIST_PRED),
        query_seed=QUERY_SEED, bank_seed=17, rows=EXPECTED_ROWS))
    records = read_records(cfg)
    gpu_snapshot("before_verify")
    model = load_model(cfg)
    verify_equivalence(model, records, cfg, dataset)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    bank_started = time.perf_counter()
    banks = []
    for seed in NEW_SEEDS:
        banks.append((seed, ensure_bank(dataset, cfg, seed)))
    ids = [set(uid for group in bank.metadata["sample_ids"].values() for uid in group) for _, bank in banks]
    historical_ids = set(uid for group in PrototypeBank.load(HIST_BANK).metadata["sample_ids"].values() for uid in group)
    if any(found == historical_ids for found in ids) or len({frozenset(found) for found in ids}) != len(ids):
        raise SystemExit("Two banks contain the same sample IDs")
    write_json(ROOT / "bank_timing.json", dict(seconds=time.perf_counter() - bank_started, seeds=list(NEW_SEEDS), finished_at=now()))
    print(f"BANKS_READY seconds={time.perf_counter() - bank_started:.1f}", flush=True)
    gpu_snapshot("before_score")
    model = load_model(cfg)
    score_new_banks(model, records, cfg, banks)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gpu_snapshot("after_score")
    subprocess.check_call([sys.executable, "-u", "scripts/aggregate_zeroshot_five_seed.py"], cwd=REPO)
    print(f"ALL_DONE at={now()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
