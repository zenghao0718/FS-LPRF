"""FS-LPRF Codec Offline v1 cross-dataset 0-shot generalization evaluation.

Uses the official Step 4000 checkpoint and the official A Clean source-domain
prototype banks. Target-domain Support samples and labels are never used to
build prototypes, compute reliability weights, or adapt the model. Query lists
reuse the completed 10-shot cross-dataset protocols so 0-shot and 10-shot EERs
are comparable. Does not train, retune, or modify the main method.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch

from data.cache_pipeline import evaluation_view, view_tokens
from data.cross_dataset import (
    DATASETS,
    SEEDS,
    CrossDatasetAudio,
    load_preprocessed_compat,
    load_records,
    sample_global_protocol,
    write_json,
)
from data.loaders import ReusableAudioLoader
from data.speechfake_dataset import SpeechFakeDataset
from engine.checkpoint import checkpoint_sha256, load_checkpoint
from engine.evaluator import feature_batches, set_feature_progress
from methods.inference import PrototypeBank, predict, zeroshot_scores
from methods.prototype_bank import select_bank_samples
from models.fs_lprf_model import FSLPRF
from scripts.evaluate_external import git_identity
from scripts.evaluate_zeroshot import validate_bank
from utils.config import load_config
from utils.metrics import binary_metrics, macro_metrics, mean_std
from utils.seed import seed_all

REPO = Path(__file__).resolve().parents[1]
TRAIN = Path("/root/autodl-tmp/fs_lprf_runs/main/codec_offline_v1")
CHECKPOINT = TRAIN / "checkpoints/step_4000.pt"
EXPECTED_SHA = "c6bd89d2b793998944bb110b25a3e1fcb3352ff93780026a174332075936248b"
CONFIG = TRAIN / "launch_config.yaml"
FRONTEND = Path("/root/autodl-tmp/datasets/resources/pretrained/xlsr2_300m.pt")
TEN_SHOT = Path("/root/autodl-tmp/fs_lprf_runs/main/cross_dataset_generalization")
OUTPUT = Path("/root/autodl-tmp/fs_lprf_runs/main/cross_dataset_zeroshot_generalization")
PACKAGE_DIR = Path("/root/autodl-tmp/fs_lprf_runs/analysis_packages/main/cross_dataset_zeroshot_generalization")
PACKAGE_NAME = "FS_LPRF_ZeroShot_Cross_Dataset_Generalization_Core.tar.zst"
REPORT_NAME = "FS_LPRF_ZeroShot_Cross_Dataset_Generalization_Report.md"
INTERIM_NAME = "FS_LPRF_ZeroShot_InTheWild_Interim_Report.md"
BANK_ROOT = Path("/root/autodl-tmp/fs_lprf_resources/prototype_banks/codec_offline_v1")
DATASET_ORDER = ("In-the-Wild", "ASVspoof2021_LA", "ASVspoof2021_DF")
TEN_SHOT_PUBLISHED = {
    "ASVspoof2021_LA": dict(mean=0.0942, std=0.0107, metric="macro_eer"),
    "ASVspoof2021_DF": dict(mean=0.0301, std=0.0026, metric="macro_eer"),
    "In-the-Wild": dict(mean=0.0423, std=0.0058, metric="pooled_eer"),
}
OVERRIDES = [
    f"runtime.output_dir={TRAIN}",
    "data.data_path=/root/autodl-tmp/datasets/SpeechFake_Processed/manifests",
    "cache.root=/root/autodl-tmp/datasets/SpeechFake_Processed",
    f"model.frontend_path={FRONTEND}",
    "train.audio_microbatch_size=32",
    "runtime.eval_num_workers=4",
    "runtime.persistent_eval_workers=true",
    "runtime.prefetch_factor=2",
    "runtime.pin_memory=true",
    "runtime.worker_torch_num_threads=1",
    "data.codec_augment.offline_cache_root=/root/autodl-tmp/datasets/data_preparation/codec_cache_build_v1/cache",
]


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def log(message):
    print(f"[{now()}] {message}", flush=True)


def disk_free_gib(path="/root/autodl-tmp"):
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


def gpu_snapshot():
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader"], text=True).strip()
    except Exception as error:  # noqa: BLE001
        text = f"unavailable: {error}"
    allocated = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    reserved = torch.cuda.max_memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    return dict(nvidia_smi=text, max_allocated_mib=allocated, max_reserved_mib=reserved)


def load_cfg():
    return load_config(CONFIG, OVERRIDES)


def bank_path(seed):
    return BANK_ROOT / f"A_clean_seed{seed}" / "prototype_bank.pt"


def seed_dir(dataset, seed):
    return OUTPUT / dataset / f"seed_{seed}"


def seed_complete(dataset, seed):
    destination = seed_dir(dataset, seed)
    needed = [
        destination / "complete.json",
        destination / "metrics.json",
        destination / "scores.npz",
        destination / "protocol.json",
    ]
    return all(path.is_file() for path in needed)


def dataset_complete(dataset):
    return all(seed_complete(dataset, seed) for seed in SEEDS)


def load_model(cfg):
    digest = checkpoint_sha256(CHECKPOINT)
    if digest != EXPECTED_SHA:
        raise SystemExit(f"Checkpoint SHA256 mismatch: {digest}")
    model = FSLPRF(cfg)
    payload = load_checkpoint(CHECKPOINT, model)
    if payload.get("method_version") != "2.4" or payload.get("step") != 4000:
        raise SystemExit("Checkpoint is not the hand-crafted reliability Step 4000 model")
    if "layer_logits" in payload.get("model", {}):
        raise SystemExit("Refusing a learnable layer-weight checkpoint")
    model.requires_grad_(False)
    model.eval()
    return model, digest, payload


def metrics_from_scores(labels, scores):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    values = binary_metrics(labels, scores)
    values["n"] = int(labels.size)
    values["n_real"] = int((labels == 0).sum())
    values["n_fake"] = int((labels == 1).sum())
    values["eer_percent"] = values["eer"] * 100.0
    return values


def open_source_dataset(cfg):
    dataset = SpeechFakeDataset(cfg["data"], "train", train_mode=False)
    if dataset.do_augment or dataset.do_codec_augment:
        raise SystemExit("A Clean source dataset unexpectedly has augmentation enabled")
    return dataset


def load_bank(seed, source_dataset, checkpoint_hash):
    path = bank_path(seed)
    if not path.is_file():
        raise SystemExit(f"Missing official A Clean prototype bank: {path}")
    bank = PrototypeBank.load(path)
    validate_bank(bank, checkpoint_hash)
    if bank.metadata.get("seed") != seed:
        raise ValueError(f"Bank seed field is {bank.metadata.get('seed')}, expected {seed}")
    if bank.metadata.get("augmentation_mode") not in (None, "clean"):
        raise ValueError(f"Seed {seed} bank is not A Clean")
    if bank.metadata.get("method_version") != "2.4":
        raise ValueError("Bank is not the handcrafted reliability version 2.4")
    if bank.metadata["sample_ids"] != select_bank_samples(source_dataset, seed):
        raise ValueError(f"Seed {seed} bank IDs do not match select_bank_samples")
    if len(bank.classes) != 33 or bank.classes[0] != "real":
        raise ValueError("Bank must keep independent source-domain Fake prototypes")
    return bank


def write_bank_sample_list(bank, seed, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in bank.classes:
        for uid in bank.metadata["sample_ids"][name]:
            rows.append(dict(uttid=uid, class_name=name, bank_seed=seed, augmentation_mode="clean"))
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def copy_ten_shot_protocols():
    destination = OUTPUT / "protocols"
    destination.mkdir(parents=True, exist_ok=True)
    for name in DATASET_ORDER:
        src = TEN_SHOT / "protocols" / name
        dst = destination / name
        if not src.is_dir():
            raise SystemExit(f"Missing 10-shot protocol directory: {src}")
        dst.mkdir(parents=True, exist_ok=True)
        for path in sorted(src.iterdir()):
            if path.is_file():
                target = dst / path.name
                if not target.exists():
                    shutil.copy2(path, target)
                elif target.read_bytes() != path.read_bytes():
                    raise SystemExit(f"Copied protocol differs from 10-shot original: {target}")
    return destination


def load_attack_aware_protocol(name, records):
    manifest_path = TEN_SHOT / "protocols" / name / "episode_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["seeds"] != list(SEEDS) or manifest["shot"] != 10:
        raise ValueError(f"{name} 10-shot manifest is not the official five-seed protocol")
    by_id = {row["uttid"]: row for row in records}
    query_ids = list(manifest["queries"]["real"])
    for attack in manifest["classes"]:
        if attack == "real":
            continue
        query_ids.extend(manifest["queries"][attack])
    if len(query_ids) != len(set(query_ids)):
        raise ValueError(f"{name} Query IDs are not unique")
    missing = [uid for uid in query_ids if uid not in by_id]
    if missing:
        raise ValueError(f"{name} Query contains unknown IDs, e.g. {missing[0]}")
    support_union = set()
    for seed in SEEDS:
        for ids in manifest["supports"][str(seed)].values():
            support_union.update(ids)
    if support_union & set(query_ids):
        raise ValueError(f"{name} Query overlaps 10-shot Support union")
    remaining = [row["uttid"] for row in records if row["uttid"] not in support_union]
    if set(remaining) != set(query_ids):
        raise ValueError(f"{name} Query is not the complement of the five-seed Support union")
    return dict(kind="attack_aware", manifest=manifest, query_ids=query_ids)


def load_global_protocol(name, records):
    payload = json.loads((TEN_SHOT / "protocols" / name / "supports.json").read_text(encoding="utf-8"))
    protocols = {}
    by_id = {row["uttid"]: row for row in records}
    for seed in SEEDS:
        regenerated = sample_global_protocol(records, seed)
        saved_supports = payload["supports"][str(seed)]
        saved_queries = payload["queries"][str(seed)]
        if regenerated["supports"] != saved_supports or regenerated["queries"] != saved_queries:
            raise ValueError(f"{name} seed {seed} Query list does not match regenerated 10-shot protocol")
        query_ids = saved_queries["real"] + saved_queries["fake"]
        if len(query_ids) != len(set(query_ids)):
            raise ValueError(f"{name} seed {seed} Query IDs are not unique")
        missing = [uid for uid in query_ids if uid not in by_id]
        if missing:
            raise ValueError(f"{name} seed {seed} Query contains unknown IDs")
        support_ids = set(saved_supports["real"]) | set(saved_supports["fake"])
        if support_ids & set(query_ids):
            raise ValueError(f"{name} seed {seed} Support/Query overlap")
        protocols[seed] = dict(
            seed=seed,
            supports=saved_supports,
            queries=saved_queries,
            query_ids=query_ids,
            query_rule=regenerated["query_rule"],
        )
    return dict(kind="global", seeds=protocols)


def prepare_protocols():
    records_by_dataset = {}
    protocols = {}
    inventories = {}
    copy_ten_shot_protocols()
    for name in DATASET_ORDER:
        log(f"Loading records for {name}")
        records = load_records(name)
        records_by_dataset[name] = records
        n_real = sum(row["label"] == 0 for row in records)
        n_fake = sum(row["label"] == 1 for row in records)
        log(f"{name}: n={len(records)} real={n_real} fake={n_fake}")
        spec = DATASETS[name]
        if spec["protocol"] == "attack_aware":
            dataset = CrossDatasetAudio(records, group_by="attack_id", identity=name)
            dataset.validation_mode = "full"
            protocol = load_attack_aware_protocol(name, records)
            protocol["dataset"] = dataset
            protocols[name] = protocol
            inventory = json.loads((TEN_SHOT / "protocols" / name / "attack_inventory.json").read_text(encoding="utf-8"))
            inventories[name] = inventory
            log(f"{name}: attack-aware classes={len(dataset.fake_classes)} query={len(protocol['query_ids'])}")
        else:
            dataset = CrossDatasetAudio(records, group_by="none", identity=name)
            dataset.validation_mode = "full"
            protocol = load_global_protocol(name, records)
            protocol["dataset"] = dataset
            protocols[name] = protocol
            inventories[name] = dict(dataset=name, protocol="global", n_eval=len(records),
                                     n_real=n_real, n_fake=n_fake)
            log(f"{name}: global Query seed17={len(protocol['seeds'][17]['query_ids'])}")
    write_json(OUTPUT / "protocols" / "crop_consistency.json", dict(
        target_split="external",
        validation_mode="full",
        crop_seed_rule="sample_seed('view', dataset.split, 'full', seed, uttid)",
        matches_ten_shot_query_crops=True,
        note=(
            "10-shot encoded Support+Query together; 0-shot encodes Query IDs only. "
            "Crop RNG depends on split/mode/seed/uttid, not batch membership or order, "
            "so Query crops for the same seed are identical to the official 10-shot run. "
            "Different seeds keep independent crops; features are not reused across seeds."
        ),
        asvspoof5_zeroshot_query_seed=42,
        this_experiment_query_seed="same as the corresponding 10-shot seed",
    ))
    return records_by_dataset, protocols, inventories


def query_ids_for_seed(protocol, seed):
    if protocol["kind"] == "attack_aware":
        return list(protocol["query_ids"])
    return list(protocol["seeds"][seed]["query_ids"])


@torch.inference_mode()
def score_query_ids(model, dataset, query_ids, bank, alpha, cfg, seed):
    view = evaluation_view(dataset, cfg, "full", seed)
    tokens = view_tokens(view, query_ids, seed, "full")
    if len(tokens) != len(query_ids):
        raise ValueError("Crop tokens do not cover every Query ID")
    bank = replace(bank, prototypes=bank.prototypes.to(model.device))
    alpha = alpha.to(model.device)
    scores = {}
    started = time.perf_counter()
    last = [0.0]
    planned = len(query_ids)

    def progress(done, total, elapsed):
        if last[0] and time.perf_counter() - last[0] < 30 and done < total:
            return
        last[0] = time.perf_counter()
        rate = done / max(elapsed, 1e-9)
        remain = (total - done) / rate if rate else 0.0
        log(f"PROGRESS {dataset.identity} seed={seed} audio={done}/{total} rate={rate:.2f}/s eta_seconds={remain:.0f}")

    set_feature_progress(progress)
    try:
        with torch.cuda.device(model.device):
            torch.cuda.reset_peak_memory_stats()
        with ReusableAudioLoader(view, cfg, training=False, seed=seed) as loader:
            for batch_ids, features in feature_batches(model, view, query_ids, cfg, seed, loader=loader):
                if features.shape != (len(batch_ids), 25, 256):
                    raise ValueError("Expected one [25,256] feature per Query ID")
                values = zeroshot_scores(features.float(), bank, alpha=alpha)
                if not torch.isfinite(values).all():
                    raise ValueError(f"Non-finite scores in Query batch beginning with {batch_ids[0]}")
                predictions = predict(values)
                for uid, score, prediction in zip(batch_ids, values.detach().cpu().tolist(),
                                                  predictions.detach().cpu().tolist()):
                    if uid in scores:
                        raise ValueError(f"Repeated Query ID {uid}")
                    scores[uid] = (float(score), int(prediction))
    finally:
        set_feature_progress(None)
    if len(scores) != len(query_ids):
        raise ValueError(f"Scored {len(scores)} of {len(query_ids)} Query IDs")
    elapsed = time.perf_counter() - started
    return scores, elapsed, planned


def evaluate_attack_aware(records, protocol, scores, seed):
    by_id = {row["uttid"]: row for row in records}
    manifest = protocol["manifest"]
    real_ids = list(manifest["queries"]["real"])
    real_scores = np.asarray([scores[uid][0] for uid in real_ids], dtype=np.float64)
    per_attack = []
    fake_ids_all = []
    fake_scores_all = []
    fake_attack_index = []
    attacks = [name for name in manifest["classes"] if name != "real"]
    for attack_index, name in enumerate(attacks):
        fake_ids = list(manifest["queries"][name])
        fake_scores = np.asarray([scores[uid][0] for uid in fake_ids], dtype=np.float64)
        labels = np.r_[np.zeros(len(real_scores), dtype=np.int64), np.ones(len(fake_scores), dtype=np.int64)]
        values = metrics_from_scores(labels, np.r_[real_scores, fake_scores])
        values.update(attack=name, real_query_count=len(real_scores), fake_query_count=len(fake_scores))
        per_attack.append(values)
        fake_ids_all.extend(fake_ids)
        fake_scores_all.append(fake_scores.astype(np.float32, copy=False))
        fake_attack_index.extend([attack_index] * len(fake_ids))
        for uid in fake_ids:
            if by_id[uid]["label"] != 1 or by_id[uid]["attack_id"] != name:
                raise ValueError(f"Attack label mismatch for {uid}")
    for uid in real_ids:
        if by_id[uid]["label"] != 0:
            raise ValueError(f"Real Query label mismatch for {uid}")
    macro = macro_metrics(per_attack)
    query_ids = real_ids + fake_ids_all
    labels = [0] * len(real_ids) + [1] * len(fake_ids_all)
    attack_ids = ["real"] * len(real_ids) + [attacks[index] for index in fake_attack_index]
    packed = dict(
        uttid=np.asarray(query_ids),
        label=np.asarray(labels, dtype=np.int8),
        attack_id=np.asarray(attack_ids),
        score=np.asarray([scores[uid][0] for uid in query_ids], dtype=np.float32),
        prediction=np.asarray([scores[uid][1] for uid in query_ids], dtype=np.int8),
        attacks=np.asarray(attacks),
        real_query=np.asarray(real_ids),
        real_scores=real_scores.astype(np.float32, copy=False),
        fake_query=np.asarray(fake_ids_all),
        fake_scores=np.concatenate(fake_scores_all),
        fake_attack_index=np.asarray(fake_attack_index, dtype=np.int16),
    )
    metrics = dict(
        dataset=protocol["dataset"].identity, mode="0shot", seed=seed, metric="macro_eer",
        aggregation="mean of per-attack EER; each attack uses shared Real Query plus that attack Fake Query",
        eer=macro["eer"], eer_percent=macro["eer"] * 100.0, auc=macro["auc"], acc=macro["acc"],
        n_attacks=len(per_attack), per_attack=per_attack,
        query_count=len(query_ids),
        labels_used_only_for_evaluation=True,
    )
    return packed, metrics


def evaluate_global(records, protocol, scores, seed):
    by_id = {row["uttid"]: row for row in records}
    item = protocol["seeds"][seed]
    query_ids = item["queries"]["real"] + item["queries"]["fake"]
    labels = [0] * len(item["queries"]["real"]) + [1] * len(item["queries"]["fake"])
    for uid, label in zip(query_ids, labels):
        if by_id[uid]["label"] != label:
            raise ValueError(f"Global Query label mismatch for {uid}")
    values = metrics_from_scores(labels, [scores[uid][0] for uid in query_ids])
    packed = dict(
        uttid=np.asarray(query_ids),
        label=np.asarray(labels, dtype=np.int8),
        score=np.asarray([scores[uid][0] for uid in query_ids], dtype=np.float32),
        prediction=np.asarray([scores[uid][1] for uid in query_ids], dtype=np.int8),
    )
    metrics = dict(
        dataset=protocol["dataset"].identity, mode="0shot", seed=seed, metric="pooled_eer",
        query="seed-specific 10-shot remainder; Support excluded only for evaluation alignment",
        labels_used_only_for_evaluation=True,
        **values,
    )
    return packed, metrics


def score_seed(model, records, protocol, bank, alpha, cfg, seed, destination):
    seed_all(seed)
    dataset = protocol["dataset"]
    query_ids = query_ids_for_seed(protocol, seed)
    scores, elapsed, planned = score_query_ids(model, dataset, query_ids, bank, alpha, cfg, seed)
    if protocol["kind"] == "attack_aware":
        packed, metrics = evaluate_attack_aware(records, protocol, scores, seed)
        protocol_payload = dict(
            seed=seed, protocol="attack_aware_shared_10shot_query",
            query_rule="Query excludes the union of 10-shot Support IDs from seeds 17/42/71/100/123.",
            query_count=len(query_ids),
            support_used_for_adaptation=False,
            crop_seed=seed,
        )
        metric_text = f"macro_eer={metrics['eer'] * 100:.4f}%"
    else:
        packed, metrics = evaluate_global(records, protocol, scores, seed)
        protocol_payload = dict(
            seed=seed, protocol="global_shared_10shot_query",
            query_rule=protocol["seeds"][seed]["query_rule"],
            query_counts={name: len(protocol["seeds"][seed]["queries"][name]) for name in ("real", "fake")},
            excluded_support=protocol["seeds"][seed]["supports"],
            support_used_for_adaptation=False,
            crop_seed=seed,
        )
        metric_text = f"pooled_eer={metrics['eer_percent']:.4f}%"
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "scores.npz", **packed)
    write_json(destination / "protocol.json", protocol_payload)
    write_json(destination / "metrics.json", metrics)
    write_json(destination / "complete.json", dict(
        status="complete", seed=seed, elapsed_seconds=elapsed,
        throughput=planned / max(elapsed, 1e-9), encoded=planned, gpu=gpu_snapshot(),
        bank_sha256=checkpoint_sha256(bank_path(seed)),
        checkpoint_sha256=EXPECTED_SHA, crop_seed=seed, finished_at=now(),
    ))
    log(f"DONE {dataset.identity} seed={seed} {metric_text} elapsed={elapsed:.1f}s")
    return dict(eer=metrics["eer"], elapsed=elapsed)


def run_preflight(cfg):
    report = dict(started_at=now(), disk_free_gib=disk_free_gib(), gpu=gpu_snapshot())
    if OUTPUT.exists() and any(OUTPUT.iterdir()) and not (OUTPUT / "logs" / "preflight.json").is_file():
        existing = [path.name for path in OUTPUT.iterdir()]
        if existing:
            log(f"Resuming existing output directory contents={existing}")
    if not CHECKPOINT.is_file() or not FRONTEND.is_file():
        raise SystemExit("Checkpoint or XLS-R frontend is missing")
    digest = checkpoint_sha256(CHECKPOINT)
    if digest != EXPECTED_SHA:
        raise SystemExit(f"Checkpoint SHA256 mismatch: {digest}")
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    report["checkpoint"] = dict(path=str(CHECKPOINT), sha256=digest, step=payload.get("step"),
                                method_version=payload.get("method_version"),
                                train_seed=payload.get("train_seed"))
    if payload.get("method_version") != "2.4" or payload.get("step") != 4000:
        raise SystemExit("Checkpoint is not the official Step 4000 reliability model")

    decode_checks = []
    failing = None
    ok_file = None
    la_dir = DATASETS["ASVspoof2021_LA"]["audio_dir"]
    import soundfile as sf
    for path in sorted(la_dir.glob("*.flac"))[:80]:
        try:
            sf.read(str(path), dtype="float32")
            if ok_file is None:
                ok_file = path
        except Exception:
            if failing is None:
                failing = path
        if ok_file is not None and failing is not None:
            break
    if failing is None or ok_file is None:
        raise SystemExit("Preflight could not find both a soundfile-readable and unreadable LA FLAC")
    official, backend_ok = load_preprocessed_compat(str(ok_file))
    fallback, backend_fail = load_preprocessed_compat(str(failing))
    decode_checks.append(dict(path=str(ok_file), backend=backend_ok, shape=list(official.shape),
                              finite=bool(torch.isfinite(official).all())))
    decode_checks.append(dict(path=str(failing), backend=backend_fail, shape=list(fallback.shape),
                              finite=bool(torch.isfinite(fallback).all())))
    if backend_ok != "soundfile" or backend_fail == "soundfile":
        raise SystemExit(f"Unexpected decode backends: ok={backend_ok}, fail={backend_fail}")
    report["decode"] = decode_checks

    records_by_dataset, protocols, inventories = prepare_protocols()
    report["datasets"] = {
        name: dict(n=len(records), n_real=sum(r["label"] == 0 for r in records),
                   n_fake=sum(r["label"] == 1 for r in records),
                   expected=DATASETS[name]["expected_eval"],
                   protocol=DATASETS[name]["protocol"])
        for name, records in records_by_dataset.items()
    }
    report["inventories"] = {
        name: {key: inventories[name][key] for key in inventories[name] if key != "groups"}
        for name in inventories
    }

    source = open_source_dataset(cfg)
    banks = {}
    bank_report = {}
    for seed in SEEDS:
        bank = load_bank(seed, source, digest)
        banks[seed] = bank
        alpha = bank.alpha
        bank_report[str(seed)] = dict(
            path=str(bank_path(seed)), sha256=checkpoint_sha256(bank_path(seed)),
            classes=len(bank.classes), fake_classes=len(bank.classes) - 1,
            alpha_sum=float(alpha.sum()), seed=bank.metadata["seed"],
        )
        write_bank_sample_list(bank, seed, OUTPUT / "protocols" / "source_banks" / f"A_clean_seed{seed}_sample_ids.csv")
        write_json(OUTPUT / "protocols" / "source_banks" / f"A_clean_seed{seed}_info.json", dict(
            path=str(bank_path(seed)), sha256=checkpoint_sha256(bank_path(seed)), seed=seed,
            classes=bank.classes, layer_weights=alpha.tolist(),
            checkpoint_sha256=digest, real_quotas=bank.metadata["real_quotas"],
            samples_per_class=bank.metadata["samples_per_class"],
        ))
    report["banks"] = bank_report

    model, _, _ = load_model(cfg)
    smoke = {}
    throughputs = []
    bank = banks[17]
    alpha = validate_bank(bank, digest)
    for name in DATASET_ORDER:
        records = records_by_dataset[name]
        protocol = protocols[name]
        query_ids = query_ids_for_seed(protocol, 17)
        by_id = {row["uttid"]: row for row in records}
        real_ids = [uid for uid in query_ids if by_id[uid]["label"] == 0][:16]
        fake_ids = [uid for uid in query_ids if by_id[uid]["label"] == 1][:16]
        sample_ids = real_ids + fake_ids
        if name == "ASVspoof2021_LA" and failing.stem in by_id and failing.stem not in sample_ids:
            sample_ids = [failing.stem] + sample_ids[:-1]
        seed_all(17)
        scores, elapsed, planned = score_query_ids(
            model, protocol["dataset"], sample_ids, bank, alpha, cfg, 17)
        real_scores = [scores[uid][0] for uid in sample_ids if by_id[uid]["label"] == 0]
        fake_scores = [scores[uid][0] for uid in sample_ids if by_id[uid]["label"] == 1]
        if not real_scores or not fake_scores:
            raise SystemExit(f"{name} smoke sample does not contain both labels")
        mean_real = float(np.mean(real_scores))
        mean_fake = float(np.mean(fake_scores))
        labels = [by_id[uid]["label"] for uid in sample_ids]
        values = np.asarray([scores[uid][0] for uid in sample_ids], dtype=np.float64)
        metrics = metrics_from_scores(labels, values)
        if metrics["eer"] > 0.5:
            raise SystemExit(f"{name} smoke EER {metrics['eer']:.4f} suggests reversed score/label direction")
        throughput = planned / max(elapsed, 1e-9)
        throughputs.append(throughput)
        smoke[name] = dict(
            n=planned, elapsed_seconds=elapsed, throughput=throughput,
            mean_real_score=mean_real, mean_fake_score=mean_fake,
            fake_minus_real=mean_fake - mean_real, eer=metrics["eer"],
            finite=True, gpu=gpu_snapshot(),
        )
        log(f"SMOKE {name} n={planned} eer={metrics['eer']*100:.2f}% "
            f"mean_real={mean_real:.4f} mean_fake={mean_fake:.4f} rate={throughput:.2f}/s")
        if mean_fake <= mean_real:
            log(f"WARNING {name} smoke Fake mean score is not higher than Real; direction will be rechecked on full Query")

    assumed = 180.0
    encodes = 0
    for name in DATASET_ORDER:
        for seed in SEEDS:
            encodes += len(query_ids_for_seed(protocols[name], seed))
    report["smoke"] = smoke
    report["estimate"] = dict(
        encodes=encodes,
        smoke_median_throughput=float(np.median(throughputs)),
        assumed_throughput=assumed,
        hours=encodes / assumed / 3600.0,
        historical_10shot_hours=5.43,
        note="Smoke batches are too small for throughput. Full-run estimate uses the historical ~180 audio/s from the official 10-shot cross-dataset evaluation.",
    )
    report["disk_free_gib_after"] = disk_free_gib()
    report["status"] = "passed"
    report["finished_at"] = now()
    write_json(OUTPUT / "logs" / "preflight.json", report)
    log(f"PREFLIGHT passed throughput={assumed:.2f}/s estimate_hours={report['estimate']['hours']:.2f} "
        f"disk_free_gib={report['disk_free_gib_after']:.2f}")
    del model
    torch.cuda.empty_cache()
    return report, records_by_dataset, protocols, inventories, banks


def run_evaluation(cfg, records_by_dataset, protocols, banks):
    model, digest, payload = load_model(cfg)
    write_json(OUTPUT / "logs" / "run_identity.json", dict(
        started_at=now(), checkpoint=str(CHECKPOINT), checkpoint_sha256=digest,
        method_version=payload.get("method_version"), step=payload.get("step"),
        seeds=list(SEEDS), git=git_identity(), config_overrides=OVERRIDES,
        score="max_fake_cosine - real_cosine, reliability-weighted",
        modes=["0shot"],
        dataset_order=list(DATASET_ORDER),
        banks={str(seed): dict(path=str(bank_path(seed)), sha256=checkpoint_sha256(bank_path(seed)))
               for seed in SEEDS},
        query_protocol="reuse official 10-shot Query lists; Support excluded only for evaluation alignment",
        crop_seed="same as the corresponding 10-shot seed",
        no_target_support_adaptation=True,
        no_cross_seed_feature_share=True,
        streaming_scores_without_saving_layer_features=True,
    ))
    alphas = {seed: validate_bank(banks[seed], digest) for seed in SEEDS}
    started = time.perf_counter()
    for name in DATASET_ORDER:
        dataset_log = OUTPUT / "logs" / f"{name}.log"
        log(f"START dataset={name}")
        protocol = protocols[name]
        records = records_by_dataset[name]
        for seed in SEEDS:
            destination = seed_dir(name, seed)
            if seed_complete(name, seed):
                log(f"SKIP completed {name} seed={seed}")
                continue
            if destination.exists():
                shutil.rmtree(destination)
            if disk_free_gib() < 8:
                raise SystemExit(f"Disk free space is below 8 GiB before {name} seed {seed}")
            log(f"RUN {name} seed={seed}")
            score_seed(model, records, protocol, banks[seed], alphas[seed], cfg, seed, destination)
            with dataset_log.open("a", encoding="utf-8") as handle:
                handle.write(f"{now()} completed seed={seed}\n")
            torch.cuda.empty_cache()
        log(f"DONE dataset={name}")
        if name == "In-the-Wild":
            write_interim_itw_report()
            log("INTERIM_ITW_READY")
    del model
    torch.cuda.empty_cache()
    return time.perf_counter() - started


def collect_results(datasets=None):
    summary = {}
    names = DATASET_ORDER if datasets is None else datasets
    for name in names:
        spec = DATASETS[name]
        rows = []
        per_attack = {}
        for seed in SEEDS:
            metrics = json.loads((seed_dir(name, seed) / "metrics.json").read_text(encoding="utf-8"))
            rows.append(dict(seed=seed, eer=metrics["eer"], eer_percent=metrics["eer_percent"],
                             auc=metrics["auc"], acc=metrics["acc"], metric=metrics["metric"]))
            if spec["protocol"] == "attack_aware":
                for attack in metrics["per_attack"]:
                    per_attack.setdefault(attack["attack"], []).append(
                        dict(seed=seed, eer=attack["eer"], eer_percent=attack["eer_percent"],
                             n_real=attack["n_real"], n_fake=attack["n_fake"]))
        stats = mean_std([{"eer": row["eer"], "auc": row["auc"], "ap": row["auc"], "acc": row["acc"]}
                          for row in rows])
        block = dict(metric=rows[0]["metric"], seeds=rows,
                     mean=stats["eer"]["mean"], std=stats["eer"]["std"])
        if per_attack:
            attack_summary = []
            for attack, values in per_attack.items():
                attack_stats = mean_std([{"eer": row["eer"], "auc": row["eer"], "ap": row["eer"], "acc": row["eer"]}
                                         for row in values])
                attack_summary.append(dict(
                    attack=attack, seeds=values,
                    mean=attack_stats["eer"]["mean"], std=attack_stats["eer"]["std"],
                    n_real=values[0]["n_real"], n_fake=values[0]["n_fake"],
                ))
            block["per_attack"] = attack_summary
        summary[name] = block
    return summary


def load_ten_shot_summary():
    summary = {}
    for name in DATASET_ORDER:
        rows = []
        per_attack = {}
        for seed in SEEDS:
            metrics = json.loads((TEN_SHOT / name / f"seed_{seed}" / "metrics.json").read_text(encoding="utf-8"))
            rows.append(dict(seed=seed, eer=metrics["eer"], eer_percent=metrics["eer_percent"]))
            if DATASETS[name]["protocol"] == "attack_aware":
                for attack in metrics["per_attack"]:
                    per_attack.setdefault(attack["attack"], []).append(attack["eer"])
        mean = float(np.mean([row["eer"] for row in rows]))
        std = float(np.std([row["eer"] for row in rows], ddof=0))
        block = dict(seeds=rows, mean=mean, std=std)
        if per_attack:
            block["per_attack"] = {
                attack: dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=0)))
                for attack, values in per_attack.items()
            }
        summary[name] = block
    return summary


def mean_std_text(mean, std):
    return f"{mean * 100:.2f} ± {std * 100:.2f}"


def elapsed_hours_from_completes(names):
    total = 0.0
    for name in names:
        for seed in SEEDS:
            path = seed_dir(name, seed) / "complete.json"
            if path.is_file():
                total += json.loads(path.read_text(encoding="utf-8"))["elapsed_seconds"]
    return total / 3600.0


def write_interim_itw_report():
    if not dataset_complete("In-the-Wild"):
        raise SystemExit("Cannot write In-the-Wild interim report before all five seeds complete")
    summary = collect_results(["In-the-Wild"])["In-the-Wild"]
    ten = load_ten_shot_summary()["In-the-Wild"]
    delta = (ten["mean"] - summary["mean"]) * 100.0
    hours = elapsed_hours_from_completes(["In-the-Wild"])
    remaining_encodes = 0
    la_manifest = json.loads((TEN_SHOT / "protocols/ASVspoof2021_LA/episode_manifest.json").read_text())
    df_manifest = json.loads((TEN_SHOT / "protocols/ASVspoof2021_DF/episode_manifest.json").read_text())
    la_query = len(la_manifest["queries"]["real"]) + sum(
        len(la_manifest["queries"][name]) for name in la_manifest["classes"] if name != "real")
    df_query = len(df_manifest["queries"]["real"]) + sum(
        len(df_manifest["queries"][name]) for name in df_manifest["classes"] if name != "real")
    remaining_encodes = 5 * (la_query + df_query)
    rates = []
    for seed in SEEDS:
        complete = json.loads((seed_dir("In-the-Wild", seed) / "complete.json").read_text())
        rates.append(complete["throughput"])
    rate = float(np.mean(rates))
    remain_hours = remaining_encodes / max(rate, 1.0) / 3600.0
    comparison_note = (
        "本机未找到此前八个对比方法在这三个外部数据集上的正式数值表，"
        "因此中途汇报不能填入那些对照数字。后续完整报告会继续如实记录这一缺失，不会编造对比结果。"
    )
    direction = "下降" if delta < 0 else ("上升" if delta > 0 else "不变")
    lines = [
        "# FS-LPRF In-the-Wild 0-shot 阶段性结果",
        "",
        "In-the-Wild 五个随机种子的 0-shot 正式测试已经完成。后续 LA 与 DF 测试按原方案继续，不因本阶段数字调整协议或参数。",
        "",
        "## 五个随机种子的 0-shot Pooled EER（%）",
        "",
        "| Seed 17 | Seed 42 | Seed 71 | Seed 100 | Seed 123 | Mean | Std |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = {row["seed"]: row["eer_percent"] for row in summary["seeds"]}
    lines.append(
        f"| {rows[17]:.2f} | {rows[42]:.2f} | {rows[71]:.2f} | {rows[100]:.2f} | "
        f"{rows[123]:.2f} | {summary['mean'] * 100:.2f} | {summary['std'] * 100:.2f} |"
    )
    lines += [
        "",
        "## 与 10-shot 对照",
        "",
        f"- 0-shot：{mean_std_text(summary['mean'], summary['std'])}%",
        f"- 10-shot：{mean_std_text(ten['mean'], ten['std'])}%（任务给定对照为 4.23 ± 0.58%）",
        f"- EER 变化（10-shot − 0-shot）：{delta:+.2f} 个百分点。负值表示少样本适应带来改善，正值表示性能下降。",
        f"- 就 In-the-Wild 而言，少样本适应后主指标相对 0-shot {direction}。",
        "",
        "## 与八个对比方法",
        "",
        comparison_note,
        "",
        "## 时间",
        "",
        f"- In-the-Wild 五个种子评分合计约 {hours:.2f} 小时。",
        f"- 按当前平均吞吐量 {rate:.1f} 条/秒估计，剩余 LA 与 DF 约 {remain_hours:.2f} 小时。",
        "",
        "以上只陈述实测数字。即使 0-shot 更好，也不能据此认定原型混合是唯一原因。",
        "",
    ]
    path = OUTPUT / "reports" / INTERIM_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    shutil.copy2(path, OUTPUT / INTERIM_NAME)
    write_json(OUTPUT / "reports" / "interim_itw.json", dict(
        zeroshot=summary, tenshot=ten, delta_pp=delta, elapsed_hours=hours,
        remaining_hours_estimate=remain_hours, comparison_baselines_found=False,
        finished_at=now(),
    ))
    return path


def error_analysis(name):
    """Compare 0-shot and 10-shot Query scores on the shared evaluation IDs."""
    rows = []
    for seed in SEEDS:
        zero = np.load(seed_dir(name, seed) / "scores.npz", allow_pickle=True)
        ten = np.load(TEN_SHOT / name / f"seed_{seed}" / "scores.npz", allow_pickle=True)
        if DATASETS[name]["protocol"] == "global":
            zero_ids = [str(uid) for uid in zero["uttid"].tolist()]
            ten_ids = [str(uid) for uid in ten["uttid"].tolist()]
            if zero_ids != ten_ids:
                raise ValueError(f"{name} seed {seed} 0-shot/10-shot Query IDs differ")
            labels = zero["label"].astype(np.int64)
            z = zero["score"].astype(np.float64)
            t = ten["score"].astype(np.float64)
            z_pred = (z >= 0).astype(np.int64)
            t_pred = (t >= 0).astype(np.int64)
            rows.append(dict(
                seed=seed,
                n=int(labels.size),
                zeroshot_acc=float((z_pred == labels).mean()),
                tenshot_acc=float((t_pred == labels).mean()),
                zeroshot_only_correct=int(((z_pred == labels) & (t_pred != labels)).sum()),
                tenshot_only_correct=int(((t_pred == labels) & (z_pred != labels)).sum()),
                both_wrong=int(((z_pred != labels) & (t_pred != labels)).sum()),
            ))
        else:
            rows.append(dict(seed=seed, note="LA/DF 10-shot Real scores are attack-specific; compare per-attack EER instead."))
    return rows


def generate_report(summary, records_by_dataset, inventories):
    ten = load_ten_shot_summary()
    lines = [
        "# FS-LPRF 跨数据集 0-shot 泛化实验结果",
        "",
        "## 1. 实验设置",
        "",
        "本实验评估正式主方法 FS-LPRF Codec Offline v1 在未见目标数据集上的 0-shot 跨数据集泛化能力，并与已经完成的 10-shot 结果对照。测试不重新训练，不调整模型参数，不使用任何目标域 Support 样本或标签构建原型、计算权重或进行适应。",
        "",
        "- 方法：FS-LPRF Codec Offline v1，手工可靠性层权重，`method_version=2.4`。",
        f"- Checkpoint：`{CHECKPOINT}`，SHA256 `{EXPECTED_SHA}`，Step 4000。",
        "- 源域原型：沿用正式 A Clean 方案，五个种子 17、42、71、100、123 各自独立构建 33 类原型库；32 个 Fake 生成器原型保持独立，不合并。",
        "- 评分：每条 Query 只提取一次 25 层特征；各层用 32 个 Fake 原型的最大余弦相似度减去 Real 相似度，再按该原型库的可靠性权重求和。分数达到 0 判为 Fake。",
        "- 随机种子控制源域原型抽样，以及与对应 10-shot 实验一致的目标音频裁剪。它们不是五次独立训练。",
        "- Query 清单复用正式 10-shot 协议。排除 Support 只为保持评价范围一致，这些样本不参与 0-shot 适应。",
        "- LA / DF 按攻击类别计算 EER 后再取 Macro EER；In-the-Wild 计算全局 Pooled EER。攻击类别与目标域标签只用于评价。",
        "- 目标音频裁剪种子与对应 10-shot 种子相同。裁剪随机数由 `split/mode/seed/uttid` 决定，与是否同时编码 Support 无关，因此 Query 裁剪与正式 10-shot 一致。不同种子不共享特征。",
        "- ASVspoof 2021 中 soundfile 无法解码的 FLAC 使用 torchaudio 或 FFmpeg 读取后，继续执行原有重采样、静音裁剪和 RMS 归一化。",
        "",
        "## 2. 测试数据集与实际样本数量",
        "",
        "| 数据集 | 测试范围 | Real | Fake | 合计 | 0-shot 评价 Query | 主指标 |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    query_desc = {
        "ASVspoof2021_LA": "排除五个种子 Support 并集后的公共 Query",
        "ASVspoof2021_DF": "排除五个种子 Support 并集后的公共 Query",
        "In-the-Wild": "对应当前种子的 10-shot 剩余 Query",
    }
    ranges = {
        "ASVspoof2021_LA": "官方 eval 子集",
        "ASVspoof2021_DF": "官方 eval 子集",
        "In-the-Wild": "全集",
    }
    metrics_name = {
        "ASVspoof2021_LA": "Macro EER",
        "ASVspoof2021_DF": "Macro EER",
        "In-the-Wild": "Pooled EER",
    }
    for name in DATASET_ORDER:
        records = records_by_dataset[name]
        n_real = sum(row["label"] == 0 for row in records)
        n_fake = sum(row["label"] == 1 for row in records)
        lines.append(
            f"| {name} | {ranges[name]} | {n_real} | {n_fake} | {len(records)} | "
            f"{query_desc[name]} | {metrics_name[name]} |"
        )
    lines += [
        "",
        f"LA 可识别攻击类别 {inventories['ASVspoof2021_LA']['n_identifiable_attacks']} 个。",
        f"DF 可识别攻击类别 {inventories['ASVspoof2021_DF']['n_identifiable_attacks']} 个。",
        "",
        "## 3. 五个随机种子的 0-shot 主指标（%）",
        "",
        "| Dataset | Metric | Seed 17 | Seed 42 | Seed 71 | Seed 100 | Seed 123 | Mean | Std |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in DATASET_ORDER:
        rows = {row["seed"]: row["eer_percent"] for row in summary[name]["seeds"]}
        lines.append(
            f"| {name} | {metrics_name[name]} | {rows[17]:.2f} | {rows[42]:.2f} | {rows[71]:.2f} | "
            f"{rows[100]:.2f} | {rows[123]:.2f} | {summary[name]['mean'] * 100:.2f} | {summary[name]['std'] * 100:.2f} |"
        )
    lines += [
        "",
        "## 4. 0-shot 与 10-shot 对照",
        "",
        "EER 变化定义为 10-shot EER 减去 0-shot EER。负值表示少样本适应带来改善，正值表示性能下降。",
        "",
        "| 数据集 | 0-shot EER | 10-shot EER | EER 变化 |",
        "|---|---:|---:|---:|",
    ]
    for name in ("ASVspoof2021_LA", "ASVspoof2021_DF", "In-the-Wild"):
        delta = (ten[name]["mean"] - summary[name]["mean"]) * 100.0
        display = {"ASVspoof2021_LA": "ASVspoof2021 LA",
                   "ASVspoof2021_DF": "ASVspoof2021 DF",
                   "In-the-Wild": "In-the-Wild"}[name]
        published = TEN_SHOT_PUBLISHED[name]
        lines.append(
            f"| {display} | {mean_std_text(summary[name]['mean'], summary[name]['std'])}% | "
            f"{mean_std_text(published['mean'], published['std'])}% | {delta:+.2f} |"
        )
    lines += [
        "",
        "10-shot 列使用任务给定的正式汇总；本次同时从原始 10-shot 指标文件复核了均值与标准差。",
        "",
        "## 5. LA 与 DF 攻击类别变化",
        "",
    ]
    for name in ("ASVspoof2021_LA", "ASVspoof2021_DF"):
        improved = worsened = tied = 0
        lines += [
            f"### {name}",
            "",
            "| Attack | 0-shot Mean | 10-shot Mean | 变化（10-shot − 0-shot） |",
            "|---|---:|---:|---:|",
        ]
        for attack in summary[name]["per_attack"]:
            zero_mean = attack["mean"]
            ten_mean = ten[name]["per_attack"][attack["attack"]]["mean"]
            delta = (ten_mean - zero_mean) * 100.0
            if delta < -1e-12:
                improved += 1
            elif delta > 1e-12:
                worsened += 1
            else:
                tied += 1
            lines.append(
                f"| {attack['attack']} | {zero_mean * 100:.2f} | {ten_mean * 100:.2f} | {delta:+.2f} |"
            )
        lines += [
            "",
            f"{name}：少样本适应后 EER 下降（改善）的类别 {improved} 个，上升（变差）的类别 {worsened} 个，持平 {tied} 个。",
            "",
        ]
    itw_delta = (ten["In-the-Wild"]["mean"] - summary["In-the-Wild"]["mean"]) * 100.0
    lines += [
        "## 6. In-the-Wild",
        "",
        f"- 0-shot Pooled EER：{mean_std_text(summary['In-the-Wild']['mean'], summary['In-the-Wild']['std'])}%。",
        f"- 10-shot Pooled EER：{mean_std_text(ten['In-the-Wild']['mean'], ten['In-the-Wild']['std'])}%。",
        f"- EER 变化：{itw_delta:+.2f} 个百分点。",
    ]
    if itw_delta > 0:
        lines.append("- 实测结果显示，In-the-Wild 上 10-shot 主指标高于 0-shot，少样本适应伴随性能下降。")
    elif itw_delta < 0:
        lines.append("- 实测结果显示，In-the-Wild 上 10-shot 主指标低于 0-shot，少样本适应伴随性能改善。")
    else:
        lines.append("- 实测结果显示，In-the-Wild 上 0-shot 与 10-shot 主指标相同。")
    lines += [
        "- 该数据集没有生成器类别标签。若 10-shot 更差，混合 Fake Support 可能削弱目标域原型代表性，但这只是待验证假设，不是本次实验直接证明的唯一原因。",
        "",
        "## 7. 与八个对比方法",
        "",
        "本机未找到此前八个对比方法在 ASVspoof2021 LA、ASVspoof2021 DF 和 In-the-Wild 上的正式数值。下表只列入本次 FS-LPRF 实测结果，不编造对照方法数字。",
        "",
        "| Method | ASVspoof2021 LA | ASVspoof2021 DF | In-the-Wild |",
        "|---|---|---|---|",
        "| FS-LPRF (0-shot) | "
        + " | ".join(mean_std_text(summary[name]["mean"], summary[name]["std"]) for name in
                     ("ASVspoof2021_LA", "ASVspoof2021_DF", "In-the-Wild"))
        + " |",
        "| FS-LPRF (10-shot) | "
        + " | ".join(mean_std_text(ten[name]["mean"], ten[name]["std"]) for name in
                     ("ASVspoof2021_LA", "ASVspoof2021_DF", "In-the-Wild"))
        + " |",
        "",
        "## 8. 错误样本对照",
        "",
    ]
    itw_errors = error_analysis("In-the-Wild")
    lines += [
        "| Seed | N | 0-shot ACC | 10-shot ACC | 仅 0-shot 正确 | 仅 10-shot 正确 | 两者都错 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in itw_errors:
        lines.append(
            f"| {row['seed']} | {row['n']} | {row['zeroshot_acc']*100:.2f} | {row['tenshot_acc']*100:.2f} | "
            f"{row['zeroshot_only_correct']} | {row['tenshot_only_correct']} | {row['both_wrong']} |"
        )
    lines += [
        "",
        "LA / DF 的 10-shot Real 分数随攻击任务变化，因此攻击类别层面的对照以第 5 节 EER 变化为准。",
        "",
        "## 9. 主要发现",
        "",
    ]
    for name in DATASET_ORDER:
        delta = (ten[name]["mean"] - summary[name]["mean"]) * 100.0
        lines.append(
            f"- {name}：0-shot {summary[name]['mean']*100:.2f}% ，10-shot {ten[name]['mean']*100:.2f}% ，"
            f"变化 {delta:+.2f} 个百分点。"
        )
    lines += [
        "- 五个种子的 0-shot 差异来自源域原型抽样和对应目标音频裁剪，不是重新训练带来的方差。",
        "- 以上结论只依据本次实测数字。即使 0-shot 优于 10-shot，也不能直接认定原型混合是唯一原因。",
        "",
    ]
    report_path = OUTPUT / "reports" / REPORT_NAME
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    shutil.copy2(report_path, OUTPUT / REPORT_NAME)
    write_json(OUTPUT / "reports" / "summary.json", dict(zeroshot=summary, tenshot=ten))
    return report_path


def package_results():
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    staging = PACKAGE_DIR / "FS_LPRF_ZeroShot_Cross_Dataset_Generalization_Core"
    archive = PACKAGE_DIR / PACKAGE_NAME
    if archive.exists():
        raise SystemExit(f"Refusing to overwrite existing package: {archive}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    shutil.copy2(OUTPUT / "reports" / REPORT_NAME, staging / REPORT_NAME)
    if (OUTPUT / "reports" / INTERIM_NAME).is_file():
        shutil.copy2(OUTPUT / "reports" / INTERIM_NAME, staging / INTERIM_NAME)
    config_dir = staging / "config"
    config_dir.mkdir()
    shutil.copy2(OUTPUT / "logs" / "run_identity.json", config_dir / "run_identity.json")
    shutil.copy2(OUTPUT / "logs" / "preflight.json", config_dir / "preflight.json")
    shutil.copy2(OUTPUT / "protocols" / "crop_consistency.json", config_dir / "crop_consistency.json")
    shutil.copy2(OUTPUT / "reports" / "summary.json", staging / "summary.json")
    banks_dst = staging / "protocols" / "source_banks"
    banks_dst.mkdir(parents=True)
    for seed in SEEDS:
        shutil.copy2(OUTPUT / "protocols" / "source_banks" / f"A_clean_seed{seed}_info.json",
                     banks_dst / f"A_clean_seed{seed}_info.json")
        shutil.copy2(OUTPUT / "protocols" / "source_banks" / f"A_clean_seed{seed}_sample_ids.csv",
                     banks_dst / f"A_clean_seed{seed}_sample_ids.csv")
    for name in DATASET_ORDER:
        proto_src = OUTPUT / "protocols" / name
        proto_dst = staging / "protocols" / name
        proto_dst.mkdir(parents=True)
        for filename in ("eval_labels.csv", "supports.json", "query_rule.json"):
            shutil.copy2(proto_src / filename, proto_dst / filename)
        if DATASETS[name]["protocol"] == "attack_aware":
            shutil.copy2(proto_src / "episode_manifest.json", proto_dst / "episode_manifest.json")
            shutil.copy2(proto_src / "attack_inventory.json", proto_dst / "attack_inventory.json")
        for seed in SEEDS:
            src = seed_dir(name, seed)
            dst = staging / "results" / name / f"seed_{seed}"
            dst.mkdir(parents=True)
            for filename in ("metrics.json", "scores.npz", "protocol.json"):
                shutil.copy2(src / filename, dst / filename)
    tar_path = PACKAGE_DIR / "FS_LPRF_ZeroShot_Cross_Dataset_Generalization_Core.tar"
    if tar_path.exists():
        tar_path.unlink()
    with tarfile.open(tar_path, "w") as tar:
        tar.add(staging, arcname=staging.name)
    subprocess.check_call(["zstd", "-f", "-q", "-T0", "-o", str(archive), str(tar_path)])
    tar_path.unlink()
    subprocess.check_call(["zstd", "-t", str(archive)])
    listing = subprocess.check_output(["tar", "--zstd", "-tf", str(archive)], text=True)
    required = [REPORT_NAME, "summary.json", "config/run_identity.json"]
    for name in DATASET_ORDER:
        required += [f"protocols/{name}/eval_labels.csv", f"protocols/{name}/supports.json"]
        if DATASETS[name]["protocol"] == "attack_aware":
            required.append(f"protocols/{name}/episode_manifest.json")
        for seed in SEEDS:
            required.append(f"results/{name}/seed_{seed}/metrics.json")
            required.append(f"results/{name}/seed_{seed}/scores.npz")
    missing = [item for item in required if not any(line.endswith(item) for line in listing.splitlines())]
    if missing:
        raise SystemExit(f"Package is missing files: {missing}")
    info = dict(path=str(archive), bytes=archive.stat().st_size,
                mib=archive.stat().st_size / (1024 ** 2),
                disk_free_gib=disk_free_gib(), verified_at=now(),
                members=len(listing.splitlines()))
    write_json(PACKAGE_DIR / "PACKAGE_VERIFICATION.json", info)
    shutil.rmtree(staging)
    return info


def verify_complete():
    missing = []
    for name in DATASET_ORDER:
        for seed in SEEDS:
            if not seed_complete(name, seed):
                missing.append(f"{name}/seed_{seed}")
    if missing:
        raise SystemExit(f"Incomplete experiments: {missing}")
    summary = collect_results()
    report = (OUTPUT / "reports" / REPORT_NAME).read_text(encoding="utf-8")
    for name in DATASET_ORDER:
        text = f"{summary[name]['mean'] * 100:.2f}"
        if text not in report:
            raise SystemExit(f"Report does not contain recomputed mean for {name}: {text}")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--package-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not TEN_SHOT.is_dir():
        raise SystemExit("Completed 10-shot cross-dataset experiment directory is missing")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "reports").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "protocols").mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    try:
        if args.package_only:
            records = {name: load_records(name) for name in DATASET_ORDER}
            inventories = {
                name: json.loads((OUTPUT / "protocols" / name / "attack_inventory.json").read_text(encoding="utf-8"))
                if DATASETS[name]["protocol"] == "attack_aware"
                else dict(dataset=name, protocol="global")
                for name in DATASET_ORDER
            }
            summary = collect_results()
            generate_report(summary, records, inventories)
            verify_complete()
            info = package_results()
            log(f"PACKAGE {info}")
            return
        if args.skip_preflight:
            records_by_dataset, protocols, inventories = prepare_protocols()
            source = open_source_dataset(cfg)
            digest = checkpoint_sha256(CHECKPOINT)
            banks = {seed: load_bank(seed, source, digest) for seed in SEEDS}
        else:
            _, records_by_dataset, protocols, inventories, banks = run_preflight(cfg)
            if args.preflight_only:
                return
        run_evaluation(cfg, records_by_dataset, protocols, banks)
        summary = collect_results()
        generate_report(summary, records_by_dataset, inventories)
        verify_complete()
        info = package_results()
        write_json(OUTPUT / "logs" / "finished.json", dict(status="complete", finished_at=now(), package=info))
        log(f"ALL COMPLETE package={info['path']} size_mib={info['mib']:.2f} disk_free_gib={info['disk_free_gib']:.2f}")
    except Exception:
        write_json(OUTPUT / "logs" / "failed.json", dict(status="failed", finished_at=now(),
                                                         traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    sys.exit(main())
