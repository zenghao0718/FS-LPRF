"""ASVspoof5 attack-aware 10-shot for the official five-seed protocol.

Scoring stays in engine.evaluator.evaluate. This script only builds the
paper protocol (seeds 17, 42, 71, 100, 123), checks it against the completed
single-seed 42 run, and executes seeds that do not already have equivalent
scores. It does not train or change prototypes, reliability, or fusion.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import shutil
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import csv
import torch

from data.evaluation_manifest import DEV_SEEDS
from data.external_dataset import ExternalDataset
from engine.checkpoint import checkpoint_sha256, load_checkpoint
from engine.evaluator import build_support_tasks, evaluate, feature_batches
from engine.external_protocol import labeled_protocol
from methods.inference import kshot_scores
from models.fs_lprf_model import FSLPRF
from scripts.evaluate_external import git_identity, prepare_inputs
from utils.config import load_config
from utils.seed import seed_all

ROOT = Path(__file__).resolve().parents[1]
TRAIN = Path("/root/autodl-tmp/fs_lprf_runs/experiments/codec_offline_v1")
CHECKPOINT = TRAIN / "checkpoints/step_4000.pt"
EXPECTED_CHECKPOINT_SHA = "c6bd89d2b793998944bb110b25a3e1fcb3352ff93780026a174332075936248b"
HISTORICAL = TRAIN / "evaluation/asvspoof5/seed42_full_v1"
OUTPUT = TRAIN / "evaluation/asvspoof5/five_seed_v1"
MANIFEST_TSV = Path("/root/autodl-tmp/datasets/ASVspoof5_extracted/ASVspoof5.eval.track_1.tsv")
MAPPING = ROOT / "configs/external/asvspoof5.yaml"
MISSING_SEEDS = [17, 71, 100, 123]
VERIFY_ATTACK = "A17"
VERIFY_PER_CLASS = 32


def overrides():
    return [
        f"runtime.output_dir={TRAIN}",
        "model.frontend_path=/root/autodl-tmp/datasets/pretrained/xlsr2_300m.pt",
        "train.audio_microbatch_size=32",
        "runtime.eval_num_workers=8",
        "data.codec_augment.offline_cache_root=/root/autodl-tmp/fs_lprf_runs/data_preparation/codec_cache_build_v1/cache",
    ]


def load_records(cfg):
    args = argparse.Namespace(
        mode="labeled", manifest=str(MANIFEST_TSV), mapping=str(MAPPING), query_mapping=None,
        label_map=None, group_by="attack_id", support_manifest=None, query_manifest=None,
        real_support_dir=None, fake_support_dir=None, query_dir=None)
    records, mapping, sources, _, _ = prepare_inputs(args)
    return records, mapping, sources, cfg


def build_five_seed_manifest(records):
    dataset = ExternalDataset(records, group_by="attack_id", identity=str(MANIFEST_TSV.resolve()))
    protocol_path = OUTPUT / "protocol" / "episode_manifest.json"
    OUTPUT.joinpath("protocol").mkdir(parents=True, exist_ok=True)
    manifest = labeled_protocol(dataset, protocol_path, list(DEV_SEEDS))
    return dataset, manifest, protocol_path


def audit_protocol(dataset, manifest):
    historical_path = HISTORICAL / "episode_manifest.json"
    historical = json.loads(historical_path.read_text(encoding="utf-8"))
    if historical.get("seeds") != [42] or historical.get("shot") != 10:
        raise SystemExit("Historical Seed 42 manifest is not the single-seed 10-shot protocol")
    if manifest["seeds"] != list(DEV_SEEDS) or manifest["shot"] != 10:
        raise SystemExit("Five-seed manifest was not created with the paper seeds")
    if manifest["classes"] != historical["classes"]:
        raise SystemExit("Class order differs between the historical and five-seed manifests")
    if manifest["dataset_fingerprint"] != historical["dataset_fingerprint"]:
        raise SystemExit("Dataset fingerprint differs; Support sampling is not comparable")
    support_same = manifest["supports"]["42"] == historical["supports"]["42"]
    query_delta = {}
    overlap = {}
    for name in manifest["classes"]:
        new_query = manifest["queries"][name]
        old_query = historical["queries"][name]
        new_set, old_set = set(new_query), set(old_query)
        union = set()
        for seed in DEV_SEEDS:
            union.update(manifest["supports"][str(seed)][name])
        if union & new_set:
            raise SystemExit(f"Support/Query overlap in five-seed protocol for {name}")
        if not new_set <= old_set:
            raise SystemExit(f"Five-seed Query is not a subset of the Seed 42 Query for {name}")
        query_delta[name] = dict(historical_query=len(old_set), five_seed_query=len(new_set),
                                 excluded_extra=len(old_set - new_set))
        overlap[name] = len(union)
    removed = sum(item["excluded_extra"] for item in query_delta.values())
    report = dict(
        status="protocol_ready",
        support_seed42_identical=support_same,
        dataset_fingerprint=manifest["dataset_fingerprint"],
        classes=manifest["classes"],
        support_union_sizes=overlap,
        query_delta=query_delta,
        historical_queries_removed_from_seed42=removed,
        feature_reuse="Cross-seed pooled features are not reused. view_tokens includes the evaluation seed, so the same utterance is cropped differently. Seed 42 scores can be filtered because its Support is identical and its historical Query contains the five-seed Query.",
        historical_manifest=str(historical_path),
        five_seed_manifest=str(OUTPUT / "protocol" / "episode_manifest.json"),
    )
    if not support_same:
        report["status"] = "stop_support_mismatch"
    (OUTPUT / "protocol" / "protocol_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "status", "support_seed42_identical", "historical_queries_removed_from_seed42", "support_union_sizes")},
        ensure_ascii=False), flush=True)
    if not support_same:
        raise SystemExit("Seed 42 Support differs from the five-seed protocol; refusing to mix results")
    return report


def load_model(cfg):
    digest = checkpoint_sha256(CHECKPOINT)
    if digest != EXPECTED_CHECKPOINT_SHA:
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


def historical_scores(keys):
    found = {}
    with (HISTORICAL / "external_predictions.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["uttid"], row["fake_class"])
            if key in keys:
                found[key] = float(row["score"])
                if len(found) == len(keys):
                    break
    missing = keys - set(found)
    if missing:
        raise SystemExit(f"Historical predictions missing {len(missing)} verification rows")
    return found


def verify_seed42(model, dataset, manifest, cfg):
    """Recompute a few Seed 42 scores with the current official path."""
    seed = 42
    seed_all(seed)
    from data.cache_pipeline import evaluation_view
    from data.loaders import ReusableAudioLoader
    view = evaluation_view(dataset, cfg, "full", seed)
    supports = manifest["supports"][str(seed)]
    with ReusableAudioLoader(view, cfg, training=False, seed=seed) as loader:
        from engine.evaluator import extract_support_features
        features = extract_support_features(model, view, supports, cfg, seed, loader=loader)
        tasks = build_support_tasks(model, features, dataset.fake_classes)
        real_ids = manifest["queries"]["real"][:VERIFY_PER_CLASS]
        fake_ids = manifest["queries"][VERIFY_ATTACK][:VERIFY_PER_CLASS]
        scored = {}
        for name, ids, label in (("real", real_ids, 0), (VERIFY_ATTACK, fake_ids, 1)):
            for batch_ids, batch in feature_batches(model, view, ids, cfg, seed, loader=loader):
                values = kshot_scores(batch, *tasks[VERIFY_ATTACK]).detach().cpu()
                for uid, score in zip(batch_ids, values.tolist()):
                    scored[(uid, VERIFY_ATTACK)] = float(score)
                if label == 0 and any(dataset.by_id[uid]["label"] != 0 for uid in batch_ids):
                    raise SystemExit("Verification Real batch has a non-Real label")
    expected = historical_scores(set(scored))
    diffs = [abs(scored[key] - expected[key]) for key in scored]
    worst = max(diffs) if diffs else None
    report = dict(status="pass" if worst is not None and worst <= 1e-5 else "fail",
                  compared=len(diffs), max_abs_diff=worst, attack=VERIFY_ATTACK, seed=seed,
                  checkpoint_sha256=EXPECTED_CHECKPOINT_SHA)
    (OUTPUT / "protocol" / "seed42_score_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if report["status"] != "pass":
        raise SystemExit("Seed 42 score verification failed; refusing to continue")
    return report


class _Capture:
    def __init__(self, seed, destination):
        self.seed = seed
        self.destination = destination
        self.box = {}
        self.original = None

    def __enter__(self):
        import engine.evaluator as evaluator
        self.original = evaluator.build_support_tasks
        box = self.box

        def wrapped(model, support_features, fake_classes):
            tasks = self.original(model, support_features, fake_classes)
            box["payload"] = dict(
                seed=self.seed,
                attacks={name: dict(prototypes=tasks[name][0].detach().float().cpu(),
                                    alpha=tasks[name][1].detach().float().cpu())
                         for name in fake_classes},
                support_features={name: value.detach().float().cpu() for name, value in support_features.items()})
            return tasks

        evaluator.build_support_tasks = wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        import engine.evaluator as evaluator
        evaluator.build_support_tasks = self.original
        if exc_type is None and "payload" in self.box:
            torch.save(self.box["payload"], self.destination)
        return False


def seed_manifest(full, seed):
    """One seed, but the Query already excludes every paper seed's Support."""
    return dict(full, seeds=[seed], supports={str(seed): full["supports"][str(seed)]})


def seed_complete(path):
    marker = path / "seed_status.json"
    if not marker.exists():
        return False
    status = json.loads(marker.read_text(encoding="utf-8"))
    return (status.get("status") == "complete" and status.get("checkpoint_sha256") == EXPECTED_CHECKPOINT_SHA
            and (path / "external_predictions.csv").is_file() and (path / "prototypes.pt").is_file())


def run_seed(model, dataset, full, cfg, seed, digest):
    destination = OUTPUT / f"seed_{seed}"
    if seed_complete(destination):
        print(json.dumps(dict(event="skip_complete_seed", seed=seed)), flush=True)
        return
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    started = time.perf_counter()
    manifest = seed_manifest(full, seed)
    print(json.dumps(dict(event="seed_start", seed=seed,
                          real_query=len(manifest["queries"]["real"]),
                          attacks=len(dataset.fake_classes)), ensure_ascii=False), flush=True)
    with _Capture(seed, destination / "prototypes.pt"):
        result = evaluate(model, dataset, manifest, cfg, destination, "external")
    elapsed = time.perf_counter() - started
    kept = {name: result[name] for name in ("eer", "auc", "ap", "acc")}
    status = dict(status="complete", seed=seed, checkpoint=str(CHECKPOINT), checkpoint_sha256=digest,
                  method_version="2.4", step=4000, shot=10, protocol="official_five_seed_query",
                  official_seeds=list(DEV_SEEDS), aggregation="held_for_five_seed_pool",
                  elapsed_seconds=elapsed, metrics=kept, code=git_identity(),
                  real_query_count=result["per_class"][0]["real_query_count"])
    (destination / "seed_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(event="seed_complete", seed=seed, eer=kept["eer"], elapsed_seconds=elapsed),
                     ensure_ascii=False), flush=True)


def export_seed42_prototypes(model, dataset, manifest, cfg, digest):
    """Encode only the 170 Seed 42 Support clips and store the official prototypes."""
    destination = OUTPUT / "seed_42"
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "prototypes.pt"
    if target.is_file():
        print(json.dumps(dict(event="seed42_prototypes_exist", path=str(target))), flush=True)
        return
    seed = 42
    seed_all(seed)
    from data.cache_pipeline import evaluation_view
    from data.loaders import ReusableAudioLoader
    from engine.evaluator import extract_support_features
    view = evaluation_view(dataset, cfg, "full", seed)
    started = time.perf_counter()
    import engine.evaluator as evaluator
    with ReusableAudioLoader(view, cfg, training=False, seed=seed) as loader:
        with _Capture(seed, target):
            features = extract_support_features(model, view, manifest["supports"]["42"], cfg, seed, loader=loader)
            evaluator.build_support_tasks(model, features, dataset.fake_classes)
    if not target.is_file():
        raise SystemExit("Seed 42 prototype export did not write prototypes.pt")
    print(json.dumps(dict(event="seed42_prototypes_saved", seconds=time.perf_counter() - started,
                          checkpoint_sha256=digest), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["protocol", "verify", "eval", "prototypes42", "all"], default="all")
    parser.add_argument("--config", default=str(TRAIN / "launch_config.yaml"))
    args = parser.parse_args()
    started = time.perf_counter()
    cfg = load_config(args.config, overrides())
    records, mapping, sources, cfg = load_records(cfg)
    dataset, manifest, protocol_path = build_five_seed_manifest(records)
    audit_protocol(dataset, manifest)
    if args.stage == "protocol":
        return
    if args.stage == "prototypes42":
        model, digest, payload = load_model(cfg)
        export_seed42_prototypes(model, dataset, manifest, cfg, digest)
        return
    model, digest, payload = load_model(cfg)
    if args.stage in ("verify", "all"):
        marker = OUTPUT / "protocol" / "seed42_score_verification.json"
        if not (args.stage == "all" and marker.exists() and json.loads(marker.read_text()).get("status") == "pass"):
            verify_seed42(model, dataset, manifest, cfg)
    if args.stage == "verify":
        return
    for seed in MISSING_SEEDS:
        run_seed(model, dataset, manifest, cfg, seed, digest)
    summary = dict(status="eval_complete", seeds=MISSING_SEEDS, elapsed_seconds=time.perf_counter() - started,
                   checkpoint_sha256=digest, checkpoint_step=payload.get("step"),
                   protocol=str(protocol_path), label_mapping=mapping, manifest_sha256=sources)
    (OUTPUT / "eval_status.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(status="eval_complete", elapsed_seconds=summary["elapsed_seconds"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
