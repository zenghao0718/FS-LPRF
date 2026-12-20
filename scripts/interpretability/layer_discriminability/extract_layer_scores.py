"""Extract one forward pass of handcrafted FS-LPRF layer scores.

The scoring path is the Codec Offline v1 / main-branch implementation:
25 independent attention-pooled layers, shared bottleneck, support prototypes,
and support reliability weights. Learnable layer weights are not loaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CHECKPOINT,
    CONFIG_DIR,
    LOG_DIR,
    N_LAYERS,
    ORIGINAL_EVAL,
    RAW_DIR,
    ROOT,
    SEED,
    WORKTREE,
    durable_memmap,
    sha256_file,
    write_json,
)

UID_DTYPE = np.dtype("S16")
F32 = np.dtype("<f4")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    print(f"{now_iso()} {message}", flush=True)


def use_handcrafted_code() -> None:
    worktree = str(WORKTREE)
    if worktree not in sys.path:
        sys.path.insert(0, worktree)
    else:
        sys.path.remove(worktree)
        sys.path.insert(0, worktree)


def verify_source_identity(expected: dict) -> dict:
    mismatches = []
    for relative, digest in expected.items():
        path = WORKTREE / relative
        actual = sha256_file(path) if path.is_file() else None
        if actual != digest:
            mismatches.append({"file": relative, "expected": digest, "actual": actual})
    if mismatches:
        raise RuntimeError(f"Handcrafted source does not match the 7.2613% run: {mismatches[:5]}")
    return {"files": len(expected), "worktree": str(WORKTREE), "matched": True}


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            metadata = json.loads(row["metadata"])
            records.append(dict(
                uttid=row["uttid"],
                audio_path=row["audio_path"],
                raw_label=row["raw_label"],
                label=int(row["label"]),
                attack_id=row["attack_id"],
                metadata=metadata,
            ))
    if not records:
        raise RuntimeError(f"No records in {path}")
    return records


def open_array(path: Path, shape: tuple, dtype, *, create: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    if create and not path.exists():
        array = np.memmap(path, mode="w+", dtype=dtype, shape=shape)
        array.flush()
        return array
    array = np.memmap(path, mode="r+", dtype=dtype, shape=shape)
    if array.shape != shape:
        raise RuntimeError(f"Unexpected array shape for {path}: {array.shape} != {shape}")
    return array


def encode_ids(ids: list[str]) -> np.ndarray:
    encoded = np.empty(len(ids), dtype=UID_DTYPE)
    for index, uid in enumerate(ids):
        raw = str(uid).encode("ascii")
        if not raw or len(raw) > UID_DTYPE.itemsize:
            raise RuntimeError(f"Unexpected utterance id {uid!r}")
        encoded[index] = raw
    return encoded


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def collect_environment() -> dict:
    import torch

    def run(command):
        try:
            return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"

    gpu = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    return {
        "collected_at": now_iso(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }


class ScoreStore:
    def __init__(self, attacks: list[str], counts: dict, *, create: bool):
        self.attacks = attacks
        self.real_total = counts["real"]
        self.fake_total = {name: counts[name] for name in attacks}
        self.real_uttids = open_array(RAW_DIR / "real_uttids.s16", (self.real_total,), UID_DTYPE, create=create)
        self.real_layers = {}
        self.real_fused = {}
        self.fake_uttids = {}
        self.fake_layers = {}
        self.fake_fused = {}
        for name in attacks:
            folder = RAW_DIR / name
            fake_count = self.fake_total[name]
            self.real_layers[name] = open_array(folder / "real_layers.f32", (self.real_total, N_LAYERS), F32, create=create)
            self.real_fused[name] = open_array(folder / "real_fused.f32", (self.real_total,), F32, create=create)
            self.fake_uttids[name] = open_array(folder / "fake_uttids.s16", (fake_count,), UID_DTYPE, create=create)
            self.fake_layers[name] = open_array(folder / "fake_layers.f32", (fake_count, N_LAYERS), F32, create=create)
            self.fake_fused[name] = open_array(folder / "fake_fused.f32", (fake_count,), F32, create=create)

    def write_real(self, start: int, ids: list[str], layer_map: dict, fused_map: dict) -> None:
        stop = start + len(ids)
        self.real_uttids[start:stop] = encode_ids(ids)
        durable_memmap(self.real_uttids)
        for name in self.attacks:
            self.real_layers[name][start:stop] = layer_map[name]
            self.real_fused[name][start:stop] = fused_map[name]
            durable_memmap(self.real_layers[name])
            durable_memmap(self.real_fused[name])

    def write_fake(self, name: str, start: int, ids: list[str], layers: np.ndarray, fused: np.ndarray) -> None:
        stop = start + len(ids)
        self.fake_uttids[name][start:stop] = encode_ids(ids)
        self.fake_layers[name][start:stop] = layers
        self.fake_fused[name][start:stop] = fused
        durable_memmap(self.fake_uttids[name])
        durable_memmap(self.fake_layers[name])
        durable_memmap(self.fake_fused[name])

    def sync(self, *, fake: str | None = None) -> None:
        durable_memmap(self.real_uttids, sync=True)
        names = self.attacks if fake is None else [fake]
        for name in names:
            for array in (self.real_layers[name], self.real_fused[name], self.fake_uttids[name],
                          self.fake_layers[name], self.fake_fused[name]):
                durable_memmap(array, sync=True)


def score_batch(features, prototypes, alpha):
    import torch
    from methods.prototypes import cosine_logits

    logits = cosine_logits(features, prototypes)
    layers = logits[:, :, 1] - logits[:, :, 0]
    fused = (layers * alpha).sum(dim=-1)
    if layers.shape[1:] != (N_LAYERS,) or fused.shape != (features.shape[0],):
        raise RuntimeError(f"Unexpected score shape layers={tuple(layers.shape)} fused={tuple(fused.shape)}")
    if not torch.isfinite(layers).all() or not torch.isfinite(fused).all():
        raise RuntimeError("Non-finite layer or fused scores")
    return (
        layers.detach().to(dtype=torch.float32).cpu().numpy(),
        fused.detach().to(dtype=torch.float32).cpu().numpy(),
    )


def load_support_features(model, dataset, manifest, cfg, loader):
    import torch
    from engine.evaluator import extract_support_features

    path = RAW_DIR / "support_bottleneck.npz"
    ids_path = RAW_DIR / "support_uttids.json"
    supports = manifest["supports"][str(SEED)]
    classes = ["real"] + list(dataset.fake_classes)
    expected_ids = {name: list(supports[name]) for name in classes}
    if path.is_file() and ids_path.is_file():
        saved_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if saved_ids != expected_ids:
            raise RuntimeError("Saved Support IDs do not match the original episode manifest")
        payload = np.load(path)
        features = {name: torch.from_numpy(np.array(payload[name], dtype=np.float32, copy=True)) for name in classes}
        log("reuse saved Support bottleneck features")
        return features
    features = extract_support_features(model, dataset, supports, cfg, SEED, loader=loader)
    arrays = {}
    for name in classes:
        array = features[name].detach().to(dtype=torch.float32).cpu().numpy()
        if array.shape != (10, N_LAYERS, 256):
            raise RuntimeError(f"Unexpected Support feature shape for {name}: {array.shape}")
        arrays[name] = array
    temporary = path.with_name(f".{path.stem}.partial.npz")
    np.savez(temporary, **arrays)
    os.replace(temporary, path)
    write_json(ids_path, expected_ids)
    log("saved Support bottleneck features")
    return {name: torch.from_numpy(arrays[name]) for name in classes}


def save_alpha(tasks) -> dict:
    folder = RAW_DIR / "alpha"
    folder.mkdir(parents=True, exist_ok=True)
    saved = {}
    for name, (_prototypes, alpha) in tasks.items():
        array = alpha.detach().float().cpu().numpy().astype(np.float32, copy=False)
        if array.shape != (N_LAYERS,) or not np.isfinite(array).all() or array.min() < 0:
            raise RuntimeError(f"Invalid alpha for {name}")
        if abs(float(array.sum()) - 1.0) > 1e-5:
            raise RuntimeError(f"Alpha for {name} does not sum to 1: {float(array.sum())}")
        path = folder / f"{name}.npy"
        if path.exists():
            previous = np.load(path)
            if not np.array_equal(previous, array):
                difference = float(np.max(np.abs(previous.astype(np.float64) - array.astype(np.float64))))
                raise RuntimeError(f"Recomputed alpha for {name} changed by {difference}")
        else:
            np.save(path, array)
        saved[name] = array
    return saved


def initial_progress(attacks: list[str], counts: dict) -> dict:
    return {
        "version": 1,
        "status": "running",
        "seed": SEED,
        "started_at": now_iso(),
        "real_total": counts["real"],
        "real_written": 0,
        "fake_total": {name: counts[name] for name in attacks},
        "fake_written": {name: 0 for name in attacks},
        "support_saved": False,
        "completed": False,
        "active_seconds": 0.0,
    }


def extract(check_only: bool) -> None:
    use_handcrafted_code()
    import torch
    from data.cache_pipeline import evaluation_view
    from data.evaluation_manifest import load_or_create_manifest
    from data.external_dataset import ExternalDataset
    from data.loaders import ReusableAudioLoader
    from engine.checkpoint import load_checkpoint
    from engine.evaluator import build_support_tasks, feature_batches
    from models.fs_lprf_model import FSLPRF
    from utils.seed import preserved_rng, seed_all

    ROOT.mkdir(parents=True, exist_ok=True)
    for folder in (CONFIG_DIR, LOG_DIR, RAW_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    external = json.loads((ORIGINAL_EVAL / "external_run.json").read_text(encoding="utf-8"))
    identity = verify_source_identity(external["code"]["source_sha256"])
    log(f"source identity matched files={identity['files']}")
    if "layer_logits" in (WORKTREE / "models" / "fs_lprf_model.py").read_text(encoding="utf-8"):
        raise RuntimeError("Worktree model contains learnable layer logits")

    records = load_records(ORIGINAL_EVAL / "inputs.csv")
    dataset_identity = external["dataset_identity"]
    dataset = ExternalDataset(records, group_by="attack_id", identity=dataset_identity)
    if dataset.do_augment or dataset.cache_mode != "none":
        raise RuntimeError("External evaluation must not augment audio or read a cache")
    manifest = load_or_create_manifest(dataset, ORIGINAL_EVAL / "episode_manifest.json", 10, [SEED])
    attacks = list(dataset.fake_classes)
    if attacks != [f"A{i}" for i in range(17, 33)] or manifest["seeds"] != [SEED]:
        raise RuntimeError(f"Unexpected attacks or seeds: {attacks} {manifest['seeds']}")
    counts = {name: len(manifest["queries"][name]) for name in manifest["classes"]}
    log("manifest validated " + " ".join(f"{name}={counts[name]}" for name in ["real", attacks[0], attacks[-1]]))

    spot = [records[0]["audio_path"], records[len(records) // 2]["audio_path"], records[-1]["audio_path"]]
    missing = [path for path in spot if not Path(path).is_file()]
    if missing:
        raise RuntimeError(f"Sample audio missing: {missing}")

    environment = collect_environment()
    write_json(CONFIG_DIR / "environment.json", environment)
    if environment["device_count"] < 1:
        raise RuntimeError("CUDA device is not available")
    protocol = {
        "experiment": "codec_offline_v1_layer_importance_v1",
        "method": "FS-LPRF handcrafted reliability weights",
        "method_excluded": "FS-LPRF-LW",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "expected_checkpoint_sha256": external["checkpoint_sha256"],
        "original_commit": external["code"]["commit"],
        "worktree": str(WORKTREE),
        "worktree_commit": subprocess.check_output(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], text=True).strip(),
        "feature_branch_untouched": subprocess.check_output(
            ["git", "-C", "/root/autodl-tmp/FS-LPRF", "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip(),
        "seed": SEED,
        "shot": 10,
        "protocol": "attack_aware_10shot",
        "score": "S_fake - S_real",
        "attacks": attacks,
        "query_counts": counts,
        "episode_manifest": str(ORIGINAL_EVAL / "episode_manifest.json"),
        "episode_manifest_sha256": sha256_file(ORIGINAL_EVAL / "episode_manifest.json"),
        "inputs_sha256": sha256_file(ORIGINAL_EVAL / "inputs.csv"),
        "original_macro_eer": external["summary"]["eer"],
        "dataset_identity": dataset_identity,
        "mapping": external["input_mappings"]["labeled"]["mapping_file"],
        "source_identity": identity,
        "environment": environment,
    }
    if protocol["checkpoint_sha256"] != protocol["expected_checkpoint_sha256"]:
        raise RuntimeError("Checkpoint SHA-256 does not match the 7.2613% run")
    if protocol["worktree_commit"] != external["code"]["commit"]:
        raise RuntimeError("Worktree commit does not match the original evaluation")
    write_json(CONFIG_DIR / "protocol.json", protocol)
    if check_only:
        cfg = external["config"]
        model = FSLPRF(cfg)
        payload = load_checkpoint(CHECKPOINT, model)
        if payload.get("step") != 4000 or payload.get("method_version") != "2.4":
            raise RuntimeError(f"Unexpected checkpoint identity: step={payload.get('step')} method={payload.get('method_version')}")
        if any("layer_logit" in key for key in model.state_dict()):
            raise RuntimeError("Loaded model exposes learnable layer logits")
        log(f"check ok checkpoint_step={payload.get('step')} method={payload.get('method_version')}")
        return

    progress_path = RAW_DIR / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else initial_progress(attacks, counts)
    if progress.get("completed") and (RAW_DIR / "READY.json").is_file():
        log("layer scores already complete")
        return
    pid_path = LOG_DIR / "extract.pid"
    if pid_path.exists() and pid_alive(int(pid_path.read_text().strip())):
        raise RuntimeError(f"Extraction already running with pid {pid_path.read_text().strip()}")
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    progress["status"] = "running"
    progress.pop("error", None)
    write_json(progress_path, progress)
    write_json(LOG_DIR / "run_status.json", {"status": "running", "stage": "extract", "updated_at": now_iso()})
    session_started = time.perf_counter()
    cfg = external["config"]
    try:
        model = FSLPRF(cfg)
        payload = load_checkpoint(CHECKPOINT, model)
        if payload.get("step") != 4000 or payload.get("method_version") != "2.4":
            raise RuntimeError("Refusing to score with an unexpected checkpoint")
        if any("layer_logit" in key for key in model.state_dict()):
            raise RuntimeError("Refusing to score with learnable layer weights")
        del payload
        model.requires_grad_(False)
        model.eval()
        log("checkpoint loaded")
        store = ScoreStore(attacks, counts, create=True)
        with preserved_rng():
            seed_all(SEED)
            view = evaluation_view(dataset, cfg, "full", SEED)
            with ReusableAudioLoader(view, cfg, training=False, seed=SEED) as loader:
                support = load_support_features(model, view, manifest, cfg, loader)
                tasks = build_support_tasks(model, support, attacks)
                alpha = save_alpha(tasks)
                progress["support_saved"] = True
                write_json(progress_path, progress)
                del support
                real_ids = list(manifest["queries"]["real"])
                written = int(progress["real_written"])
                if written > len(real_ids) or (written and bytes(store.real_uttids[written - 1]).rstrip(b"\x00").decode() != real_ids[written - 1]):
                    raise RuntimeError("Saved real-query progress does not align with the episode manifest")
                last_log = time.perf_counter()
                real_started = time.perf_counter()
                if written < len(real_ids):
                    for batch_ids, features in feature_batches(model, view, real_ids[written:], cfg, SEED, loader=loader):
                        batch_ids = [str(uid) for uid in batch_ids]
                        expected = real_ids[written:written + len(batch_ids)]
                        if batch_ids != expected or len(features) != len(batch_ids):
                            raise RuntimeError("Real Query batch order changed")
                        layer_map, fused_map = {}, {}
                        for name in attacks:
                            layer_map[name], fused_map[name] = score_batch(features, *tasks[name])
                        store.write_real(written, batch_ids, layer_map, fused_map)
                        written += len(batch_ids)
                        progress["real_written"] = written
                        write_json(progress_path, progress)
                        if time.perf_counter() - last_log >= 30 or written == len(real_ids):
                            log(f"PROGRESS stage=real_query audio={written}/{len(real_ids)} "
                                f"elapsed_seconds={time.perf_counter() - real_started:.1f}")
                            last_log = time.perf_counter()
                store.sync()
                log(f"real queries complete n={written}")
                for name in attacks:
                    fake_ids = list(manifest["queries"][name])
                    fake_written = int(progress["fake_written"][name])
                    if fake_written > len(fake_ids):
                        raise RuntimeError(f"Fake progress exceeds manifest for {name}")
                    if fake_written and bytes(store.fake_uttids[name][fake_written - 1]).rstrip(b"\x00").decode() != fake_ids[fake_written - 1]:
                        raise RuntimeError(f"Saved fake-query progress does not align for {name}")
                    fake_started = time.perf_counter()
                    if fake_written < len(fake_ids):
                        for batch_ids, features in feature_batches(model, view, fake_ids[fake_written:], cfg, SEED, loader=loader):
                            batch_ids = [str(uid) for uid in batch_ids]
                            expected = fake_ids[fake_written:fake_written + len(batch_ids)]
                            if batch_ids != expected or len(features) != len(batch_ids):
                                raise RuntimeError(f"Fake Query batch order changed for {name}")
                            layers, fused = score_batch(features, *tasks[name])
                            store.write_fake(name, fake_written, batch_ids, layers, fused)
                            fake_written += len(batch_ids)
                            progress["fake_written"][name] = fake_written
                            write_json(progress_path, progress)
                            if time.perf_counter() - last_log >= 30 or fake_written == len(fake_ids):
                                log(f"PROGRESS stage={name} audio={fake_written}/{len(fake_ids)} "
                                    f"elapsed_seconds={time.perf_counter() - fake_started:.1f}")
                                last_log = time.perf_counter()
                    store.sync(fake=name)
                    log(f"fake queries complete attack={name} n={fake_written}")
                # Alpha files are the exact vectors used for every score above.
                del alpha
        if progress["real_written"] != counts["real"] or any(progress["fake_written"][name] != counts[name] for name in attacks):
            raise RuntimeError(f"Incomplete progress: {progress}")
        progress["completed"] = True
        progress["status"] = "complete"
        progress["ended_at"] = now_iso()
        progress["active_seconds"] = float(progress.get("active_seconds", 0.0)) + (time.perf_counter() - session_started)
        write_json(progress_path, progress)
        write_json(RAW_DIR / "READY.json", {
            "status": "complete",
            "ended_at": progress["ended_at"],
            "started_at": progress["started_at"],
            "active_seconds": progress["active_seconds"],
            "seed": SEED,
            "attacks": attacks,
            "query_counts": counts,
            "score": "S_fake - S_real",
            "layers": N_LAYERS,
            "dtype": "float32",
            "l0": "XLS-R post_features",
            "l1_l24": "XLS-R transformer layers 1-24",
        })
        write_json(LOG_DIR / "run_status.json", {"status": "extract_complete", "updated_at": now_iso(),
                                                 "active_seconds": progress["active_seconds"]})
        log(f"extraction complete active_seconds={progress['active_seconds']:.1f}")
    except Exception:
        progress["status"] = "failed"
        progress["active_seconds"] = float(progress.get("active_seconds", 0.0)) + (time.perf_counter() - session_started)
        progress["error"] = traceback.format_exc()
        write_json(progress_path, progress)
        write_json(LOG_DIR / "run_status.json", {"status": "failed", "updated_at": now_iso(), "stage": "extract"})
        (LOG_DIR / "extract_failure.txt").write_text(progress["error"], encoding="utf-8")
        raise
    finally:
        if pid_path.exists() and pid_path.read_text().strip() == str(os.getpid()):
            pid_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Validate protocol and checkpoint, then exit")
    args = parser.parse_args()
    extract(args.check)


if __name__ == "__main__":
    main()
