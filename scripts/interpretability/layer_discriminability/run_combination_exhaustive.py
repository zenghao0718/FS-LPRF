"""Seed 42 exhaustive equal-weight EER with durable, restartable blocks."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import sqlite3
import sys
import time

import numpy as np
import torch

from combination_preflight import BatchEvaluator, FULL, load_attacks
from common import CONFIG_DIR, RESULT_DIR, ROOT, read_json, sha256_file

CACHE_ALGORITHM = "fp32-gemm-no-tf32/fp32-mean/fake-first-stable-argsort/original-fp64-det/v1"
CONFIG = CONFIG_DIR / "combination_exhaustive_seed42.json"
ARRAY = "macro_eer_by_mask.npy"
PAUSE = False


def stop_at_batch_boundary(_signum, _frame):
    global PAUSE
    PAUSE = True


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sync_file(path):
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, writer):
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    sync_dir(path.parent)


def save_json(path, data):
    atomic(path, lambda stream: stream.write(
        (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")))


def emit(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def cached_results(preflight, digest, full=FULL):
    summary = read_json(preflight / "summary.json")
    if (summary["status"] != "complete" or summary["input_sha256"] != digest or summary["seed"] != 42
            or summary["selected_batch_size"] != 32):
        raise ValueError("Preflight is incomplete or does not match these exact inputs")
    db_path = preflight / "mask_eer.sqlite3"
    with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as db:
        meta = dict(db.execute("SELECT key, value FROM metadata"))
        if meta != {"input_sha256": digest, "algorithm": CACHE_ALGORITHM, "seed": "42"}:
            raise ValueError("Incompatible cache algorithm or protocol")
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Invalid preflight cache")
        rows = db.execute("SELECT mask, macro_eer FROM scores ORDER BY mask").fetchall()
    ids = np.array([m for m, _ in rows], dtype=np.int32)
    values = np.array([v for _, v in rows], dtype=np.float64)
    if (len(ids) != summary["cached_unique_masks"] or np.any((ids < 1) | (ids > full))
            or np.any(np.diff(ids) <= 0) or not valid(values)):
        raise ValueError("Invalid preflight mask/EER rows")
    return ids, values, db_path


def valid(values):
    return bool(((values >= 0) & (values <= 1)).all())


class Store:
    """Write-ahead block journal; the progress pointer advances only after fsync."""

    def __init__(self, path, ids, values, full=FULL):
        self.path = path
        self.array_path = path / ARRAY
        self.checkpoint = path / "progress.json"
        self.pending = path / ".pending_block.npz"
        self.ids, self.values, self.full = ids, values, full
        if not self.array_path.exists():
            if self.checkpoint.exists() or self.pending.exists():
                raise ValueError("Missing data array for an existing checkpoint")
            blank = path / ".array_initializing.npy"
            array = np.lib.format.open_memmap(blank, mode="w+", dtype="<f8", shape=(full + 1,))
            array[:] = np.nan
            array[ids] = values
            array.flush()
            del array
            sync_file(blank)
            blank.replace(self.array_path)
            sync_dir(path)
        self.array = np.load(self.array_path, mmap_mode="r+", allow_pickle=False)
        if self.array.shape != (full + 1,) or self.array.dtype != np.dtype("<f8") or not np.isnan(self.array[0]):
            raise ValueError("Wrong result-array shape, dtype or sentinel")
        if not self.checkpoint.exists():
            self.write_state(self.state(1, 0.0, "running"))
        self.info = read_json(self.checkpoint)
        if not 1 <= self.info["next_mask"] <= full + 1:
            raise ValueError("Invalid resume checkpoint")
        if self.pending.exists():
            self.replay()
        self.audit_prefix()

    def state(self, next_mask, seconds, status, block_rate=None):
        inside_prefix = int(np.searchsorted(self.ids, next_mask))
        gpu_count = next_mask - 1 - inside_prefix
        completed = gpu_count + len(self.ids)
        rate = gpu_count / seconds if seconds > 0 else None
        return {
            "status": status, "at_utc": now(), "next_mask": next_mask,
            "expected_masks": self.full, "completed_masks": completed,
            "completed_percent": 100 * completed / self.full,
            "preflight_reused_masks": len(self.ids), "gpu_evaluated_masks": gpu_count,
            "enumeration_elapsed_seconds": seconds, "elapsed_mean_masks_per_second": rate,
            "last_block_masks_per_second": block_rate,
            "eta_seconds": (self.full - completed) / rate if rate else None,
        }

    def write_state(self, payload):
        save_json(self.checkpoint, payload)
        self.info = payload

    def audit_prefix(self):
        next_mask = self.info["next_mask"]
        expected = self.state(next_mask, self.info["enumeration_elapsed_seconds"], self.info["status"])
        if any(self.info[k] != expected[k] for k in ("completed_masks", "gpu_evaluated_masks", "preflight_reused_masks")):
            raise ValueError("Inconsistent resume counts")
        if not np.array_equal(self.array[self.ids], self.values):
            raise ValueError("Preflight cache rows changed in the result array")
        for start in range(1, next_mask, 1 << 20):
            if not valid(self.array[start:min(next_mask, start + (1 << 20))]):
                raise ValueError(f"Uncommitted or invalid mask inside finalized range at {start}")
        for start in range(next_mask, self.full + 1, 1 << 20):
            stop = min(self.full + 1, start + (1 << 20))
            lo, hi = np.searchsorted(self.ids, [start, stop])
            if np.count_nonzero(~np.isnan(self.array[start:stop])) != hi - lo:
                raise ValueError(f"Unexpected data beyond checkpoint near mask {start}")

    def replay(self):
        with np.load(self.pending, allow_pickle=False) as journal:
            begin = int(journal["begin"].item())
            block = journal["values"]
            state = json.loads(str(journal["state"].item()))
        end = begin + len(block)
        if (state["next_mask"] != end or not 1 <= begin < end <= self.full + 1
                or not valid(block) or self.info["next_mask"] not in (begin, end)):
            raise ValueError("Invalid pending block")
        if self.info["next_mask"] == begin:
            self.array[begin:end] = block
            self.array.flush()
            sync_file(self.array_path)
            self.write_state(state)
        elif not np.array_equal(self.array[begin:end], block):
            raise ValueError("Committed block differs from the durable journal")
        self.pending.unlink()
        sync_dir(self.path)

    def commit(self, begin, values, seconds, rate):
        if begin != self.info["next_mask"] or not len(values) or not valid(values):
            raise ValueError("Cannot commit an invalid or out-of-order block")
        state = self.state(begin + len(values), seconds, "running", rate)
        atomic(self.pending, lambda stream: np.savez(
            stream, begin=begin, values=values, state=json.dumps(state, allow_nan=False)))
        self.replay()


def enumerate_masks(store, evaluator, cfg):
    entered = time.perf_counter()
    elapsed_before = store.info["enumeration_elapsed_seconds"]
    while store.info["next_mask"] <= store.full and not PAUSE:
        begin = store.info["next_mask"]
        end = min(store.full + 1, begin + cfg["checkpoint_masks"])
        block = store.array[begin:end].copy()
        missing = np.flatnonzero(np.isnan(block))
        t0 = time.perf_counter()
        done = 0
        for offset in range(0, len(missing), cfg["batch_size"]):
            if PAUSE:
                end = begin + int(missing[offset])
                break
            slots = missing[offset:offset + cfg["batch_size"]]
            values, _ = evaluator.evaluate(slots + begin)
            block[slots] = values
            done += len(slots)
        if end > begin:
            rate = done / max(time.perf_counter() - t0, 1e-9)
            store.commit(begin, block[:end - begin], elapsed_before + time.perf_counter() - entered, rate)
            emit(store.info)
    if PAUSE and store.info["next_mask"] <= store.full:
        store.write_state({**store.info, "status": "paused", "at_utc": now()})
        emit(store.info)
        return False
    store.audit_prefix()
    if store.info["completed_masks"] != store.full or store.info["next_mask"] != store.full + 1:
        raise RuntimeError("Not all nonempty masks have been evaluated")
    return True


def run(cfg, out, resume):
    if (cfg["seed"], cfg["protocol"], cfg["batch_size"]) != (42, "attack_aware_10shot", 32):
        raise ValueError("Expected the validated Seed 42 10-shot configuration with B=32")
    if not 32 <= cfg["checkpoint_masks"] <= 1 << 20:
        raise ValueError("Unsupported checkpoint block size")
    device = torch.device(f"cuda:{cfg['device']}")
    torch.cuda.set_device(device)
    if torch.cuda.get_device_name(device) != cfg["gpu_name"]:
        raise ValueError(f"Unexpected GPU: {torch.cuda.get_device_name(device)}")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    attacks, proto, digest = load_attacks(device)
    if proto["checkpoint_sha256"] != sha256_file(Path(proto["checkpoint"])):
        raise ValueError("Checkpoint provenance does not match the extracted scores")
    preflight = RESULT_DIR / "combination_preflight" / cfg["preflight_run"]
    ids, values, db = cached_results(preflight, digest)
    alpha = np.stack([a.alpha.cpu().numpy() for a in attacks])
    import hashlib
    identity = {
        "config": cfg, "input_sha256": digest, "manifest_sha256": proto["episode_manifest_sha256"],
        "checkpoint_sha256": proto["checkpoint_sha256"], "alpha_sha256": hashlib.sha256(alpha.tobytes()).hexdigest(),
        "preflight_cache_sha256": sha256_file(db), "algorithm": CACHE_ALGORITHM,
        "backend_sha256": sha256_file(Path(__file__).with_name("combination_preflight.py")),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "weighted_macro_eer": proto["original_macro_eer"],
        "n_attacks": len(attacks), "n_task_query_rows": sum(a.n_fake + a.n_real for a in attacks),
        "n_unique_queries": attacks[0].n_real + sum(a.n_fake for a in attacks),
    }
    identity_path = out / "run_identity.json"
    if identity_path.exists():
        old = read_json(identity_path)
        if old.get("identity") != identity:
            raise ValueError("Input/configuration/cache/backend identity changed since the first launch")
        start = old["started_at_utc"]
    else:
        if resume and any((out / name).exists() for name in (ARRAY, "progress.json")):
            raise ValueError("Cannot resume unbound output")
        start = now()
        save_json(identity_path, {"started_at_utc": start, "identity": identity})
    store = Store(out, ids, values)
    emit({"event": "ready", "gpu": cfg["gpu_name"], "output": str(out), **store.info})
    if store.info["status"] == "complete":
        from combination_exhaustive_analysis import verify_delivery
        verify_delivery(out, cfg, store.info)
        return 0
    if not enumerate_masks(store, BatchEvaluator(attacks, device), cfg):
        return 130
    mem = torch.cuda.max_memory_allocated(device) / 2**20
    peak = max(mem, store.info.get("gpu_peak_allocated_mib_last_session", 0))
    store.write_state({**store.info, "status": "finalizing", "at_utc": now(),
                       "gpu_peak_allocated_mib_last_session": peak})
    emit(store.info)
    # Import the plotting stack only after finishing GPU evaluation.
    from combination_exhaustive_analysis import finalize, verify_delivery
    delivery = finalize(out, cfg, identity, store.info, [a.name for a in attacks], alpha)
    verify_delivery(out, cfg, delivery)
    wall = (datetime.now(timezone.utc) - datetime.fromisoformat(start)).total_seconds()
    store.write_state({**store.info, **delivery, "status": "complete", "at_utc": now(),
                       "wall_seconds_since_first_start_including_downtime": wall})
    emit(store.info)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Continue only the bound experiment directory")
    args = parser.parse_args()
    cfg = read_json(CONFIG)
    out = ROOT / cfg["result_dir"]
    if args.resume and not out.is_dir():
        parser.error(f"No existing run: {out}")
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGTERM, stop_at_batch_boundary)
    signal.signal(signal.SIGINT, stop_at_batch_boundary)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with torch.inference_mode():
            return run(cfg, out, args.resume)


if __name__ == "__main__":
    sys.exit(main())
