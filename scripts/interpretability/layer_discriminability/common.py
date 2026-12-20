"""Shared paths and helpers for the handcrafted FS-LPRF layer-importance run."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path("/root/autodl-tmp/fs_lprf_runs/interpretability/layer_discriminability")
WORKTREE = Path("/root/autodl-tmp/FS-LPRF-handcrafted")
ORIGINAL_EVAL = Path(
    "/root/autodl-tmp/fs_lprf_runs/main/codec_offline_v1/evaluation/asvspoof5/seed42_full_v1"
)
CHECKPOINT = Path("/root/autodl-tmp/fs_lprf_runs/main/codec_offline_v1/checkpoints/step_4000.pt")
EXPECTED_EER = 0.07261333883178586
EXPECTED_PERCENT = 7.2613
SEED = 42
N_LAYERS = 25

CONFIG_DIR = ROOT / "config"
LOG_DIR = ROOT / "logs"
RAW_DIR = ROOT / "raw_scores"
RESULT_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"
SCRIPT_DIR = ROOT / "scripts"
PACKAGE_DIR = Path("/root/autodl-tmp/fs_lprf_runs/analysis_packages/interpretability/layer_discriminability")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def layer_name(index: int) -> str:
    return f"L{index}"


def durable_memmap(array, *, sync: bool = False) -> None:
    """Flush to the OS page cache. fsync only at stage boundaries.

    Process interruption keeps flushed pages. Stage-end fsync limits loss
    across a reboot to the unfinished stage.
    """
    array.flush()
    if sync:
        # This runtime's mmap object has flush() but no fileno().
        descriptor = os.open(array.filename, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
