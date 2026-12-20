"""Pack the layer-importance report and the reusable per-layer scores."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PACKAGE_DIR, ROOT, sha256_file, write_json  # noqa: E402

CORE_NAME = "FS_LPRF_Layer_Importance_Core.tar.zst"
SCORE_NAME = "FS_LPRF_Layer_Importance_Scores.tar.zst"


def run(command: list[str]) -> str:
    return subprocess.check_output(command, text=True)


def make_archive(name: str, paths: list[str]) -> dict:
    destination = PACKAGE_DIR / name
    if destination.exists():
        destination.unlink()
    listing = PACKAGE_DIR / f".{name}.list"
    listing.write_text("\n".join(paths) + "\n", encoding="utf-8")
    subprocess.check_call([
        "tar", "-C", str(ROOT), "--files-from", str(listing),
        "-I", "zstd -10 -T0", "-cf", str(destination),
    ])
    listing.unlink()
    uncompressed = 0
    for relative in paths:
        target = ROOT / relative
        if target.is_file():
            uncompressed += target.stat().st_size
        else:
            uncompressed += sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
    members = run(["tar", "-I", "zstd", "-tf", str(destination)])
    member_count = len([line for line in members.splitlines() if line.strip()])
    subprocess.check_call(["zstd", "-t", str(destination)])
    return {
        "name": name,
        "path": str(destination),
        "compressed_bytes": destination.stat().st_size,
        "uncompressed_bytes": uncompressed,
        "member_count": member_count,
        "sha256": sha256_file(destination),
        "decompression_test": "zstd -t passed; tar listing completed",
    }


def relative_files(root: Path) -> list[str]:
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and not path.name.endswith(".tmp"):
            files.append(path.relative_to(ROOT).as_posix())
    return files


def main() -> None:
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    core_paths = []
    for folder in ("reports", "results", "figures", "config", "scripts"):
        core_paths.extend(relative_files(ROOT / folder))
    for relative in (
        "logs/run_status.json",
        "logs/wrapper.log",
        "raw_scores/README.md",
        "raw_scores/READY.json",
        "raw_scores/progress.json",
        "raw_scores/support_uttids.json",
    ):
        if (ROOT / relative).is_file():
            core_paths.append(relative)
    core_paths.extend(relative_files(ROOT / "raw_scores" / "alpha"))
    core = make_archive(CORE_NAME, core_paths)
    if core["compressed_bytes"] > 100 * 1024 * 1024:
        raise RuntimeError(f"Core package exceeds 100 MB: {core['compressed_bytes']}")

    score_paths = list(dict.fromkeys(["raw_scores/README.md", "config/protocol.json", *relative_files(ROOT / "raw_scores")]))
    # The score archive must stay free of checkpoints, audio, and duplicated report figures.
    forbidden = (".pt", ".flac", ".wav", "figures/", "reports/")
    if any(any(token in path for token in forbidden) for path in score_paths):
        raise RuntimeError("Score package contains forbidden content")
    scores = make_archive(SCORE_NAME, score_paths)
    parts = [scores]
    if scores["compressed_bytes"] > 500 * 1024 * 1024:
        destination = PACKAGE_DIR / SCORE_NAME
        destination.unlink()
        attacks = sorted(path.name for path in (ROOT / "raw_scores").iterdir()
                         if path.is_dir() and path.name.startswith("A"))
        parts = []
        shared = [path for path in score_paths if not any(f"raw_scores/{attack}/" in path for attack in attacks)]
        midpoint = len(attacks) // 2
        for index, group in enumerate((attacks[:midpoint], attacks[midpoint:]), start=1):
            selected = list(shared)
            for attack in group:
                selected.extend(path for path in score_paths if path.startswith(f"raw_scores/{attack}/"))
            parts.append(make_archive(f"FS_LPRF_Layer_Importance_Scores_part{index}.tar.zst", selected))
    manifest = {"core": core, "scores": parts}
    write_json(PACKAGE_DIR / "PACKAGE_VERIFICATION.json", manifest)
    checksums = PACKAGE_DIR / "SHA256SUMS"
    lines = []
    for item in [core, *parts]:
        lines.append(f"{item['sha256']}  {Path(item['path']).name}")
    checksums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(checksums.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
