"""Time exact, attack-macro EER over bitmasks; never launch the formal experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from common import CONFIG_DIR, N_LAYERS, RAW_DIR, RESULT_DIR, ROOT, read_json, sha256_file, write_json

PROJECT = ROOT.parents[2] / "FS-LPRF"
BASELINE = "20ce4d11d9a40c9dc561ce41ab884922a6f772e6"
if not (PROJECT / "utils" / "metrics.py").is_file():
    raise RuntimeError(f"Missing original EER source: {PROJECT}")
sys.path.insert(0, str(PROJECT))
from utils.metrics import compute_eer  # noqa: E402

FULL = (1 << N_LAYERS) - 1
SINGLE = [1 << i for i in range(N_LAYERS)]


@dataclass
class Attack:
    name: str
    cpu: np.ndarray  # [N,25], fake first as required by the original stable DET sort
    gpu: torch.Tensor  # [25,N]
    alpha: torch.Tensor
    saved_fused: np.ndarray
    n_fake: int
    n_real: int
    baseline_eer: float
    denominators: tuple[torch.Tensor, torch.Tensor]


def load_attacks(device):
    proto = read_json(CONFIG_DIR / "protocol.json")
    ready = read_json(RAW_DIR / "READY.json")
    names = [f"A{i}" for i in range(17, 33)]
    counts = proto["query_counts"]
    if not (proto["original_commit"] == BASELINE and proto["seed"] == ready["seed"] == 42
            and proto["shot"] == 10 and proto["attacks"] == ready["attacks"] == names
            and ready["status"] == "complete" and ready["query_counts"] == counts
            and proto["score"] == ready["score"] == "S_fake - S_real"
            and ready["layers"] == N_LAYERS and ready["dtype"] == "float32"):
        raise ValueError("Raw score metadata and Seed 42 baseline protocol do not agree")
    source = (PROJECT / "utils" / "metrics.py").read_bytes()
    pinned = subprocess.check_output(["git", "show", f"{BASELINE}:utils/metrics.py"], cwd=PROJECT)
    if source != pinned:
        raise ValueError("Original EER implementation differs from the pinned evaluation commit")
    manifest_path = Path(proto["episode_manifest"])
    if sha256_file(manifest_path) != proto["episode_manifest_sha256"]:
        raise ValueError("Unexpected episode manifest fingerprint")
    manifest = read_json(manifest_path)
    support = read_json(RAW_DIR / "support_uttids.json")
    if support != manifest["supports"]["42"] or any(len(support[n]) != 10 for n in ["real", *names]):
        raise ValueError("Support IDs do not agree with the 10-shot manifest")
    with (manifest_path.parent / "external_per_class.csv").open(newline="") as stream:
        original = {r["fake_class"]: r for r in csv.DictReader(stream)}
    digest = hashlib.sha256()
    digest.update(source)
    digest.update(manifest_path.read_bytes())

    def checked_ids(path, name):
        ids = np.fromfile(path, dtype="S16")
        query = manifest["queries"][name]
        if (len(query) != counts[name] or not np.array_equal(ids, np.asarray(query, dtype="S16"))
                or not set(support[name]).isdisjoint(query)):
            raise ValueError(f"Query ID/count/order or Support overlap mismatch for {name}")

    checked_ids(RAW_DIR / "real_uttids.s16", "real")
    attacks = []
    n_real = counts["real"]
    for name in names:
        folder = RAW_DIR / name
        n_fake = counts[name]
        row = original[name]
        if int(row["real_query_count"]) != n_real or int(row["fake_query_count"]) != n_fake:
            raise ValueError(f"Baseline Query count mismatch for {name}")
        checked_ids(folder / "fake_uttids.s16", name)
        cpu = np.empty((n_fake + n_real, N_LAYERS), dtype=np.float32)
        saved_fused = np.empty(n_fake + n_real, dtype=np.float32)
        for label, selection in (("fake", slice(0, n_fake)), ("real", slice(n_fake, None))):
            part = cpu[selection]
            part[:] = np.fromfile(folder / f"{label}_layers.f32", dtype="<f4").reshape(part.shape)
            saved_fused[selection] = np.fromfile(folder / f"{label}_fused.f32", dtype="<f4")
        alpha = np.load(RAW_DIR / "alpha" / f"{name}.npy", allow_pickle=False)
        if (alpha.shape != (N_LAYERS,) or alpha.dtype != np.float32
                or not np.isfinite(alpha).all() or np.any(alpha < 0)
                or abs(float(alpha.sum()) - 1) > 1e-5
                or not np.isfinite(cpu).all() or not np.isfinite(saved_fused).all()):
            raise ValueError(f"Invalid cached scores or reliability weights: {name}")
        digest.update(memoryview(cpu).cast("B"))
        attacks.append(Attack(
            name, cpu, torch.from_numpy(np.ascontiguousarray(cpu.T)).to(device),
            torch.from_numpy(alpha).to(device), saved_fused, n_fake, n_real, float(row["eer"]),
            tuple(torch.tensor(x, dtype=torch.float64, device=device) for x in (n_fake, n_real)),
        ))
    return attacks, proto, digest.hexdigest()


def sorted_eer(indices, n_fake, n_real, denominators):
    # Prefix length j = 1..N. Fake is the target class in the original code.
    # Using FP64 tensor/tensor division preserves rounding of the first minimum.
    fake_seen = (indices < n_fake).cumsum(dim=1, dtype=torch.int32)
    positions = torch.arange(1, indices.shape[1] + 1, dtype=torch.int32, device=indices.device)
    frr = fake_seen.to(torch.float64).div_(denominators[0])
    far = (fake_seen - positions + n_real).to(torch.float64).div_(denominators[1])
    diff = (frr - far).abs_()
    best = diff.argmin(dim=1, keepdim=True)
    # The omitted j=0 state has gap=1. With both classes nonempty, j=1 has gap<1.
    return ((frr.gather(1, best) + far.gather(1, best)) * 0.5).squeeze(1)


def torch_eer(scores, n_fake, n_real, denominators):
    return sorted_eer(torch.argsort(scores, dim=1, stable=True), n_fake, n_real, denominators)


class BatchEvaluator:
    def __init__(self, attacks, device):
        self.attacks = attacks
        self.device = device
        self.bits = torch.arange(N_LAYERS, device=device, dtype=torch.int32)

    def selections(self, masks):
        ids = torch.as_tensor(masks, dtype=torch.int32).to(self.device)
        binary = ((ids[:, None] >> self.bits) & 1).to(torch.float32)
        return binary, binary.sum(dim=1, keepdim=True)

    @staticmethod
    def fuse(binary, counts, attack):
        return (binary @ attack.gpu).div_(counts)

    def evaluate(self, masks, profile=False, return_attacks=False):
        binary, counts = self.selections(masks)
        rows = []
        events = []
        for attack in self.attacks:
            if profile:
                markers = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                markers[0].record()
            fused = self.fuse(binary, counts, attack)
            if profile:
                markers[1].record()
            indices = torch.argsort(fused, dim=1, stable=True)
            if profile:
                markers[2].record()
            rows.append(sorted_eer(indices, attack.n_fake, attack.n_real, attack.denominators))
            if profile:
                markers[3].record()
                events.append(markers)
            del fused, indices
        per_attack = torch.stack(rows, dim=1)
        out = (per_attack if return_attacks else per_attack.mean(dim=1)).cpu().numpy()
        if not profile:
            return out, None
        elapsed = [sum(e[i].elapsed_time(e[i + 1]) for e in events) / 1000 for i in range(3)]
        return out, dict(zip(("fusion", "sort", "eer"), elapsed, strict=True))


class MaskSampler:
    def __init__(self, seed, used=()):
        self.rng = np.random.default_rng(seed)
        self.used = {0, *used}

    def draw(self, sizes):
        masks = []
        for size in sizes:
            if not 0 < size <= N_LAYERS:
                raise ValueError(f"Invalid combination size {size}")
            while True:
                mask = sum(1 << int(i) for i in self.rng.choice(N_LAYERS, size, replace=False))
                if mask not in self.used:
                    self.used.add(mask)
                    masks.append(mask)
                    break
                if size in (1, N_LAYERS - 1, N_LAYERS):
                    available = [m for m in (SINGLE if size == 1 else
                                 [FULL ^ m for m in SINGLE] if size == N_LAYERS - 1 else [FULL])
                                 if m not in self.used]
                    if not available:
                        raise ValueError(f"Exhausted available masks of size {size}")
                    mask = int(self.rng.choice(available))
                    self.used.add(mask)
                    masks.append(mask)
                    break
        return masks

    def stratified(self, count):
        # Cover small through large subsets without over-sampling the tiny strata.
        sizes = np.resize(np.arange(3, N_LAYERS - 2), count)
        self.rng.shuffle(sizes)
        return self.draw(sizes)


def test_ties(device):
    rng = np.random.default_rng(42)
    groups = [(1, 1), (2, 3), (3, 5), (5, 3), (13, 17), (41, 41), (49, 51)]
    checked = 0
    for n_fake, n_real in groups:
        scores = rng.integers(-2, 3, size=(128, n_fake + n_real)).astype(np.float32)
        scores[0] = 0  # one tie spanning both classes: fake first
        scores[1, :n_fake], scores[1, n_fake:] = 1, 0  # perfect separation
        scores[2] = -scores[1]  # reversed separation
        labels = np.arange(scores.shape[1]) < n_fake
        want = np.array([compute_eer(labels, line.astype(np.float64))[0] for line in scores])
        denominators = tuple(torch.tensor(x, dtype=torch.float64, device=device) for x in (n_fake, n_real))
        got = torch_eer(torch.from_numpy(scores).to(device), n_fake, n_real, denominators).cpu().numpy()
        np.testing.assert_array_equal(got, want, err_msg="Synthetic tied DET or first minimum mismatch")
        checked += len(scores)
    return checked


def validate(evaluator, cfg, baseline, sampler):
    tie_cases = test_ties(evaluator.device)
    a = evaluator.attacks
    got_single, _ = evaluator.evaluate(SINGLE, return_attacks=True)
    with (RESULT_DIR / "single_layer" / "eer_by_attack.csv").open(newline="") as stream:
        historical_rows = {r["Layer"]: r for r in csv.DictReader(stream)}
    saved_single = np.array([[float(historical_rows[f"L{i}"][x.name]) for x in a] for i in range(N_LAYERS)])
    saved_macro = np.array([float(historical_rows[f"L{i}"]["Macro EER"]) for i in range(N_LAYERS)])
    np.testing.assert_allclose(got_single * 100, saved_single, atol=1e-7, rtol=0)
    np.testing.assert_allclose(got_single.mean(axis=1) * 100, saved_macro, atol=1e-7, rtol=0)

    # Repeat the original elementwise weight multiplication/reduction in FP32.
    weighted_rows, score_diffs = [], []
    for x in a:
        weighted = (x.gpu.T.contiguous() * x.alpha).sum(dim=1, keepdim=True).T
        score_diffs.append(float(np.max(np.abs(weighted.cpu().numpy()[0] - x.saved_fused))))
        weighted_rows.append(float(torch_eer(weighted, x.n_fake, x.n_real, x.denominators).item()))
    np.testing.assert_allclose(weighted_rows, [x.baseline_eer for x in a], atol=1e-14, rtol=0)
    np.testing.assert_allclose(np.mean(weighted_rows), baseline, atol=1e-14, rtol=0)
    if max(score_diffs) > 1e-6 or f"{np.mean(weighted_rows) * 100:.4f}" != "7.2613":
        raise RuntimeError("Historical weighted recombination did not reproduce the baseline")

    masks = sampler.draw(np.repeat(cfg["reference_sizes"], cfg["reference_masks_per_size"])) + [FULL]
    all_gpu, _ = evaluator.evaluate(masks, return_attacks=True)
    cpu_original = np.empty_like(all_gpu)
    ref_cpu_gemm_scores = np.empty_like(all_gpu)
    score_error = np.zeros(len(masks))
    for j, x in enumerate(a):
        fused_gpu = evaluator.fuse(*evaluator.selections(masks), x).cpu().numpy()
        labels = np.arange(len(x.cpu)) < x.n_fake
        for i, mask in enumerate(masks):
            layers = [k for k in range(N_LAYERS) if (mask >> k) & 1]
            cpu_scores = x.cpu[:, layers].mean(axis=1, dtype=np.float32)
            cpu_original[i, j] = compute_eer(labels, cpu_scores.astype(np.float64))[0]
            ref_cpu_gemm_scores[i, j] = compute_eer(labels, fused_gpu[i].astype(np.float64))[0]
            score_error[i] = max(score_error[i], float(np.max(np.abs(cpu_scores - fused_gpu[i]))))
    np.testing.assert_array_equal(all_gpu, ref_cpu_gemm_scores, err_msg="GPU vs CPU EER, identical fused scores")
    macro = all_gpu.mean(axis=1)
    reference = []
    for i, mask in enumerate(masks):
        reference.append({
            "mask": mask, "size": mask.bit_count(), "gpu_macro_eer": float(macro[i]),
            "cpu_independent_macro_eer": float(cpu_original[i].mean()),
            "macro_abs_diff_pp": float(abs(macro[i] - cpu_original[i].mean()) * 100),
            "worst_attack_abs_diff_pp": float(np.max(np.abs(all_gpu[i] - cpu_original[i])) * 100),
            "max_fused_score_abs_diff": float(score_error[i]),
        })
    if (max(r["macro_abs_diff_pp"] for r in reference) > cfg["max_independent_macro_diff_pp"]
            or max(r["worst_attack_abs_diff_pp"] for r in reference) > cfg["max_independent_attack_diff_pp"]):
        raise RuntimeError(f"Independent CPU FP32 fusion difference too large: {reference}")
    return {
        "synthetic_tie_cases": tie_cases,
        "singleton_max_macro_abs_diff_pp": float(np.max(np.abs(got_single.mean(axis=1) * 100 - saved_macro))),
        "singleton_max_attack_abs_diff_pp": float(np.max(np.abs(got_single * 100 - saved_single))),
        "singletons": [{"layer": i, "gpu_macro_eer": m, "saved_macro_eer": s / 100}
                       for i, (m, s) in enumerate(zip(got_single.mean(axis=1), saved_macro, strict=True))],
        "weighted_macro_eer": float(np.mean(weighted_rows)),
        "weighted_max_score_abs_diff": max(score_diffs),
        "weighted_per_attack": {x.name: w for x, w in zip(a, weighted_rows, strict=True)},
        "same_fused_scores_max_cpu_gpu_eer_abs_diff": float(np.max(np.abs(all_gpu - ref_cpu_gemm_scores))),
        "independent_cpu_checks": reference,
        "all_layers_equal_weight_macro_eer": float(macro[-1]),
    }


def bench(evaluator, db, masks, batch, tag):
    # An ignored duplicate would inflate throughput; both checks run outside the timer.
    if len(set(masks)) != len(masks) or any(m < 1 or m > FULL for m in masks):
        raise ValueError("Benchmark requires unique nonempty 25-bit masks")
    if any(db.execute("SELECT 1 FROM scores WHERE mask = ?", (m,)).fetchone() for m in masks):
        raise ValueError("Benchmark masks must not already be cached")
    torch.cuda.synchronize(evaluator.device)
    torch.cuda.reset_peak_memory_stats(evaluator.device)
    phases = dict.fromkeys(("fusion", "sort", "eer"), 0.0)
    started = time.perf_counter()
    with db:
        for offset in range(0, len(masks), batch):
            ids = masks[offset:offset + batch]
            values, elapsed = evaluator.evaluate(ids, profile=True)
            for name in phases:
                phases[name] += elapsed[name]
            db.executemany("INSERT INTO scores VALUES (?, ?, ?)",
                           ((m, float(v), tag) for m, v in zip(ids, values, strict=True)))
    torch.cuda.synchronize(evaluator.device)
    seconds = time.perf_counter() - started
    return {
        "tag": tag, "masks": len(masks), "batch_size": batch, "seconds": seconds,
        "ms_per_mask": seconds / len(masks) * 1000, "masks_per_second": len(masks) / seconds,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(evaluator.device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(evaluator.device) / 2**20,
        "gpu_phase_seconds": phases,
        "size_counts": {k: int(v) for k, v in enumerate(np.bincount([m.bit_count() for m in masks])) if v},
    }


def extrapolate(counts, rate, seed):
    rng = np.random.default_rng(seed)
    unique = set()
    estimates = []

    def row(label, count, maximum):
        return {"scheme": label, "maximum_masks": maximum, "unique_masks": count,
                "one_seed_hours": count / rate / 3600, "five_seeds_hours": 5 * count / rate / 3600}

    for index in range(1, max(counts) + 1):
        mask = 0
        for layer in rng.permutation(N_LAYERS):
            mask |= 1 << int(layer)
            unique.add(mask)
        if index in counts:
            estimates.append(row(f"{index}_permutations", len(unique), index * N_LAYERS))
    return [row("exhaustive", FULL, FULL), *estimates]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "combination_preflight.json")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not args.run_id or not args.run_id.replace("_", "").isalnum():
        parser.error("--run-id must use letters/digits/underscores")
    cfg = read_json(args.config)
    if (cfg["seed"] != 42 or not 1 <= cfg["tuning_repeats"] <= 3
            or not 1 <= cfg["tuning_masks_per_repeat"] <= 1024
            or not cfg["batch_sizes"] or not all(1 <= b <= 512 for b in cfg["batch_sizes"])
            or not cfg["stage_counts"] or not all(1 <= n <= 10_000 for n in cfg["stage_counts"])
            or len(cfg["stage_counts"]) > 3):
        parser.error("Preflight only: Seed 42 with bounded tuning and benchmark stages")
    device = torch.device(f"cuda:{cfg['device']}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    out = RESULT_DIR / "combination_preflight" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config_resolved.json", cfg)
    started = time.perf_counter()
    attacks, proto, digest = load_attacks(device)
    run = {
        "status": "inputs_verified", "device": torch.cuda.get_device_name(device),
        "device_total_mib": torch.cuda.get_device_properties(device).total_memory / 2**20,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "numpy": np.__version__,
        "input_sha256": digest, "manifest_sha256": proto["episode_manifest_sha256"],
        "input_load_seconds": time.perf_counter() - started,
        "unique_queries": attacks[0].n_real + sum(a.n_fake for a in attacks),
        "attack_query_rows": sum(a.n_real + a.n_fake for a in attacks),
        "resident_allocated_mib": torch.cuda.memory_allocated(device) / 2**20,
        "baseline_macro_eer": proto["original_macro_eer"], "seed": cfg["seed"],
        "tuning": [], "stages": [],
    }
    summary = out / "summary.json"
    write_json(summary, run)
    print(json.dumps({k: v for k, v in run.items() if k != "input_sha256"}), flush=True)
    evaluator = BatchEvaluator(attacks, device)
    sampler = MaskSampler(cfg["seed"], [FULL, *SINGLE])
    val = validate(evaluator, cfg, proto["original_macro_eer"], sampler)
    run["status"] = "validated"
    write_json(out / "validation.json", val)
    write_json(summary, run)
    print(f"Validation passed: weighted={val['weighted_macro_eer']:.10%}, "
          f"all-layer equal={val['all_layers_equal_weight_macro_eer']:.10%}", flush=True)
    db = sqlite3.connect(out / "mask_eer.sqlite3")
    try:
        with db:
            db.execute("CREATE TABLE scores (mask INTEGER PRIMARY KEY CHECK(mask BETWEEN 1 AND "
                       f"{FULL}), macro_eer REAL NOT NULL, source TEXT NOT NULL)")
            db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.executemany("INSERT INTO metadata VALUES (?, ?)", [
                ("input_sha256", digest),
                ("algorithm", "fp32-gemm-no-tf32/fp32-mean/fake-first-stable-argsort/original-fp64-det/v1"),
                ("seed", str(cfg["seed"])),
            ])
            db.executemany("INSERT INTO scores VALUES (?, ?, 'validation')",
                           [(1 << r["layer"], r["gpu_macro_eer"]) for r in val["singletons"]]
                           + [(r["mask"], r["gpu_macro_eer"]) for r in val["independent_cpu_checks"]])

        # Warm each distinct batch shape with disjoint masks; none are timed or stored.
        warm = MaskSampler(cfg["seed"] + 1, sampler.used)
        for batch in cfg["batch_sizes"]:
            evaluator.evaluate(warm.stratified(batch))
        sampler.used.update(warm.used)
        rates = {b: [] for b in cfg["batch_sizes"]}
        for repeat in range(cfg["tuning_repeats"]):
            order = cfg["batch_sizes"][::(-1 if repeat % 2 else 1)]
            for batch in order:
                torch.cuda.empty_cache()
                # Restore a warm GPU allocator/clock after discarding prior batch-size reservations.
                evaluator.evaluate(warm.stratified(batch))
                sampler.used.update(warm.used)
                result = bench(evaluator, db, sampler.stratified(cfg["tuning_masks_per_repeat"]), batch,
                               f"tune_{repeat + 1}_batch_{batch}")
                warm.used.update(sampler.used)
                rates[batch].append(result["masks_per_second"])
                run["tuning"].append(result)
                write_json(summary, run)
                print(json.dumps(result), flush=True)
        run["tuning_median_masks_per_second"] = {b: float(np.median(v)) for b, v in rates.items()}
        batch = max(rates, key=lambda b: run["tuning_median_masks_per_second"][b])
        run["selected_batch_size"] = batch
        torch.cuda.empty_cache()
        evaluator.evaluate(warm.stratified(batch))
        sampler.used.update(warm.used)
        for count in cfg["stage_counts"]:
            if run["stages"] and count / run["stages"][-1]["masks_per_second"] > cfg["next_stage_limit_seconds"]:
                run["skipped_from_stage"] = count
                break
            result = bench(evaluator, db, sampler.stratified(count), batch, f"stage_{count}")
            run["stages"].append(result)
            write_json(summary, run)
            print(json.dumps(result), flush=True)
        run["estimates"] = extrapolate(cfg["permutation_counts"], run["stages"][-1]["masks_per_second"], cfg["seed"])
        run["cached_unique_masks"] = db.execute("SELECT COUNT(*) FROM scores").fetchone()[0]
        run["status"] = "complete"
        run["total_seconds"] = time.perf_counter() - started
        write_json(summary, run)
        print(f"Preflight complete: {out}", flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
