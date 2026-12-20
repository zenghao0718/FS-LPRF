"""Small CPU fixtures for the checkpoint journal and exhaustive reduction."""
import json

import numpy as np
import pytest

import run_combination_exhaustive as runner
from combination_exhaustive_analysis import accumulate, classify, plot


def test_exhaustive_against_literal_definition():
    n = 6
    r = np.random.default_rng(42)
    eer = r.integers(1, 21, size=1 << n).astype(np.float64) / 50
    eer[0] = np.nan
    got = accumulate(eer, n=n, chunk=11)
    for i in range(n):
        expect = [[(eer[s] - eer[s | (1 << i)]) * 100 for s in range(1, 1 << n)
                   if not s & (1 << i) and s.bit_count() == k] for k in range(1, n)]
        np.testing.assert_allclose(got["contribution_by_size_pp"][i], [np.mean(x) for x in expect])
        assert got["joint"][i] == pytest.approx(np.mean([np.mean(x) for x in expect]))
    for k in range(1, n + 1):
        group = [s for s in range(1, 1 << n) if s.bit_count() == k]
        best = min(group, key=lambda s: eer[s])
        assert got["best_mask_by_size"][k - 1] == best
        assert got["mean_eer_percent_by_size"][k - 1] == pytest.approx(eer[group].mean() * 100)
        assert got["ties_by_size"][k - 1] == np.count_nonzero(eer[group] == eer[best])
    eer[8] = np.nan
    with pytest.raises(ValueError, match="invalid EER"):
        accumulate(eer, n=n)


@pytest.mark.parametrize("crash_step", ["journal_committed", "array_written", "state_written"])
def test_journal_replay_and_resume(tmp_path, crash_step):
    prefilled_ids = np.array([3, 5, 15])
    prefilled_eer = np.array([0.3, 0.5, 0.15])
    store = runner.Store(tmp_path, prefilled_ids, prefilled_eer, full=15)
    block = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    state = store.state(7, 1, "running")
    runner.atomic(store.pending, lambda f: np.savez(f, begin=1, values=block, state=json.dumps(state)))
    if crash_step in ("array_written", "state_written"):
        store.array[1:7] = block if crash_step == "state_written" else np.zeros(6)
        store.array.flush()
    if crash_step == "state_written":
        store.write_state(state)
    resumed = runner.Store(tmp_path, prefilled_ids, prefilled_eer, full=15)
    np.testing.assert_array_equal(resumed.array[1:7], block)
    assert resumed.info["next_mask"] == 7
    assert not resumed.pending.exists()
    assert np.isnan(resumed.array[0])

    class FakeGPU:
        seen = []

        def evaluate(self, masks):
            self.seen.extend(masks.tolist())
            return masks / 100, None

    gpu = FakeGPU()
    assert runner.enumerate_masks(resumed, gpu, {"checkpoint_masks": 4, "batch_size": 2})
    assert gpu.seen == list(range(7, 15))
    assert resumed.info["completed_masks"] == 15
    assert resumed.info["gpu_evaluated_masks"] == 12


def test_scatter_outputs(tmp_path):
    r = np.random.default_rng(9)
    single = r.uniform(8, 24, 25)
    joint = r.normal(0, 1, 25)
    weights = r.dirichlet(np.full(25, 4))
    med_x, med_y, groups = classify(single, joint)
    assert len(groups) == 25
    plot(tmp_path, single, joint, weights, med_x, med_y)
    assert (tmp_path / "layer_contribution_scatter.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "layer_contribution_scatter.pdf").read_bytes().startswith(b"%PDF")
    assert "<svg" in (tmp_path / "layer_contribution_scatter.svg").read_text()
