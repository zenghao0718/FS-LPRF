import copy
from argparse import Namespace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from engine.checkpoint import load_checkpoint, save_checkpoint
from engine.evaluator import build_support_tasks
from methods.inference import kshot_scores, kshot_task
from methods.layer_weights import layer_weight_mode, method_version_for_mode, uniform_layer_weights
from methods.loss import episode_loss, step_loss
from methods.prototypes import build_prototypes, cosine_logits
from utils.config import load_config
from utils.provenance import UPSTREAM_COMMIT


def make_task(seed):
    generator = torch.Generator().manual_seed(seed)
    support = torch.randn(15, 25, 7, generator=generator, requires_grad=True)
    query = torch.randn(15, 25, 7, generator=generator, requires_grad=True)
    labels = torch.arange(3).repeat_interleave(5)
    return support, labels, query, labels


def test_uniform_weights_constants_sum_gradient_free():
    alpha = uniform_layer_weights()
    assert alpha.shape == (25,) and alpha.dtype == torch.float32
    assert torch.all(alpha == torch.tensor(1.0 / 25.0, dtype=torch.float32))
    assert float(alpha.sum()) == 1.0
    assert not alpha.requires_grad and alpha.grad_fn is None
    assert layer_weight_mode({"model": {}}) == "reliability"
    assert layer_weight_mode({"model": {"layer_weight_mode": "uniform"}}) == "uniform"
    assert method_version_for_mode("uniform") == "FS-LPRF-Uniform-v1"
    assert method_version_for_mode("reliability") == "2.4"


def test_uniform_loss_is_exact_arithmetic_mean_of_layer_losses(monkeypatch):
    import methods.loss as loss_module

    def forbidden(*args, **kwargs):
        raise AssertionError("handcrafted reliability must not be used in uniform mode")

    monkeypatch.setattr(loss_module, "support_reliability", forbidden)
    tasks = [make_task(17), make_task(42)]
    loss, diagnostics = step_loss(tasks, weight_mode="uniform")
    manual = []
    for support, labels, query, qlabels in tasks:
        logits = cosine_logits(query, build_prototypes(support, labels, 3))
        layer_losses = F.cross_entropy(
            logits.reshape(15 * 25, 3),
            qlabels[:, None].expand(15, 25).reshape(-1), reduction="none"
        ).view(15, 25).mean(0)
        manual.append(layer_losses.mean())
    expected = torch.stack(manual).mean()
    assert torch.allclose(loss, expected)
    for details in diagnostics:
        assert torch.all(details["alpha"] == torch.tensor(0.04, dtype=torch.float32))
        assert not details["alpha"].requires_grad
    # Uniform alpha is identical for different episodes/supports.
    assert torch.equal(diagnostics[0]["alpha"], diagnostics[1]["alpha"])

    # Scaled gradient check: uniform objective is the plain mean over the 25 layers.
    loss.backward()
    for support, labels, query, qlabels in tasks:
        assert support.grad is not None and support.grad.abs().sum() > 0
        assert query.grad is not None and query.grad.abs().sum() > 0


def test_uniform_backend_parameters_receive_gradients():
    torch.manual_seed(42)
    projection = torch.nn.Linear(9, 256)
    support_input = torch.randn(15, 25, 9, requires_grad=True)
    query_input = torch.randn(15, 25, 9, requires_grad=True)
    labels = torch.arange(3).repeat_interleave(5)
    loss, details = episode_loss(projection(support_input), labels,
                                 projection(query_input), labels, weight_mode="uniform")
    loss.backward()
    assert support_input.grad.abs().sum() > 0
    assert query_input.grad.abs().sum() > 0
    assert projection.weight.grad is not None and projection.weight.grad.abs().sum() > 0
    assert projection.bias.grad is not None and projection.bias.grad.abs().sum() > 0
    assert not details["alpha"].requires_grad


def test_uniform_kshot_scores_are_per_layer_fusion_not_feature_averaging(monkeypatch):
    import methods.inference as inference

    def forbidden(*args, **kwargs):
        raise AssertionError("handcrafted reliability must not be used in uniform mode")

    monkeypatch.setattr(inference, "support_reliability", forbidden)
    torch.manual_seed(71)
    support = torch.randn(20, 25, 8)
    labels = torch.tensor([0] * 10 + [1] * 10)
    query = torch.randn(6, 25, 8)
    prototypes, alpha = kshot_task(support, labels, weight_mode="uniform")
    assert torch.all(alpha == torch.tensor(0.04, dtype=torch.float32))
    assert alpha.shape == (25,)
    assert torch.equal(prototypes, build_prototypes(support, labels, 2))
    scores = kshot_scores(query, prototypes, alpha)
    logits = cosine_logits(query, prototypes)
    per_layer = logits[:, :, 1] - logits[:, :, 0]
    assert torch.allclose(scores, per_layer.mean(-1), atol=1e-6, rtol=1e-6)
    # Confirm prototypes are built on each layer before fusion, not after averaging.
    for layer in (0, 7, 24):
        assert torch.allclose(prototypes[:, layer], support[:, layer].reshape(2, 10, -1).mean(1))


def test_build_support_tasks_passes_weight_mode():
    class Dummy(torch.nn.Module):
        device = torch.device("cpu")
        layer_weight_mode = "uniform"

    features = {"real": torch.randn(10, 25, 8), "fake": torch.randn(10, 25, 8)}
    tasks = build_support_tasks(Dummy(), features, ["fake"])
    prototypes, alpha = tasks["fake"]
    assert prototypes.shape == (2, 25, 8)
    assert torch.equal(alpha, uniform_layer_weights())


def test_uniform_config_and_checkpoint_mode_roundtrip(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs/speechfake.yaml", ["model.layer_weight_mode=uniform"])
    assert cfg["model"]["layer_weight_mode"] == "uniform"
    with pytest.raises(ValueError, match="layer_weight_mode"):
        load_config(root / "configs/speechfake.yaml", ["model.layer_weight_mode=learnable"])

    class Model(torch.nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.layer_weight_mode = mode
            self.projection = torch.nn.Linear(3, 4)

    model = Model("uniform")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    path = tmp_path / "checkpoints" / "step_0001.pt"
    save_checkpoint(path, model, optimizer, scheduler, cfg, 1, None, float("inf"),
                    "manifest", "fingerprint")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["method_version"] == "FS-LPRF-Uniform-v1"
    assert payload["layer_weight_mode"] == "uniform"
    restored = Model("uniform")
    loaded = load_checkpoint(path, restored)
    assert loaded["layer_weight_mode"] == "uniform"
    assert all(torch.equal(restored.state_dict()[k], v) for k, v in model.state_dict().items())
    with pytest.raises(ValueError, match="layer_weight_mode"):
        load_checkpoint(path, Model("reliability"))
    assert getattr(restored, "layer_logits", None) is None
