"""Layer-weight modes for FS-LPRF fusion.

The historical handcrafted mode computes support-based reliability weights.
The uniform ablation fixes every one of the 25 layer weights to 1/25.
"""
import torch

NUM_LAYERS = 25
LAYER_WEIGHT_MODES = ("reliability", "uniform")


def layer_weight_mode(cfg_or_model):
    """Return the configured mode, defaulting to the historical handcrafted mode."""
    if isinstance(cfg_or_model, dict):
        mode = cfg_or_model.get("model", {}).get("layer_weight_mode", "reliability")
    else:
        mode = getattr(cfg_or_model, "layer_weight_mode", "reliability")
    if mode not in LAYER_WEIGHT_MODES:
        raise ValueError(f"Unsupported layer_weight_mode: {mode!r}")
    return mode


def uniform_layer_weights(device=None):
    """Constant [25] vector with every weight equal to 1/25; never trainable."""
    return torch.full((NUM_LAYERS,), 1.0 / NUM_LAYERS, dtype=torch.float32, device=device)


def method_version_for_mode(mode):
    if mode not in LAYER_WEIGHT_MODES:
        raise ValueError(f"Unsupported layer_weight_mode: {mode!r}")
    return "FS-LPRF-Uniform-v1" if mode == "uniform" else "2.4"
