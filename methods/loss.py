import torch
import torch.nn.functional as F
from .prototypes import build_prototypes, cosine_logits
from .reliability import support_reliability
from .layer_weights import uniform_layer_weights


def episode_loss(support, support_labels, query, query_labels, *, weight_mode="reliability"):
    prototypes = build_prototypes(support, support_labels, 3)
    if weight_mode == "uniform":
        alpha = uniform_layer_weights(device=support.device)
    elif weight_mode == "reliability":
        alpha = support_reliability(support, support_labels, prototypes)
    else:
        raise ValueError(f"Unsupported weight_mode: {weight_mode!r}")
    logits = cosine_logits(query, prototypes)
    q, layers, classes = logits.shape
    losses = F.cross_entropy(logits.reshape(q * layers, classes),
                             query_labels[:, None].expand(q, layers).reshape(-1),
                             reduction="none").view(q, layers).mean(0)
    return (alpha * losses).sum(), {"alpha": alpha, "prototypes": prototypes, "layer_losses": losses}


def step_loss(episodes, *, weight_mode="reliability"):
    results = [episode_loss(*episode, weight_mode=weight_mode) for episode in episodes]
    return torch.stack([result[0] for result in results]).mean(), [result[1] for result in results]
