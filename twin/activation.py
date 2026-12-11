"""Activation steering: add strength * (target's mean residual stream - other authors' mean) to a decoder layer's
output, at every position."""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn

from .importance import ActivationStats


def residual_modules(model: nn.Module) -> dict[str, nn.Module]:
    """{"resid.L": module whose (first) input is decoder layer L's output}, for every layer L: the next layer's
    input_layernorm, or the final norm. For collect_activation_stats."""
    blocks = model.model.layers
    return {f"resid.{i}": blocks[i + 1].input_layernorm if i + 1 < len(blocks) else model.model.norm
            for i in range(len(blocks))}


def steering_vectors(stats: dict[str, ActivationStats], layer: int) -> dict[str, torch.Tensor]:
    """{name: mean(name) - unweighted mean over the other names' means} at decoder layer `layer`'s output."""
    names = list(stats)
    means = torch.stack([stats[n].mean(f"resid.{layer}") for n in names])
    total = means.sum(0)
    return {n: (means[k] - (total - means[k]) / (len(names) - 1)).float() for k, n in enumerate(names)}


@contextmanager
def steer(model: nn.Module, layer: int, vec: torch.Tensor, strength: float):
    """Within the block, decoder layer `layer` outputs output + strength * vec."""
    p = next(model.parameters())
    v = (strength * vec).to(p.device, p.dtype)

    def hook(module, args, output):
        if isinstance(output, tuple):
            return (output[0] + v,) + tuple(output[1:])
        return output + v

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
