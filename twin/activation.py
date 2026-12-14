"""Activation steering: add strength * (target's mean residual stream - other authors' mean) to a decoder layer's
output, at every position."""

from __future__ import annotations

import zlib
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


def steering_vectors(stats: dict[str, ActivationStats], layer: int,
                     normalize: bool = True) -> dict[str, torch.Tensor]:
    """{name: mean(name) - unweighted mean over the other names' means} at decoder layer `layer`'s output.
    With `normalize`, every vector is rescaled to the mean norm over names."""
    names = list(stats)
    means = torch.stack([stats[n].mean(f"resid.{layer}") for n in names])
    total = means.sum(0)
    vecs = {n: (means[k] - (total - means[k]) / (len(names) - 1)).float() for k, n in enumerate(names)}
    return normalize_vectors(vecs) if normalize else vecs


def normalize_vectors(vecs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    norm = sum(v.norm() for v in vecs.values()) / len(vecs)
    return {n: v * (norm / v.norm()) for n, v in vecs.items()}


def random_like(vec: torch.Tensor, seed: int, layer: int) -> torch.Tensor:
    """A random direction with the norm of `vec` (the control); seeded by (seed, layer), so the same for every book."""
    g = torch.Generator().manual_seed(zlib.crc32(f"{seed}/{layer}".encode()))
    r = torch.randn(vec.shape, generator=g)
    return r * (vec.norm() / r.norm())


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


@contextmanager
def capture_prompts(model: nn.Module, ids: list[list[int]], layers: list[int] | None = None):
    """Within the block, record the residual stream after each decoder layer (default: every layer) on the first forward
    pass; must be over `ids` left-padded to one batch, as in chat_answers (the prefill, before any answer token).
    Yields a dict, filled when the block exits:
      layers: the layers;
      last: [prompts, layers, d], at each prompt's last token (the position that predicts the first answer token)
      mean: [prompts, layers, d], float32, the mean over each prompt's tokens but the first (an attention sink);
      n_tokens: each prompt's length."""
    model = model.get_base_model() if hasattr(model, "get_base_model") else model  # a PeftModel
    modules = residual_modules(model)
    layers = list(range(len(modules))) if layers is None else list(layers)
    assert all(f"resid.{L}" in modules for L in layers), f"layers {layers} not all in 0..{len(modules) - 1}"
    width = max(map(len, ids))
    keep = torch.tensor([[0.0] * (width - len(t) + 1) + [1.0] * (len(t) - 1) for t in ids]).unsqueeze(-1)
    seen: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def make_hook(layer):
        def hook(module, args, kwargs):
            if layer in seen:
                return
            h = args[0] if args else kwargs["hidden_states"]
            if tuple(h.shape[:2]) != tuple(keep.shape[:2]):
                raise RuntimeError(f"first pass is {tuple(h.shape[:2])}, not the prompts {tuple(keep.shape[:2])}")
            m = keep.to(h.device)
            seen[layer] = h[:, -1].detach().cpu(), ((h.float() * m).sum(1) / m.sum(1)).cpu()
        return hook

    handles = [modules[f"resid.{L}"].register_forward_pre_hook(make_hook(L), with_kwargs=True) for L in layers]
    out: dict = {}
    try:
        yield out
    finally:
        for handle in handles:
            handle.remove()
    missing = [L for L in layers if L not in seen]
    if missing:
        raise RuntimeError(f"no forward pass reached layers {missing}")
    out.update(layers=layers, last=torch.stack([seen[L][0] for L in layers], 1),
               mean=torch.stack([seen[L][1] for L in layers], 1), n_tokens=[len(t) for t in ids])
