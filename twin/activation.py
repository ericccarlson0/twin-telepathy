"""Activation steering: add strength * (target's mean residual stream - other authors' mean) to a decoder layer's
output, at every position. Gradient-aligned activation steering (GAAS, arXiv:2612.10211) adds instead the contrastive
gradient of the target's log-likelihood, projected onto the top principal directions of the target's chunk means
(or, for a survey, of its per-question differences from the other people: paired_differences), or onto the top
discriminant directions of all the books' chunk means (discriminant_basis)."""

from __future__ import annotations

import zlib
from collections import defaultdict
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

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
    vecs = contrast({n: s.mean(f"resid.{layer}") for n, s in stats.items()})
    return normalize_vectors(vecs) if normalize else vecs


def contrast(means: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """{name: means[name] - unweighted mean over the other names' means} (float32)."""
    names = list(means)
    stacked = torch.stack([means[n] for n in names])
    total = stacked.sum(0)
    return {n: (stacked[k] - (total - stacked[k]) / (len(names) - 1)).float() for k, n in enumerate(names)}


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


@dataclass
class GradStats:
    """For GAAS, over one corpus, at each decoder layer L in `grad_sum`:
      grad_sum: the gradient of the summed log-likelihood of the predicted tokens (those counted in the stats, but a
        sequence's first) with respect to a vector added to layer L's output at every position, as steering adds it
        (i.e. the gradient with respect to the output, summed over positions); float64.
      chunk_means: each sequence's mean of layer L's output over its counted tokens (as in the stats); float32
        [sequences, d].
    n_predicted: the number of predicted tokens."""
    grad_sum: dict[int, torch.Tensor] = field(default_factory=dict)
    chunk_means: dict[int, torch.Tensor] = field(default_factory=dict)
    n_predicted: int = 0

    def grad_mean(self, layer: int) -> torch.Tensor:
        return self.grad_sum[layer] / max(self.n_predicted, 1)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.__dict__, path)

    @classmethod
    def load(cls, path: str | Path) -> "GradStats":
        return cls(**torch.load(path, weights_only=False))


def collect_gradient_stats(model: nn.Module, layers: list[int], batches: Iterable[dict[str, torch.Tensor]],
                           desc: str = "grads", total: int | None = None, head_rows: int = 1024) -> GradStats:
    """GradStats over `batches` (make_batches; with stat_mask, only its tokens count and are predicted). The model's
    weights are frozen, so the backward pass only reaches down to the lowest of `layers`; the LM head is applied
    `head_rows` predicted positions at a time (its own backward pass), to bound the memory of the logits."""
    blocks = model.model.layers
    device = model.get_input_embeddings().weight.device
    head = model.get_output_embeddings()
    flags = [p.requires_grad for p in model.parameters()]
    was_training = model.training
    out = GradStats(grad_sum={L: torch.zeros(model.config.hidden_size, dtype=torch.float64) for L in layers},
                    chunk_means={L: [] for L in layers})
    current: dict = {}  # this batch's added vectors and counted-token mask

    def make_hook(layer):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            m = current["mask"].to(h.device).unsqueeze(-1)
            out.chunk_means[layer].append(((h.detach().float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
            h = h + current["vecs"][layer].to(h.device, h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return hook

    handles = [blocks[L].register_forward_hook(make_hook(L)) for L in layers]
    model.requires_grad_(False)
    model.eval()
    try:
        for batch in tqdm(batches, desc=desc, total=total, leave=False):
            ids = batch["input_ids"].to(device)
            att = batch["attention_mask"].to(device)
            mask = batch.get("stat_mask", batch["attention_mask"]).to(device)
            predicted = (mask[:, 1:] * att[:, 1:]).bool()
            current["mask"] = mask.float()
            current["vecs"] = {L: torch.zeros(model.config.hidden_size, device=device, requires_grad=True)
                               for L in layers}
            with torch.enable_grad():
                hidden = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                h = hidden[:, :-1][predicted]
                labels = ids[:, 1:][predicted].to(h.device)
                leaf = h.detach().requires_grad_()
                for i in range(0, len(leaf), head_rows):
                    logits = head(leaf[i:i + head_rows])
                    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
                    logits.log_softmax(-1).gather(1, labels[i:i + head_rows, None]).sum().backward()
                if len(leaf):
                    h.backward(leaf.grad)
            for L in layers:
                g = current["vecs"][L].grad
                if g is not None:
                    out.grad_sum[L] += g.double().cpu()
            out.n_predicted += int(predicted.sum())
    finally:
        for handle in handles:
            handle.remove()
        for p, flag in zip(model.parameters(), flags):
            p.requires_grad_(flag)
        model.train(was_training)
        current.clear()
    out.chunk_means = {L: torch.cat(v) for L, v in out.chunk_means.items()}
    return out


def paired_differences(rows: dict[str, torch.Tensor], keys: dict[str, list]) -> dict[str, torch.Tensor]:
    """{name: [keys, d]}: per key (a question), name's mean row minus the unweighted mean over the other names'
    (keys no other name has are dropped). rows[name] [n, d] is keyed row by row by keys[name]."""
    means = {}
    for n, x in rows.items():
        groups = defaultdict(list)
        for i, key in enumerate(keys[n]):
            groups[key].append(i)
        means[n] = {key: x[i].double().mean(0) for key, i in groups.items()}
    total, count = {}, defaultdict(int)
    for m in means.values():
        for key, v in m.items():
            total[key] = total.get(key, 0) + v
            count[key] += 1
    return {n: torch.stack([v - (total[key] - v) / (count[key] - 1) for key, v in m.items() if count[key] > 1]).float()
            for n, m in means.items()}


def principal_basis(rows: torch.Tensor, k: int) -> torch.Tensor:
    """[k, d]: the top-k principal directions of the centered `rows` [n, d] (the target's contrastive differences:
    paired_differences, or a book's chunk means, the same up to a constant that centering removes)."""
    x = rows.double()
    x = x - x.mean(0)
    assert k < len(x), f"k={k} needs more than {len(x)} rows"
    return torch.linalg.svd(x, full_matrices=False).Vh[:k]


def discriminant_basis(chunk_means: dict[str, torch.Tensor], k: int, shrinkage: float) -> torch.Tensor:
    """[k, d], orthonormal: the span of the top-k discriminant directions of the names' chunk means [n, d], the
    generalized eigenvectors of the between-name scatter (of the names' means, unweighted) against the within-name
    scatter (each name's chunk covariance, averaged unweighted), shrunk toward its mean eigenvalue by `shrinkage`
    (1: the principal directions of the names' means)."""
    xs = [x.double() for x in chunk_means.values()]
    assert k < len(xs), f"k={k} needs more than {len(xs)} names"
    means = torch.stack([x.mean(0) for x in xs])
    within = sum(torch.cov(x.T, correction=0) for x in xs) / len(xs)
    eye = torch.eye(len(within), dtype=within.dtype)
    within = (1 - shrinkage) * within + shrinkage * within.trace() / len(within) * eye
    e, u = torch.linalg.eigh(within)
    w = u @ torch.diag(e.rsqrt()) @ u.T  # within^(-1/2)
    v = w @ torch.linalg.eigh(w @ torch.cov(means.T, correction=0) @ w).eigenvectors[:, -k:].flip(1)
    return torch.linalg.qr(v).Q.T


def gradient_aligned(mu: torch.Tensor, grad: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """The GAAS vector (arXiv:2612.10211, eqs. 18-19): `grad` projected onto the span of `basis` [k, d]
    (orthonormal), rescaled to the norm of `mu` (the difference-of-means vector), so strengths stay comparable."""
    p = basis.T @ (basis @ grad.double())
    return (p * (mu.double().norm() / p.norm())).float()
