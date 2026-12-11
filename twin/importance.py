from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from .models import input_axis


@dataclass
class ActivationStats:
    sum_sq: dict[str, torch.Tensor] = field(default_factory=dict)  # float64, cpu, [in_features]
    sum: dict[str, torch.Tensor] = field(default_factory=dict)  # float64, cpu, [in_features] (signed)
    count: dict[str, int] = field(default_factory=dict)  # tokens seen by each layer
    max_abs: dict[str, torch.Tensor] = field(default_factory=dict)  # float32, cpu (monitoring)
    n_tokens: int = 0  # tokens counted (non-pad, and within `stat_mask` if provided)

    def rms(self, name: str) -> torch.Tensor:
        return (self.sum_sq[name] / max(self.count[name], 1)).sqrt()

    def mean_sq(self, name: str) -> torch.Tensor:
        return self.sum_sq[name] / max(self.count[name], 1)

    def mean(self, name: str) -> torch.Tensor:
        return self.sum[name] / max(self.count[name], 1)

    @property
    def layer_names(self) -> list[str]:
        return list(self.sum_sq)

    def __add__(self, other: "ActivationStats") -> "ActivationStats":
        assert self.sum_sq.keys() == other.sum_sq.keys(), "layer sets differ"
        return ActivationStats(
            sum_sq={k: self.sum_sq[k] + other.sum_sq[k] for k in self.sum_sq},
            sum={k: self.sum[k] + other.sum[k] for k in self.sum},
            count={k: self.count[k] + other.count[k] for k in self.count},
            max_abs={k: torch.maximum(self.max_abs[k], other.max_abs[k]) for k in self.max_abs},
            n_tokens=self.n_tokens + other.n_tokens,
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.__dict__, path)

    @classmethod
    def load(cls, path: str | Path) -> "ActivationStats":
        return cls(**torch.load(path, weights_only=False))


def combine_stats(stats: Iterable[ActivationStats], mode: str = "balanced") -> ActivationStats:
    """Combine statistics across several corpora into one contrast set.
    Note: one pass; `stats` can be a generator.

    pooled:   token-weighted (basically, one big corpus)
    balanced: each corpus contributes equally to mean(x^2) and mean(x)
    """
    if mode not in ("balanced", "pooled"):
        raise ValueError(mode)
    total, mean_sq, mean, n = None, {}, {}, 0
    for s in stats:
        total = s if total is None else total + s  # counts / max_abs / n_tokens (and pooled sums)
        for k in s.sum_sq:
            mean_sq[k] = s.mean_sq(k) + mean_sq.get(k, 0)
            mean[k] = s.mean(k) + mean.get(k, 0)
        n += 1
    if total is None:
        raise ValueError("no stats to combine")
    if mode == "balanced" and n > 1:
        for k in total.sum_sq:
            total.sum_sq[k] = mean_sq[k] / n * total.count[k]
            total.sum[k] = mean[k] / n * total.count[k]
    return total


class StatsPool:
    """Note: totals over a fixed set of corpora, so that combine_stats over all of them but one (leave-one-out)
    costs O(layers) instead of O(corpora).

    max_abs is the whole pool's (an upper bound for any subset; monitoring only)."""

    def __init__(self, stats: Iterable[ActivationStats], mode: str = "balanced"):
        if mode not in ("balanced", "pooled"):
            raise ValueError(mode)
        self.mode, self.n, self.total = mode, 0, None
        self.mean_sq_sum: dict[str, torch.Tensor] = {}
        self.mean_sum: dict[str, torch.Tensor] = {}
        self._members: set[int] = set()
        for s in stats:
            self.total = s if self.total is None else self.total + s  # never mutated in place
            for k in s.sum_sq:
                self.mean_sq_sum[k] = s.mean_sq(k) + self.mean_sq_sum.get(k, 0)
                self.mean_sum[k] = s.mean(k) + self.mean_sum.get(k, 0)
            self._members.add(id(s))
            self.n += 1
        if self.total is None:
            raise ValueError("no stats to pool")

    def without(self, s: ActivationStats | None = None) -> ActivationStats:
        """combine_stats(<all pooled stats except `s`>, mode); s=None leaves none out."""
        t = self.total
        if s is None:
            n, count, n_tokens = self.n, dict(t.count), t.n_tokens
        else:
            if id(s) not in self._members:
                raise ValueError("stats to leave out are not in the pool")
            n = self.n - 1
            count = {k: t.count[k] - s.count[k] for k in t.count}
            n_tokens = t.n_tokens - s.n_tokens
        if n < 1:
            raise ValueError("no stats left after leaving one out")
        sum_sq, sum_ = {}, {}
        for k in t.sum_sq:
            if self.mode == "balanced" and n > 1:
                mean_sq, mean = self.mean_sq_sum[k], self.mean_sum[k]
                if s is not None:
                    mean_sq, mean = mean_sq - s.mean_sq(k), mean - s.mean(k)
                sum_sq[k], sum_[k] = mean_sq / n * count[k], mean / n * count[k]
            elif s is not None:
                sum_sq[k], sum_[k] = t.sum_sq[k] - s.sum_sq[k], t.sum[k] - s.sum[k]
            else:
                sum_sq[k], sum_[k] = t.sum_sq[k].clone(), t.sum[k].clone()
        return ActivationStats(sum_sq=sum_sq, sum=sum_, count=count, max_abs=dict(t.max_abs), n_tokens=n_tokens)


class _Collector:
    """Forward pre-hooks to accumulate sum(x) and sum(x^2) over tokens."""

    FLUSH_EVERY = 64  # move float32 device accumulators into float64 cpu totals

    def __init__(self, layers: dict[str, nn.Module]):
        self.layers = layers
        self.row_mask: torch.Tensor | None = None  # float [B*T], 1 = real token
        self.n_real = 0
        self.dev_sum: dict[str, torch.Tensor] = {}
        self.dev_lin: dict[str, torch.Tensor] = {}  # signed sum(x)
        self.dev_max: dict[str, torch.Tensor] = {}
        self.stats = ActivationStats()
        self.handles: list = []
        self._warned: set[str] = set()
        self._batches = 0

    def __enter__(self):
        for name, mod in self.layers.items():
            self.handles.append(mod.register_forward_pre_hook(self._make_hook(name)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.flush()

    def _make_hook(self, name: str):
        def hook(module, args):
            x = args[0].detach()
            x = x.reshape(-1, x.shape[-1]).float()
            mask = self.row_mask
            if mask is not None and mask.shape[0] == x.shape[0]:
                sq = mask @ x.square()
                lin = mask @ x
                cnt = self.n_real
                amax = (x.abs() * mask[:, None]).amax(0)
            else:
                # e.g. MoE experts see a routed subset of tokens
                if mask is not None and name not in self._warned:
                    self._warned.add(name)
                    warnings.warn(f"{name}: input rows != batch tokens; pad tokens not masked")
                sq = x.square().sum(0)
                lin = x.sum(0)
                cnt = x.shape[0]
                amax = x.abs().amax(0)
            if name in self.dev_sum:
                self.dev_sum[name] += sq
                self.dev_lin[name] += lin
                torch.maximum(self.dev_max[name], amax, out=self.dev_max[name])
            else:
                self.dev_sum[name] = sq
                self.dev_lin[name] = lin
                self.dev_max[name] = amax
            self.stats.count[name] = self.stats.count.get(name, 0) + cnt

        return hook

    def flush(self):
        for name, s in self.dev_sum.items():
            s64 = s.detach().cpu().double()
            if name in self.stats.sum_sq:
                self.stats.sum_sq[name] += s64
            else:
                self.stats.sum_sq[name] = s64
            l64 = self.dev_lin[name].detach().cpu().double()
            self.stats.sum[name] = self.stats.sum[name] + l64 if name in self.stats.sum else l64
            dev_max = self.dev_max[name].detach().cpu()
            prev = self.stats.max_abs.get(name)
            self.stats.max_abs[name] = dev_max if prev is None else torch.maximum(prev, dev_max)
        self.dev_sum.clear()
        self.dev_lin.clear()
        self.dev_max.clear()

    def step(self):
        self._batches += 1
        if self._batches % self.FLUSH_EVERY == 0:
            self.flush()


@torch.no_grad()
def collect_activation_stats(
    model: nn.Module,
    layers: dict[str, nn.Module],
    batches: Iterable[dict[str, torch.Tensor]],
    desc: str = "collect",
    total: int | None = None,
    *,
    on_hidden_states=None,
) -> ActivationStats:
    device = next(model.parameters()).device
    # Skip the LM head (use the "base model") when we are not steering it.
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    need_head = out_emb is not None and any(l is out_emb for l in layers.values())
    fwd = model if (need_head or not hasattr(model, "base_model")) else model.base_model
    was_training = model.training
    model.eval()
    try:
        with _Collector(layers) as col:
            for batch in tqdm(batches, desc=desc, total=total, leave=False):
                ids = batch["input_ids"].to(device)
                att_mask = batch["attention_mask"].to(device)
                # only `stat_mask` tokens (if provided, as for e.g. survey answers) count toward the stats.
                stat_mask = batch.get("stat_mask", batch["attention_mask"]).to(device)
                col.row_mask = stat_mask.reshape(-1).float()
                col.n_real = int(stat_mask.sum())
                col.stats.n_tokens += col.n_real
                if on_hidden_states is None:
                    fwd(input_ids=ids, attention_mask=att_mask, use_cache=False)
                else:
                    if need_head:
                        raise ValueError("joint residual collection expects backbone layers")
                    result = fwd(input_ids=ids, attention_mask=att_mask, use_cache=False,
                                 output_hidden_states=True, return_dict=True)
                    on_hidden_states(result.hidden_states, stat_mask)
                    del result
                col.step()
    finally:
        model.train(was_training)
    missing = set(layers) - set(col.stats.sum_sq)
    if missing:
        raise RuntimeError(f"hooks not fired for: {sorted(missing)[:5]}...")
    return col.stats


def importance_scores(module: nn.Module, rms: torch.Tensor) -> torch.Tensor:
    """S = |W| * rms broadcast, input-feature axis (float32, on the weight's device), to produce S_{ij} = |W_{ij}| E[a_j(x, t)^2]"""
    w = module.weight.detach().float().abs()
    r = rms.float().to(w.device)
    return w * (r[None, :] if input_axis(module) == 1 else r[:, None])


def directional_scores(module: nn.Module, mean_diff: torch.Tensor) -> torch.Tensor:
    """D = W * (mu_pos - mu_neg) broadcast over the input-feature axis (signed; float32, on the weight's device).

    D_{ij} = E_pos[W_{ij} a_j] - E_neg[W_{ij} a_j]: how much more weight (i, j) contributes to output i on the
    positive set than on the negative set. Unlike |W| * rms, it separates features whose activations have opposite
    signs on the two sets (e.g. +2 vs -2)."""
    w = module.weight.detach().float()
    d = mean_diff.float().to(w.device)
    return w * (d[None, :] if input_axis(module) == 1 else d[:, None])
