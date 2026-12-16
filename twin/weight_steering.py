from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from .importance import ActivationStats, directional_scores
from .models import input_axis


def top_fraction_indices(scores: torch.Tensor, rho: float) -> torch.Tensor:
    """Return the flat indices of the top `rho` fraction of `scores`."""
    flat = scores.reshape(-1)
    k = int(round(rho * flat.numel()))
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    return torch.topk(flat, k, sorted=False).indices


def top_fraction_mask(scores: torch.Tensor, rho: float) -> torch.Tensor:
    mask = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
    mask[top_fraction_indices(scores, rho)] = True
    return mask.view(scores.shape)


@dataclass
class LayerMasks:
    """Flat indices of the weights to AMPLIFY or SUPPRESS, per layer."""
    amp: torch.Tensor
    sup: torch.Tensor
    amp_w: torch.Tensor | None = None  # per-weight strength factors (mean 1); None: uniform
    sup_w: torch.Tensor | None = None


def _log_ratio_stats(rp: torch.Tensor, rn: torch.Tensor) -> dict:
    eps = 1e-8
    lr = torch.log((rp + eps) / (rn + eps))
    return {
        "rms_pos_mean": rp.mean().item(),
        "rms_neg_mean": rn.mean().item(),
        "rms_logratio_mean": lr.mean().item(),
        "rms_logratio_absmean": lr.abs().mean().item(),
        "rms_logratio_max": lr.max().item(),
        "rms_logratio_min": lr.min().item(),
    }


def _mean_diff_se(pos: ActivationStats, neg: ActivationStats, name: str) -> torch.Tensor:
    """Standard error of mu_pos - mu_neg per input feature (float64, cpu)."""
    def var_over_n(s: ActivationStats) -> torch.Tensor:
        return (s.mean_sq(name) - s.mean(name).square()).clamp_min(0) / max(s.count[name], 1)
    return (var_over_n(pos) + var_over_n(neg)).sqrt().clamp_min(1e-12)


def compute_masks(
    layers: dict[str, nn.Module],
    pos: ActivationStats,
    neg: ActivationStats,
    rho: float,
    ref: ActivationStats | None = None,
    standardize: bool = False,
    graded: bool = False,
) -> tuple[dict[str, LayerMasks], list[dict]]:
    """Signed, sign-aware directional contrast.

    D_ij = W_ij (mu_pos - mu_neg)_j;  gap_i = sum_j D_ij = E_pos[y_i] - E_neg[y_i];  A = sign(gap_i) * D_ij.
    amp = top_rho(A) & (A > 0);  sup = top_rho(-A) & (A < 0).
    To first order, both edits widen |E_pos[y_i] - E_neg[y_i]| for the edited output y_i; unlike ranking D
    itself, this is invariant to flipping the sign of an output unit (negating its row and its readers).

    With `ref` (inputs at evaluation, e.g. question-only prompts), weights are ranked by their effect there instead:
    A = sign(gap_i) * W_ij * mu_ref_j, so that scaling W_ij moves y_i, on the reference inputs, along the gap
    (to first order: amp by +alpha * A, sup by +beta * |A|). The contrast only sets the direction, sign(gap_i).

    With `standardize`, mu_pos - mu_neg is divided by its standard error, sqrt(var_pos/n_pos + var_neg/n_neg)
    (per input feature; tokens treated as independent), so that noisy features count for less.

    With `graded`, each selected weight's edit strength is proportional to |A_ij| (normalized to mean 1 per tail).

    Rank per layer (each layer contributes at most rho of its weights to each tail).
    Done in float32 on each weight's own device; indices stay on that device.
    Returns masks plus one diagnostics dict per layer.
    """
    masks: dict[str, LayerMasks] = {}
    diags: list[dict] = []
    for i, (name, mod) in enumerate(layers.items()):
        diff = pos.mean(name) - neg.mean(name)
        z = diff / _mean_diff_se(pos, neg, name) if standardize else diff
        d = directional_scores(mod, z)
        ax = input_axis(mod)
        gap = d.sum(ax, keepdim=True)  # per output unit, broadcastable against d
        a = (d if ref is None else directional_scores(mod, ref.mean(name))) * torch.sign(gap)
        amp = top_fraction_mask(a, rho).reshape(-1) & (a.reshape(-1) > 0)
        sup = top_fraction_mask(-a, rho).reshape(-1) & (a.reshape(-1) < 0)
        lm = LayerMasks(amp=amp.nonzero().squeeze(1), sup=sup.nonzero().squeeze(1))
        if graded:
            s = a.reshape(-1).abs()
            lm.amp_w, lm.sup_w = (s[ix] / s[ix].mean().clamp_min(1e-12) for ix in (lm.amp, lm.sup))
        masks[name] = lm
        # One device->host transfer for all counts.
        n_amp, n_sup = torch.stack([amp.sum(), sup.sum()]).tolist()
        rp, rn = pos.rms(name), neg.rms(name)
        diags.append({
            "layer": name, "idx": i, "kind": name.rsplit(".", 1)[-1],
            "numel": amp.numel(), "k": int(round(rho * amp.numel())),
            "n_amp": n_amp, "n_sup": n_sup,
            "frac_amp": n_amp / amp.numel(), "frac_sup": n_sup / amp.numel(),
            "mean_diff_absmean": diff.abs().mean().item(),
            "out_gap_absmean": gap.abs().mean().item(),
            "mean_diff_rel": (diff.abs().mean() / (0.5 * (rp + rn)).mean().clamp_min(1e-12)).item(),
            **_log_ratio_stats(rp.float(), rn.float()),
            **({"ref_mean_absmean": ref.mean(name).abs().mean().item()} if ref is not None else {}),
            **({"mean_diff_z_absmean": z.abs().mean().item()} if standardize else {}),
        })
    return masks, diags


def random_masks_like(
    layers: dict[str, nn.Module], masks: dict[str, LayerMasks], seed: int = 0
) -> dict[str, LayerMasks]:
    """Control: same number of amp/sup weights per layer, chosen uniformly at random.

    Sampled on each weight's device; reproducible for a given seed and device type.
    """
    gens: dict[torch.device, torch.Generator] = {}  # one per device (multi-GPU)
    out = {}
    for name, mask in masks.items():
        w = layers[name].weight
        if w.device not in gens:
            gens[w.device] = torch.Generator(device=w.device).manual_seed(seed)
        n = w.numel()
        a, s = mask.amp.numel(), mask.sup.numel()
        perm = torch.randperm(n, generator=gens[w.device], device=w.device)[: a + s]
        out[name] = LayerMasks(amp=perm[:a].clone(), sup=perm[a:].clone())
    return out


@dataclass
class EditRecord:
    """The "Edit Record": everything needed to undo, re-apply, or save an edit exactly."""

    layers: dict[str, nn.Module]
    idx: dict[str, torch.Tensor] = field(default_factory=dict)  # on weight device
    orig: dict[str, torch.Tensor] = field(default_factory=dict)
    alpha: float = 0.0
    beta: float = 0.0
    diags: list[dict] = field(default_factory=list)
    active: bool = True

    def revert(self) -> None:
        if not self.active:
            raise RuntimeError("edit already reverted")
        with torch.no_grad():
            for name, idx in self.idx.items():
                self.layers[name].weight.data.view(-1)[idx] = self.orig[name]
        self.active = False

    def save_delta(self, path: str | Path) -> None:
        payload = {
            name: {"idx": idx.cpu(), "new": self.layers[name].weight.data.view(-1)[idx].cpu()}
            for name, idx in self.idx.items()
        }
        torch.save({"alpha": self.alpha, "beta": self.beta, "delta": payload}, path)


@torch.no_grad()
def apply_edit(
    layers: dict[str, nn.Module],
    masks: dict[str, LayerMasks],
    alpha: float,
    beta: float,
) -> EditRecord:
    """W[amp] *= (1 + alpha * amp_w); W[sup] *= (1 - beta * sup_w), clamped at 0 (factors 1 if not graded).
    Returns an undo record. Note: in-place!
    """
    rec = EditRecord(layers=layers, alpha=alpha, beta=beta)
    for name, mask in masks.items():
        w = layers[name].weight
        assert w.is_contiguous(), name
        flat = w.data.view(-1)
        amp = mask.amp.to(flat.device)
        sup = mask.sup.to(flat.device)
        idx = torch.cat([amp, sup])
        rec.idx[name] = idx
        rec.orig[name] = flat[idx].clone()
        # pre-edit norm and mean absolute weight (float32, on device)
        wn = w.detach().float().norm()
        w_abs_mean = w.detach().float().abs().mean()
        one = torch.ones((), device=flat.device)
        fa = 1 + alpha * (one if mask.amp_w is None else mask.amp_w.to(flat.device).float())
        fs = (1 - beta * (one if mask.sup_w is None else mask.sup_w.to(flat.device).float())).clamp_min(0)
        flat[amp] = (flat[amp].float() * fa).to(flat.dtype)
        flat[sup] = (flat[sup].float() * fs).to(flat.dtype)
        # ||dW||_F / ||W||_F (Frobenius norms)
        orig = rec.orig[name].float()
        na = amp.numel()
        ns = sup.numel()
        d2 = ((fa - 1).square() * orig[:na].square()).sum() + ((fs - 1).square() * orig[na:].square()).sum()
        nan = torch.tensor(float("nan"), device=orig.device)
        # One device->host transfer for all diagnostics.
        d2, wn, w_abs_mean, amp_abs, sup_abs = torch.stack([
            d2, wn, w_abs_mean,
            orig[:na].abs().mean() if na else nan,
            orig[na:].abs().mean() if ns else nan,
        ]).tolist()
        rec.diags.append({
            "layer": name,
            "rel_fro_change": math.sqrt(d2) / max(wn, 1e-12),
            "amp_abs_mean": amp_abs,
            "sup_abs_mean": sup_abs,
            "w_abs_mean": w_abs_mean,
        })
    return rec
