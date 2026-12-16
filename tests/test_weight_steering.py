import pytest
import torch

from conftest import snapshot_weights, weights_equal
from twin.importance import ActivationStats
from twin.models import get_linear_layers, input_axis
from twin.weight_steering import (apply_edit, compute_masks, random_masks_like, top_fraction_indices,
                           top_fraction_mask)


def fake_stats(layers, fn):
    """ActivationStats with one token per layer: activation (= mean, signed) for layer `name` is fn(name, in_features)."""
    lin, cnt = {}, {}
    for name, module in layers.items():
        d = module.weight.shape[input_axis(module)]
        lin[name] = fn(name, d).double()
        cnt[name] = 1
    sq = {k: v.square() for k, v in lin.items()}
    return ActivationStats(sq, lin, cnt, {k: v.abs().float() for k, v in lin.items()}, 1)


def random_contrast(layers, seed=0):
    """Generate random (pos, neg) stats, with means away from zero."""
    gen = torch.Generator().manual_seed(seed)
    pos = fake_stats(layers, lambda n, d: torch.rand(d, generator=gen) + 0.125)
    neg = fake_stats(layers, lambda n, d: torch.rand(d, generator=gen) + 0.125)
    return pos, neg


def test_top_fraction_mask_exact_count_and_values():
    # rho * 2048 is non-integer for rho = 0.01 and 0.1, so rounding is exercised.
    s = torch.randn(32, 64)
    for rho in (0.0, 0.01, 0.1, 0.5):
        mask = top_fraction_mask(s, rho)
        k = round(rho * s.numel())
        assert int(mask.sum()) == k
        if 0 < k < s.numel():
            assert s[mask].min() >= s[~mask].max()
    assert top_fraction_indices(s, 0.0).numel() == 0


def test_compute_masks_identical_contrast_produces_empty_masks(llama):
    layers = get_linear_layers(llama)
    stats = fake_stats(layers, lambda n, d: torch.rand(d) + 0.5)
    masks, diags = compute_masks(layers, stats, stats, rho=0.0625)
    assert all(m.amp.numel() == 0 and m.sup.numel() == 0 for m in masks.values())
    assert all(d["n_amp"] == d["n_sup"] == 0 for d in diags)


def test_compute_masks_disjoint(llama):
    layers = get_linear_layers(llama)
    pos, neg = random_contrast(layers, seed=0)
    masks, diags = compute_masks(layers, pos, neg, rho=0.0625)
    for mask, d in zip(masks.values(), diags):
        amp, sup = set(mask.amp.tolist()), set(mask.sup.tolist())
        assert not (amp & sup)
        assert 0 < len(amp) <= d["k"] and 0 < len(sup) <= d["k"]


def const_with_feature0(v):
    def fn(n, d):
        r = torch.ones(d)
        r[0] = v
        return r
    return fn


@pytest.mark.parametrize("fixture", ["llama", "gpt2"])
@pytest.mark.parametrize("pos_val,neg_val", [(1024.0, 1.0), (2.0, -2.0)])
def test_compute_masks_targets_contrasting_feature(fixture, pos_val, neg_val, request):
    """Only input feature 0 differs between sets (incl. +2 vs -2: same RMS, opposite sign).
    Each weight on feature 0 is the whole of its row's gap, so it widens it: all amp, no sup."""
    model = request.getfixturevalue(fixture)
    layers = get_linear_layers(model)
    pos, neg = fake_stats(layers, const_with_feature0(pos_val)), fake_stats(layers, const_with_feature0(neg_val))
    masks, _ = compute_masks(layers, pos, neg, rho=0.01)
    for name, mask in masks.items():
        w = layers[name].weight
        assert mask.amp.numel() > 0 and mask.sup.numel() == 0, name
        assert (torch.unravel_index(mask.amp, w.shape)[input_axis(layers[name])] == 0).all(), name


def test_compute_masks_suppresses_weights_opposing_the_gap():
    """Row gap = 3*1 + 1*(-1) = 2 > 0: weight 0 widens it (amp), weight 1 opposes it (sup)."""
    lin = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[3.0, 1.0]]))
    layers = {"l": lin}
    pos = fake_stats(layers, lambda n, d: torch.tensor([1.0, -1.0]))
    neg = fake_stats(layers, lambda n, d: torch.zeros(d))
    masks, diags = compute_masks(layers, pos, neg, rho=0.5)
    assert masks["l"].amp.tolist() == [0] and masks["l"].sup.tolist() == [1]
    assert diags[0]["out_gap_absmean"] == pytest.approx(2.0)


def test_compute_masks_standardize_downweights_noisy_features():
    """Feature 0 has the larger mean difference (2 vs 1) but 100x the variance on the positive set, so it wins
    unstandardized and loses standardized."""
    lin = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[1.0, 1.0]]))
    layers, n = {"l": lin}, 100
    mean, var = torch.tensor([2.0, 1.0], dtype=torch.float64), torch.tensor([100.0, 1.0], dtype=torch.float64)
    pos = ActivationStats({"l": (var + mean.square()) * n}, {"l": mean * n}, {"l": n}, {"l": torch.ones(2)}, n)
    neg = ActivationStats({"l": torch.ones(2, dtype=torch.float64) * n}, {"l": torch.zeros(2, dtype=torch.float64)},
                          {"l": n}, {"l": torch.ones(2)}, n)
    plain, _ = compute_masks(layers, pos, neg, rho=0.5)
    std, diags = compute_masks(layers, pos, neg, rho=0.5, standardize=True)
    assert plain["l"].amp.tolist() == [0] and std["l"].amp.tolist() == [1]
    se = torch.sqrt(var / n + 1.0 / n)
    assert diags[0]["mean_diff_z_absmean"] == pytest.approx((mean / se).abs().mean().item())


def test_compute_masks_ref_ranks_by_effect_on_reference_inputs():
    """Gap = 3*1 + 1*(-1) = 2 > 0. The contrast picks weight 0 (amp) and 1 (sup); on reference inputs (0, 5) only
    weight 1 moves y, and along the gap when amplified."""
    lin = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[3.0, 1.0]]))
    layers = {"l": lin}
    pos = fake_stats(layers, lambda n, d: torch.tensor([1.0, -1.0]))
    neg = fake_stats(layers, lambda n, d: torch.zeros(d))
    ref = fake_stats(layers, lambda n, d: torch.tensor([0.0, 5.0]))
    masks, diags = compute_masks(layers, pos, neg, rho=0.5, ref=ref)
    assert masks["l"].amp.tolist() == [1] and masks["l"].sup.tolist() == []
    assert diags[0]["ref_mean_absmean"] == pytest.approx(2.5)
    ref_neg = fake_stats(layers, lambda n, d: torch.tensor([0.0, -5.0]))
    masks, _ = compute_masks(layers, pos, neg, rho=0.5, ref=ref_neg)
    assert masks["l"].amp.tolist() == [] and masks["l"].sup.tolist() == [1]


@pytest.mark.parametrize("with_ref", [False, True])
def test_compute_masks_invariant_to_output_sign_flip(llama, with_ref):
    """Negating a layer's output rows (a function-preserving reparametrization, given its readers are negated too)
    leaves the masks unchanged."""
    layers = get_linear_layers(llama)
    pos, neg = random_contrast(layers, seed=3)
    ref = random_contrast(layers, seed=4)[0] if with_ref else None
    name = next(iter(layers))
    before, _ = compute_masks({name: layers[name]}, pos, neg, rho=0.0625, ref=ref)
    with torch.no_grad():
        layers[name].weight[::2].neg_()
    after, _ = compute_masks({name: layers[name]}, pos, neg, rho=0.0625, ref=ref)
    with torch.no_grad():
        layers[name].weight[::2].neg_()
    assert torch.equal(before[name].amp.sort().values, after[name].amp.sort().values)
    assert torch.equal(before[name].sup.sort().values, after[name].sup.sort().values)


def test_apply_edit_changes_exactly_masked_and_reverts(llama):
    layers = get_linear_layers(llama)
    pos, neg = random_contrast(layers, seed=1)
    masks, _ = compute_masks(layers, pos, neg, rho=0.0625)
    w0 = snapshot_weights(layers)
    rec = apply_edit(layers, masks, alpha=0.25, beta=0.5)
    for k, module in layers.items():
        exp = w0[k].clone().view(-1)
        exp[masks[k].amp] *= 1.25
        exp[masks[k].sup] *= 0.5
        assert torch.equal(module.weight.view(-1), exp)
    assert all(d["rel_fro_change"] > 0 for d in rec.diags if d["layer"] in masks)
    rec.revert()
    assert weights_equal(layers, w0)
    with pytest.raises(RuntimeError):
        rec.revert()


def test_apply_edit_graded_scales_by_score_and_reverts(llama):
    layers = get_linear_layers(llama)
    pos, neg = random_contrast(layers, seed=1)
    masks, _ = compute_masks(layers, pos, neg, rho=0.0625, graded=True)
    w0 = snapshot_weights(layers)
    rec = apply_edit(layers, masks, alpha=0.25, beta=0.5)
    for k, module in layers.items():
        m = masks[k]
        assert torch.allclose(m.amp_w.mean(), torch.tensor(1.0)) and m.amp_w.std() > 0
        exp = w0[k].clone().view(-1)
        exp[m.amp] *= 1 + 0.25 * m.amp_w
        exp[m.sup] *= (1 - 0.5 * m.sup_w).clamp_min(0)
        assert torch.allclose(module.weight.view(-1), exp)
    rec.revert()
    assert weights_equal(layers, w0)


def test_apply_edit_zero_strength_is_noop(llama):
    layers = get_linear_layers(llama)
    pos, neg = random_contrast(layers)
    masks, _ = compute_masks(layers, pos, neg, rho=0.125)
    w0 = snapshot_weights(layers)
    apply_edit(layers, masks, 0.0, 0.0)
    assert weights_equal(layers, w0)


def test_random_masks_like_matches_counts(llama):
    layers = get_linear_layers(llama)
    pos, neg = random_contrast(layers)
    masks, _ = compute_masks(layers, pos, neg, rho=0.0625)
    rnd = random_masks_like(layers, masks, seed=0)
    for k in masks:
        assert rnd[k].amp.numel() == masks[k].amp.numel()
        assert rnd[k].sup.numel() == masks[k].sup.numel()
        assert not set(rnd[k].amp.tolist()) & set(rnd[k].sup.tolist())


def test_get_linear_layers_dedups_tied_weights(llama):
    # lm_head's weight is tied to embed_tokens (an Embedding, so never selected itself)
    layers = get_linear_layers(llama, exclude=None)
    assert "lm_head" in layers
    ptrs = [module.weight.data_ptr() for module in layers.values()]
    assert len(ptrs) == len(set(ptrs))
    # excluded by default
    assert "lm_head" not in get_linear_layers(llama)


def test_get_linear_layers_on_meta_device(llama):
    """meta/offloaded weights all have data_ptr() == 0"""
    from transformers import LlamaForCausalLM

    with torch.device("meta"):
        meta = LlamaForCausalLM(llama.config)
    assert list(get_linear_layers(meta)) == list(get_linear_layers(llama))
    assert list(get_linear_layers(meta, exclude=None)) == list(get_linear_layers(llama, exclude=None))
