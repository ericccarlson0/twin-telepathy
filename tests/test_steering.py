import pytest
import torch

from conftest import snapshot_weights, weights_equal
from twin.importance import ActivationStats
from twin.models import get_linear_layers, input_axis
from twin.steering import (apply_edit, compute_masks, random_masks_like, top_fraction_indices,
                           top_fraction_mask)


def fake_stats(layers, fn):
    """ActivationStats whose RMS for layer `name` is fn(name, in_features)."""
    sq, cnt = {}, {}
    for name, module in layers.items():
        d = module.weight.shape[input_axis(module)]
        sq[name] = fn(name, d).double().square()
        cnt[name] = 1
    return ActivationStats(sq, cnt, {k: v.float() for k, v in sq.items()}, 1)


def random_contrast(layers, seed=0):
    """Generate random (pos, neg) stats, with RMS away from zero."""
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
    assert all(d["jaccard"] == 1.0 for d in diags)


def test_compute_masks_disjoint(llama):
    layers = get_linear_layers(llama)
    pos, neg = random_contrast(layers, seed=0)
    masks, diags = compute_masks(layers, pos, neg, rho=0.0625)
    for mask, d in zip(masks.values(), diags):
        amp, sup = set(mask.amp.tolist()), set(mask.sup.tolist())
        assert not (amp & sup)
        assert len(amp) == len(sup) == d["k"] - d["overlap"]  # symmetric by construction


@pytest.mark.parametrize("fixture", ["llama", "gpt2"])
def test_compute_masks_amplifies_boosted_feature(fixture, request):
    """The target corpus activates highly for input feature 0."""
    model = request.getfixturevalue(fixture)
    layers = get_linear_layers(model)

    def boosted(n, d):
        r = torch.ones(d)
        r[0] = 1024.0
        return r

    pos = fake_stats(layers, boosted)
    neg = fake_stats(layers, lambda n, d: torch.ones(d))
    masks, _ = compute_masks(layers, pos, neg, rho=0.01)
    for name, mask in masks.items():
        w = layers[name].weight
        ax = input_axis(layers[name])
        a_feat = torch.unravel_index(mask.amp, w.shape)[ax]
        assert mask.amp.numel() > 0 and (a_feat == 0).all(), name
        s_feat = torch.unravel_index(mask.sup, w.shape)[ax]
        assert (s_feat != 0).all(), name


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
