import pytest
import torch

from conftest import random_chunks, snapshot_weights, weights_equal
from twin.data import make_batches
from twin.importance import ActivationStats, StatsPool, collect_activation_stats, combine_stats, directional_scores, importance_scores
from twin.models import get_linear_layers


def stats_for(model, layers, chunks, b_size):
    return collect_activation_stats(model, layers, make_batches(chunks, b_size, pad_id=0))


def no_hooks(model):
    return all(len(module._forward_pre_hooks) == 0 for module in model.modules())


def single_layer_stats(sum_sq, count, max_abs, sum_=0.0):
    """ActivationStats for a single one-feature layer named "layer"."""
    return ActivationStats({"layer": torch.tensor([sum_sq], dtype=torch.float64)},
                           {"layer": torch.tensor([sum_], dtype=torch.float64)}, {"layer": count},
                           {"layer": torch.tensor([max_abs])}, count)


def test_collect_activation_stats_matches_manual_and_ignores_padding(toy):
    layers = {"proj": toy.proj}
    chunks = [[1, 2, 3], [4, 5], [6]]
    stats = stats_for(toy, layers, chunks, b_size=3)
    real = torch.tensor([t for c in chunks for t in c])
    x = toy.emb.weight[real].double()
    assert stats.count["proj"] == len(real) == stats.n_tokens
    torch.testing.assert_close(stats.rms("proj"), x.square().mean(0).sqrt(), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(stats.mean("proj"), x.mean(0), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(stats.max_abs["proj"], x.abs().amax(0).float())


@pytest.mark.parametrize("fixture", ["llama", "gpt2"])
def test_collect_activation_stats_batching_and_padding_invariance(fixture, request):
    model = request.getfixturevalue(fixture)
    layers = get_linear_layers(model)
    chunks = random_chunks(8)
    a = stats_for(model, layers, chunks, b_size=1)
    b = stats_for(model, layers, chunks, b_size=4)
    for k in layers:
        assert a.count[k] == b.count[k]
        torch.testing.assert_close(a.rms(k), b.rms(k), rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(a.mean(k), b.mean(k), rtol=1e-4, atol=1e-6)


def test_collect_activation_stats_removes_hooks_and_leaves_model_untouched(llama):
    layers = get_linear_layers(llama)
    ids = torch.tensor([random_chunks(1)[0]])
    before = llama(ids).logits.clone()
    w0 = snapshot_weights(layers)
    stats_for(llama, layers, random_chunks(8), b_size=2)
    assert no_hooks(llama)
    assert weights_equal(layers, w0)
    torch.testing.assert_close(llama(ids).logits, before)


def test_collect_activation_stats_removes_hooks_on_error(llama):
    layers = get_linear_layers(llama)
    # Force an Error (pass an input ID that is higher than the vocab size).
    bad = [{"input_ids": torch.tensor([[llama.config.vocab_size]]), "attention_mask": torch.tensor([[1]])}]
    with pytest.raises(IndexError):
        collect_activation_stats(llama, layers, bad)
    assert no_hooks(llama)


def test_activation_stats_add_and_save_load_roundtrip(llama, tmp_path):
    layers = get_linear_layers(llama)
    A, B = random_chunks(8, seed=1), random_chunks(8, seed=2)
    stats_a, stats_b, stats_ab = (stats_for(llama, layers, c, 2) for c in (A, B, A + B))
    stats_sum = stats_a + stats_b
    for k in layers:
        assert stats_sum.count[k] == stats_ab.count[k]
        torch.testing.assert_close(stats_sum.sum_sq[k], stats_ab.sum_sq[k], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(stats_sum.sum[k], stats_ab.sum[k], rtol=1e-5, atol=1e-5)
    stats_sum.save(tmp_path / "stats_sum.pt")
    stats_load = ActivationStats.load(tmp_path / "stats_sum.pt")
    assert all(torch.equal(stats_sum.sum_sq[k], stats_load.sum_sq[k]) for k in layers)


def test_combine_stats_balanced_weights_corpora_equally():
    a = single_layer_stats(sum_sq=1.0, count=1, max_abs=1.0, sum_=1.0)
    b = single_layer_stats(sum_sq=3.0, count=128, max_abs=4.0, sum_=-8.0)
    pooled, balanced = combine_stats([a, b], "pooled"), combine_stats([a, b], "balanced")
    assert pooled.mean_sq("layer").item() == pytest.approx((1 + 3) / 129)
    assert balanced.mean_sq("layer").item() == pytest.approx((1 / 1 + 3 / 128) / 2)
    assert pooled.mean("layer").item() == pytest.approx((1 - 8) / 129)
    assert balanced.mean("layer").item() == pytest.approx((1 / 1 - 8 / 128) / 2)


def random_stats(gen, n_layers=3, d=8, max_count=200):
    layers = [f"l{i}" for i in range(n_layers)]
    count = {k: int(torch.randint(1, max_count, (), generator=gen)) for k in layers}
    lin = {k: torch.randn(d, generator=gen, dtype=torch.float64) * count[k] for k in layers}
    sq = {k: torch.rand(d, generator=gen, dtype=torch.float64) * count[k] for k in layers}
    mx = {k: torch.rand(d, generator=gen) for k in layers}
    return ActivationStats(sq, lin, count, mx, max(count.values()))


@pytest.mark.parametrize("mode", ["balanced", "pooled"])
@pytest.mark.parametrize("n", [2, 3, 7])
def test_stats_pool_leave_one_out_matches_combine_stats(mode, n):
    gen = torch.Generator().manual_seed(n)
    stats = [random_stats(gen) for _ in range(n)]
    pool = StatsPool(stats, mode)
    for i, s in enumerate(stats):
        loo, direct = pool.without(s), combine_stats([t for j, t in enumerate(stats) if j != i], mode)
        assert loo.count == direct.count and loo.n_tokens == direct.n_tokens
        for k in s.sum_sq:
            torch.testing.assert_close(loo.mean(k), direct.mean(k), rtol=1e-10, atol=1e-12)
            torch.testing.assert_close(loo.mean_sq(k), direct.mean_sq(k), rtol=1e-10, atol=1e-12)
    everyone = pool.without(None)
    direct = combine_stats(stats, mode)
    for k in stats[0].sum_sq:
        torch.testing.assert_close(everyone.mean(k), direct.mean(k), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(pool.without(None).sum["l0"], everyone.sum["l0"], rtol=0, atol=0)


def test_stats_pool_rejects_non_members_and_empty_result():
    gen = torch.Generator().manual_seed(0)
    a, b = random_stats(gen), random_stats(gen)
    with pytest.raises(ValueError):
        StatsPool([a]).without(b)
    with pytest.raises(ValueError):
        StatsPool([a]).without(a)


def test_importance_scores_axis_linear_vs_conv1d(llama, gpt2):
    # weight [out, in]
    linear = llama.model.layers[0].mlp.down_proj
    r = torch.arange(linear.in_features, dtype=torch.float64)
    torch.testing.assert_close(importance_scores(linear, r), linear.weight.abs() * r.float()[None, :])
    # Conv1D weight [in, out]
    conv = gpt2.transformer.h[0].mlp.c_proj
    r = torch.arange(conv.weight.shape[0], dtype=torch.float64)
    torch.testing.assert_close(importance_scores(conv, r), conv.weight.abs() * r.float()[:, None])


def test_directional_scores_axis_and_sign(llama, gpt2):
    linear = llama.model.layers[0].mlp.down_proj
    d = torch.linspace(-1, 1, linear.in_features, dtype=torch.float64)
    torch.testing.assert_close(directional_scores(linear, d), linear.weight * d.float()[None, :])
    conv = gpt2.transformer.h[0].mlp.c_proj
    d = torch.linspace(-1, 1, conv.weight.shape[0], dtype=torch.float64)
    torch.testing.assert_close(directional_scores(conv, d), conv.weight * d.float()[:, None])
