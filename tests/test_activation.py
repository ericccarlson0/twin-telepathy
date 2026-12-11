import torch

from conftest import random_chunks
from twin.activation import residual_modules, steer, steering_vectors
from twin.data import make_batches
from twin.importance import ActivationStats, collect_activation_stats


def test_residual_stats_are_decoder_layer_outputs(llama):
    chunks = random_chunks(5, seed=1)
    stats = collect_activation_stats(llama, residual_modules(llama), make_batches(chunks, 2, 257))
    n = len(llama.model.layers)
    assert set(stats.layer_names) == {f"resid.{i}" for i in range(n)}
    with torch.no_grad():
        hs = [llama(input_ids=torch.tensor([c]), output_hidden_states=True).hidden_states for c in chunks]
    for i in range(n - 1):  # HF's last hidden state is after the final norm; ours is before it
        expected = torch.cat([h[i + 1][0] for h in hs]).double().mean(0)
        torch.testing.assert_close(stats.mean(f"resid.{i}"), expected, rtol=1e-4, atol=1e-5)


def test_steering_vectors_subtract_mean_of_others():
    means = {"a": torch.tensor([3.0, 0.0]), "b": torch.tensor([1.0, 2.0]), "c": torch.tensor([-1.0, 4.0])}
    stats = {k: ActivationStats(sum={"resid.0": 2 * v.double()}, count={"resid.0": 2}) for k, v in means.items()}
    vecs = steering_vectors(stats, 0)
    torch.testing.assert_close(vecs["a"], torch.tensor([3.0, -3.0]))
    torch.testing.assert_close(vecs["c"], torch.tensor([-3.0, 3.0]))


def test_steer_adds_vector_and_is_removed(llama):
    # read layer 1's input directly: transformers' output_hidden_states records layer outputs before our hook runs
    ids = torch.tensor([random_chunks(1, seed=2)[0]])
    vec = torch.randn(llama.config.hidden_size)
    seen = []
    llama.model.layers[1].input_layernorm.register_forward_pre_hook(lambda m, args: seen.append(args[0].clone()))
    with torch.no_grad():
        before = llama(input_ids=ids).logits
        with steer(llama, 0, vec, 2.0):
            steered = llama(input_ids=ids).logits
        after = llama(input_ids=ids).logits
    torch.testing.assert_close(seen[1], seen[0] + 2.0 * vec)
    assert not torch.allclose(steered, before)
    assert torch.equal(seen[2], seen[0]) and torch.equal(after, before)
