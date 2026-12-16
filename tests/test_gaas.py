import json

import pytest
import torch

from conftest import random_chunks
from test_activation import QUESTIONS, _chat_tokenizer
from test_memoirs import _bundle
from twin.activation import (collect_gradient_stats, discriminant_basis, gradient_aligned, paired_differences,
                             principal_basis, residual_modules, steer)
from twin.data import make_batches
from twin.importance import collect_activation_stats


def _masks(chunks, seed=0):
    """A context prefix (mask 0), then counted tokens (mask 1), as in a memoir bundle."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for c in chunks:
        n = int(torch.randint(0, len(c) // 2, (1,), generator=g))
        out.append([0] * n + [1] * (len(c) - n))
    return out


def _loglik(model, chunks, masks):
    """Summed log-likelihood of each chunk's counted tokens (but its first), one chunk at a time (no padding)."""
    total = 0.0
    for c, m in zip(chunks, masks):
        lp = model(input_ids=torch.tensor([c])).logits[0, :-1].double().log_softmax(-1)
        keep = torch.tensor(m[1:]).bool()
        total += lp[keep].gather(1, torch.tensor(c[1:])[keep, None]).sum().item()
    return total


def test_gradient_is_the_derivative_of_the_loglik_under_steering(llama):
    model = llama.double()
    chunks = random_chunks(5, seed=4)
    masks = _masks(chunks)
    layers = [0, 1]
    grads = collect_gradient_stats(model, layers, make_batches(chunks, 2, 257, masks), head_rows=7)
    assert grads.n_predicted == sum(sum(m[1:]) for m in masks)
    assert all(p.requires_grad for p in model.parameters())  # restored
    eps = 1e-4
    for L in layers:
        u = torch.randn(model.config.hidden_size, dtype=torch.float64)
        with torch.no_grad(), steer(model, L, u, eps):
            up = _loglik(model, chunks, masks)
        with torch.no_grad(), steer(model, L, u, -eps):
            down = _loglik(model, chunks, masks)
        # rel 1e-4: transformers' RMSNorm computes in float32 even in a float64 model, so the finite difference is noisy
        assert grads.grad_sum[L] @ u == pytest.approx((up - down) / (2 * eps), rel=1e-4)


def test_chunk_means_are_each_chunks_stats_mean(llama):
    chunks = random_chunks(5, seed=5)
    masks = _masks(chunks, seed=1)
    grads = collect_gradient_stats(llama, [0, 1], make_batches(chunks, 2, 257, masks))
    modules = residual_modules(llama)
    for L in (0, 1):
        assert grads.chunk_means[L].shape == (5, llama.config.hidden_size)
        for i, (c, m) in enumerate(zip(chunks, masks)):
            stats = collect_activation_stats(llama, {f"resid.{L}": modules[f"resid.{L}"]},
                                              make_batches([c], 1, 257, [m]))
            torch.testing.assert_close(grads.chunk_means[L][i].double(), stats.mean(f"resid.{L}"),
                                       rtol=1e-4, atol=1e-5)


def test_gradient_aligned_projects_onto_top_components_and_matches_the_norm():
    g = torch.Generator().manual_seed(0)
    basis = torch.linalg.qr(torch.randn(6, 6, generator=g, dtype=torch.float64)).Q
    # chunk means spread most along basis[:, 0], then basis[:, 1]; none along the rest (orthogonal, centered patterns)
    a = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64).repeat(12)
    b = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64).repeat(12)
    coef = torch.stack([10 * a, b], 1)
    chunk_means = (coef @ basis[:, :2].T + 7.0).float()  # the offset is centered away
    grad = (2 * basis[:, 0] - 3 * basis[:, 1] + 5 * basis[:, 4]).float()
    mu = torch.full((6,), 0.5)
    v1 = gradient_aligned(mu, grad, principal_basis(chunk_means, 1))
    v2 = gradient_aligned(mu, grad, principal_basis(chunk_means, 2))
    assert v1.norm().item() == pytest.approx(mu.norm().item()) == pytest.approx(v2.norm().item())
    torch.testing.assert_close(v1, (basis[:, 0] * mu.norm()).float(), rtol=1e-4, atol=1e-5)
    expected = 2 * basis[:, 0] - 3 * basis[:, 1]
    torch.testing.assert_close(v2, (expected / expected.norm() * mu.norm()).float(), rtol=1e-4, atol=1e-5)
    with pytest.raises(AssertionError):
        principal_basis(chunk_means[:2], 2)


def test_discriminant_basis_prefers_directions_with_little_within_book_spread():
    # two books, means at +-(1, 0.5); within each, spread 10 along the first axis, 0.1 along the second
    spread = torch.tensor([[x, y, 0, 0] for x in (-10.0, 10.0) for y in (-0.1, 0.1)])
    mean = torch.tensor([1.0, 0.5, 0, 0])
    chunk_means = {"a": spread + mean, "b": spread - mean}
    lda = discriminant_basis(chunk_means, 1, 1e-6)[0]
    assert lda[1].abs().item() == pytest.approx(1, abs=1e-3)  # S_W^-1 (1, 0.5) is almost the second axis
    between = discriminant_basis(chunk_means, 1, 1.0)[0]  # no within-book weighting: the means' direction
    torch.testing.assert_close(between.abs(), (mean / mean.norm()).double(), rtol=0, atol=1e-6)
    with pytest.raises(AssertionError):
        discriminant_basis(chunk_means, 2, 0.1)


def test_paired_differences_average_repeats_and_drop_unshared_questions():
    rows = {"a": torch.tensor([[1.0, 0], [3.0, 0], [0, 5.0], [7.0, 7.0]]), "b": torch.tensor([[0, 1.0], [0, 2.0]]),
            "c": torch.tensor([[4.0, 4.0]])}
    keys = {"a": ["q", "q", "r", "s"], "b": ["q", "r"], "c": ["q"]}
    d = paired_differences(rows, keys)
    torch.testing.assert_close(d["a"], torch.tensor([[2 - 2.0, 0 - 2.5], [0, 5.0 - 2]]))  # q: mean of its two rows
    torch.testing.assert_close(d["b"], torch.tensor([[0 - 3.0, 1 - 2.0], [0, 2.0 - 5]]))
    torch.testing.assert_close(d["c"], torch.tensor([[4 - 1.0, 4 - 0.5]]))


def test_gaas_answers_steer_with_the_saved_vectors(llama, tokenizer, tmp_path):
    import twin.experiment as ex
    from dataclasses import replace

    from twin.config import ActivationConfig, AnswerConfig, GaasConfig

    chat = _chat_tokenizer(tokenizer)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    books = ["a--one", "b--two", "c--three"]
    _bundle(tmp_path / "memoirs", books, checkpoint=str(model_dir), revision="local")
    cfg = ex.Config(model=str(model_dir), revision="local", data_dir=str(tmp_path / "memoirs"), batch_size=2,
                    activation=ActivationConfig(layers=[0, 1], strengths=[2.0]),
                    gaas=GaasConfig(k=[1, 2], subspace="chunks"),
                    answer=AnswerConfig(max_new_tokens=4, capture=False),
                    run_root=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    run_dirs = ex.answer_gaas_targets(cfg, llama, chat, books[:2], QUESTIONS)
    assert sorted(d.name.split("_", 1)[1] for d in run_dirs) == sorted(
        f"gaas_k{k}_answers_{t}" for k in (1, 2) for t in books[:2])
    for k in (1, 2):
        vecs = torch.load(tmp_path / "runs" / "gaas" / f"vectors_k{k}.pt", weights_only=True)
        assert set(vecs) == {0, 1} and all(set(v) == set(books) for v in vecs.values())
    for d in run_dirs:
        answers = json.loads((d / "answers.json").read_text())["answers"]
        assert set(answers) == {"base", "L0_s2_contrastive", "L1_s2_contrastive"}  # no random control by default
    # cached: a second call does no gradient pass
    logger = ex.RunLogger(cfg.run_root, "again", {})
    books_data, _ = ex.load_bundle(cfg.data_dir, cfg)
    ex.gaas_vectors(cfg, llama, chat, books_data, logger)
    logger.close()
    events = [json.loads(line)["event"] for line in (logger.dir / "events.jsonl").read_text().splitlines()]
    assert "grads_cache_hit" in events and "grads_collected" not in events
    # the discriminant subspace: from the same (cached) gradient files
    sub = replace(cfg, run_root=str(tmp_path / "runs2"), gaas=GaasConfig(k=[1, 2], subspace="discriminant"))
    logger = ex.RunLogger(sub.run_root, "lda", {})
    paths = ex.gaas_vectors(sub, llama, chat, books_data, logger)
    logger.close()
    events = [json.loads(line) for line in (logger.dir / "events.jsonl").read_text().splitlines()]
    assert not any(e["event"] in ("grads_collected", "stats_collected") for e in events)
    vecs = torch.load(paths[2], weights_only=True)
    assert all(set(v) == set(books) for v in vecs.values())
