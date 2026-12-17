import json

import pytest
import torch

from twin.similarity import (compare_conditions, cosine_distance, cka, condition_name, cross_products, delta_norms,
                             gram, load_deltas, permutation_p, rsa)


def _gram(x):
    x = x - x.mean(0)
    return x @ x.T


def test_cka_is_one_for_rotated_scaled_and_shifted_copies_and_near_zero_for_independent():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(50, 300, generator=g, dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(300, 300, generator=g, dtype=torch.float64))
    assert cka(_gram(x), _gram(3 * x @ q + 5)).item() == pytest.approx(1.0)
    # debiased: about 0 for independent features, even with far more features than books
    y = torch.randn(50, 2560, generator=g, dtype=torch.float64)
    assert abs(cka(_gram(torch.randn(50, 2560, generator=g, dtype=torch.float64)), _gram(y)).item()) < 0.1


def test_rsa_is_one_for_monotone_copies_and_batches():
    g = torch.Generator().manual_seed(1)
    d = cosine_distance(_gram(torch.randn(20, 30, generator=g, dtype=torch.float64)))
    assert rsa(d, d ** 2).item() == pytest.approx(1.0)
    perm = torch.randperm(20, generator=g)
    batch = torch.stack([d, d[perm][:, perm]])
    assert rsa(d, batch)[0].item() == pytest.approx(1.0) and rsa(d, batch)[1].item() < 0.5


def test_permutation_p_is_small_for_shared_structure_and_not_for_none():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(30, 50, generator=g, dtype=torch.float64)
    noise = torch.randn(30, 50, generator=g, dtype=torch.float64)
    _, p = permutation_p(cka, _gram(x), _gram(x + 0.5 * noise), 500, g)
    assert p < 0.01
    _, p = permutation_p(cka, _gram(x), _gram(noise), 500, g)
    assert p > 0.01


def test_grams_from_cross_products_match_direct_pooling():
    g = torch.Generator().manual_seed(3)
    deltas = torch.randn(7, 5, 11, generator=g, dtype=torch.float64)
    cross = cross_products(deltas)
    torch.testing.assert_close(gram(cross, "average"), _gram(deltas.mean(1)))
    torch.testing.assert_close(gram(cross, "concatenate") * 5, _gram(deltas.reshape(7, -1)))
    w = torch.tensor([2, 0, 1, 0, 2])  # a bootstrap draw: question 0 twice, 2 once, 4 twice
    picked = deltas[:, [0, 0, 2, 4, 4]]
    torch.testing.assert_close(gram(cross, "average", w), _gram(picked.mean(1)))
    torch.testing.assert_close(gram(cross, "concatenate", w) * 5, _gram(picked.reshape(7, -1)))


def test_cosine_distance_matches_rows():
    x = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]], dtype=torch.float64)
    d = cosine_distance(x @ x.T)
    torch.testing.assert_close(d, 1 - torch.nn.functional.cosine_similarity(x[:, None], x[None], dim=-1))


def test_compare_conditions_rows_and_intervals():
    g = torch.Generator().manual_seed(4)
    shared = torch.randn(12, 6, 20, generator=g, dtype=torch.float64)
    cross = {"a": cross_products(shared), "b": cross_products(shared + 0.1 * torch.randn(12, 6, 20, generator=g,
                                                                                         dtype=torch.float64)),
             "c": cross_products(torch.randn(12, 6, 20, generator=g, dtype=torch.float64))}
    rows, grams, dists = compare_conditions(cross, "average", n_perm=200, n_boot=50)
    assert [(r["a"], r["b"], r["measure"]) for r in rows][:2] == [("a", "b", "cka"), ("a", "b", "rsa")]
    assert len(rows) == 6 and set(grams) == set(dists) == {"a", "b", "c"}
    ab = next(r for r in rows if (r["a"], r["b"], r["measure"]) == ("a", "b", "cka"))
    ac = next(r for r in rows if (r["a"], r["b"], r["measure"]) == ("a", "c", "cka"))
    assert ab["value"] > 0.9 and ab["p"] < 0.05 and ab["ci_lo"] <= ab["value"] <= ab["ci_hi"]
    assert ac["value"] < ab["value"]


def test_delta_norms_split_shared_and_author_parts():
    deltas = torch.zeros(2, 3, 2, dtype=torch.float64)
    deltas[:, :, 0] = 1.0  # shared by both books
    deltas[0, :, 1], deltas[1, :, 1] = 2.0, -2.0  # each book's own
    norms = delta_norms(deltas)
    assert norms["shared"] == pytest.approx(1.0) and norms["author"] == pytest.approx(2.0)
    assert norms["delta"] == pytest.approx(5 ** 0.5)


def test_load_deltas_subtracts_base_skips_random_and_follows_shared_paths(tmp_path):
    questions = ["q1", "q2"]

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        t = torch.full((2, 2, 3), float(value))
        torch.save({"layers": [16, 24], "last": t.bfloat16(), "mean": t, "n_tokens": [4, 5]}, path)

    first = tmp_path / "20261214-165346_activation_activations_a--one"
    second = tmp_path / "20261214-165400_activation_activations_b--two"
    save(first / "activations" / "base.pt", 1)
    save(first / "activations" / "L24_s3_random.pt", 9)
    for run_dir, value in ((first, 3), (second, 5)):
        save(run_dir / "activations" / "L24_s3_contrastive.pt", value)
        conditions = {"base": "activations/base.pt", "L24_s3_contrastive": "activations/L24_s3_contrastive.pt",
                      "L24_s3_random": "activations/L24_s3_random.pt"}
        if run_dir == second:
            conditions.update(base="../" + first.name + "/activations/base.pt",
                              L24_s3_random="../" + first.name + "/activations/L24_s3_random.pt")
        run_dir.joinpath("activations.json").write_text(json.dumps(
            {"questions": questions, "layers": [16, 24], "conditions": conditions}))
    (tmp_path / "activation").mkdir()  # other dirs in the run root are ignored
    books, deltas, qs = load_deltas(tmp_path, layer=24, position="mean")
    assert books == ["a--one", "b--two"] and qs == questions and list(deltas) == ["activation:L24_s3"]
    assert deltas["activation:L24_s3"].shape == (2, 2, 3)
    assert deltas["activation:L24_s3"][0].unique().tolist() == [2.0]
    assert deltas["activation:L24_s3"][1].unique().tolist() == [4.0]

    # GAAS in another root, on more questions: named by its subspace, both on the common questions
    gaas = tmp_path / "gaas_root"
    for book in ("a--one", "b--two"):
        run_dir = gaas / f"20261217-024635_gaas_k16_answers_{book}"
        for name, value in (("base", 0), ("L16_s3_contrastive", 7)):
            path = run_dir / "activations" / f"{name}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            t = torch.tensor([[[value + q] * 3] for q in range(3)], dtype=torch.float32)  # [3 questions, 1 layer, 3]
            torch.save({"layers": [24], "last": t, "mean": t, "n_tokens": [4] * 3}, path)
        run_dir.joinpath("activations.json").write_text(json.dumps(
            {"questions": ["q0", "q1", "q2"], "layers": [24],
             "conditions": {"base": "activations/base.pt", "L16_s3_contrastive": "activations/L16_s3_contrastive.pt"}}))
        run_dir.joinpath("config.json").write_text(json.dumps({"config": {"gaas": {"subspace": "discriminant"}}}))
    books, deltas, qs = load_deltas([tmp_path, gaas], layer=24, position="mean")
    assert qs == questions and list(deltas) == ["activation:L24_s3", "gaas-discriminant_k16:L16_s3"]
    assert deltas["gaas-discriminant_k16:L16_s3"].shape == (2, 2, 3)
    assert deltas["gaas-discriminant_k16:L16_s3"].unique().tolist() == [7.0]


def test_condition_names():
    assert condition_name("lora", "lora") == "lora"
    assert condition_name("activation", "L16_s3_contrastive") == "activation:L16_s3"
    assert condition_name("weight", "rho0.01_a0.1_b0.1_contrastive") == "weight:rho0.01_a0.1_b0.1"


def test_average_linkage_ari_and_silhouette_on_two_blobs():
    from twin.similarity import ari, average_linkage, silhouette

    g = torch.Generator().manual_seed(6)
    x = torch.cat([torch.randn(6, 5, generator=g) + 10, torch.randn(4, 5, generator=g) - 10]).double()
    dist = torch.cdist(x, x)
    labels = average_linkage(dist, [2, 3])
    assert sorted(torch.bincount(torch.tensor(labels[2])).tolist()) == [4, 6] and len(set(labels[3])) == 3
    assert ari(labels[2], [0] * 6 + [1] * 4) == pytest.approx(1.0)
    assert ari([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(1.0) and ari([0, 1, 0, 1], [0, 0, 1, 1]) < 0
    assert silhouette(dist, labels[2]) > 0.8


def test_principal_angles_find_shared_factors():
    from twin.similarity import principal_angles_p, top_scores

    g = torch.Generator().manual_seed(7)
    shared, a_only, b_only = (torch.randn(50, 1, generator=g, dtype=torch.float64) for _ in range(3))
    noise = lambda: 0.1 * torch.randn(50, 200, generator=g, dtype=torch.float64)
    xa = torch.cat([5 * shared, 3 * a_only], 1) @ torch.randn(2, 200, generator=g, dtype=torch.float64) + noise()
    xb = torch.cat([4 * shared, 3 * b_only], 1) @ torch.randn(2, 200, generator=g, dtype=torch.float64) + noise()
    (ua, fa), (ub, _) = top_scores(_gram(xa), 2), top_scores(_gram(xb), 2)
    torch.testing.assert_close(ua.T @ ua, torch.eye(2, dtype=torch.float64))
    assert fa.sum() > 0.9 and fa[0] >= fa[1]
    cos, p = principal_angles_p(ua, ub, 1000, g)
    assert cos[0] > 0.95 and p[0] < 0.01 and cos[1] < cos[0]
