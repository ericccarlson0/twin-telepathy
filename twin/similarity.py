"""Representational similarity between interventions, over authors: debiased linear CKA and RSA (Spearman correlation
between cosine-distance matrices) on each condition's induced activations (the condition's activation minus the
unsteered model's, from the run dirs' activations.json; see capture_prompts).

For a condition, D[b, q] is book b's induced activation at question q. D is centered over books at each question (each
condition's change shared by every book is removed), and every matrix comes from the cross-products
C[q, r] = D[:, q] D[:, r]^T, so that question weights (a bootstrap over questions) cost no pass over the features:
  average:     the books' mean over questions,   Gram sum_{q,r} w_q w_r C[q, r] / (sum w)^2;
  concatenate: the questions side by side,       Gram sum_q w_q C[q, q] / sum w.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import torch

RUN_DIR = re.compile(r"^\d{8}-\d{6}_(weight|activation|lora|gaas_k\d+)_(?:answers|activations)_(.+?)(?:_\d+)?$")
POSITIONS = ("mean", "last")
POOLINGS = ("average", "concatenate")


def condition_name(method: str, condition: str) -> str:
    """weight:rho0.01_a0.1_b0.1, activation:L16_s3, lora."""
    condition = condition.removesuffix("_contrastive")
    return method if condition == method else f"{method}:{condition}"


def load_deltas(roots: str | Path | list, layer: int = 24, position: str = "mean") -> tuple[list[str], dict[str, torch.Tensor], list[str]]:
    """Every per-book condition's induced activations in the run dirs under `roots` with activations.json, at decoder
    layer `layer`'s output and `position` ("mean" or "last"; see capture_prompts), on the questions common to all of
    them (in the first run dir's order). Skips base and the random controls (one per method, the same for every book,
    so nothing to compare across books). GAAS is named by its subspace (gaas-discriminant_k16:L16_s3).
    Returns (books, {condition: [books, questions, d] float64}, questions)."""
    files: dict[Path, dict] = {}

    def acts(path: Path) -> torch.Tensor:
        path = path.resolve()
        if path not in files:
            files[path] = torch.load(path, weights_only=True)
        a = files[path]
        return a[position][:, a["layers"].index(layer)].double()

    rows: dict[str, dict[str, tuple[torch.Tensor, list[str]]]] = {}
    roots = [roots] if isinstance(roots, (str, Path)) else roots
    for run_dir in sorted(d for root in roots for d in Path(root).iterdir()):
        match = RUN_DIR.match(run_dir.name)
        if not match or not (run_dir / "activations.json").exists():
            continue
        method, book = match.groups()
        if method.startswith("gaas"):
            subspace = json.loads((run_dir / "config.json").read_text())["config"]["gaas"]["subspace"]
            method = method.replace("gaas", f"gaas-{subspace}")
        index = json.loads((run_dir / "activations.json").read_text())
        base = acts(run_dir / index["conditions"]["base"])
        for condition, rel in index["conditions"].items():
            if condition == "base" or condition.endswith("_random"):
                continue
            name = condition_name(method, condition)
            assert book not in rows.setdefault(name, {}), f"{name}: two run dirs for {book}"
            rows[name][book] = (acts(run_dir / rel) - base, index["questions"])
    assert rows, f"no run dirs with activations.json in {roots}"
    books = sorted(next(iter(rows.values())))
    for name, by_book in rows.items():
        assert sorted(by_book) == books, f"{name}: books differ from the others"
    asked = [qs for by_book in rows.values() for _, qs in by_book.values()]
    questions = [q for q in asked[0] if all(q in qs for qs in asked)]
    assert questions, "no questions common to all run dirs"
    pick = lambda d, qs: d[[qs.index(q) for q in questions]]
    return books, {name: torch.stack([pick(*by_book[b]) for b in books]) for name, by_book in sorted(rows.items())}, questions


def cross_products(deltas: torch.Tensor) -> torch.Tensor:
    """[books, questions, d] -> C[q, r, a, b] = <D[a, q], D[b, r]>, with D centered over books at each question."""
    centered = deltas - deltas.mean(0, keepdim=True)
    return torch.einsum("aqd,brd->qrab", centered, centered)


def gram(cross: torch.Tensor, pooling: str, weights: torch.Tensor | None = None) -> torch.Tensor:
    """The books' (centered) Gram matrix from cross_products, with the questions averaged or concatenated; `weights`
    (one per question, default 1) are counts, for a bootstrap."""
    w = torch.ones(cross.shape[0], dtype=cross.dtype) if weights is None else weights.to(cross.dtype)
    if pooling == "average":
        return torch.einsum("q,r,qrab->ab", w, w, cross) / w.sum() ** 2
    if pooling == "concatenate":
        return torch.einsum("q,abq->ab", w, cross.diagonal(dim1=0, dim2=1)) / w.sum()
    raise ValueError(pooling)


def cosine_distance(k: torch.Tensor) -> torch.Tensor:
    """1 - cosine similarity between the rows behind the Gram matrix `k`."""
    norm = k.diagonal(dim1=-2, dim2=-1).clamp_min(1e-30).sqrt()
    return 1 - k / (norm[..., :, None] * norm[..., None, :])


def _hsic(k: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
    """Unbiased HSIC estimator (Song et al. 2012) of Gram matrices; `l` may have leading (batch) dims."""
    n = k.shape[-1]
    k = k - torch.diag_embed(k.diagonal(dim1=-2, dim2=-1))
    l = l - torch.diag_embed(l.diagonal(dim1=-2, dim2=-1))
    trace = (k * l).sum((-2, -1))
    sums = k.sum((-2, -1)) * l.sum((-2, -1)) / ((n - 1) * (n - 2))
    rows = (k.sum(-1) * l.sum(-1)).sum(-1) * 2 / (n - 2)
    return (trace + sums - rows) / (n * (n - 3))


def cka(k: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
    """Debiased linear CKA between Gram matrices (of centered features); `l` may be a batch."""
    return _hsic(k, l) / (_hsic(k, k) * _hsic(l, l)).sqrt()


def upper(d: torch.Tensor) -> torch.Tensor:
    i, j = torch.triu_indices(d.shape[-1], d.shape[-1], 1)
    return d[..., i, j]


def _ranks(x: torch.Tensor) -> torch.Tensor:
    return x.argsort(-1).argsort(-1).to(torch.float64)  # distances are continuous: ties are not handled


def rsa(d1: torch.Tensor, d2: torch.Tensor) -> torch.Tensor:
    """Spearman correlation between the upper triangles of distance matrices; `d2` may be a batch."""
    a, b = _ranks(upper(d1)), _ranks(upper(d2))
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))


def permutation_p(stat, x: torch.Tensor, y: torch.Tensor, n_perm: int, generator: torch.Generator,
                  chunk: int = 2000) -> tuple[float, float]:
    """(stat(x, y), one-sided permutation p-value): y's books (rows and columns) shuffled n_perm times."""
    observed = stat(x, y).item()
    n, exceed, done = x.shape[-1], 0, 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        perm = torch.rand(m, n, generator=generator).argsort(-1)
        exceed += int((stat(x, y[perm[:, :, None], perm[:, None, :]]) >= observed).sum())
        done += m
    return observed, (1 + exceed) / (1 + n_perm)


def compare_conditions(cross: dict[str, torch.Tensor], pooling: str, n_perm: int = 10000, n_boot: int = 1000,
                       seed: int = 0) -> tuple[list[dict], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """CKA and RSA between every pair of conditions: the value, its permutation p-value over books, and a 95%
    percentile interval from a bootstrap over questions. Returns (rows, {condition: Gram}, {condition: distances})."""
    g = torch.Generator().manual_seed(seed)
    names = list(cross)
    grams = {n: gram(cross[n], pooling) for n in names}
    dists = {n: cosine_distance(k) for n, k in grams.items()}
    n_questions = next(iter(cross.values())).shape[0]
    boots = []
    for _ in range(n_boot):
        w = torch.bincount(torch.randint(n_questions, (n_questions,), generator=g), minlength=n_questions)
        boots.append({n: gram(cross[n], pooling, w) for n in names})
    measures = {"cka": (cka, lambda k: k), "rsa": (rsa, cosine_distance)}
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for measure, (stat, f) in measures.items():
                value, p = permutation_p(stat, f(grams[a]), f(grams[b]), n_perm, g)
                boot = torch.tensor([stat(f(k[a]), f(k[b])).item() for k in boots], dtype=torch.float64)
                lo, hi = boot.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist() if boots \
                    else (float("nan"),) * 2
                rows.append({"pooling": pooling, "measure": measure, "a": a, "b": b, "value": value, "p": p,
                             "ci_lo": lo, "ci_hi": hi})
    return rows, grams, dists


def delta_norms(deltas: torch.Tensor) -> dict[str, float]:
    """Sizes of a condition's induced activations ([books, questions, d]): `delta` the mean norm over books and
    questions; `shared` the norm of the mean over books (removed by centering); `author` the mean norm of each book's
    deviation from it (what CKA and RSA compare); both on the average over questions."""
    avg = deltas.mean(1)
    shared = avg.mean(0)
    return {"delta": deltas.norm(dim=-1).mean().item(), "shared": shared.norm().item(),
            "author": (avg - shared).norm(dim=-1).mean().item()}


def average_linkage(dist: torch.Tensor, ks) -> dict[int, list[int]]:
    """Agglomerative clustering (average linkage) on a distance matrix; labels at each k in `ks`."""
    clusters = [[i] for i in range(dist.shape[0])]
    out = {}
    while len(clusters) > 1:
        if len(clusters) in ks:
            labels = [0] * dist.shape[0]
            for c, members in enumerate(sorted(clusters)):
                for i in members:
                    labels[i] = c
            out[len(clusters)] = labels
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = dist[clusters[i]][:, clusters[j]].mean().item()
                if best is None or d < best[0]:
                    best = (d, i, j)
        _, i, j = best
        clusters[i] += clusters.pop(j)
    return out


def ari(a: list[int], b: list[int]) -> float:
    """Adjusted Rand index between two labelings."""
    a, b = torch.tensor(a), torch.tensor(b)
    table = torch.zeros(int(a.max()) + 1, int(b.max()) + 1, dtype=torch.float64)
    table.index_put_((a, b), torch.ones(len(a), dtype=torch.float64), accumulate=True)
    pairs = lambda x: (x * (x - 1) / 2).sum()
    index, ra, rb, total = pairs(table), pairs(table.sum(1)), pairs(table.sum(0)), len(a) * (len(a) - 1) / 2
    expected = ra * rb / total
    return ((index - expected) / ((ra + rb) / 2 - expected)).item()


def silhouette(dist: torch.Tensor, labels: list[int]) -> float:
    """Mean silhouette of a labeling on a distance matrix (0 for singletons)."""
    labels = torch.tensor(labels)
    scores = []
    for i in range(len(labels)):
        own = labels == labels[i]
        if own.sum() == 1:
            scores.append(0.0)
            continue
        a = dist[i][own].sum() / (own.sum() - 1)
        b = min(dist[i][labels == c].mean() for c in labels.unique() if c != labels[i])
        scores.append(((b - a) / max(a, b)).item())
    return sum(scores) / len(scores)


def top_scores(k: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The books' scores on the top `n` PCs of a centered Gram matrix: (orthonormal [books, n], variance fractions)."""
    values, vectors = torch.linalg.eigh(k)
    return vectors[:, -n:].flip(-1), values[-n:].flip(-1) / values.sum()


def principal_cosines(ua: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
    """Cosines of the principal angles between the column spaces of orthonormal ua and ub (canonical correlations
    between the two sets of scores), largest first; ub may be a batch."""
    return torch.linalg.svdvals(ua.T @ ub)


def principal_angles_p(ua: torch.Tensor, ub: torch.Tensor, n_perm: int,
                       generator: torch.Generator) -> tuple[list[float], list[float]]:
    """(the cosines, a permutation p for each: ub's books shuffled)."""
    observed = principal_cosines(ua, ub)
    perm = torch.rand(n_perm, ub.shape[0], generator=generator).argsort(-1)
    null = principal_cosines(ua, ub[perm])
    return observed.tolist(), ((1 + (null >= observed).sum(0)) / (1 + n_perm)).tolist()


def write_csv(path: str | Path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
