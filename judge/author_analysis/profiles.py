"""Analyze an ordinal judge export with any set of factor IDs."""

import argparse
import csv
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


from .scores import average, build_arrays, prompt_share
from .__main__ import read_scores


def cosine(left, right, min_traits):
    left = left[:, None, :]
    right = right[None, :, :]
    observed = np.isfinite(left) & np.isfinite(right)
    x, y = np.where(observed, left, 0), np.where(observed, right, 0)
    norm = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return np.divide((x * y).sum(axis=-1), norm, out=np.full_like(norm, np.nan),
                     where=(norm > 0) & (observed.sum(axis=-1) >= min_traits))


def split_results(array, families, repeats, seed):
    rng = np.random.default_rng(seed)
    unique = np.unique(families)
    if len(unique) < 2:
        raise ValueError("At least two question families are required")
    rows = []
    min_traits = min(3, array.shape[-1])
    off_diagonal = ~np.eye(array.shape[1], dtype=bool)
    for _ in range(repeats):
        first = rng.permutation(unique)[:len(unique) // 2]
        mask = np.isin(families, first)
        a, b = average(array[:, :, mask], axis=2), average(array[:, :, ~mask], axis=2)
        # Remove each method's average profile using only authors in that half.
        a -= average(a, axis=1)[:, None, :]
        b -= average(b, axis=1)[:, None, :]
        for method in range(len(a)):
            similarity = cosine(a[method], b[method], min_traits)
            diagonal = np.diag(similarity)
            others = similarity[off_diagonal]
            rows.append((method, int(mask.sum()), int((~mask).sum()), average(diagonal),
                         average(others), int(np.isfinite(diagonal).sum()), int(np.isfinite(others).sum())))
    return rows


def cluster_agreement(profiles, clusters):
    from scipy.cluster.hierarchy import cut_tree, linkage

    complete = [np.isfinite(profile).all(axis=0) for profile in profiles]
    usable = min(int(mask.sum()) for mask in complete)
    if not usable or len(profiles[0]) <= clusters:
        return [np.nan] * (len(profiles) - 1), usable
    pairs = np.triu_indices(len(profiles[0]), 1)
    memberships = []
    for profile, mask in zip(profiles, complete):
        tree = linkage(profile[:, mask], method="average", metric="euclidean")
        labels = cut_tree(tree, n_clusters=[clusters]).ravel()
        memberships.append(labels[pairs[0]] == labels[pairs[1]])
    base = memberships[-1]
    return [float((other & base).sum() / (other | base).sum()) if (other | base).any()
            else np.nan for other in memberships[:-1]], usable


def heatmap(out, matrix, xlabels, ylabels, title, *, vmax=None, cmap="viridis"):
    fig, ax = plt.subplots(figsize=(max(6, len(xlabels) * .28), max(3.5, len(ylabels) * .25)))
    if cmap == "RdBu_r" and vmax is None:
        vmax = np.nanmax(np.abs(matrix)) if np.isfinite(matrix).any() else 1
        vmax = max(vmax, .01)
    chart = ax.imshow(matrix, aspect="auto", cmap=cmap, vmax=vmax,
                      vmin=-vmax if cmap == "RdBu_r" else 0)
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=60, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_title(title)
    fig.colorbar(chart, ax=ax, shrink=.82)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_csv(path, header, rows):
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--lookup", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt-tags", type=Path)
    parser.add_argument("--aliases", type=Path, help="JSON mapping factor ID to prompt-exception cues")
    parser.add_argument("--quality", nargs="*", default=[], help="Optional quality factor IDs")
    parser.add_argument("--splits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=4705)
    parser.add_argument("--clusters", type=int, default=5)
    args = parser.parse_args()
    if args.splits < 1 or args.clusters < 2:
        parser.error("Use at least one split and two clusters")
    lookup = json.loads(args.lookup.read_text())
    scores = read_scores(args.scores)
    if set(scores) - set(lookup):
        raise ValueError("Scores contain response IDs missing from lookup")
    methods, authors, questions, traits, raw, delta = build_arrays(scores, lookup)
    if not np.isfinite(delta).any():
        raise ValueError("No matched baseline scores")
    unknown_quality = set(args.quality) - set(traits)
    if unknown_quality:
        parser.error(f"Unknown quality factors: {sorted(unknown_quality)}")
    tags = {} if args.prompt_tags is None else {
        item["question"]: item for item in json.loads(args.prompt_tags.read_text())["prompts"]
    }
    aliases = {} if args.aliases is None else json.loads(args.aliases.read_text())
    aliases = {trait: set(cues) for trait, cues in aliases.items()}
    families = np.array([tags.get(q, {}).get("task_family") or q for q in questions])
    expected = np.array([[bool(aliases.get(trait, set()) & set(tags.get(q, {}).get("prompt_expected_cues", [])))
                          for trait in traits] for q in questions])
    clean_delta = np.where(expected, np.nan, delta)
    qids = [tags.get(q, {}).get("prompt_id", f"q{index + 1:02d}") for index, q in enumerate(questions)]
    groups = [
        ("raw", raw),
        ("delta", delta),
        ("delta_without_expected", clean_delta),
    ] if expected.any() else [("raw", raw), ("delta", delta)]
    if args.quality and len(args.quality) < len(traits):
        keep = np.array([trait not in args.quality for trait in traits])
        groups.append(("delta_without_quality", np.where(keep, delta, np.nan)))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "summary.json").write_text(json.dumps({
        "scores": str(args.scores), "lookup": str(args.lookup), "methods": methods, "authors": len(authors),
        "questions": len(questions), "families": len(set(families)), "tagged_questions": sum(q in tags for q in questions),
        "traits": len(traits), "excluded_question_trait_cells": int(expected.sum()), "aliases": {k: sorted(v) for k,v in aliases.items()},
        "nonmissing_raw": int(np.isfinite(raw).sum()), "nonmissing_delta": int(np.isfinite(delta).sum()),
        "seed": args.seed, "splits": args.splits, "clusters": args.clusters,
    }, indent=2) + "\n")
    write_csv(args.out / "questions.csv", ["id", "family", "question"], zip(qids, families, questions))
    write_csv(args.out / "prompt-dependence.csv", ["input", "trait", "variance_share"],
              ((name, trait, share) for name, array in groups for trait, share in zip(traits, prompt_share(array))))
    heatmap(args.out / "prompt-dependence.png", np.stack([prompt_share(array) for _, array in groups]).T,
            [name.replace("_", " ") for name, _ in groups], traits, "Variation explained by question", vmax=1)
    heatmap(args.out / "question-deltas.png", average(delta, axis=(0, 1)).T, qids, traits,
            "Mean matched baseline delta by question", cmap="RdBu_r")

    stability = [(name, *row) for name, array in groups for row in split_results(array, families, args.splits, args.seed)]
    write_csv(args.out / "split-half.csv",
              ["input", "method", "questions_a", "questions_b", "same_author_cosine", "different_author_cosine",
               "same_pairs", "different_pairs"],
              ((name, methods[m], *rest) for name, m, *rest in stability))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (name, _) in enumerate(groups):
        medians, low, high = [], [], []
        for m in range(len(methods)):
            differences = [sa - da for variant, j, _, _, sa, da, *_ in stability if j == m and variant == name]
            lo, mid, hi = np.nanpercentile(differences, [10, 50, 90])
            medians.append(mid)
            low.append(mid - lo)
            high.append(hi - mid)
        ax.errorbar(np.arange(len(methods)) + (i - (len(groups)-1)/2) * .13, medians,
                    yerr=[low, high], marker="o", linestyle="none", capsize=3, label=name.replace("_", " "))
    ax.axhline(0, color="grey", linewidth=1)
    ax.set_xticks(range(len(methods)), methods)
    ax.set_ylabel("Same-author minus different-author cosine")
    ax.set_title("Split-half profile stability by question family")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "split-half.png", dpi=180)
    plt.close(fig)

    profiles = average(delta, axis=2)
    similarities = np.full((len(methods), len(methods)), np.nan)
    author_method = []
    for m, left in enumerate(profiles):
        for n, right in enumerate(profiles):
            comparison = cosine(left, right, min(3, len(traits)))
            same = average(np.diag(comparison)) if m != n else np.nan
            different = average(comparison[~np.eye(len(authors), dtype=bool)])
            similarities[m, n] = same - different if m != n else np.nan
            author_method.append((methods[m], methods[n], same, different))
    write_csv(args.out / "author-method.csv", ["method_a", "method_b", "same_author_cosine", "different_author_cosine"],
              author_method)
    heatmap(args.out / "author-method.png", similarities, methods, methods,
            "Cross-method similarity advantage for the same author", cmap="RdBu_r")

    # Compare pairwise co-memberships; cluster numbers themselves are arbitrary.
    cluster_profiles = [average(array, axis=2) for _, array in groups]
    cluster_pairs = [(0, 1)] + [(1, j) for j in range(2, len(groups))]
    cluster_names = [f"{groups[a][0].replace('_', ' ')} vs. {groups[b][0].replace('_', ' ')}"
                     for a, b in cluster_pairs]
    agreement = np.empty((len(methods), len(cluster_pairs)))
    cluster_rows = []
    for m, method in enumerate(methods):
        for j, (a, b) in enumerate(cluster_pairs):
            scores_pair, usable = cluster_agreement([cluster_profiles[a][m], cluster_profiles[b][m]], args.clusters)
            agreement[m, j] = scores_pair[0]
            cluster_rows.append((method, cluster_names[j], usable, scores_pair[0]))
    write_csv(args.out / "cluster-sensitivity.csv", ["method", "comparison", "traits", "co_membership_jaccard"], cluster_rows)
    heatmap(args.out / "cluster-sensitivity.png", agreement, cluster_names, methods,
            f"Cluster co-membership agreement at k={args.clusters}", vmax=1)

    if args.quality:
        selected = [traits.index(trait) for trait in args.quality]
        quality = average(raw[..., selected], axis=(1, 2))
        write_csv(args.out / "quality.csv", ["method", "factor", "raw_mean"],
                  ((method, trait, quality[m, j]) for m, method in enumerate(methods)
                   for j, trait in enumerate(args.quality)))
        heatmap(args.out / "quality.png", quality, args.quality, methods,
                "Mean judge-rated response quality factors", vmax=3)


if __name__ == "__main__":
    main()
