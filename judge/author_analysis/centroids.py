import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .__main__ import load_capture, read_scores, read_sources
from .scores import build_arrays


def centroid_cosines(gram, memberships):
    """Cosine to each group centroid, subtracting each author's own contribution."""
    groups = np.eye(memberships.max() + 1)[memberships]
    dot = gram @ groups
    own = groups * gram.diagonal()[:, None]
    centroid_norm_sq = (groups * dot).sum(axis=0) - 2 * groups * dot + own
    denominator = np.sqrt(np.maximum(gram.diagonal()[:, None] * centroid_norm_sq, 0))
    return np.divide(dot - own, denominator, out=np.full_like(dot, np.nan), where=denominator > 0)


def summarize(gram, memberships):
    cosines = centroid_cosines(gram, memberships)
    n = memberships.max() + 1
    matrix = np.stack([np.nanmean(cosines[memberships == group], axis=0) for group in range(n)])
    diagonal = matrix.diagonal().mean()
    off = matrix[~np.eye(n, dtype=bool)].mean()
    return matrix, float(diagonal - off), float(np.mean(np.argmax(cosines, axis=1) == memberships))


def main():
    parser = argparse.ArgumentParser()
    for name in ("groups", "split", "scores", "lookup", "sources", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=24)
    parser.add_argument("--position", choices=("last", "mean"), default="last")
    args = parser.parse_args()
    with args.groups.open() as file:
        group_lookup = {row["author"]: int(row["reference_cluster"]) for row in csv.DictReader(file)}
    methods, authors, questions, traits, _, delta = build_arrays(
        read_scores(args.scores), json.loads(args.lookup.read_text()))
    split = json.loads(args.split.read_text())
    heldout = split["heldout_questions"]
    positions = [questions.index(q) for q in heldout]
    memberships = np.array([group_lookup[author] - 1 for author in authors])
    n_groups = np.bincount(memberships)
    if min(n_groups) < 2:
        raise ValueError("Leave-one-author-out centroids require at least two authors per group")
    rng = np.random.default_rng(4705)
    permutations = [rng.permutation(memberships) for _ in range(999)]
    sources = read_sources(args.sources, methods)
    matrices, results = {}, {}
    for method in methods:
        capture, _ = load_capture(*sources[method], authors, heldout, args.layer, args.position)
        flattened = capture.reshape(len(authors), -1).astype(np.float64)
        gram = flattened @ flattened.T
        matrix, gap, accuracy = summarize(gram, memberships)
        null = np.array([summarize(gram, shuffled)[1:] for shuffled in permutations])
        matrices[method] = matrix
        results[method] = {"centroid_gap": gap, "nearest_centroid_accuracy": accuracy,
                           "shuffled_accuracy": float(null[:, 1].mean()),
                           "gap_permutation_p": float((1 + (null[:, 0] >= gap).sum()) / (len(null) + 1))}
    args.out.mkdir(exist_ok=False)
    group_labels = [f"G{i + 1} (n={size})" for i, size in enumerate(n_groups)]
    rows = (len(methods) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(10, 4.5 * rows), layout="constrained", squeeze=False)
    for ax in list(axes.flat)[len(methods):]:
        ax.set_visible(False)
    limit = max(np.abs(matrix).max() for matrix in matrices.values())
    for ax, (method, matrix) in zip(axes.flat, matrices.items()):
        im = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set(xticks=range(len(n_groups)), yticks=range(len(n_groups)), xticklabels=group_labels,
               yticklabels=group_labels, title=method, xlabel="Activation centroid", ylabel="Behavioral group")
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(matrix[i, j]) > .6 * limit else "black",
                    fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=axes, label="Mean cosine similarity")
    fig.suptitle("Behavioral groups and held-out activation centroids")
    fig.savefig(args.out / "cluster-activation-centroids.png", dpi=180)
    plt.close(fig)

    reference = methods.index(split["reference"])
    keep = [i for i, trait in enumerate(traits) if trait not in split["excluded"]]
    profiles = delta[reference][:, positions][:, :, keep].mean(axis=1)
    group_profiles = np.stack([profiles[memberships == group].mean(axis=0) for group in range(len(n_groups))])
    displayed = np.ptp(group_profiles, axis=0).argsort()[-10:][::-1]
    shown = group_profiles[:, displayed]
    limit = np.abs(shown).max()
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    im = ax.imshow(shown, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set(xticks=range(len(displayed)), yticks=range(len(n_groups)), yticklabels=group_labels,
           title="Held-out judged behavior by group · 10 largest between-group ranges")
    ax.set_xticklabels([traits[keep[i]].replace("_", " ") for i in displayed], rotation=40, ha="right")
    fig.colorbar(im, ax=ax, label="Mean change vs. baseline")
    fig.savefig(args.out / "cluster-behavior-profiles.png", dpi=180)
    plt.close(fig)
    (args.out / "summary.json").write_text(json.dumps({"sizes": n_groups.tolist(), "methods": results}, indent=2) + "\n")
    with (args.out / "centroid-similarities.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "behavioral_group", "activation_group", "mean_cosine"])
        for method, matrix in matrices.items():
            writer.writerows((method, i + 1, j + 1, matrix[i, j]) for i, j in np.ndindex(matrix.shape))


if __name__ == "__main__":
    main()
