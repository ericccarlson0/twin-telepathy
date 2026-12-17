"""Group author responses on development questions and test on held-out questions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, leaves_list, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

from .profiles import heatmap
from .scores import build_arrays
from .__main__ import read_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "lookup", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--reference", default="activation")
    parser.add_argument("--internal", type=Path, help="NPZ with authors, methods, and distances (method × author × author)")
    parser.add_argument("--split", type=Path, help="Reuse an exact development/held-out question split")
    args = parser.parse_args()
    lookup = json.loads(args.lookup.read_text())
    methods, authors, questions, traits, _, delta = build_arrays(read_scores(args.scores), lookup)
    keep = [i for i, trait in enumerate(traits) if trait not in args.exclude]
    delta = delta[..., keep]
    if not np.isfinite(delta).all():
        raise ValueError("Clustering requires a complete matched panel for the selected traits.")
    rng = np.random.default_rng(4705)
    if args.split:
        split = json.loads(args.split.read_text())
        dev, test = ([questions.index(q) for q in split[key]] for key in ("development_questions", "heldout_questions"))
        if not dev or not test or sorted(dev + test) != list(range(len(questions))):
            raise ValueError("Question split must partition the scored questions exactly once")
    else:
        dev, test = np.array_split(rng.permutation(len(questions)), 2)
    reference = methods.index(args.reference)
    dev_profiles = delta[:, :, dev].mean(axis=2)
    held = delta[:, :, test].mean(axis=2)
    tree = linkage(dev_profiles[reference], method="average")
    groups = cut_tree(tree, n_clusters=[5]).ravel()
    order = leaves_list(tree)
    labels = [authors[i].split("--")[0] for i in order]
    tagged = [f"{groups[i]+1} · {label}" for i, label in zip(order, labels)]
    pairs = np.triu_indices(len(authors), 1)
    within = groups[pairs[0]] == groups[pairs[1]]
    result = {}
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "groups.csv").open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["author", "reference_cluster"])
        writer.writerows((authors[i], groups[i] + 1) for i in order)
    observed = [pdist(profile) for profile in held]
    scale = max(x.max() for x in observed)
    for method, array, distances in zip(methods, delta, observed):
        matrix = squareform(distances)
        heatmap(args.out / f"{method}-heldout.png", matrix[np.ix_(order, order)], tagged, tagged,
                f"{method} · held-out author distances", vmax=scale)
        stability = np.zeros_like(matrix)
        for _ in range(100):
            sample = rng.choice(dev, size=len(dev), replace=True)
            fit = linkage(array[:, sample].mean(axis=1), method="average")
            membership = cut_tree(fit, n_clusters=[5]).ravel()
            stability += membership[:, None] == membership[None, :]
        heatmap(args.out / f"{method}-co-clustering.png", stability[np.ix_(order, order)] / 100, tagged, tagged,
                f"{method} · development co-clustering frequency", vmax=1)
        result[method] = {"within": float(distances[within].mean()), "between": float(distances[~within].mean())}
    group_profiles = np.stack([held[reference, groups == group].mean(axis=0) for group in np.unique(groups)])
    heatmap(args.out / "reference-cluster-profiles.png", group_profiles, [traits[i] for i in keep],
            [f"Group {group+1}" for group in np.unique(groups)], f"{args.reference} groups · held-out mean deltas", cmap="RdBu_r")
    if args.internal:
        import matplotlib.pyplot as plt
        data = np.load(args.internal)
        if list(data["authors"]) != authors:
            raise ValueError("Internal author order does not match scored authors")
        for method, matrix in zip(data["methods"], data["distances"]):
            if method not in methods or matrix.shape != (len(authors), len(authors)):
                raise ValueError("Internal method or distance matrix does not match scored panel")
            behavioral = observed[methods.index(method)]
            internal = matrix[pairs]
            x, y = rankdata(behavioral), rankdata(internal)
            rho = np.corrcoef(x, y)[0, 1]
            ranks = squareform(y)
            null = []
            for _ in range(999):
                perm = rng.permutation(len(authors))
                null.append(np.corrcoef(x, ranks[np.ix_(perm, perm)][pairs])[0, 1])
            result[method]["internal_spearman"] = float(rho)
            result[method]["permutation_p"] = float((1 + np.sum(np.abs(null) >= abs(rho))) / 1000)
            result[method]["internal_within"] = float(internal[within].mean())
            result[method]["internal_between"] = float(internal[~within].mean())
            heatmap(args.out / f"{method}-internal.png", matrix[np.ix_(order, order)], tagged, tagged,
                    f"{method} · internal author distances")
            fig, ax = plt.subplots()
            ax.scatter(behavioral, internal, s=9, alpha=.3)
            ax.set(xlabel="Held-out behavioral distance", ylabel="Internal distance", title=f"{method} · ρ={rho:.2f}")
            fig.tight_layout()
            fig.savefig(args.out / f"{method}-distance-comparison.png", dpi=180)
            plt.close(fig)
    (args.out / "summary.json").write_text(json.dumps({
        "reference": args.reference, "development_questions": [questions[i] for i in dev],
        "heldout_questions": [questions[i] for i in test], "excluded": args.exclude,
        "heldout_group_distances": result,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
