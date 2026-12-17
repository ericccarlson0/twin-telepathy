#!/usr/bin/env python
"""Clusters of books within each method, on the cosine distances between books' induced activations (books as rows,
centered over books at each question; twin/similarity.py), at each position and pooling over questions. Reliability:
correlation of the books' distances between random halves of the questions (Spearman-Brown corrected to all of them).
For k in --ks: average-linkage clusters, silhouette, and stability (ARI between the halves' clusterings). Writes to
--out (default <runs>/similarity/clusters): summary.csv, clusters.csv, neighbors.csv, tables.md."""
import argparse
from pathlib import Path

import torch

from twin.similarity import (POOLINGS, POSITIONS, ari, average_linkage, cosine_distance, cross_products, gram,
                             load_deltas, silhouette, upper, write_csv)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="more run roots (e.g. GAAS), on the common questions")
    ap.add_argument("--out")
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--ks", type=int, nargs="+", default=list(range(2, 9)))
    ap.add_argument("--n-split", type=int, default=20)
    ap.add_argument("--n-neighbors", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out or Path(args.runs) / "similarity" / "clusters")
    out.mkdir(parents=True, exist_ok=True)
    summary, clusters, neighbors = [], [], []
    md = [f"# Clusters of books within each method: {', '.join([args.runs, *args.extra])}, layer {args.layer}", "",
          "reliability: books' distances, split halves of the questions (Spearman-Brown). "
          "Per k: silhouette / stability (ARI between halves).", ""]
    for position in POSITIONS:
        books, deltas, questions = load_deltas([args.runs, *args.extra], args.layer, position)
        n_q = len(questions)
        g = torch.Generator().manual_seed(args.seed)
        halves = []
        for _ in range(args.n_split):
            w = torch.zeros(n_q)
            w[torch.randperm(n_q, generator=g)[: n_q // 2]] = 1
            halves.append(w)
        for pooling in POOLINGS:
            md += [f"## {position}, {pooling}", "",
                   "| method | reliability | " + " | ".join(f"k={k}" for k in args.ks) + " |",
                   "|---" * (len(args.ks) + 2) + "|"]
            for name, d in deltas.items():
                cross = cross_products(d)
                dist = cosine_distance(gram(cross, pooling))
                labels = average_linkage(dist, args.ks)
                rs, stab = [], {k: [] for k in args.ks}
                for w in halves:
                    da = cosine_distance(gram(cross, pooling, w))
                    db = cosine_distance(gram(cross, pooling, 1 - w))
                    rs.append(torch.corrcoef(torch.stack([upper(da), upper(db)]))[0, 1].item())
                    la, lb = average_linkage(da, args.ks), average_linkage(db, args.ks)
                    for k in args.ks:
                        stab[k].append(ari(la[k], lb[k]))
                r = sum(rs) / len(rs)
                rel = 2 * r / (1 + r)
                cells = []
                for k in args.ks:
                    s, st = silhouette(dist, labels[k]), sum(stab[k]) / len(stab[k])
                    sizes = "/".join(map(str, sorted(torch.bincount(torch.tensor(labels[k])).tolist(), reverse=True)))
                    summary.append({"position": position, "pooling": pooling, "condition": name, "reliability": rel,
                                    "k": k, "silhouette": s, "stability": st, "sizes": sizes})
                    clusters += [{"position": position, "pooling": pooling, "condition": name, "k": k, "book": b,
                                  "cluster": c} for b, c in zip(books, labels[k])]
                    cells.append(f"{s:.2f} / {st:.2f} ({sizes})")
                md.append(f"| {name} | {rel:.2f} | " + " | ".join(cells) + " |")
                for i, b in enumerate(books):
                    order = [j for j in dist[i].argsort().tolist() if j != i][: args.n_neighbors]
                    neighbors.append({"position": position, "pooling": pooling, "condition": name, "book": b,
                                      **{f"n{m + 1}": f"{books[j]} ({dist[i, j]:.2f})" for m, j in enumerate(order)}})
            md.append("")
    write_csv(out / "summary.csv", summary)
    write_csv(out / "clusters.csv", clusters)
    write_csv(out / "neighbors.csv", neighbors)
    (out / "tables.md").write_text("\n".join(md))
    print("wrote", out)


if __name__ == "__main__":
    main()
