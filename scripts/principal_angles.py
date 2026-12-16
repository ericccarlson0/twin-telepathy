#!/usr/bin/env python
"""Principal angles between methods' top-k author factors: for each condition, the books' scores on the top --k PCs
of its centered Gram matrix (from scripts/similarity.py's matrices_<position>_<pooling>.npz); for each pair of
conditions, the cosines of the principal angles between the two score subspaces (canonical correlations), largest
first, each with a permutation p (one side's books shuffled). Writes to --out (default <runs>/similarity/angles):
angles.csv, variance.csv, tables.md."""
import argparse
from pathlib import Path

import numpy as np
import torch

from twin.similarity import POOLINGS, POSITIONS, principal_angles_p, top_scores, write_csv


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out or Path(args.runs) / "similarity" / "angles")
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(args.seed)
    angles, variance = [], []
    md = [f"# Principal angles between methods' top-{args.k} author factors: {args.runs}", "",
          "Cells: cosines of the principal angles (1 = a shared factor, largest first), permutation p over books "
          f"(* < 0.05, ** < 0.01, *** < 0.001; {args.n_perm} permutations). Variance: each condition's top-{args.k} "
          "PCs' share of its author variance.", ""]
    for position in POSITIONS:
        for pooling in POOLINGS:
            m = np.load(Path(args.runs) / "similarity" / f"matrices_{position}_{pooling}.npz")
            names = m["conditions"].tolist()
            scores = {}
            for n, k in zip(names, torch.from_numpy(m["gram"])):
                scores[n], frac = top_scores(k, args.k)
                variance.append({"position": position, "pooling": pooling, "condition": n,
                                 **{f"pc{i + 1}": f.item() for i, f in enumerate(frac)}})
            md += [f"## {position}, {pooling}", "", "| condition | variance |", "|---|---|"]
            md += [f"| {v['condition']} | " + " / ".join(f"{v[f'pc{i + 1}']:.2f}" for i in range(args.k)) + " |"
                   for v in variance[-len(names):]]
            cell = {}
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    cos, p = principal_angles_p(scores[a], scores[b], args.n_perm, g)
                    angles.append({"position": position, "pooling": pooling, "a": a, "b": b,
                                   **{f"cos{j + 1}": c for j, c in enumerate(cos)},
                                   **{f"p{j + 1}": q for j, q in enumerate(p)}})
                    cell[a, b] = cell[b, a] = " / ".join(f"{c:.2f}{stars(q)}" for c, q in zip(cos, p))
            md += ["", "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
            md += [f"| {a} | " + " | ".join("—" if a == b else cell[a, b] for b in names) + " |" for a in names]
            md.append("")
    write_csv(out / "angles.csv", angles)
    write_csv(out / "variance.csv", variance)
    (out / "tables.md").write_text("\n".join(md))
    print("wrote", out)


if __name__ == "__main__":
    main()
