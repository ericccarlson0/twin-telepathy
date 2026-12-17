#!/usr/bin/env python
"""CKA and RSA between the interventions' induced activations, over authors (twin/similarity.py), from the run dirs
with activations.json under --runs (e.g. runs/pipeline1, runs/pipeline1-base). For each position (mean, last) and pooling
over questions (average: the main result; concatenate: a check), writes to --out (default <runs>/similarity):
  similarity.csv          every pair of conditions: value, permutation p over books, 95% bootstrap interval over questions
  norms.csv               each condition's induced activation sizes (delta, shared by all books, per author)
  matrices_<position>_<pooling>.npz   conditions, books, gram [conditions, books, books] (centered), distance (cosine)
  tables.md               the same, as condition-by-condition tables
  meta.json               the settings"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from twin.monitor import _git_rev
from twin.similarity import (POOLINGS, POSITIONS, compare_conditions, cross_products, delta_norms, load_deltas,
                             write_csv)


def fmt(row: dict) -> str:
    stars = "***" if row["p"] < 0.001 else "**" if row["p"] < 0.01 else "*" if row["p"] < 0.05 else ""
    return f"{row['value']:.2f}{stars} [{row['ci_lo']:.2f}, {row['ci_hi']:.2f}]"


def table(rows: list[dict], names: list[str], measure: str) -> list[str]:
    cell = {(r["a"], r["b"]): fmt(r) for r in rows if r["measure"] == measure}
    cell.update({(b, a): v for (a, b), v in list(cell.items())})
    lines = ["| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for a in names:
        lines.append(f"| {a} | " + " | ".join("—" if a == b else cell[a, b] for b in names) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="dir of run dirs with activations.json")
    ap.add_argument("--extra", nargs="*", default=[], help="more run roots (e.g. GAAS), on the common questions")
    ap.add_argument("--out", help="default: <runs>/similarity")
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out or Path(args.runs) / "similarity")
    out.mkdir(parents=True, exist_ok=True)

    results, norms, md = [], [], [f"# Similarity between interventions: {', '.join([args.runs, *args.extra])}, layer {args.layer}", "",
                                    "Debiased linear CKA and RSA (Spearman over cosine distances) between conditions, "
                                    "over books. Cells: value, permutation p over books (* < 0.05, ** < 0.01, "
                                    f"*** < 0.001; {args.n_perm} permutations), [95% interval, {args.n_boot} "
                                    "bootstraps over questions]. Main result: mean position, average pooling.", ""]
    for position in POSITIONS:
        books, deltas, questions = load_deltas([args.runs, *args.extra], args.layer, position)
        names = list(deltas)
        print(f"{position}: {len(books)} books, {len(questions)} questions, conditions {names}")
        cross = {n: cross_products(d) for n, d in deltas.items()}
        md += [f"## Sizes ({position})", "", "| condition | delta | shared | author |", "|---|---|---|---|"]
        for n, d in deltas.items():
            row = {"position": position, "condition": n, **delta_norms(d)}
            norms.append(row)
            md.append(f"| {n} | {row['delta']:.2f} | {row['shared']:.2f} | {row['author']:.2f} |")
        md.append("")
        del deltas
        for pooling in POOLINGS:
            rows, grams, dists = compare_conditions(cross, pooling, args.n_perm, args.n_boot, args.seed)
            results += [{"position": position, **r} for r in rows]
            np.savez(out / f"matrices_{position}_{pooling}.npz", conditions=np.array(names), books=np.array(books),
                     gram=torch.stack([grams[n] for n in names]).numpy(),
                     distance=torch.stack([dists[n] for n in names]).numpy())
            for measure in ("cka", "rsa"):
                md += [f"## {measure.upper()} ({position}, {pooling})", "", *table(rows, names, measure), ""]
            print(f"  {pooling}: done")

    write_csv(out / "similarity.csv", results)
    write_csv(out / "norms.csv", norms)
    (out / "tables.md").write_text("\n".join(md))
    (out / "meta.json").write_text(json.dumps({**vars(args), "git": _git_rev(), "n_books": len(books),
                                               "n_questions": len(questions), "conditions": names}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
