"""Compare each personalized answer's factor scores with the baseline answer to the same question.

    python -m judge.analyze --out runs/<id>/judge

Writes scores.csv (one row per personalized answer and factor: score, baseline score, difference)
and profiles.csv (per method, book and factor: mean score and mean difference from the baseline),
and prints the mean difference per method and factor.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from judge.data import question_id


def analyze(out):
    lookup = json.loads((out / "lookup.json").read_text())
    factors = [f["id"] for f in json.loads((out / "factors.json").read_text())]
    scores = {}
    for line in (out / "scores.jsonl").open():
        record = json.loads(line)
        scores.setdefault(record["id"], {}).update(record["scores"])  # factors added later

    rows, missing = [], 0
    for rid, r in lookup.items():
        if r["method"] == "base" or rid not in scores:
            continue
        if r["baseline"] not in scores:
            missing += 1
            continue
        for factor in factors:
            value, base = scores[rid][factor], scores[r["baseline"]][factor]
            rows.append(dict(response_id=rid, method=r["method"], book=r["book"],
                             question_id=question_id(r["question"]), factor=factor,
                             score=value, baseline_score=base, difference=value - base))
    if not rows:
        raise SystemExit("No personalized answers with a scored baseline")

    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["book"], row["factor"]].append(row)
    profiles = [dict(method=m, book=b, factor=f, n=len(g), mean_score=mean(x["score"] for x in g),
                     mean_difference=mean(x["difference"] for x in g))
                for (m, b, f), g in sorted(groups.items())]
    for name, table in [("scores.csv", rows), ("profiles.csv", profiles)]:
        with (out / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)

    methods = sorted({row["method"] for row in rows})
    by_method = defaultdict(list)
    for row in rows:
        by_method[row["method"], row["factor"]].append(row["difference"])
    print(f"mean difference from baseline ({len(rows) // len(factors)} answers"
          + (f"; {missing} skipped, baseline unscored" if missing else "") + ")")
    print(f"{'factor':32}" + "".join(f"{m:>12}" for m in methods))
    for factor in factors:
        print(f"{factor:32}" + "".join(f"{mean(by_method[m, factor]):>+12.2f}" if by_method[m, factor]
                                       else f"{'':>12}" for m in methods))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    analyze(parser.parse_args().out)
