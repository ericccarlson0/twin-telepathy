"""Test cross-question transfer, factor ablations, screening, and author retrieval."""
import argparse
import csv
import json
import re
import tomllib
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import rankdata
import torch

from .scores import build_arrays, load_scores, prompt_share

def read_sources(path, methods):
    with path.open("rb") as file:
        sources = tomllib.load(file)["sources"]
    missing = set(methods) - set(sources)
    if missing:
        raise ValueError(f"No capture source configured for: {', '.join(sorted(missing))}")
    return {
        method: (path.parent / source["root"], source["prefix"], source["condition"],
                 source.get("baseline", "base"))
        for method, source in sources.items()
    }


def question_split(path, questions, seed):
    if path is None:
        order = np.random.default_rng(seed).permutation(len(questions))
        halves = np.array_split(order, 2)
        dev, test = (part.tolist() for part in halves)
    else:
        split = json.loads(path.read_text())
        dev = [questions.index(q) for q in split["development_questions"]]
        test = [questions.index(q) for q in split["heldout_questions"]]
    if not dev or not test or sorted(dev + test) != list(range(len(questions))):
        raise ValueError("The split must partition all scored questions exactly once")
    return dev, test


def read_scores(path):
    if path.suffix.lower() != ".json":
        return load_scores(path)
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object keyed by response ID")
    scores = {}
    for response_id, traits in payload.items():
        if not isinstance(traits, dict):
            raise ValueError(f"Expected a trait map for {response_id}")
        scores[response_id] = {}
        for trait, value in traits.items():
            score = value["score"] if isinstance(value, dict) else value
            if score is not None and (type(score) is not int or not 0 <= score <= 3):
                raise ValueError(f"Invalid intensity for {response_id} / {trait}: {score!r}")
            scores[response_id][trait] = score
    return scores


def table(path, header, rows):
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def repeated_phrase(text):
    words = re.findall(r"\w+", text.lower())
    return max(Counter(zip(*(words[i:] for i in range(8)))).values(), default=0) >= 3


def load_capture(root, prefix, condition, baseline, authors, questions, layer, position):
    vectors, loops = [], []
    cache = {}
    for author in authors:
        matches = list(root.glob(f"*_{prefix}_answers_{author}"))
        if len(matches) != 1:
            raise ValueError(f"Expected one {prefix} capture for {author} under {root}; found {len(matches)}")
        directory = matches[0]
        index = json.loads((directory / "activations.json").read_text())
        if set(questions) - set(index["questions"]):
            raise ValueError(f"Capture is missing scored questions: {directory}")
        positions = [index["questions"].index(question) for question in questions]

        def activation(key):
            path = (directory / index["conditions"][key]).resolve()
            if path not in cache:
                item = torch.load(path, map_location="cpu", weights_only=True)
                if layer not in item["layers"] or position not in item:
                    raise ValueError(f"Capture lacks layer {layer}, position {position}: {path}")
                cache[path] = item[position][positions, item["layers"].index(layer)].float().numpy()
            return cache[path]

        vectors.append(activation(condition) - activation(baseline))
        text = json.loads((directory / "answers.json").read_text())
        answers = text["answers"][condition]
        loops.append([repeated_phrase(answers[text["questions"].index(q)][0]) for q in questions])
    vectors = np.stack(vectors)
    return vectors - vectors.mean(axis=0, keepdims=True), np.array(loops)


def rank_correlation(x, y):
    x, y = rankdata(x), rankdata(y)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def permutation_test(internal, behavior, permutations, pairs):
    x = internal[pairs]
    y = behavior[pairs]
    rho = rank_correlation(x, y)
    if not np.isfinite(rho):
        return np.nan, np.nan
    # Full matrices here have no missing off-diagonal values.
    ranks = squareform(rankdata(x))
    yr = rankdata(y)
    xr = ranks[permutations[:, pairs[0]], permutations[:, pairs[1]]]
    xr -= xr.mean(axis=1, keepdims=True)
    yr -= yr.mean()
    null = xr @ yr / (np.linalg.norm(xr, axis=1) * np.linalg.norm(yr))
    return rho, float((1 + (np.abs(null) >= abs(rho)).sum()) / (len(null) + 1))


def masked_distances(vectors, behavior, usable, pairs, min_questions):
    internal, response = [], []
    for i, j in zip(*pairs):
        mask = usable[i] & usable[j]
        if mask.sum() < min_questions:
            continue
        a, b = vectors[i, mask].ravel(), vectors[j, mask].ravel()
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm == 0:
            continue
        internal.append(1 - np.dot(a, b) / norm)
        response.append(np.linalg.norm((behavior[i, mask] - behavior[j, mask]).mean(axis=0)))
    return internal, response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "lookup", "sources", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", type=Path, help="Optional JSON split; otherwise split questions by seed")
    parser.add_argument("--exclude", nargs="*", default=[], help="Factor IDs to omit from profiles")
    parser.add_argument("--failure-factors", nargs="*", default=[], help="Factor IDs used in answer screening")
    parser.add_argument("--failure-threshold", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--layer", type=int, default=24)
    parser.add_argument("--position", choices=("last", "mean"), default="last")
    parser.add_argument("--seed", type=int, default=4705)
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--partitions", type=int, default=20)
    parser.add_argument("--min-shared-questions", type=int, default=5)
    args = parser.parse_args()
    if min(args.permutations, args.partitions, args.min_shared_questions) < 1:
        parser.error("Counts must be positive")
    lookup = json.loads(args.lookup.read_text())
    scores = read_scores(args.scores)
    if set(scores) - set(lookup):
        raise ValueError("Scores contain response IDs missing from lookup")
    methods, authors, questions, traits, raw, delta = build_arrays(scores, lookup)
    if len(authors) < 6:
        raise ValueError("At least six authors are required for landmark retrieval")
    sources = read_sources(args.sources, methods)
    dev, test = question_split(args.split, questions, args.seed)
    unknown = (set(args.exclude) | set(args.failure_factors)) - set(traits)
    if unknown:
        parser.error(f"Configured factors not present in scores: {', '.join(sorted(unknown))}")
    keep = [i for i, t in enumerate(traits) if t not in args.exclude]
    if len(keep) < 2:
        raise ValueError("Keep at least two traits for leave-one-factor-out analysis")
    outcomes = delta[..., keep]
    if not np.isfinite(outcomes).all():
        raise ValueError("Expected a complete panel for cross-question comparisons")
    rng = np.random.default_rng(args.seed)
    pairs = np.triu_indices(len(authors), 1)
    permutations = np.stack([rng.permutation(len(authors)) for _ in range(args.permutations)])
    partitions = [np.array_split(rng.permutation(len(authors)), 2) for _ in range(args.partitions)]
    captures, loops = zip(*(load_capture(*sources[method], authors, questions, args.layer, args.position)
                            for method in methods))
    failures = sorted(set(args.failure_factors))
    judge_flags = (raw[..., [traits.index(t) for t in failures]] >= args.failure_threshold).any(axis=-1)
    flagged = np.stack(loops) | judge_flags
    shared = ~flagged.any(axis=0)
    ranked = prompt_share(raw[:, :, dev, :][..., keep])
    ranking = np.argsort(np.nan_to_num(ranked, nan=-1))[::-1]
    high_prompt = ranking[np.isfinite(ranked[ranking])][:min(5, len(keep) - 1)]
    prompt_ablation = "most_prompt_dependent"
    transfer, ablations, screened, retrieval = [], [], [], []
    for mi, method in enumerate(methods):
        for source, target, direction in ((dev, test, "dev-to-heldout"), (test, dev, "heldout-to-dev")):
            internal = squareform(pdist(captures[mi][:, source].reshape(len(authors), -1), metric="cosine"))
            profile = outcomes[mi][:, target].mean(axis=1)
            behavior = squareform(pdist(profile))
            rho, p = permutation_test(internal, behavior, permutations, pairs)
            transfer.append((method, direction, rho, p))
            for index, (landmarks, gallery) in enumerate(partitions):
                left, right = internal[np.ix_(gallery, landmarks)], behavior[np.ix_(gallery, landmarks)]
                costs = cdist(left - left.mean(axis=1, keepdims=True),
                              right - right.mean(axis=1, keepdims=True), metric="cosine")
                # Randomize tie order with a fixed seed before ranking.
                tie_order = rng.permutation(len(gallery))
                ranked_ids = tie_order[np.argsort(costs[:, tie_order], axis=1, kind="stable")]
                row_ranks = np.argsort(ranked_ids, axis=1)
                correct = np.diag(row_ranks)
                null_order = np.stack([rng.permutation(len(gallery)) for _ in range(100)])
                null_ranks = row_ranks[np.arange(len(gallery)), null_order]
                retrieval.append((method, direction, index, (correct < 1).mean(), (correct < 5).mean(),
                                  (null_ranks < 1).mean(), (null_ranks < 5).mean()))
        internal = pdist(captures[mi][:, test].reshape(len(authors), -1), metric="cosine")
        profile = outcomes[mi][:, test].mean(axis=1)
        ablations.append((method, "none", rank_correlation(internal, pdist(profile))))
        for j, column in enumerate(keep):
            ablations.append((method, traits[column], rank_correlation(internal, pdist(np.delete(profile, j, axis=1)))))
        ablations.append((method, prompt_ablation, rank_correlation(
            internal, pdist(np.delete(profile, high_prompt, axis=1)))))
        for name, mask in [("all", np.ones_like(shared[:, test])), ("screened", shared[:, test])]:
            x, y = masked_distances(captures[mi][:, test], outcomes[mi][:, test], mask, pairs, args.min_shared_questions)
            screened.append((method, name, int(mask.sum()), len(x), rank_correlation(x, y)))
    args.out.mkdir(parents=True, exist_ok=False)
    table(args.out / "transfer.csv", ["method", "direction", "spearman", "permutation_p"], transfer)
    table(args.out / "factor-ablation.csv", ["method", "dropped", "spearman"], ablations)
    table(args.out / "screening.csv", ["method", "subset", "cells", "pairs", "spearman"], screened)
    table(args.out / "retrieval.csv", ["method", "direction", "partition", "top1", "top5", "shuffled_top1", "shuffled_top5"], retrieval)
    table(args.out / "screening-coverage.csv", ["method", "phrase_loop_cells", "judge_flagged_cells", "union_cells"],
          ((m, int(loop.sum()), int(judge.sum()), int(flag.sum())) for m, loop, judge, flag in zip(methods, loops, judge_flags, flagged)))
    (args.out / "summary.json").write_text(json.dumps({
        "authors": len(authors), "development_questions": len(dev), "heldout_questions": len(test),
        "development_question_text": [questions[i] for i in dev], "heldout_question_text": [questions[i] for i in test],
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "shared_usable_cells": int(shared.sum()), "total_cells": int(shared.size),
        "top_prompt_factors": [traits[keep[i]] for i in high_prompt],
    }, indent=2) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    x = np.arange(len(methods))
    for i, direction in enumerate(("dev-to-heldout", "heldout-to-dev")):
        axes[0, 0].bar(x + (i - .5) * .30, [r[2] for r in transfer if r[1] == direction], .30, label=direction)
    axes[0, 0].set(title="Cross-question prediction", ylabel="Spearman ρ")
    axes[0, 0].legend()
    for i, subset in enumerate(("all", "screened")):
        axes[0, 1].bar(x + (i - .5) * .30, [r[-1] for r in screened if r[1] == subset], .30, label=subset)
    axes[0, 1].set(title="Shared answer-quality screening", ylabel="Spearman ρ")
    axes[0, 1].legend()
    for i, (key, label) in enumerate(((3, "top 1"), (4, "top 5"))):
        rates = [np.mean([r[key] for r in retrieval if r[0] == m]) for m in methods]
        axes[1, 0].bar(x + (i - .5) * .30, rates, .30, label=label)
        axes[1, 0].axhline(np.mean([r[key + 2] for r in retrieval]), linestyle="--", color=f"C{i}", alpha=.6)
    axes[1, 0].set(title="Cross-question author retrieval", ylabel="Fraction retrieved")
    axes[1, 0].legend()
    for i, method in enumerate(methods):
        one_out = [r[-1] for r in ablations if r[0] == method and r[1] not in {"none", prompt_ablation}]
        axes[1, 1].scatter([i] * len(one_out), one_out, s=12, alpha=.4, color="C0", label="drop one factor" if i == 0 else None)
        for label, marker, legend in [("none", "o", "all selected factors"), (prompt_ablation, "D", "drop five prompt factors")]:
            axes[1, 1].scatter(i, next(r[-1] for r in ablations if r[:2] == (method, label)), marker=marker,
                               color="C1" if label == "none" else "C2", label=legend if i == 0 else None)
    axes[1, 1].set(title="Factor ablation on held-out questions", ylabel="Spearman ρ")
    axes[1, 1].legend(fontsize=8)
    for ax in axes.flat:
        ax.set_xticks(x, methods)
        ax.axhline(0, color="0.6", linewidth=.8)
    fig.savefig(args.out / "followups.png", dpi=180)


if __name__ == "__main__":
    main()
