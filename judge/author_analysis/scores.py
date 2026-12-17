"""Load matched judge scores and summarize prompt dependence."""

import json
import warnings

import numpy as np


def average(values, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=axis)


def load_scores(path):
    merged = {}
    with path.open() as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            scores = merged.setdefault(row["id"], {})
            for trait, value in row["scores"].items():
                if isinstance(value, dict):
                    value = value["score"]
                if value is not None and (type(value) is not int or not 0 <= value <= 3):
                    raise ValueError(f"Invalid intensity for {row['id']} / {trait}: {value!r}")
                if trait in scores and scores[trait] != value:
                    raise ValueError(f"Conflicting scores for {row['id']} / {trait}")
                scores[trait] = value
    return merged


def build_arrays(scores, lookup):
    methods = sorted({row["method"] for row in lookup.values() if row["book"] is not None})
    authors = sorted({row["book"] for row in lookup.values() if row["book"] is not None})
    questions = sorted({row["question"] for row in lookup.values() if row["book"] is not None})
    traits = sorted({trait for values in scores.values() for trait in values})
    axes = [dict(zip(values, range(len(values)))) for values in (methods, authors, questions)]
    raw = np.full((len(methods), len(authors), len(questions), len(traits)), np.nan)
    delta = raw.copy()
    seen = set()
    for response, row in lookup.items():
        if row["book"] is None:
            continue
        position = tuple(axis[row[key]] for axis, key in zip(axes, ("method", "book", "question")))
        if position in seen:
            raise ValueError(f"Duplicate method/book/question cell: {response}")
        seen.add(position)
        values = np.array([scores.get(response, {}).get(trait) for trait in traits], dtype=float)
        raw[position] = values
        baseline = row.get("baseline")
        if baseline is not None:
            base_row = lookup[baseline]
            if base_row["book"] is not None or base_row["question"] != row["question"]:
                raise ValueError(f"Baseline mismatch: {response} / {baseline}")
            base = np.array([scores.get(baseline, {}).get(trait) for trait in traits], dtype=float)
            delta[position] = values - base
    return methods, authors, questions, traits, raw, delta


def prompt_share(array):
    """Share of total squared variation explained by pooled question means."""
    pooled = average(array, axis=(0, 1))
    overall = average(array, axis=(0, 1, 2))
    n = np.isfinite(array).sum(axis=(0, 1))
    between = np.nansum(n * (pooled - overall) ** 2, axis=0)
    total = np.nansum((array - overall) ** 2, axis=(0, 1, 2))
    return np.divide(between, total, out=np.full_like(total, np.nan), where=total > 0)
