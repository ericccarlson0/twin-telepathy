"""Load generations from runs/ and assemble the blinded inputs for the judge."""
from glob import glob
import hashlib
import json
from pathlib import Path
import random


def _hash(*parts):
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:10]


def question_id(question):
    return "q" + _hash(question)[:6]


def _column(doc, condition, path, allow_empty=False):
    rows = doc["answers"][condition]
    if len(rows) != len(doc["questions"]) or any(len(r) != 1 or not (allow_empty or r[0].strip()) for r in rows):
        raise ValueError(f"{path}: expected one nonempty {condition} answer per question")
    return {q: r[0] for q, r in zip(doc["questions"], rows)}


def load_responses(sources, only=None):
    """Return {response_id: response} for every answer to the questions all sources share
    (and, if `only` is given, that are in it).

    A response is dict(method, book, question, answer, baseline); `baseline` is the ID of the
    unmodified model's answer to the same question in the same run. Baseline responses have
    method "base" and book None; identical baseline answers from different runs are one response.
    Empty personalized answers (the model stopped at once) are left out: there is nothing to judge.
    IDs are opaque hashes, so they reveal nothing to the judge and are stable across calls.
    """
    loaded = {}
    for method, source in sources.items():
        paths = sorted(glob(source["glob"]))
        if not paths:
            raise ValueError(f"{method}: no files match {source['glob']}")
        books, baseline = {}, {}
        for path in paths:
            book = Path(path).parent.name.partition("_answers_")[2]
            if not book or book in books:
                raise ValueError(f"{path}: missing or duplicate book ID")
            doc = json.loads(Path(path).read_text())
            books[book] = _column(doc, source["condition"], path, allow_empty=True)
            for q, a in _column(doc, source.get("baseline", "base"), path).items():
                if baseline.setdefault(q, a) != a:
                    raise ValueError(f"{method}: baseline answers differ across books for {q!r}")
        loaded[method] = books, baseline

    questions = set.intersection(*(set(b) for _, b in loaded.values()),
                                 *(set(a) for books, _ in loaded.values() for a in books.values()))
    if only is not None:
        questions &= set(only)
    if not questions:
        raise ValueError("The sources share no questions")
    responses, empty = {}, 0
    for method, (books, baseline) in loaded.items():
        for q in sorted(questions):
            base_id = "r" + _hash("base", q, baseline[q])
            responses[base_id] = dict(method="base", book=None, question=q, answer=baseline[q], baseline=None)
            for book, answers in books.items():
                if not answers[q].strip():
                    empty += 1
                    continue
                responses["r" + _hash(method, book, q)] = dict(
                    method=method, book=book, question=q, answer=answers[q], baseline=base_id)
    if empty:
        print(f"skipped {empty} empty personalized answers")
    return responses


def sample_books(responses, n, seed):
    """All books every method covers, or a seeded random sample of n of them."""
    methods = {r["method"] for r in responses.values()} - {"base"}
    books = sorted(set.intersection(*({r["book"] for r in responses.values() if r["method"] == m}
                                      for m in methods)))
    if n and n > len(books):
        raise ValueError(f"Asked for {n} books; only {len(books)} are covered by every method")
    return random.Random(seed).sample(books, n) if n else books


def discovery_batches(responses, config):
    """Same-question batches of shuffled answers, each including that question's baseline answers."""
    rng = random.Random(config["seed"])
    questions = sorted({r["question"] for r in responses.values()})
    if config["questions"]:
        questions = rng.sample(questions, config["questions"])
    batches = []
    for q in questions:
        books = set(sample_books(responses, config["books"], rng.random()))
        pool = [rid for rid, r in responses.items() if r["question"] == q and r["book"] in books]
        bases = sorted({rid for rid, r in responses.items() if r["question"] == q and r["method"] == "base"})
        rng.shuffle(pool)
        for start in range(0, len(pool), config["batch_size"]):
            ids = pool[start:start + config["batch_size"]] + bases
            rng.shuffle(ids)
            batches.append(dict(question=q, response_ids=ids))
    return batches
