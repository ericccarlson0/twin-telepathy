"""
Memoirs: a bundle prepared by twin/memoir_prep.py (<root>/summary.json, <root>/<book-id>/{draft.txt, tokens.json,
chunks.json}); see `load_memoirs`.
Twin-2K-500 for the pipeline: a bundle prepared by twin/survey_prep.py (<root>/summary.json,
<root>/<pid>/{wave1_3.txt, sequences.json}); see `load_survey`.
Twin-2K-500 raw (and other raw text): <data_dir>/<name>/<doc>.txt (one directory per person); see `load_corpus`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class AuthorData:
    author: str
    train: list[list[int]]
    heldout: list[list[int]]
    docs: list[str]
    train_masks: list[list[int]] | None = None  # 1 = token counts toward activation stats (None: all)
    heldout_masks: list[list[int]] | None = None  # 1 = token is scored in evaluation (None: all but the first)

    @property
    def n_train_tokens(self) -> int:
        """Tokens that count toward the stats (context tokens excluded)."""
        if self.train_masks is not None:
            return sum(map(sum, self.train_masks))
        return sum(len(c) for c in self.train)

    def fingerprint(self) -> str:
        h = hashlib.sha1()
        for c in self.train:
            h.update(len(c).to_bytes(8, "little"))
            h.update(np.asarray(c, dtype=np.int64).tobytes())
        for m in self.train_masks or []:
            h.update(np.asarray(m, dtype=np.int8).tobytes())
        return h.hexdigest()[:12]


def with_context(ids: list[int], spans: list[tuple[int, int]],
                 first: int = 0) -> tuple[list[list[int]], list[list[int]]]:
    """For chunks `spans[first:]` of the token stream `ids`: (sequences, masks), where each sequence is the previous
    chunk (context, mask 0) followed by the chunk itself (mask 1). The book's first chunk has no context."""
    seqs, masks = [], []
    for i in range(first, len(spans)):
        start, end = spans[i]
        ctx = spans[i - 1][0] if i > 0 else start
        seqs.append(ids[ctx:end])
        masks.append([0] * (start - ctx) + [1] * (end - start))
    return seqs, masks


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_memoirs(root: str | Path, verify_files: bool = True,
                 heldout: bool = True) -> tuple[dict[str, AuthorData], dict]:
    """Load a prepared memoir bundle; returns ({book_id: AuthorData}, summary).

    train / heldout hold one sequence per train / test chunk: the previous chunk in the book (context) followed by
    the chunk itself; train_masks / heldout_masks mark the chunk's own tokens. So the first test chunk is read in the
    context of the last train chunk (whose tokens are never scored). Checks the draft, token and chunk file hashes
    against summary.json, each chunk's token hash, and that the chunks tile the token stream.
    With heldout=False, every chunk (train and test) is a train sequence and heldout is empty."""
    root = Path(root)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    limit = summary["chunk_limit"]
    books: dict[str, AuthorData] = {}
    for book in summary["books"]:
        name = book["id"]
        folder = root / name
        if Path(name).name != name or name in {".", ".."} or name in books:
            raise ValueError(f"invalid or repeated book ID: {name}")
        if verify_files:
            for key, file in (("draft", "draft.txt"), ("tokens", "tokens.json"), ("chunks", "chunks.json")):
                if _sha256(folder / file) != book[f"{key}_sha256"]:
                    raise ValueError(f"{name}: {file} does not match summary.json (re-run twin.memoir_prep)")
        ids = json.loads((folder / "tokens.json").read_text(encoding="utf-8"))
        chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        if set(chunks) != {"train", "test"} or not all(chunks.values()):
            raise ValueError(f"{name}: expected nonempty train and test splits")
        spans, cursor = [], 0
        for chunk in chunks["train"] + chunks["test"]:
            start, end = chunk["token_start"], chunk["token_end"]
            if start != cursor or not 0 < end - start <= limit or end > len(ids):
                raise ValueError(f"{name}: invalid chunk boundaries")
            if hashlib.sha256(",".join(map(str, ids[start:end])).encode("ascii")).hexdigest() != chunk["token_sha256"]:
                raise ValueError(f"{name}: chunk token hash mismatch")
            spans.append((start, end))
            cursor = end
        if cursor != len(ids):
            raise ValueError(f"{name}: chunks do not cover the token stream")
        n_train = len(chunks["train"]) if heldout else len(spans)
        train, train_masks = with_context(ids, spans[:n_train])
        test, test_masks = with_context(ids, spans, first=n_train)
        books[name] = AuthorData(name, train, test, [name], train_masks, test_masks)
    if not books:
        raise ValueError(f"no books in {root}/summary.json")
    return books, summary


def load_survey(root: str | Path, verify_files: bool = True) -> tuple[dict[str, AuthorData], dict]:
    """Load a Twin-2K bundle prepared by twin/survey_prep.py; returns ({pid: AuthorData}, summary). train holds one
    sequence per answer (the question, then the answer), train_masks the answer tokens; nothing is held out."""
    root = Path(root)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    people: dict[str, AuthorData] = {}
    for person in summary["people"]:
        name = person["id"]
        folder = root / name
        if Path(name).name != name or name in {".", ".."} or name in people:
            raise ValueError(f"invalid or repeated person ID: {name}")
        if verify_files:
            for key, file in (("survey", "wave1_3.txt"), ("sequences", "sequences.json")):
                if _sha256(folder / file) != person[f"{key}_sha256"]:
                    raise ValueError(f"{name}: {file} does not match summary.json (re-run twin.survey_prep)")
        seqs = json.loads((folder / "sequences.json").read_text(encoding="utf-8"))
        if len(seqs["seqs"]) != len(seqs["masks"]) or any(len(s) != len(m) for s, m in zip(seqs["seqs"], seqs["masks"])):
            raise ValueError(f"{name}: sequences and masks differ in length")
        people[name] = AuthorData(name, seqs["seqs"], [], [name], seqs["masks"])
    if not people or not set(summary["targets"]) <= set(people):
        raise ValueError(f"no people, or targets not among them, in {root}/summary.json")
    return people, summary


def load_data(root: str | Path, heldout: bool = False) -> tuple[dict[str, AuthorData], dict]:
    """load_memoirs or load_survey, by the bundle's summary.json (a survey bundle holds nothing out)."""
    if json.loads((Path(root) / "summary.json").read_text(encoding="utf-8")).get("kind") == "survey":
        if heldout:
            raise ValueError(f"{root} is a survey bundle: nothing is held out (set heldout=false)")
        return load_survey(root)
    return load_memoirs(root, heldout=heldout)


def bundle_targets(books: dict, summary: dict) -> list[str]:
    """--all: a survey bundle's targets, else every book."""
    return summary.get("targets") or sorted(books)


def load_corpus(data_dir: str | Path) -> dict[str, list[tuple[str, str]]]:
    root = Path(data_dir)
    corpus: dict[str, list[tuple[str, str]]] = {}
    # sort for reproducibility
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        docs = [(f.name, f.read_text(encoding="utf-8", errors="replace"))
                for f in sorted(d.glob("*.txt"))]
        if docs:
            corpus[d.name] = docs
    if not corpus:
        raise FileNotFoundError(f"no <author>/*.txt in {root}")
    return corpus


def make_batches(
    chunks: list[list[int]], batch_size: int, pad_id: int, answer_masks: list[list[int]] | None = None
) -> Iterator[dict[str, torch.Tensor]]:
    """Return batches with attention masks (order preserved; right-padded).
    With `answer_masks` (one per chunk; 1 = answer token, 0 = question/context), not to be confuset with
    `stat_mask` (padded with 0)."""
    for i in range(0, len(chunks), batch_size):
        c_batch = chunks[i:i + batch_size]
        T = max(len(c) for c in c_batch)
        input_ids = torch.full((len(c_batch), T), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(c_batch), T), dtype=torch.long)
        for j, c in enumerate(c_batch):
            input_ids[j, : len(c)] = torch.tensor(c)
            attention_mask[j, : len(c)] = 1
        batch = {"input_ids": input_ids, "attention_mask": attention_mask}
        if answer_masks is not None:
            stat_mask = torch.zeros((len(c_batch), T), dtype=torch.long)
            for j, answer_mask in enumerate(answer_masks[i:i + batch_size]):
                stat_mask[j, : len(answer_mask)] = torch.tensor(answer_mask)
            batch["stat_mask"] = stat_mask
        yield batch


def n_batches(chunks: list, batch_size: int) -> int:
    return (len(chunks) + batch_size - 1) // batch_size
