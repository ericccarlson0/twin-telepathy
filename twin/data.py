"""
Expected Layout:  <data_dir>/<author>/<doc>.txt   (one directory per author)
"""

from __future__ import annotations

import hashlib
import random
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

    @property
    def n_train_tokens(self) -> int:
        return sum(len(c) for c in self.train)

    def fingerprint(self) -> str:
        h = hashlib.sha1()
        for c in self.train:
            h.update(len(c).to_bytes(8, "little"))
            h.update(np.asarray(c, dtype=np.int64).tobytes())
        for m in self.train_masks or []:
            h.update(np.asarray(m, dtype=np.int8).tobytes())
        return h.hexdigest()[:12]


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


def chunk_document(tokenizer, text: str, max_len: int, min_len: int = 32) -> list[list[int]]:
    from transformers.utils import logging as hf_logging

    verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()  # silence "sequence longer than model max" WARNING
    try:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    finally:
        hf_logging.set_verbosity(verbosity)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    body = max_len - len(bos)
    chunks = [bos + ids[i:i + body] for i in range(0, len(ids), body)]
    return [c for c in chunks if len(c) >= min_len]


def _subsample(chunks: list, n: int | None, seed: int) -> list:
    if n is None or len(chunks) <= n:
        return chunks
    rng = random.Random(seed)
    keep = sorted(rng.sample(range(len(chunks)), n))
    return [chunks[i] for i in keep]


def build_author_data(
    tokenizer,
    docs: list[tuple[str, str]],
    author: str,
    max_len: int = 512,
    heldout_frac: float = 0.1,
    max_heldout_chunks: int | None = None,
    seed: int = 0,
) -> AuthorData:
    """Divide documents into contiguous head (`train`) and tail (`heldout`)."""
    train, heldout = [], []
    for _, text in docs:
        ch = chunk_document(tokenizer, text, max_len)
        if len(ch) < 2:
            train += ch
            continue
        n_ho = max(1, int(round(heldout_frac * len(ch)))) if heldout_frac > 0 else 0
        if n_ho == 0:
            train += ch
            continue
        train += ch[:-n_ho]
        heldout += ch[-n_ho:]
    heldout = _subsample(heldout, max_heldout_chunks, seed + 1)
    return AuthorData(author, train, heldout, [d for d, _ in docs])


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
