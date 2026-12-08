"""Tokenize reviewed memoir drafts in place: <root>/<book-id>/draft.txt -> tokens.json + chunks.json, and
<root>/summary.json (checkpoint, revision, tokenizer / draft / output hashes, split sizes).

Drafts are the reviewed, cleaned text (see twin/memoir_clean.py): one paragraph per line, paragraphs separated by
a blank line. Chunks hold up to `limit` tokens and end at the last paragraph break within the limit (a hard cut if
there is none). Each book is split once, contiguously, at the chunk boundary nearest `train_frac` of its tokens.

    python -m twin.memoir_prep data/memoirs [--model Qwen/Qwen3-4B] [--revision <commit>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from bisect import bisect_left, bisect_right
from pathlib import Path

LIMIT = 512
TRAIN_FRAC = 0.9
BOOK_ID = re.compile(r"[a-z0-9][a-z0-9-]*")


def digest_ids(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


def digest_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def chunk_spans(count: int, boundaries: list[int], limit: int = LIMIT):
    """Cut at the farthest paragraph boundary within `limit` tokens; a hard cut if there is none."""
    start = 0
    while start < count:
        cap = min(start + limit, count)
        stop = boundaries[bisect_right(boundaries, cap) - 1]
        if stop <= start:
            stop = cap
        yield start, stop
        start = stop


def partition_train_test(chunks: list[dict], train_frac: float = TRAIN_FRAC) -> dict[str, list[dict]]:
    """Split at the chunk boundary nearest `train_frac` of the tokens, keeping both sides nonempty."""
    if len(chunks) < 2:
        raise ValueError("need at least two chunks for a train/test split")
    target = chunks[-1]["token_end"] * train_frac
    boundary = min(range(1, len(chunks)), key=lambda i: abs(chunks[i - 1]["token_end"] - target))
    return {"train": chunks[:boundary], "test": chunks[boundary:]}


def prepare(text: str, tokenizer, limit: int = LIMIT,
            train_frac: float = TRAIN_FRAC) -> tuple[list[int], dict[str, list[dict]], int]:
    """Returns (token ids, {"train": chunks, "test": chunks}, number of chunks cut inside a paragraph).
    `tokenizer` must return offsets (a fast tokenizer)."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids = encoded["input_ids"]
    starts = [start for start, _ in encoded["offset_mapping"]]
    # token index of the first token that starts after each paragraph break
    boundaries = sorted({0, len(ids)} | {bisect_left(starts, m.end()) for m in re.finditer(r"\n\n", text)})
    chunks = [dict(token_start=start, token_end=end, tokens=end - start, token_sha256=digest_ids(ids[start:end]))
              for start, end in chunk_spans(len(ids), boundaries, limit)]
    assert sum(chunk["tokens"] for chunk in chunks) == len(ids)
    assert all(0 < chunk["tokens"] <= limit for chunk in chunks)
    assert all(a["token_end"] == b["token_start"] for a, b in zip(chunks, chunks[1:]))
    cuts = sum(chunk["token_end"] not in boundaries for chunk in chunks)
    return ids, partition_train_test(chunks, train_frac), cuts


def _write(path: Path, payload) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def prepare_bundle(root: Path, tokenizer, *, checkpoint: str, revision: str | None,
                   tokenizer_sha256: str, limit: int = LIMIT, train_frac: float = TRAIN_FRAC) -> dict:
    """(Re)write tokens.json and chunks.json for every <root>/<book-id>/draft.txt, then summary.json."""
    books = []
    for folder in sorted(p for p in root.iterdir() if (p / "draft.txt").is_file()):
        if not BOOK_ID.fullmatch(folder.name):
            raise ValueError(f"invalid book ID: {folder.name}")
        draft = folder / "draft.txt"
        ids, splits, cuts = prepare(draft.read_bytes().decode("utf-8"), tokenizer, limit, train_frac)
        _write(folder / "tokens.json", ids)
        _write(folder / "chunks.json", splits)
        books.append({
            "id": folder.name, "tokens": len(ids), "paragraph_interior_cuts": cuts,
            "chunks": {name: len(group) for name, group in splits.items()},
            "split_tokens": {name: sum(c["tokens"] for c in group) for name, group in splits.items()},
            **{f"{name}_sha256": digest_file(folder / f"{name}.{ext}")
               for name, ext in (("draft", "txt"), ("tokens", "json"), ("chunks", "json"))},
        })
    if not books:
        raise ValueError(f"no <book-id>/draft.txt in {root}")
    summary = {"checkpoint": checkpoint, "revision": revision, "tokenizer_json_sha256": tokenizer_sha256,
               "chunk_limit": limit, "train_frac": train_frac, "books": books}
    _write(root / "summary.json", summary)
    return summary


def tokenizer_file(model: str, revision: str | None = None) -> tuple[Path, str]:
    """(path to tokenizer.json, revision); the revision is resolved the same way as models.model_revision."""
    if Path(model).is_dir():
        return Path(model) / "tokenizer.json", "local"
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(model, "tokenizer.json", revision=revision))
    return path, path.parent.name  # .../snapshots/<commit>/tokenizer.json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="directory of <book-id>/draft.txt")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", help="Hugging Face commit (default: the cached / current main)")
    ap.add_argument("--limit", type=int, default=LIMIT, help="max tokens per chunk")
    ap.add_argument("--train-frac", type=float, default=TRAIN_FRAC)
    args = ap.parse_args()
    from transformers import PreTrainedTokenizerFast

    path, revision = tokenizer_file(args.model, args.revision)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(path))
    summary = prepare_bundle(args.root, tokenizer, checkpoint=args.model, revision=revision,
                             tokenizer_sha256=digest_file(path), limit=args.limit, train_frac=args.train_frac)
    books = summary["books"]
    print(f"{len(books)} books, {sum(b['tokens'] for b in books):,} tokens "
          f"({sum(b['split_tokens']['test'] for b in books):,} test); revision {revision}")


if __name__ == "__main__":
    main()
