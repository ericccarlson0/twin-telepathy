"""Rebuild a shared memoir bundle from the frozen, reviewed text inputs."""

import argparse
from bisect import bisect_left, bisect_right
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


LIMIT = 512


def digest_ids(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


def chunk_spans(count, boundaries, limit=LIMIT):
    """Use the farthest whole paragraph boundary within the limit when available."""
    start = 0
    while start < count:
        cap = min(start + limit, count)
        stop = boundaries[bisect_right(boundaries, cap) - 1]
        if stop <= start:
            stop = cap
        yield start, stop
        start = stop


def partition_train_test(chunks):
    """Split at the whole-chunk boundary nearest 90%, keeping both sides nonempty."""
    if len(chunks) < 2:
        raise ValueError("need at least two chunks for a train/test split")
    total = chunks[-1]["token_end"]
    train_end = total * 9 // 10
    boundary = min(range(1, len(chunks)),
                   key=lambda i: abs(chunks[i - 1]["token_end"] - train_end))
    return {"train": chunks[:boundary], "test": chunks[boundary:]}


def score_range(start, end, partition_start):
    """Return disjoint target offsets with 512 prior in-partition tokens available."""
    return min(end, max(start, partition_start + LIMIT)), end


def prepare(text, tokenizer):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)
    ids = encoded["input_ids"]
    starts = [start for start, _ in encoded["offset_mapping"]]
    boundaries = sorted({0, len(ids)} | {
        bisect_left(starts, match.end()) for match in re.finditer(r"\n\n", text)
    })
    chunks = [
        dict(token_start=start, token_end=end, tokens=end - start,
             token_sha256=digest_ids(ids[start:end]))
        for start, end in chunk_spans(len(ids), boundaries)
    ]
    assert sum(chunk["tokens"] for chunk in chunks) == len(ids)
    assert all(0 < chunk["tokens"] <= LIMIT for chunk in chunks)
    assert all(a["token_end"] == b["token_start"] for a, b in zip(chunks, chunks[1:]))
    splits = partition_train_test(chunks)
    test = splits["test"]
    test_start = test[0]["token_start"]
    for chunk in test:
        first, last = score_range(chunk["token_start"], chunk["token_end"], test_start)
        chunk.update(score_start=first, score_end=last)
    assert sum(c["score_end"] - c["score_start"] for c in test) == max(
        0, test[-1]["token_end"] - test_start - LIMIT
    )
    return ids, splits, sum(c["token_end"] not in boundaries for c in chunks)



def rebuild(reviewed, tokenizer_file, output):
    """Verify the editorial inputs before rebuilding their token streams."""
    from transformers import PreTrainedTokenizerFast

    from twin.data import load_memoirs

    summary = json.loads((reviewed / "summary.json").read_text(encoding="utf-8"))
    tokenizer_hash = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
    if tokenizer_hash != summary["tokenizer_json_sha256"]:
        raise ValueError("tokenizer does not match the reviewed corpus")
    if summary["chunk_limit"] != LIMIT or summary["lookback"] != LIMIT:
        raise ValueError("reviewed corpus uses a different chunk limit or lookback")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file))

    with TemporaryDirectory(dir=output.parent) as scratch:
        staged = Path(scratch) / "bundle"
        staged.mkdir()
        seen = set()
        for book in summary["books"]:
            key = book["id"]
            expected_path = f"{key}/draft.txt"
            if (not re.fullmatch(r"[a-z0-9][a-z0-9-]*", key) or key in seen
                    or book["status"] != "tokenized draft" or book["draft_path"] != expected_path):
                raise ValueError(f"expected a reviewed draft with a unique book ID: {key}")
            seen.add(key)
            text = (reviewed / expected_path).read_bytes()
            if hashlib.sha256(text).hexdigest() != book["draft_sha256"]:
                raise ValueError(f"reviewed draft hash mismatch: {key}")
            ids, splits, cuts = prepare(text.decode("utf-8"), tokenizer)
            folder = staged / key
            folder.mkdir()
            (folder / "draft.txt").write_bytes(text)
            for name, payload in (("tokens", ids), ("chunks", splits)):
                (folder / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                       encoding="utf-8")
            book.update(tokens=len(ids), paragraph_interior_cuts=cuts,
                        below_provisional_minimum=len(ids) < 25000,
                        split_tokens={name: sum(c["tokens"] for c in group)
                                      for name, group in splits.items()},
                        held_out_targets={"test": sum(c["score_end"] - c["score_start"]
                                                     for c in splits["test"])})
        (staged / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
        load_memoirs(staged)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("tokenizer_file", type=Path, help="Pinned Qwen tokenizer.json")
    parser.add_argument("output", type=Path, help="New bundle directory")
    args = parser.parse_args()
    print(f"Rebuilt {rebuild(args.reviewed, args.tokenizer_file, args.output)} memoirs")


if __name__ == "__main__":
    main()
