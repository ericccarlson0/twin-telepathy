"""Build layerwise activation directions from the pinned memoir training split."""

import argparse
import json
from pathlib import Path

import torch

from twin.data import load_memoirs
from twin.models import load_model


@torch.inference_mode()
def mean_chunk_states(model, chunks):
    """Average each chunk over tokens, then give each chunk equal weight."""
    total = None
    device = next(model.parameters()).device
    for chunk in chunks:
        ids = torch.tensor([chunk], device=device)
        states = model.base_model(input_ids=ids, output_hidden_states=True,
                                  use_cache=False, return_dict=True).hidden_states
        # Hidden state 0 is the embedding output. Index L+1 maps to block L.
        means = torch.stack([state[0].float().mean(0) for state in states]).cpu()
        total = means if total is None else total + means
    if total is None:
        raise ValueError("no training chunks")
    return total / len(chunks)


def build_vectors(model, books, max_chunks=None):
    """Subtract an equal-weight mean of the other authors at each layer."""
    if len(books) < 2:
        raise ValueError("need at least two authors")
    means, counts = {}, {}
    for author, book in books.items():
        chunks = book.train[:max_chunks]
        means[author] = mean_chunk_states(model, chunks)
        counts[author] = len(chunks)
    total = torch.stack(list(means.values())).sum(dim=0)
    vectors = {i: {name: mean[i + 1] - (total[i + 1] - mean[i + 1]) / (len(means) - 1)
                   for name, mean in means.items()}
               for i in range(total.shape[0] - 1)}
    return means, vectors, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", nargs="+", help="restrict both targets and contrast pool for a smoke test")
    parser.add_argument("--max-chunks", type=int, help="use this many initial chunks per author for a smoke test")
    parser.add_argument("--device")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()
    if args.max_chunks is not None and args.max_chunks <= 0:
        parser.error("--max-chunks must be positive")
    books, summary = load_memoirs(args.bundle, with_previous_chunk=False)
    if args.target:
        if len(set(args.target)) != len(args.target) or not set(args.target) <= books.keys():
            parser.error("--target must list distinct IDs from the bundle")
        books = {name: books[name] for name in args.target}
    if len(books) < 2:
        parser.error("need at least two authors")
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists")
    revision = summary["revision"]
    if not revision:
        parser.error("bundle must specify a pinned checkpoint revision")
    model, _ = load_model(summary["checkpoint"], device=args.device, dtype=args.dtype, revision=revision)
    means, vectors, counts = build_vectors(model, books, args.max_chunks)
    args.output.mkdir()
    torch.save(means, args.output / "author_mean.pt")
    torch.save(vectors, args.output / "vecs.pt")
    (args.output / "settings.json").write_text(json.dumps({
        "checkpoint": summary["checkpoint"], "revision": revision,
        "authors": list(books), "chunks_per_author": counts, "context": "chunk only",
        "aggregation": "equal chunk means, then equal author contrast means",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
