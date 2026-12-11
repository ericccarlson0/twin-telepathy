"""Training-only run with a shared frozen pass for both steering methods."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from twin.data import load_memoirs, make_batches
from twin.importance import StatsPool, collect_activation_stats
from twin.lora import train_adapter
from twin.models import get_linear_layers, load_model, release_memory
from twin.steering import apply_edit, compute_masks


class ChunkMean:
    def __init__(self):
        self.total = None
        self.count = 0
        self.batches = 0

    def __call__(self, states, mask):
        weights = mask.float()
        normalized = weights / weights.sum(dim=1, keepdim=True)
        sums = torch.stack([
            (state.float() * normalized.unsqueeze(-1)).sum(dim=(0, 1))
            for state in states[1:]
        ]).cpu()
        self.total = sums if self.total is None else self.total + sums
        self.count += mask.shape[0]
        self.batches += 1

    def mean(self):
        return self.total / self.count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--authors", nargs="+", help="author pool; default is all books")
    parser.add_argument("--max-chunks", type=int, help="prefix of the training split for a smoke run")
    parser.add_argument("--weight-layer", action="append", help="matching module regex; default is all steerable layers except LM head")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    raw, summary = load_memoirs(args.bundle, with_previous_chunk=False)
    context, _ = load_memoirs(args.bundle)
    authors = args.authors or sorted(raw)
    if len(set(authors)) < 2 or len(set(authors)) != len(authors) or not set(authors) <= raw.keys():
        parser.error("choose at least two distinct author IDs from the bundle")
    if args.batch_size < 1 or (args.max_chunks is not None and args.max_chunks < 1):
        parser.error("batch and chunk limits must be positive")
    checkpoint, revision = summary["checkpoint"], summary["revision"]
    if not revision:
        parser.error("bundle must pin the model revision")
    chunks = {a: raw[a].train[:args.max_chunks] for a in authors}
    if any(len(c) < 2 for group in chunks.values() for c in group):
        parser.error("LoRA training requires at least two tokens per selected chunk")
    recipe = dict(rank=8, alpha=32, dropout=0.05, learning_rate=4e-4)
    args.output.mkdir()
    settings = dict(checkpoint=checkpoint, revision=revision, authors=authors,
                    bundle_sha256=hashlib.sha256((args.bundle / "summary.json").read_bytes()).hexdigest(),
                    train_chunks={a: len(c) for a, c in chunks.items()},
                    train_tokens={a: sum(map(len, c)) for a, c in chunks.items()},
                    steering_context="previous chunk, masked out of both methods' statistics",
                    activation_aggregation="equal-weight chunk means and author contrast means",
                    weight_pool="balanced", weight_standardize=True, rho=0.01,
                    weight_alpha=0.1, weight_beta=0.1, weight_layer_patterns=args.weight_layer,
                    batch_size=args.batch_size, device=args.device, dtype="bfloat16", lora=recipe, seed=42)
    (args.output / "registration.json").write_text(json.dumps(settings, indent=2) + "\n")
    model_args = dict(device=args.device, device_map={"": args.device}, dtype="bfloat16", revision=revision)
    model, tokenizer = load_model(checkpoint, **model_args)
    layers = get_linear_layers(model, include=args.weight_layer)
    if not layers:
        raise ValueError("no weight layers matched")
    statistics, means, batches = {}, {}, {}
    for author in authors:
        book, limit = context[author], len(chunks[author])
        acc = ChunkMean()
        stream = make_batches(book.train[:limit], args.batch_size, tokenizer.pad_token_id, book.train_masks[:limit])
        stats = collect_activation_stats(model, layers, stream, on_hidden_states=acc)
        assert stats.n_tokens == settings["train_tokens"][author] and acc.count == limit
        stats.save(args.output / author / "weight_stats.pt")
        statistics[author], means[author], batches[author] = stats, acc.mean(), acc.batches
    total = torch.stack(list(means.values())).sum(0)
    pool = StatsPool(statistics.values(), mode="balanced")
    diagnostics = {}
    for author in authors:
        folder = args.output / author
        vector = means[author] - (total - means[author]) / (len(authors) - 1)
        assert torch.isfinite(vector).all()
        torch.save(vector, folder / "activation_vectors.pt")
        masks, diags = compute_masks(layers, statistics[author], pool.without(statistics[author]),
                                     settings["rho"], standardize=True)
        torch.save({name: {"amp": mask.amp.cpu(), "sup": mask.sup.cpu()} for name, mask in masks.items()},
                   folder / "weight_masks.pt")
        edit = apply_edit(layers, masks, settings["weight_alpha"], settings["weight_beta"])
        try:
            edit.save_delta(folder / "weight_delta.pt")
        finally:
            edit.revert()
        diagnostics[author] = {"activation_shape": list(vector.shape), "weight_masks": diags}

    del edit, layers, model
    release_memory()
    for author in authors:
        torch.manual_seed(settings["seed"])
        model, _ = load_model(checkpoint, **model_args)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        losses = train_adapter(model, chunks[author], args.output / author / "adapter",
                               revision=revision, **recipe)
        diagnostics[author]["lora_losses"] = losses
        del model
        release_memory()
    (args.output / "result.json").write_text(json.dumps({
        "shared_forward_batches": batches, "authors": diagnostics,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
