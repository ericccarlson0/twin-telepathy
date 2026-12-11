"""Plan, train, or prompt independent LoRA memoir adapters."""

import argparse
import fcntl
import gc
import hashlib
import json
import math
import random
import re
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from twin.data import load_memoirs
from twin.evaluate import generate
from twin.lora import load_adapter, train_adapter
from twin.models import load_model


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare(config):
    bundle = Path(config["bundle"])
    summary = json.loads((bundle / "summary.json").read_text())
    checkpoint = config["checkpoint"]
    revision = config["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision must be a full Hugging Face commit hash")
    if (checkpoint, revision) != (summary["checkpoint"], summary["revision"]):
        raise ValueError("checkpoint and revision must match the tokenized bundle")
    corpus, _ = load_memoirs(bundle, with_previous_chunk=False)
    names = config.get("authors", sorted(corpus))
    if not names or len(set(names)) != len(names) or any(name not in corpus for name in names):
        raise ValueError("choose one or more distinct book IDs in the bundle")
    books = {name: corpus[name] for name in names}
    cap = min(sum(len(chunk) for chunk in book.train if len(chunk) >= 2)
              for book in books.values())
    if cap < 2:
        raise ValueError("each author needs trainable chunks")
    full_split = config.get("full_training_split", False)
    if type(full_split) is not bool:
        raise ValueError("full_training_split must be a boolean")
    if full_split and "training_token_cap" in config:
        raise ValueError("choose full_training_split or training_token_cap")
    limit = None if full_split else config.get("training_token_cap", cap)
    if not full_split and (not isinstance(limit, int) or not 2 <= limit <= cap):
        raise ValueError(f"training_token_cap must be between 2 and {cap}")
    seed = config.get("seed", 42)
    batch_size = config.get("eval_batch_size", 4)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("eval_batch_size must be a positive integer")
    recipe = {"rank": 16, "alpha": 64, "dropout": 0.05, "learning_rate": 4e-4}
    overrides = config.get("lora", {})
    if overrides.keys() - recipe.keys():
        raise ValueError("unknown LoRA setting")
    recipe.update(overrides)
    if (any(type(recipe[k]) is not int or recipe[k] < 1 for k in ("rank", "alpha"))
            or not 0 <= recipe["dropout"] < 1
            or not math.isfinite(recipe["learning_rate"]) or recipe["learning_rate"] <= 0):
        raise ValueError("invalid LoRA settings")

    selections = {}
    for name, book in books.items():
        chunks = book.train
        order = list(range(len(chunks)))
        if not full_split:
            random.Random(seed).shuffle(order)
        selected, total = [], 0
        for index in order:
            length = len(chunks[index])
            if length >= 2 and (full_split or length <= limit - total):
                selected.append(index)
                total += length
        if not selected:
            raise ValueError(f"{name}: no training chunk fits the cap")
        # Preserve the book's order after selecting chunks from across its training split.
        selections[name] = {
            "train_indices": sorted(selected), "train_tokens": total,
            "test_targets": max(0, sum(map(len, book.heldout)) - 512),
            "tokens_sha256": digest(bundle / name / "tokens.json"),
            "chunks_sha256": digest(bundle / name / "chunks.json"),
        }
    targets = sum(row["test_targets"] for row in selections.values())
    plan = {
        "config": config, "authors": names, "bundle_summary_sha256": digest(bundle / "summary.json"),
        "checkpoint": checkpoint, "revision": revision, "seed": seed, "lora": recipe,
        "passes": 1, "training_token_cap": limit, "eval_batch_size": batch_size,
        "selections": selections, "base_targets": targets, "adapter_targets": targets * len(books),
        "adapter_book_pairs": len(books) ** 2,
    }
    return plan, books


def write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        staged.rename(path)


def load_checkpoint(plan):
    config = plan["config"]
    device = config.get("device", "cuda")
    dtype = config.get("dtype", "bfloat16")
    return load_model(plan["checkpoint"], device=device, dtype=dtype,
                      device_map={"": device}, revision=plan["revision"])


def generate_response(root, plan, prompt, *, author=None, max_new_tokens=80):
    if not prompt.strip() or max_new_tokens < 1:
        raise ValueError("provide a nonempty prompt and a positive token limit")
    if author is not None and author not in plan["authors"]:
        raise ValueError(f"author is not in the run plan: {author}")
    adapter = None if author is None else root / "adapters" / author / "adapter"
    if adapter is not None and not adapter.is_dir():
        raise ValueError(f"train the adapter for {author} first")
    model, tokenizer = load_checkpoint(plan)
    if adapter is not None:
        model = load_adapter(model, adapter)
    return generate(model, tokenizer, [prompt], max_new_tokens=max_new_tokens, do_sample=False)[0]


def run(root, plan, books):
    device = plan["config"].get("device", "cuda")

    def release():
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()

    (root / "adapters").mkdir(exist_ok=True)
    for name, book in books.items():
        dest = root / "adapters" / name
        if not dest.exists():
            with TemporaryDirectory(dir=dest.parent) as scratch:
                staged = Path(scratch) / "result"
                staged.mkdir()
                torch.manual_seed(plan["seed"])
                model, _ = load_checkpoint(plan)
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
                chunks = [book.train[i]
                          for i in plan["selections"][name]["train_indices"]]
                losses = train_adapter(model, chunks, staged / "adapter",
                                       revision=plan["revision"], **plan["lora"])
                del model
                release()
                write_json(staged / "training.json", {"losses": losses, **plan["selections"][name]})
                staged.rename(dest)
                print(f"Saved adapter for {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "TOML requires bundle, output, checkpoint and revision. Optional keys include authors, "
        "training_token_cap or full_training_split, seed, device, dtype, eval_batch_size and a [lora] table. "
        "Relative paths are resolved from the config file."))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan").add_argument("--config", type=Path, required=True)
    run_command = commands.add_parser("run", help="train missing adapters")
    run_command.add_argument("--run", type=Path, required=True)
    run_command.add_argument("--bundle", type=Path, help="alternate path to the identical corpus bundle")
    generation = commands.add_parser("generate", help="greedily continue a raw text prefix")
    generation.add_argument("--run", type=Path, required=True)
    generation.add_argument("--prompt", required=True)
    generation.add_argument("--max-new-tokens", type=int, default=80)
    source = generation.add_mutually_exclusive_group(required=True)
    source.add_argument("--author", help="book ID of the saved adapter")
    source.add_argument("--base", action="store_true", help="use the frozen checkpoint")
    args = parser.parse_args()

    if args.command == "plan":
        config = tomllib.loads(args.config.read_text())
        root = (args.config.parent / config.pop("output")).resolve()
        config["bundle"] = str((args.config.parent / config["bundle"]).resolve())
        plan, _ = prepare(config)
        root.mkdir(parents=True)
        write_json(root / "plan.json", plan)
        print(f"{len(plan['authors'])} adapters, {plan['base_targets']:,} base targets, "
              f"{plan['adapter_targets']:,} adapter targets. Plan saved to {root / 'plan.json'}")
        return

    root = args.run
    registered = json.loads((root / "plan.json").read_text())
    if args.command == "generate":
        print(generate_response(root, registered, args.prompt, author=args.author,
                                max_new_tokens=args.max_new_tokens))
        return
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("this run directory already has an active worker")
        config = dict(registered["config"])
        if args.bundle is not None:
            config["bundle"] = str(args.bundle.resolve())
        plan, books = prepare(config)
        plan["config"] = registered["config"]
        if plan != registered:
            parser.error("the corpus or computed plan changed; create a new run")
        run(root, plan, books)


if __name__ == "__main__":
    main()
