#!/usr/bin/env python
"""Train a LoRA adapter for each target on its train chunks (its full text unless --heldout), one pass, one step per
chunk, each chunk read after the previous one (context, not trained on) unless --no-context. The model and revision
are the bundle's. Writes <run>/plan.json (checked on resume), <run>/adapters/<book ID>/{adapter/, training.json} and a
log in <run>/logs; targets with an adapter are skipped."""
import argparse
import json
import shutil
from pathlib import Path

import torch

from twin.data import load_memoirs
from twin.experiment import Config, _summary_sha256
from twin.lora import train_adapter
from twin.models import load_model, release_memory
from twin.monitor import RunLogger


def main():
    d = Config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="run directory (reused to resume)")
    ap.add_argument("--target", nargs="+", default=[], help="book ID(s) (author--title) in --data-dir")
    ap.add_argument("--all", action="store_true", help="every book in --data-dir")
    ap.add_argument("--data-dir", default=d.data_dir)
    ap.add_argument("--heldout", action="store_true", help="train on the train split only (else the full text)")
    ap.add_argument("--no-context", dest="context", action="store_false")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--device", default=d.device)
    ap.add_argument("--dtype", default=d.dtype, choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--seed", type=int, default=d.seed)
    args = ap.parse_args()
    assert args.target or args.all, "--target or --all is required"
    books, summary = load_memoirs(args.data_dir, heldout=args.heldout)
    targets = sorted(books) if args.all else args.target
    missing = [t for t in targets if t not in books]
    assert targets and not missing, f"targets not in {args.data_dir}: {missing[:5]}"

    lora = {"rank": args.rank, "alpha": args.alpha, "dropout": args.dropout, "lr": args.lr}
    plan = {"model": summary["checkpoint"], "revision": summary["revision"], "dtype": args.dtype,
            "heldout": args.heldout, "context": args.context, "seed": args.seed, "lora": lora,
            "summary_sha256": _summary_sha256(args.data_dir),
            "books": {n: {"n_chunks": len(b.train), "n_tokens": b.n_train_tokens} for n, b in books.items()}}
    run = Path(args.run)
    path = run / "plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == plan, f"{path} differs from this config or bundle; use a new --run"
    else:
        run.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(plan, indent=2))

    todo = [t for t in targets if not (run / "adapters" / t).is_dir()]
    logger = RunLogger(run / "logs", "train_lora", {**vars(args), "targets": todo})
    logger.log("plan", n_targets=len(targets), n_done=len(targets) - len(todo))
    for t in todo:
        book = books[t]
        if args.context:
            seqs, masks = book.train, book.train_masks
        else:
            seqs = [s[len(s) - sum(m):] for s, m in zip(book.train, book.train_masks)]
            seqs, masks = [s for s in seqs if len(s) > 1], None
        torch.manual_seed(args.seed)
        model, _ = load_model(plan["model"], args.device, args.dtype, revision=plan["revision"])
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        staged = run / "staging" / t
        shutil.rmtree(staged, ignore_errors=True)
        losses = train_adapter(model, seqs, masks, staged / "adapter", plan["revision"], **lora)
        (staged / "training.json").write_text(json.dumps({"losses": losses, **plan["books"][t]}, indent=2))
        (run / "adapters").mkdir(exist_ok=True)
        staged.rename(run / "adapters" / t)
        logger.log("trained", target=t, n_steps=len(losses), loss_mean=sum(losses) / len(losses),
                   loss_last=losses[-1])
        del model
        release_memory()
    logger.log("done", run_dir=str(run))
    logger.close()


if __name__ == "__main__":
    main()
