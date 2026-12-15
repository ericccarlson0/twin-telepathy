#!/usr/bin/env python
"""Train a LoRA adapter for each target on its train chunks (its full text unless heldout), one pass, one step per
chunk, each chunk read after the previous one (context, not trained on) unless lora.context is false; for a survey
bundle, one step per answer, trained on the answer tokens after the question (context). The model and revision are
the bundle's. --all: every book, or a survey bundle's targets. Writes <lora.run_dir>/plan.json (checked on resume), <lora.run_dir>/adapters/<book ID>/
{adapter/, training.json} and a log in <lora.run_dir>/logs; targets with an adapter are skipped."""
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch

from twin.config import parse_args
from twin.data import bundle_targets, load_data
from twin.experiment import _summary_sha256
from twin.lora import train_adapter
from twin.models import load_model, release_memory
from twin.monitor import RunLogger


def main():
    cfg, args = parse_args(__doc__)
    books, summary = load_data(cfg.data_dir, heldout=cfg.heldout)
    assert cfg.lora.context or summary.get("kind") != "survey", "a survey answer needs its question (lora.context)"
    cfg.revision = cfg.revision or summary["revision"]
    assert (cfg.model, cfg.revision) == (summary["checkpoint"], summary["revision"]), \
        f"{cfg.data_dir} was tokenized for {summary['checkpoint']}@{summary['revision']}"
    targets = bundle_targets(books, summary) if args.all else args.target
    missing = [t for t in targets if t not in books]
    assert targets and not missing, f"targets not in {cfg.data_dir}: {missing[:5]}"

    lora = {k: v for k, v in asdict(cfg.lora).items() if k != "run_dir"}
    plan = {"model": summary["checkpoint"], "revision": summary["revision"], "dtype": cfg.dtype,
            "heldout": cfg.heldout, "seed": cfg.seed, "lora": lora, "summary_sha256": _summary_sha256(cfg.data_dir),
            "books": {n: {"n_chunks": len(b.train), "n_tokens": b.n_train_tokens} for n, b in books.items()}}
    run = Path(cfg.lora.run_dir)
    path = run / "plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == plan, f"{path} differs from this config or bundle"
    else:
        run.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(plan, indent=2))

    todo = [t for t in targets if not (run / "adapters" / t).is_dir()]
    logger = RunLogger(run / "logs", "train_lora", {**asdict(cfg), "targets": todo})
    logger.log("plan", n_targets=len(targets), n_done=len(targets) - len(todo))
    for t in todo:
        book = books[t]
        if cfg.lora.context:
            seqs, masks = book.train, book.train_masks
        else:
            seqs = [s[len(s) - sum(m):] for s, m in zip(book.train, book.train_masks)]
            seqs, masks = [s for s in seqs if len(s) > 1], None
        torch.manual_seed(cfg.seed)
        model, _ = load_model(plan["model"], cfg.device, cfg.dtype, cfg.device_map, plan["revision"])
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        staged = run / "staging" / t
        shutil.rmtree(staged, ignore_errors=True)
        losses = train_adapter(model, seqs, masks, staged / "adapter", plan["revision"], cfg.lora.rank,
                               cfg.lora.alpha, cfg.lora.dropout, cfg.lora.lr)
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
