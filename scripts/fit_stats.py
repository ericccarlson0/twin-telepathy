#!/usr/bin/env python
"""Fit the stats of every book in --data-dir for weight and activation steering: one pass over each book's train
chunks (its full text unless --heldout), cached in .cache/stats. answer_weight.py and answer_activation.py fit any
stats not in the cache themselves."""
import argparse
from dataclasses import asdict

from twin.experiment import Config, _summary_sha256, fit_stats, load_bundle
from twin.models import load_model
from twin.monitor import RunLogger


def main():
    d = Config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=d.model)
    ap.add_argument("--data-dir", default=d.data_dir)
    ap.add_argument("--heldout", action="store_true", help="fit on the train split only (else the full text)")
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--device", default=d.device)
    ap.add_argument("--dtype", default=d.dtype, choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--run-root", default=d.run_root)
    cfg = Config(**vars(ap.parse_args()))
    model, tok = load_model(cfg.model, cfg.device, cfg.dtype)
    books, summary = load_bundle(cfg.data_dir, cfg)
    logger = RunLogger(cfg.run_root, "fit_stats", asdict(cfg))
    logger.save_json("data.json", {"data_dir": cfg.data_dir, "summary_sha256": _summary_sha256(cfg.data_dir),
                                   **summary})
    fit_stats(model, tok, books, cfg, logger)
    logger.log("done", run_dir=str(logger.dir))
    logger.close()


if __name__ == "__main__":
    main()
