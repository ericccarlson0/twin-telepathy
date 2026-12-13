#!/usr/bin/env python
"""Fit the stats of every book in data_dir for weight and activation steering: one pass over each book's train
chunks (its full text unless heldout), cached in cache_dir. answer_weight.py and answer_activation.py fit any stats
not in the cache themselves."""
from dataclasses import asdict

from twin.config import parse_args
from twin.experiment import _summary_sha256, fit_stats, load_bundle
from twin.models import load_model
from twin.monitor import RunLogger


def main():
    cfg, _ = parse_args(__doc__, targets=False)
    model, tok = load_model(cfg.model, cfg.device, cfg.dtype, cfg.device_map)
    books, summary = load_bundle(cfg.data_dir, cfg)
    logger = RunLogger(cfg.run_root, "fit_stats", asdict(cfg))
    logger.save_json("data.json", {"data_dir": cfg.data_dir, "summary_sha256": _summary_sha256(cfg.data_dir),
                                   **summary})
    fit_stats(model, tok, books, cfg, logger)
    logger.log("done", run_dir=str(logger.dir))
    logger.close()


if __name__ == "__main__":
    main()
