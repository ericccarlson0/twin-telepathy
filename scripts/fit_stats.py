#!/usr/bin/env python
"""Fit the stats of every book in data_dir for weight and activation steering: one pass over each book's train
chunks (its full text unless heldout), cached in cache_dir and copied to <run_root>/stats; then (unless --no-grads)
GAAS's gradients, one more pass (forward and backward) over each of its books (a survey's targets only), cached and
copied the same way. answer.py (weight, activation, gaas) fits any stats and gradients not in the cache itself."""
from dataclasses import asdict

from twin.config import parse_args
from twin.experiment import _summary_sha256, fit_grads, fit_stats, gaas_books, load_bundle, load_bundle_model
from twin.monitor import RunLogger


def main():
    cfg, args = parse_args(__doc__, targets=False,
                           **{"--no-grads": dict(action="store_true", help="skip GAAS's gradient pass")})
    model, tok = load_bundle_model(cfg)
    books, summary = load_bundle(cfg.data_dir, cfg)
    logger = RunLogger(cfg.run_root, "fit_stats", asdict(cfg))
    logger.save_json("data.json", {"data_dir": cfg.data_dir, "summary_sha256": _summary_sha256(cfg.data_dir),
                                   **summary})
    fit_stats(model, tok, books, cfg, logger)
    if not args.no_grads:
        fit_grads(model, tok, gaas_books(books, summary)[0], cfg, logger)
    logger.log("done", run_dir=str(logger.dir))
    logger.close()


if __name__ == "__main__":
    main()
