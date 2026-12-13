#!/usr/bin/env python
"""Answer open-ended questions (one per line in --questions-file) with each target's contrastive weight edit
and its random-mask control (chat template, thinking off), plus the unedited model. Stats not in the cache are fit
first (see fit_stats.py). Writes answers.json in each target's run dir."""
import argparse

from twin.experiment import WeightAnswerConfig, answer_weight_targets, load_bundle
from twin.models import load_model


def main():
    d = WeightAnswerConfig()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions-file", required=True)
    ap.add_argument("--target", nargs="+", default=[], help="book ID(s) (author--title) in --data-dir")
    ap.add_argument("--all", action="store_true", help="every book in --data-dir")
    ap.add_argument("--model", default=d.model)
    ap.add_argument("--data-dir", default=d.data_dir)
    ap.add_argument("--heldout", action="store_true", help="fit on the train split only (else the full text)")
    ap.add_argument("--pool", default=d.pool, choices=["balanced", "pooled"])
    ap.add_argument("--rho", type=float, nargs="+", default=d.rho)
    ap.add_argument("--alpha", type=float, nargs="+", default=d.alpha)
    ap.add_argument("--beta", type=float, nargs="+", default=d.beta)
    ap.add_argument("--no-random-control", dest="random_control", action="store_false")
    ap.add_argument("--batch-size", type=int, default=d.batch_size, help="for stats not in the cache")
    ap.add_argument("--device", default=d.device)
    ap.add_argument("--dtype", default=d.dtype, choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--sample", dest="do_sample", action="store_true", help="sample (else greedy)")
    ap.add_argument("--n", dest="n_samples", type=int, default=d.n_samples, help="answers per question")
    ap.add_argument("--max-new-tokens", type=int, default=d.max_new_tokens)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--run-root", default=d.run_root)
    args = vars(ap.parse_args())
    questions = [line.strip() for line in open(args.pop("questions_file")) if line.strip()]
    all_books, targets = args.pop("all"), args.pop("target")
    cfg = WeightAnswerConfig(questions=questions, **args)
    assert targets or all_books, "--target or --all is required"
    assert cfg.do_sample or cfg.n_samples == 1, "--n > 1 needs --sample"
    model, tok = load_model(cfg.model, cfg.device, cfg.dtype)
    if all_books:
        targets = sorted(load_bundle(cfg.data_dir, cfg)[0])
    for run_dir in answer_weight_targets(cfg, model, tok, targets):
        print("run dir:", run_dir)


if __name__ == "__main__":
    main()
