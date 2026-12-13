#!/usr/bin/env python
"""Contrastive steering toward Twin-2K-500 people (see twin.experiment.SurveyConfig)."""
import argparse
import dataclasses

from twin.config import WeightConfig
from twin.experiment import SurveyConfig, run_survey_targets, select_people
from twin.data import load_corpus
from twin.models import load_model


def main():
    d, w = SurveyConfig(), WeightConfig()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", nargs="+", default=[], help="pid(s) (directories under --data-dir)")
    ap.add_argument("--all", action="store_true", help="every person in the stats set as a target")
    ap.add_argument("--list-panel", action="store_true", help="print the evaluation panel and exit")
    ap.add_argument("--model", default=d.model)
    ap.add_argument("--data-dir", default=d.data_dir)
    ap.add_argument("--pool", default=w.pool, choices=["balanced", "pooled"])
    ap.add_argument("--rho", type=float, nargs="+", default=w.rho)
    ap.add_argument("--alpha", type=float, nargs="+", default=w.alpha)
    ap.add_argument("--beta", type=float, nargs="+", default=w.beta)
    ap.add_argument("--heldout-frac", type=float, default=d.heldout_frac)
    ap.add_argument("--stats-frac", type=float, default=d.stats_frac)
    ap.add_argument("--panel-size", type=int, default=d.panel_size)
    ap.add_argument("--contrast-k", type=int, default=d.contrast_k)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--eval-batch-size", type=int, default=d.eval_batch_size)
    ap.add_argument("--mask-score", default=d.mask_score, choices=["ref", "contrast"])
    ap.add_argument("--questions", default=d.questions, choices=["all", "choice"],
                    help="question types whose answers count (stats, evaluation, reference prompts)")
    ap.add_argument("--device", default=d.device)
    ap.add_argument("--device-map", default=d.device_map, help="'auto' to shard across GPUs")
    ap.add_argument("--dtype", default=d.dtype, choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--no-random-control", dest="random_control", action="store_false")
    ap.add_argument("--no-standardize", dest="standardize", action="store_false")
    ap.add_argument("--save-deltas", action="store_true", help="save sparse weight patches")
    ap.add_argument("--seed", type=int, default=d.seed)
    args = vars(ap.parse_args())
    corpus = load_corpus(args["data_dir"])
    stats_set, panel = select_people(list(corpus), args["stats_frac"], args["panel_size"], args["seed"])
    if args.pop("list_panel"):
        print("\n".join(panel))
        return
    targets = stats_set if args.pop("all") else args.pop("target")
    assert targets, "--target or --all is required"
    weight = WeightConfig(**{k: args.pop(k) for k in [f.name for f in dataclasses.fields(WeightConfig)] if k in args})
    cfg = SurveyConfig(weight=weight, **{k: v for k, v in args.items()
                                         if k in {f.name for f in dataclasses.fields(SurveyConfig)} - {"target"}})
    model, tok = load_model(cfg.model, cfg.device, cfg.dtype, cfg.device_map)
    for run_dir in run_survey_targets(cfg, model, tok, targets, corpus):
        print("run dir:", run_dir)


if __name__ == "__main__":
    main()
