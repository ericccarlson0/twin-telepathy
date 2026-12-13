#!/usr/bin/env python
"""weight steering on memoir targets: edit, held-out NLL against the unedited model and the random-mask control,
revert (over the rho / alpha / beta grid)."""
import argparse
import dataclasses

from twin.experiment import Config, load_bundle, run_weight_targets
from twin.models import load_model


def main():
    d = Config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", nargs="+", default=[], help="book ID(s) (author--title) in --data-dir")
    ap.add_argument("--all", action="store_true", help="every book in --data-dir as a target, in one process")
    ap.add_argument("--model", default=d.model)
    ap.add_argument("--data-dir", default=d.data_dir, help="bundle prepared by twin.memoir_prep")
    ap.add_argument("--contrast", default=d.contrast, help="'others' or path to another prepared bundle")
    ap.add_argument("--pool", default=d.pool, choices=["balanced", "pooled"])
    ap.add_argument("--rho", type=float, nargs="+", default=d.rho)
    ap.add_argument("--alpha", type=float, nargs="+", default=d.alpha)
    ap.add_argument("--beta", type=float, nargs="+", default=d.beta)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--eval-batch-size", type=int, default=d.eval_batch_size)
    ap.add_argument("--device", default=d.device)
    ap.add_argument("--device-map", default=d.device_map, help="'auto' to shard across GPUs")
    ap.add_argument("--dtype", default=d.dtype, choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--include", nargs="+", default=d.include, help="regexes over layer names")
    ap.add_argument("--exclude", nargs="+", default=d.exclude, help="regexes over layer names")
    ap.add_argument("--no-random-control", dest="random_control", action="store_false")
    ap.add_argument("--prompts-file", help="one prompt per line")
    ap.add_argument("--save-deltas", action="store_true", help="save sparse weight patches")
    ap.add_argument("--seed", type=int, default=d.seed)
    args = vars(ap.parse_args())
    p_file = args.pop("prompts_file")
    if p_file:
        args["gen_prompts"] = [line.strip() for line in open(p_file) if line.strip()]
    all_books, targets = args.pop("all"), args.pop("target")
    cfg = Config(**{k: v for k, v in args.items() if k in {f.name for f in dataclasses.fields(Config)}}, heldout=True)
    assert targets or all_books, "--target or --all is required"
    model, tok = load_model(cfg.model, cfg.device, cfg.dtype, cfg.device_map)
    if all_books:
        targets = sorted(load_bundle(cfg.data_dir, cfg)[0])
    for run_dir in run_weight_targets(cfg, model, tok, targets):
        print("run dir:", run_dir)


if __name__ == "__main__":
    main()
