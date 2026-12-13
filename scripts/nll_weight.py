#!/usr/bin/env python
"""weight steering on memoir targets: edit, held-out NLL against the unedited model and the random-mask control,
revert (over the rho / alpha / beta grid). Always holds out each book's test chunks."""
from twin.config import parse_args
from twin.experiment import load_bundle, load_bundle_model, run_weight_targets


def main():
    cfg, args = parse_args(__doc__)
    cfg.heldout = True
    model, tok = load_bundle_model(cfg)
    targets = sorted(load_bundle(cfg.data_dir, cfg)[0]) if args.all else args.target
    for run_dir in run_weight_targets(cfg, model, tok, targets):
        print("run dir:", run_dir)


if __name__ == "__main__":
    main()
