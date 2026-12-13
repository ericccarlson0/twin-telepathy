#!/usr/bin/env python
"""Answer open-ended questions (one per line in each of answer.questions_files) with each target's contrastive weight
edit and the random-mask control (chat template, thinking off), plus the unedited model. Stats not in the cache are fit
first (see fit_stats.py). Writes answers.json in each target's run dir."""
from twin.config import parse_args
from twin.experiment import answer_weight_targets, load_bundle, load_bundle_model, load_questions


def main():
    cfg, args = parse_args(__doc__)
    assert cfg.answer.do_sample or cfg.answer.n_samples == 1, "n_samples > 1 needs do_sample"
    questions = load_questions(cfg)
    model, tok = load_bundle_model(cfg)
    targets = sorted(load_bundle(cfg.data_dir, cfg)[0]) if args.all else args.target
    for run_dir in answer_weight_targets(cfg, model, tok, targets, questions):
        print("run dir:", run_dir)


if __name__ == "__main__":
    main()
