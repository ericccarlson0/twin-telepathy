#!/usr/bin/env python
"""Answer open-ended questions (one per line in each of answer.questions_files; chat template, thinking off) with each
target's intervention for each --method (default: all three), plus the unsteered model (answered once, for every
method): weight (the contrastive weight edit), activation (the steering vector at each layer and strength) and lora (the
adapter in lora.run_dir); see the answer_*_targets functions in twin/experiment.py. Stats not in the cache are fit first
(see fit_stats.py). Writes answers.json in each target's run dir (<method>_answers_<target>), and for activation and
lora with answer.nll (and heldout) results.json."""
from twin.config import parse_args
from twin.experiment import (answer_activation_targets, answer_lora_targets, answer_questions, answer_weight_targets,
                             load_bundle, load_bundle_model, load_questions)

METHODS = {"weight": answer_weight_targets, "activation": answer_activation_targets, "lora": answer_lora_targets}


def main():
    cfg, args = parse_args(__doc__, **{"--method": dict(nargs="+", choices=list(METHODS), default=list(METHODS))})
    assert cfg.answer.do_sample or cfg.answer.n_samples == 1, "n_samples > 1 needs do_sample"
    questions = load_questions(cfg)
    model, tok = load_bundle_model(cfg)
    targets = sorted(load_bundle(cfg.data_dir, cfg)[0]) if args.all else args.target
    base = answer_questions(cfg, model, tok, questions)
    for method, answer_targets in METHODS.items():  # lora last: it wraps the model
        if method in args.method:
            for run_dir in answer_targets(cfg, model, tok, targets, questions, base):
                print("run dir:", run_dir)


if __name__ == "__main__":
    main()
