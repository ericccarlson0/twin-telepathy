#!/usr/bin/env python
"""Answer open-ended questions (one per line in each of answer.questions_files; chat template, thinking off) with each
target's intervention for each --method (default: all four), plus the unsteered model (answered once, for every
method):
weight (the contrastive weight edit),
activation (the steering vector at each layer and strength),
gaas (gradient-aligned activation steering: the same, with each gaas.k's GAAS vector; run dirs
gaas_k<k>_answers_<target>), and
lora (the adapter in lora.run_dir);
see the answer_*_targets functions in twin/experiment.py.
Writes answers.json in each target's run dir (<method>_answers_<target>)
With answer.capture (default), each condition's residual stream at the prompts (the output of decoder layer 24, or of
answer.capture_layers (None: every layer), at each question's last prompt token and averaged over its tokens; recorded in
the prefill, before any answer token) is saved too: activations.json in each run dir, pointing at activations/<condition>.pt.
With --set answer.generate=false, only the pre-answer activations are collected (one forward pass per condition, no answers;
run dirs <method>_activations_<target>).
--all: every book, or a survey bundle's targets."""
from twin.config import parse_args
from twin.data import bundle_targets
from twin.experiment import (answer_activation_targets, answer_gaas_targets, answer_lora_targets, answer_questions,
                             answer_weight_targets, load_bundle, load_bundle_model, load_questions)

METHODS = {"weight": answer_weight_targets, "activation": answer_activation_targets, "gaas": answer_gaas_targets,
           "lora": answer_lora_targets}


def main():
    cfg, args = parse_args(__doc__, **{"--method": dict(nargs="+", choices=list(METHODS), default=list(METHODS))})
    assert cfg.answer.do_sample or cfg.answer.n_samples == 1, "n_samples > 1 needs do_sample"
    assert cfg.answer.generate or cfg.answer.capture, "answer.generate and answer.capture are both off"
    questions = load_questions(cfg)
    model, tok = load_bundle_model(cfg)
    targets = bundle_targets(*load_bundle(cfg.data_dir, cfg)) if args.all else args.target
    base = answer_questions(cfg, model, tok, questions)
    for method, answer_targets in METHODS.items():  # lora last: it wraps the model
        if method in args.method:
            for run_dir in answer_targets(cfg, model, tok, targets, questions, base):
                print("run dir:", run_dir)


if __name__ == "__main__":
    main()
