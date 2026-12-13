#!/usr/bin/env python
"""Answer open-ended questions (one per line in each of answer.questions_files) with each target's activation steering
vector added at each activation.layers and activation.strengths (chat template, thinking off), plus the unsteered model.
A target's vector is its mean residual stream over its train chunks minus the unweighted mean over the other books in
data_dir (stats not in the cache are fit first; see fit_stats.py), rescaled to the mean norm over books (unless
activation.normalize is false); activation.vecs uses precomputed vectors instead. Each condition is also answered with a
random direction of the same norm (the control; seeded by layer, so answered once and reused for every target). Writes
answers.json in each target's run dir, and with answer.nll (and heldout) results.json: every book's held-out NLL under
each condition, against the unsteered model."""
import itertools
from dataclasses import asdict

import torch

from twin.activation import normalize_vectors, random_like, steer, steering_vectors
from twin.evaluate import chat_answers, compare
from twin.config import parse_args
from twin.experiment import (_slug, _summary_sha256, evaluate_heldout, fit_stats, load_bundle, load_bundle_model,
                             load_questions)
from twin.models import release_memory
from twin.monitor import RunLogger


def main():
    cfg, args = parse_args(__doc__)
    act, ans = cfg.activation, cfg.answer
    assert ans.do_sample or ans.n_samples == 1, "n_samples > 1 needs do_sample"
    assert cfg.heldout or not ans.nll, "answer.nll needs heldout"
    questions = load_questions(cfg)
    model, tok = load_bundle_model(cfg)
    books, summary = load_bundle(cfg.data_dir, cfg)
    targets = sorted(books) if args.all else args.target
    missing = [t for t in targets if t not in books]
    assert targets and not missing, f"targets not in {cfg.data_dir}: {missing[:5]}"
    given = torch.load(act.vecs, weights_only=True) if act.vecs else None
    if given is not None and act.normalize:
        given = {L: normalize_vectors(v) for L, v in given.items()}

    def answer():
        answers, n_truncated = chat_answers(model, tok, questions, ans.n_samples, ans.max_new_tokens, ans.do_sample,
                                            cfg.seed)
        release_memory()
        return answers, n_truncated

    def evaluate(tag):
        nll = evaluate_heldout(model, books, cfg.eval_batch_size, tok.pad_token_id, tag)
        release_memory()
        return nll

    base, base_truncated = answer()
    base_nll = evaluate(":base") if ans.nll else None
    all_vecs = None
    shared = {}
    for t in targets:
        logger = RunLogger(cfg.run_root, _slug(f"activation_answers_{t}"), {**asdict(cfg), "target": t})
        logger.save_json("data.json", {"data_dir": cfg.data_dir, "summary_sha256": _summary_sha256(cfg.data_dir),
                                       **summary})
        logger.log("answered", condition="base", n_truncated=base_truncated)
        if given is not None:
            vecs = {L: given[L][t if t in given[L] else t.split("--")[0]] for L in act.layers}
            logger.log("vectors", source=act.vecs, norms={L: v.norm().item() for L, v in vecs.items()})
        else:
            if all_vecs is None:
                stats = fit_stats(model, tok, books, cfg, logger)
                all_vecs = {L: steering_vectors(stats, L, act.normalize) for L in act.layers}
                del stats
            vecs = {L: all_vecs[L][t] for L in act.layers}
            logger.log("vectors", source="computed", norms={L: v.norm().item() for L, v in vecs.items()})
        variants = [("contrastive", vecs)]
        if act.random_control:
            variants.append(("random", {L: random_like(v, cfg.seed, L) for L, v in vecs.items()}))
        answers, results = {"base": base}, []
        for L, s in itertools.product(act.layers, act.strengths):
            for kind, variant_vecs in variants:
                condition = f"L{L}_s{s:g}_{kind}"
                if condition in shared:
                    answers[condition], nll, source = shared[condition]
                    logger.log("reused", condition=condition, target=source)
                else:
                    with steer(model, L, variant_vecs[L], s):
                        answers[condition], n_truncated = answer()
                        logger.log("answered", condition=condition, n_truncated=n_truncated)
                        nll = evaluate(f":{condition}") if ans.nll else None
                    if kind == "random":
                        shared[condition] = answers[condition], nll, t
                if ans.nll:
                    cmp = compare(base_nll, nll, t)
                    results.append({"condition": condition, "layer": L, "strength": s, "vector": kind, **cmp})
                    logger.log("eval", condition=condition, target_delta=cmp["target_delta"],
                               other_delta=cmp["other_delta_mean"], selectivity=cmp["selectivity"],
                               auroc=cmp["auroc"])
                    logger.save_json("results.json", results)
        logger.save_json("answers.json", {"questions": questions, "answers": answers})
        logger.log("done", run_dir=str(logger.dir))
        logger.close()
        print("run dir:", logger.dir)


if __name__ == "__main__":
    main()
