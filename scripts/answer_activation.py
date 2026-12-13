#!/usr/bin/env python
"""Answer open-ended questions (one per line in --questions-file) with each target's activation steering vector added
at each --layer and --strength (chat template, thinking off), plus the unsteered model. A target's vector is its mean
residual stream over its train chunks minus the unweighted mean over the other books in --data-dir (stats are cached),
rescaled to the mean norm over books (unless --no-normalize); --vecs uses precomputed vectors instead. Each condition
is also answered with a random direction of the same norm (the control). Writes answers.json in each target's run
dir, and with --nll (and --heldout) results.json: every book's held-out NLL under each condition, against the
unsteered model."""
import argparse
import itertools

import torch

from twin.activation import normalize_vectors, random_like, steer, steering_vectors
from twin.evaluate import chat_answers, compare
from twin.experiment import Config, _slug, _summary_sha256, evaluate_heldout, get_stats, load_bundle, stat_modules
from twin.models import load_model, release_memory
from twin.monitor import RunLogger


def main():
    d = Config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions-file", required=True)
    ap.add_argument("--target", nargs="+", default=[], help="book ID(s) (author--title) in --data-dir")
    ap.add_argument("--all", action="store_true", help="every book in --data-dir")
    ap.add_argument("--layer", type=int, nargs="+", required=True, help="decoder layer(s) whose output is steered")
    ap.add_argument("--strength", type=float, nargs="+", required=True, help="multiplier(s) of the vector")
    ap.add_argument("--vecs", default=None,
                    help="torch file {layer: {book ID or author: vector}} to use instead of computed vectors")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false")
    ap.add_argument("--no-random-control", dest="random_control", action="store_false")
    ap.add_argument("--model", default=d.model)
    ap.add_argument("--data-dir", default=d.data_dir)
    ap.add_argument("--heldout", action="store_true", help="fit on the train split only (else the full text)")
    ap.add_argument("--nll", action="store_true", help="the NLL sanity check (needs --heldout)")
    ap.add_argument("--batch-size", type=int, default=d.batch_size, help="for stats not in the cache")
    ap.add_argument("--eval-batch-size", type=int, default=d.eval_batch_size)
    ap.add_argument("--device", default=d.device)
    ap.add_argument("--dtype", default=d.dtype, choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--sample", dest="do_sample", action="store_true", help="sample (else greedy)")
    ap.add_argument("--n", dest="n_samples", type=int, default=1, help="answers per question")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--run-root", default=d.run_root)
    args = ap.parse_args()
    assert args.target or args.all, "--target or --all is required"
    assert args.do_sample or args.n_samples == 1, "--n > 1 needs --sample"
    assert args.heldout or not args.nll, "--nll needs --heldout"
    questions = [line.strip() for line in open(args.questions_file) if line.strip()]
    cfg = Config(model=args.model, data_dir=args.data_dir, heldout=args.heldout, batch_size=args.batch_size,
                 device=args.device, dtype=args.dtype, seed=args.seed, run_root=args.run_root)
    model, tok = load_model(cfg.model, cfg.device, cfg.dtype)
    model.requires_grad_(False)  # loaded first: load_bundle checks the cached model's revision
    books, summary = load_bundle(cfg.data_dir, cfg)
    targets = sorted(books) if args.all else args.target
    missing = [t for t in targets if t not in books]
    assert targets and not missing, f"targets not in {cfg.data_dir}: {missing[:5]}"
    modules = stat_modules(model, cfg)
    given = torch.load(args.vecs, weights_only=True) if args.vecs else None
    if given is not None and args.normalize:
        given = {L: normalize_vectors(v) for L, v in given.items()}

    def answer():
        answers, n_truncated = chat_answers(model, tok, questions, args.n_samples, args.max_new_tokens,
                                            args.do_sample, args.seed)
        release_memory()
        return answers, n_truncated

    def evaluate(tag):
        nll = evaluate_heldout(model, books, args.eval_batch_size, tok.pad_token_id, tag)
        release_memory()
        return nll

    base, base_truncated = answer()
    base_nll = evaluate(":base") if args.nll else None
    all_vecs = None
    for t in targets:
        logger = RunLogger(cfg.run_root, _slug(f"activation_answers_{t}"),
                           {**vars(args), "target": t, "questions": questions})
        logger.save_json("data.json", {"data_dir": cfg.data_dir, "summary_sha256": _summary_sha256(cfg.data_dir),
                                       **summary})
        logger.log("answered", condition="base", n_truncated=base_truncated)
        if given is not None:
            vecs = {L: given[L][t if t in given[L] else t.split("--")[0]] for L in args.layer}
            logger.log("vectors", source=args.vecs, norms={L: v.norm().item() for L, v in vecs.items()})
        else:
            if all_vecs is None:
                stats = {b: get_stats(model, modules, books[b], cfg, logger, tok.pad_token_id, b) for b in books}
                all_vecs = {L: steering_vectors(stats, L, args.normalize) for L in args.layer}
                del stats
            vecs = {L: all_vecs[L][t] for L in args.layer}
            logger.log("vectors", source="computed", norms={L: v.norm().item() for L, v in vecs.items()})
        variants = [("contrastive", vecs)]
        if args.random_control:
            variants.append(("random", {L: random_like(v, args.seed, t, L) for L, v in vecs.items()}))
        answers, results = {"base": base}, []
        for L, s in itertools.product(args.layer, args.strength):
            for kind, variant_vecs in variants:
                condition = f"L{L}_s{s:g}_{kind}"
                with steer(model, L, variant_vecs[L], s):
                    answers[condition], n_truncated = answer()
                    logger.log("answered", condition=condition, n_truncated=n_truncated)
                    if args.nll:
                        cmp = compare(base_nll, evaluate(f":{condition}"), t)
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
