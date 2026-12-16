"""End-to-end experiment: stats -> masks -> edit -> evaluate -> revert, over a grid.

Mirrors the pseudocode:
    positives = collect_importance(target_texts)      -> stats[target]
    negatives = collect_importance(contrast_texts)    -> combine(stats[others])
    amp = top(pos) & ~top(neg); sup = top(neg) & ~top(pos)
    W[amp] *= 1 + alpha; W[sup] *= 1 - beta
    evaluate(model)
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import shutil
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel

from .activation import (GradStats, capture_prompts, collect_gradient_stats, contrast, discriminant_basis,
                         gradient_aligned, normalize_vectors, paired_differences, principal_basis, random_like,
                         residual_modules, steer, steering_vectors)
from .config import Config
from .data import AuthorData, load_corpus, load_data, make_batches, n_batches
from .evaluate import chat_answers, chat_prompt_ids, compare, compare_acc, evaluate_authors, evaluate_items, generate
from .importance import ActivationStats, StatsPool, collect_activation_stats, combine_stats
from .models import get_linear_layers, load_model, model_revision, release_memory, weights_checksum
from .monitor import RunLogger
from .weight_steering import apply_edit, compute_masks, random_masks_like
from .survey import build_person_data, question_prompts, select_people


STATS_VERSION = 2  # 2: ActivationStats also stores signed sum(x)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def stats_cache_key(cfg: Config, layers, data: AuthorData) -> tuple[str, dict]:
    """hash over stats format version, model name + revision, dtype, layer names, and training chunks.
    Returns (key, readable metadata)."""
    meta = {"stats_version": STATS_VERSION, "model": cfg.model, "revision": cfg.revision or model_revision(cfg.model), "dtype": cfg.dtype,
            "layers": list(layers), "data_fingerprint": data.fingerprint()}
    hasher = hashlib.sha1()
    for part in (str(meta["stats_version"]), meta["model"], str(meta["revision"]), meta["dtype"], "|".join(meta["layers"]),
                 meta["data_fingerprint"]):
        hasher.update(part.encode())
        hasher.update(b"\0")
    return hasher.hexdigest()[:16], meta


def stats_path(cfg: Config, key: str, cache_tag: str) -> Path:
    return Path(cfg.cache_dir) / f"{_slug(cache_tag)}_{key}.pt"


def get_stats(model, layers, data: AuthorData, cfg: Config, logger: RunLogger, pad_id: int,
              cache_tag: str) -> ActivationStats:
    key, meta = stats_cache_key(cfg, layers, data)
    path = stats_path(cfg, key, cache_tag)
    if path.exists():
        stats = ActivationStats.load(path)
        logger.log("stats_cache_hit", corpus=cache_tag, path=str(path), n_tokens=stats.n_tokens)
        return stats
    stats = collect_activation_stats(
        model, layers, make_batches(data.train, cfg.batch_size, pad_id, data.train_masks),
        desc=f"stats:{cache_tag}", total=n_batches(data.train, cfg.batch_size))
    release_memory()
    stats.save(path)
    meta.update(corpus=cache_tag, n_chunks=len(data.train),
                n_tokens=stats.n_tokens, n_layers=len(meta.pop("layers")))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    logger.log("stats_collected", corpus=cache_tag, n_tokens=stats.n_tokens, path=str(path))
    return stats


def stat_modules(model, cfg: Config) -> dict:
    """Linear-layer inputs (weight steering) and decoder-layer outputs (activation steering), for one pass."""
    return {**get_linear_layers(model, cfg.include, cfg.exclude), **residual_modules(model)}


def fit_stats(model, tokenizer, books: dict[str, AuthorData], cfg: Config, logger: RunLogger) -> dict:
    """Every book's stats for both steering methods: one pass over each book not in the cache; copied to
    <run_root>/stats."""
    modules = stat_modules(model, cfg)
    stats = {name: get_stats(model, modules, book, cfg, logger, tokenizer.pad_token_id, name)
             for name, book in books.items()}
    out = Path(cfg.run_root) / "stats"
    out.mkdir(parents=True, exist_ok=True)
    for name, book in books.items():
        path = stats_path(cfg, stats_cache_key(cfg, modules, book)[0], name)
        for p in (path, path.with_suffix(".json")):
            shutil.copy2(p, out / p.name)
    return stats


def get_grads(model, data: AuthorData, cfg: Config, logger: RunLogger, pad_id: int, cache_tag: str) -> GradStats:
    """GAAS's gradient pass over a book's train chunks at activation.layers (collect_gradient_stats), cached like the
    stats (keyed by grad.<layer>)."""
    layers = cfg.activation.layers
    key, meta = stats_cache_key(cfg, [f"grad.{L}" for L in layers], data)
    path = stats_path(cfg, key, cache_tag)
    if path.exists():
        grads = GradStats.load(path)
        logger.log("grads_cache_hit", corpus=cache_tag, path=str(path), n_predicted=grads.n_predicted)
        return grads
    bs = cfg.gaas.batch_size
    grads = collect_gradient_stats(model, layers, make_batches(data.train, bs, pad_id, data.train_masks),
                                   desc=f"grads:{cache_tag}", total=n_batches(data.train, bs))
    release_memory()
    grads.save(path)
    meta.update(corpus=cache_tag, n_chunks=len(data.train), n_predicted=grads.n_predicted)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    logger.log("grads_collected", corpus=cache_tag, n_predicted=grads.n_predicted, path=str(path))
    return grads


def fit_grads(model, tokenizer, books: dict[str, AuthorData], cfg: Config, logger: RunLogger) -> dict[str, GradStats]:
    """Every book's GradStats (one gradient pass over each book not in the cache); copied to <run_root>/stats."""
    grads = {name: get_grads(model, book, cfg, logger, tokenizer.pad_token_id, name) for name, book in books.items()}
    out = Path(cfg.run_root) / "stats"
    out.mkdir(parents=True, exist_ok=True)
    for name, book in books.items():
        path = stats_path(cfg, stats_cache_key(cfg, [f"grad.{L}" for L in cfg.activation.layers], book)[0], name)
        for p in (path, path.with_suffix(".json")):
            shutil.copy2(p, out / p.name)
    return grads


def gaas_books(books: dict[str, AuthorData], summary: dict) -> tuple[dict[str, AuthorData], bool]:
    """(GAAS's books, paired): every book of a memoir bundle; a survey bundle's targets alone (each contrasted with
    the others, which also pair its questions)."""
    if summary.get("kind") != "survey":
        return books, False
    return {n: books[n] for n in summary["targets"]}, True


def gaas_vectors(cfg: Config, model, tokenizer, books: dict[str, AuthorData], logger: RunLogger,
                 paired: bool = False) -> dict[int, Path]:
    """For each gaas.k, every book's GAAS vector at each activation.layers: its contrastive gradient (its mean
    log-likelihood gradient minus the unweighted mean over the other books') projected onto the top-k discriminant
    directions of all the books' chunk means, shared by every book (gaas.subspace "chunks": the top-k principal
    directions of its centered chunk means; `paired`, for a survey: of its per-question differences from the others,
    paired by the question's tokens), rescaled to the norm of its difference-of-means vector (before
    activation.normalize, which answering applies). Fits any stats and gradients not in the cache. Saved to
    <run_root>/gaas/vectors_k<k>.pt, {layer: {book ID: vector}} (the activation.vecs format)."""
    layers = cfg.activation.layers
    stats = fit_stats(model, tokenizer, books, cfg, logger)
    mus = {L: steering_vectors(stats, L, normalize=False) for L in layers}
    del stats
    grads = fit_grads(model, tokenizer, books, cfg, logger)
    gs = {L: contrast({n: g.grad_mean(L) for n, g in grads.items()}) for L in layers}
    rows = {L: {n: g.chunk_means[L] for n, g in grads.items()} for L in layers}
    sub = cfg.gaas.subspace
    assert sub in ("chunks", "discriminant"), sub
    if sub == "discriminant":  # the first k columns of a QR span the first k directions: one basis for every k
        top = {L: discriminant_basis(rows[L], max(cfg.gaas.k), cfg.gaas.shrinkage) for L in layers}
    elif paired:
        keys = {n: [tuple(s[:m.index(1)]) for s, m in zip(b.train, b.train_masks)] for n, b in books.items()}
        rows = {L: paired_differences(rows[L], keys) for L in layers}
    paths = {}
    for k in cfg.gaas.k:
        vecs = {L: {n: gradient_aligned(mus[L][n], gs[L][n], top[L][:k] if sub == "discriminant"
                                        else principal_basis(rows[L][n], k)) for n in books}
                for L in layers}
        paths[k] = Path(cfg.run_root) / "gaas" / f"vectors_k{k}.pt"
        paths[k].parent.mkdir(parents=True, exist_ok=True)
        torch.save(vecs, paths[k])
        logger.log("gaas_vectors", k=k, path=str(paths[k]), sha256=_sha256(paths[k]),
                   cos_dim={L: float(np.mean([torch.cosine_similarity(vecs[L][n], mus[L][n], 0).item()
                                              for n in books])) for L in layers})
    return paths


def load_bundle(path: str, cfg: Config) -> tuple[dict[str, AuthorData], dict]:
    """load_data (a memoir or survey bundle), checking that the bundle was tokenized for the model being steered."""
    books, summary = load_data(path, heldout=cfg.heldout)
    expected = (cfg.model, cfg.revision or model_revision(cfg.model))
    if (summary["checkpoint"], summary["revision"]) != expected:
        raise ValueError(f"{path} was tokenized for {summary['checkpoint']}@{summary['revision']}, "
                         f"not {expected[0]}@{expected[1]}; re-run twin.memoir_prep")
    return books, summary


def load_bundle_model(cfg: Config):
    """The model at the bundle's revision (which cfg.revision, if set, must be); sets cfg.revision."""
    cfg.revision = cfg.revision or json.loads((Path(cfg.data_dir) / "summary.json").read_text())["revision"]
    return load_model(cfg.model, cfg.device, cfg.dtype, cfg.device_map, cfg.revision)


def load_questions(cfg: Config) -> list[str]:
    return [line.strip() for f in cfg.answer.questions_files for line in open(f) if line.strip()]


def evaluate_heldout(model, books: dict[str, AuthorData], batch_size: int, pad_id: int, tag: str = "") -> dict:
    """NLL of every book's held-out chunks, each in the context of the previous chunk."""
    return evaluate_authors(model, {n: b.heldout for n, b in books.items()}, batch_size, pad_id, tag,
                            {n: b.heldout_masks for n, b in books.items()})


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _summary_sha256(path: str) -> str:
    return _sha256(Path(path) / "summary.json")


@dataclass
class Baseline:
    """The unedited model's evaluation, shared by every target of a run."""
    nll: dict
    acc: dict
    gens: dict  # {"base": [...]}, if there are any gens (prompts)
    target: str


def run_weight(cfg: Config, model, tokenizer, books: dict[str, AuthorData] | None = None) -> Path:
    return run_weight_targets(cfg, model, tokenizer, [cfg.target], books)[0]


def run_weight_targets(cfg: Config, model, tokenizer, targets: list[str],
                       books: dict[str, AuthorData] | None = None) -> list[Path]:
    """Memoirs: stats on every train chunk (in the context of the previous chunk); NLL on every test chunk.
    With several targets in one process, the bundle is loaded, stats are collected (or read from the cache) for all
    targets, and the unedited model and the random-mask control (built from the first target's mask counts) are
    evaluated once.
    With contrast="others", each target's contrast is the pool of all books' stats with the target left out."""
    assert cfg.heldout, "the NLL sanity check needs held-out text (heldout=True)"
    summary = None
    if books is None:
        books, summary = load_bundle(cfg.data_dir, cfg)
    missing = [target for target in targets if target not in books]
    assert targets and not missing, f"targets not in {cfg.data_dir}: {missing[:5]}"
    pad_id = tokenizer.pad_token_id
    layers = get_linear_layers(model, cfg.include, cfg.exclude)
    modules = stat_modules(model, cfg)
    n_params_steerable = sum(module.weight.numel() for module in layers.values())
    n_params_total = sum(param.numel() for param in model.parameters())
    heldout = {name: book.heldout for name, book in books.items() if book.heldout}
    heldout_masks = {name: books[name].heldout_masks for name in heldout}
    stats: dict[str, ActivationStats] = {}
    pool: StatsPool | None = None
    contrast: ActivationStats | None = None
    baseline: Baseline | None = None
    shared: dict = {}  # the random-mask control, evaluated once
    if cfg.weight.contrast != "others":
        contrast_books, contrast_summary = load_bundle(cfg.weight.contrast, cfg)
        contrast_data = AuthorData("contrast", [s for b in contrast_books.values() for s in b.train], [],
                                   sorted(contrast_books), [m for b in contrast_books.values() for m in b.train_masks])

    def evaluate(tag, names=None):
        sets = heldout if names is None else {name: heldout[name] for name in names}
        return evaluate_authors(model, sets, cfg.eval_batch_size, pad_id, tag=tag, masks=heldout_masks), {}

    run_dirs = []
    for i, target in enumerate(targets):
        tcfg = replace(cfg, target=target)
        torch.manual_seed(cfg.seed)
        assert target in heldout, f"{target} has no held-out chunks"
        logger = RunLogger(cfg.run_root, _slug(f"weight_nll_{target}"), asdict(tcfg))
        logger.log("layers", n_layers=len(layers), n_params_steerable=n_params_steerable,
                   n_params_total=n_params_total)

        # STEP: Data (fingerprints of every file used: summary.json, and each book's draft / tokens / chunks)
        if summary is not None:
            logger.save_json("data.json", {"data_dir": cfg.data_dir,
                                           "summary_sha256": _summary_sha256(cfg.data_dir), **summary})
        for name, book in books.items():
            logger.log("author_data", quiet=True, author=name, n_train_chunks=len(book.train),
                       n_train_tokens=book.n_train_tokens, n_heldout_chunks=len(book.heldout),
                       n_heldout_tokens=sum(map(sum, book.heldout_masks or [])))
        logger.log("data", n_books=len(books), n_heldout_tokens_target=sum(map(sum, heldout_masks[target])),
                   target_index=i, n_targets=len(targets))

        # STEP: Collect Activations (once per book, then held in memory)
        def book_stats(name):
            if name not in stats:
                stats[name] = get_stats(model, modules, books[name], tcfg, logger, pad_id, name)
            return stats[name]

        pos = book_stats(target)
        if cfg.weight.contrast == "others":
            assert len(books) > 1, "need at least one other book for contrast='others'"
            first = pool is None
            if first:
                pool = StatsPool((book_stats(name) for name in books), cfg.weight.pool)
            neg = pool.without(pos)
            if first:  # Sanity Check (once): leave-one-out vs. direct combination.
                logger.log("contrast_check", **_stats_rel_diff(
                    neg, combine_stats((book_stats(name) for name in books if name != target), cfg.weight.pool)))
        else:
            logger.save_json("contrast_data.json", {"data_dir": cfg.weight.contrast,
                                                    "summary_sha256": _summary_sha256(cfg.weight.contrast),
                                                    **contrast_summary})
            if contrast is None:
                contrast = get_stats(model, modules, contrast_data, tcfg, logger, pad_id,
                                     "contrast_" + Path(cfg.weight.contrast).name)
            neg = contrast
        logger.log("contrast", pos_tokens=pos.n_tokens, neg_tokens=neg.n_tokens, mode=cfg.weight.contrast,
                   pool=cfg.weight.pool)

        # STEP: Baseline (once), Modify + Evaluate, Restore
        if baseline is None:
            nll, acc = evaluate(":base")
            gens = {"base": generate(model, tokenizer, cfg.weight.gen_prompts, cfg.weight.gen_max_new_tokens)} \
                if cfg.weight.gen_prompts else {}
            baseline = Baseline(nll, acc, gens, target)
            release_memory()
        weight_sweep(tcfg, logger, model, tokenizer, layers, pos, neg, evaluate, baseline=baseline, shared=shared,
                     recheck=i == len(targets) - 1)
        run_dirs.append(logger.dir)
    return run_dirs


def weight_sweep(cfg: Config, logger: RunLogger, model, tokenizer, layers, pos: ActivationStats,
                 neg: ActivationStats, evaluate, ref: ActivationStats | None = None, baseline: Baseline | None = None,
                 recheck: bool = True, shared: dict | None = None) -> list[dict]:
    """Edit + Evaluate + Revert.
    `baseline`: the unedited model's evaluation, if already computed.
    `shared`: the random-mask control's evaluations by tag, reused across targets (filled on first use)."""
    checksum = weights_checksum(layers)
    if baseline is None:
        nll, acc = evaluate(":base")
        gens = {"base": generate(model, tokenizer, cfg.weight.gen_prompts, cfg.weight.gen_max_new_tokens)} \
            if cfg.weight.gen_prompts else {}
        baseline = Baseline(nll, acc, gens, cfg.target)
        release_memory()
    reused = baseline.target != cfg.target
    baseline, base_acc, gens = baseline.nll, baseline.acc, dict(baseline.gens)
    logger.log("baseline", reused=reused, **{f"nll/{author}": nll.mean for author, nll in baseline.items()})
    np.savez(logger.dir / "nll_base.npz", **{author: nll.per_chunk for author, nll in baseline.items()})
    do_generate = bool(cfg.weight.gen_prompts)

    results = []
    for rho in cfg.weight.rho:
        masks, mask_diags = compute_masks(layers, pos, neg, rho, ref, cfg.weight.standardize, cfg.weight.graded)
        logger.save_jsonl(f"layers/masks_rho{rho:g}.jsonl", mask_diags)
        logger.log("masks", rho=rho, n_amp=sum(diag["n_amp"] for diag in mask_diags),
                   n_sup=sum(diag["n_sup"] for diag in mask_diags))
        random_masks = None
        release_memory()
        for alpha, beta in itertools.product(cfg.weight.alpha, cfg.weight.beta):
            tag = f"rho{rho:g}_a{alpha:g}_b{beta:g}"
            for kind in ["contrastive"] + (["random"] if cfg.weight.random_control else []):
                if kind == "random" and shared is not None and tag in shared:
                    edited, edited_acc, rel_fro, source = shared[tag]
                    logger.log("reused", tag=tag, masks=kind, target=source)
                else:
                    if kind == "random" and random_masks is None:
                        random_masks = random_masks_like(layers, masks, cfg.seed)
                    edit_rec = apply_edit(layers, masks if kind == "contrastive" else random_masks, alpha, beta)
                    try:
                        # Evaluate the edited model on the held-out data; compare to the baseline.
                        edited, edited_acc = evaluate(f":{tag}")
                        rel_fro = float(np.mean([diag["rel_fro_change"] for diag in edit_rec.diags]))
                        if kind == "contrastive":
                            logger.save_jsonl(f"layers/edit_{tag}.jsonl", edit_rec.diags)
                            if do_generate:
                                gens[tag] = generate(model, tokenizer, cfg.weight.gen_prompts,
                                                     cfg.weight.gen_max_new_tokens)
                            if cfg.weight.save_deltas:
                                edit_rec.save_delta(logger.dir / f"delta_{tag}.pt")
                    finally:
                        edit_rec.revert()
                        del edit_rec
                        release_memory()
                    if kind == "random" and shared is not None:
                        shared[tag] = edited, edited_acc, rel_fro, cfg.target
                cmp = compare(baseline, edited, cfg.target)
                if base_acc:
                    cmp.update(compare_acc(base_acc, edited_acc, cfg.target))
                    for author, row in cmp["per_author"].items():
                        row.update(acc_base=base_acc[author], acc_edit=edited_acc[author])
                row = {"rho": rho, "alpha": alpha, "beta": beta, "masks": kind, **cmp, "rel_fro_change_mean": rel_fro}
                results.append(row)
                logger.log("eval", rho=rho, alpha=alpha, beta=beta, masks=kind,
                           target_delta=cmp["target_delta"],
                           other_delta=cmp["other_delta_mean"],
                           selectivity=cmp["selectivity"], auroc=cmp["auroc"],
                           **({"acc_selectivity": cmp["acc_selectivity"]} if base_acc else {}))
                np.savez(logger.dir / f"nll_{tag}_{kind}.npz",
                         **{author: nll.per_chunk for author, nll in edited.items()})
            logger.save_json("results.json", results)  # incremental: safe to inspect mid-run
        del masks, random_masks  # before the next rho's masks are built

    # STEP: Sanity Check (Restore)
    changed = [name for name, value in weights_checksum(layers).items() if value != checksum[name]]
    logger.log("weights_check", n_layers_changed=len(changed), changed=changed[:5])
    if changed:
        logger.log("WARNING_weights_not_restored", n_layers_changed=len(changed))
    if recheck:
        target = cfg.target
        rechecked, _ = evaluate(":recheck")
        drifts = {name: abs(rechecked[name].mean - baseline[name].mean) for name in baseline}
        drift = max(drifts.values())
        logger.log("revert_check", nll_drift=drifts[target], max_nll_drift=drift)
        if drift > 1e-4:
            logger.log("WARNING_revert_mismatch", drift=drift)

    if gens:
        logger.save_json("generations.json", {"prompts": cfg.weight.gen_prompts, "outputs": gens})
    logger.save_json("results.json", results)
    logger.log("done", run_dir=str(logger.dir))
    logger.close()
    return results


@dataclass
class Answered:
    """Answers to the questions, for one condition (None with answer.generate off) and its residual stream at the prompts
    (capture_prompts; None with answer.capture off)."""
    answers: list | None
    n_truncated: int | None
    acts: dict | None
    path: Path | None = None


def answer_questions(cfg: Config, model, tokenizer, questions: list[str]) -> Answered:
    """Answers with the answer settings (answer.prompt: the chat template, thinking off, or "Q: ...\nA:"). With
    answer.capture, the residual stream at the prompts is recorded during the same generation's prefill (before any
    answer token)."""
    gen = cfg.answer.generate
    ids = chat_prompt_ids(tokenizer, questions, cfg.answer.prompt)
    capture = capture_prompts(model, ids, cfg.answer.capture_layers) if cfg.answer.capture else nullcontext({})
    with capture as acts:
        answers, n_truncated = chat_answers(model, tokenizer, questions, cfg.answer.n_samples if gen else 1,
                                            cfg.answer.max_new_tokens if gen else 1, cfg.answer.do_sample, cfg.seed,
                                            cfg.answer.prompt, cfg.answer.repetition_penalty)
    release_memory()
    return Answered(answers if gen else None, n_truncated if gen else None, acts or None)


def _save_answers(cfg: Config, logger: RunLogger, questions: list[str], outs: dict[str, Answered]):
    """answers.json (with answer.generate) and activations.json (with answer.capture);
    activations are saved for each condition (once) as activations/<condition>.pt (see capture_prompts)."""
    if cfg.answer.generate:
        logger.save_json("answers.json", {"questions": questions, "answers": {c: a.answers for c, a in outs.items()}})
    if cfg.answer.capture:
        index = {}
        for condition, a in outs.items():
            if a.path is None:
                a.path = logger.dir / "activations" / f"{_slug(condition)}.pt"
                a.path.parent.mkdir(exist_ok=True)
                torch.save(a.acts, a.path)
            index[condition] = os.path.relpath(a.path, logger.dir)
        logger.save_json("activations.json", {"questions": questions,
                                              "layers": next(iter(outs.values())).acts["layers"],
                                              "conditions": index})


def answer_weight_targets(cfg: Config, model, tokenizer, targets: list[str], questions: list[str],
                          base: tuple[list, int] | None = None) -> list[Path]:
    """Answers to the questions from the unedited model (`base`, else answered here) and from each target's edit, and
    from the random-mask control (built from the first target's mask counts, answered once and reused for every
    target); no evaluation. One run dir per target, with answers.json."""
    assert cfg.weight.contrast == "others" and questions
    books, summary = load_bundle(cfg.data_dir, cfg)
    missing = [target for target in targets if target not in books]
    assert targets and not missing, f"targets not in {cfg.data_dir}: {missing[:5]}"
    layers = get_linear_layers(model, cfg.include, cfg.exclude)
    stats: dict[str, ActivationStats] = {}
    pool: StatsPool | None = None
    base = base or answer_questions(cfg, model, tokenizer, questions)
    random_answers: dict[str, tuple[Answered, str]] = {}

    def answer(logger, condition):
        answered = answer_questions(cfg, model, tokenizer, questions)
        logger.log("answered", condition=condition, n_truncated=answered.n_truncated)
        return answered

    def edited_answer(logger, condition, masks, alpha, beta):
        edit_rec = apply_edit(layers, masks, alpha, beta)
        try:
            return answer(logger, condition)
        finally:
            edit_rec.revert()
            del edit_rec
            release_memory()

    run_dirs = []
    for i, target in enumerate(targets):
        logger = _answer_logger(cfg, "weight", target, summary)
        if pool is None:
            stats = fit_stats(model, tokenizer, books, cfg, logger)
            pool = StatsPool(stats.values(), cfg.weight.pool)
        pos = stats[target]
        neg = pool.without(pos)
        checksum = weights_checksum(layers)
        if i == 0:
            logger.log("answered", condition="base", n_truncated=base.n_truncated)
        answers = {"base": base}
        for rho in cfg.weight.rho:
            masks, _ = compute_masks(layers, pos, neg, rho, None, cfg.weight.standardize, cfg.weight.graded)
            random_masks = None
            release_memory()
            for alpha, beta in itertools.product(cfg.weight.alpha, cfg.weight.beta):
                tag = f"rho{rho:g}_a{alpha:g}_b{beta:g}"
                answers[f"{tag}_contrastive"] = edited_answer(logger, f"{tag}_contrastive", masks, alpha, beta)
                if not cfg.weight.random_control:
                    continue
                if f"{tag}_random" not in random_answers:
                    random_masks = random_masks or random_masks_like(layers, masks, cfg.seed)
                    random_answers[f"{tag}_random"] = (
                        edited_answer(logger, f"{tag}_random", random_masks, alpha, beta), target)
                answers[f"{tag}_random"], source = random_answers[f"{tag}_random"]
                if source != target:
                    logger.log("reused", condition=f"{tag}_random", target=source)
            del masks, random_masks
        changed = [name for name, value in weights_checksum(layers).items() if value != checksum[name]]
        logger.log("weights_check", n_layers_changed=len(changed), changed=changed[:5])
        if changed:
            logger.log("WARNING_weights_not_restored", n_layers_changed=len(changed))
        _save_answers(cfg, logger, questions, answers)
        logger.log("done", run_dir=str(logger.dir))
        logger.close()
        run_dirs.append(logger.dir)
    return run_dirs


def _answer_logger(cfg: Config, method: str, target: str, summary: dict, **extra) -> RunLogger:
    """Run dir <method>_answers_<target>, or <method>_activations_<target> with answer.generate off."""
    kind = "answers" if cfg.answer.generate else "activations"
    logger = RunLogger(cfg.run_root, _slug(f"{method}_{kind}_{target}"), {**asdict(cfg), "target": target, **extra})
    logger.save_json("data.json", {"data_dir": cfg.data_dir, "summary_sha256": _summary_sha256(cfg.data_dir),
                                   **summary})
    return logger


def _log_eval(logger: RunLogger, condition: str, cmp: dict):
    logger.log("eval", condition=condition, target_delta=cmp["target_delta"], other_delta=cmp["other_delta_mean"],
               selectivity=cmp["selectivity"], auroc=cmp["auroc"])


def answer_activation_targets(cfg: Config, model, tokenizer, targets: list[str], questions: list[str],
                              base: tuple[list, int] | None = None, method: str = "activation") -> list[Path]:
    """Answers from the unsteered model (`base`, else answered here) and with each target's activation steering vector
    added at each activation.layers and activation.strengths. A target's vector is its mean residual stream over its
    train chunks minus the unweighted mean over the other books (stats not in the cache are fit first), rescaled to the
    mean norm over books (unless activation.normalize is false); activation.vecs uses precomputed vectors instead. Each
    condition is also answered with a random direction of the same norm (the control; seeded by layer, so answered once
    and reused for every target). Computed vectors (every book's, as steered with before the strength) are saved once
    to <run_root>/activation/vectors.pt, {layer: {book ID: vector}} (the activation.vecs format); each run dir's
    "vectors" event records the file and its sha256. One run dir per target, with answers.json, and with answer.nll
    (and heldout) results.json: every book's held-out NLL under each condition, against the unsteered model.
    `method` names the run dirs (<method>_answers_<target>)."""
    act, nll = cfg.activation, cfg.answer.nll
    assert cfg.heldout or not nll, "answer.nll needs heldout"
    books, summary = load_bundle(cfg.data_dir, cfg)
    missing = [t for t in targets if t not in books]
    assert targets and not missing, f"targets not in {cfg.data_dir}: {missing[:5]}"
    given = torch.load(act.vecs, weights_only=True) if act.vecs else None
    vecs_path = act.vecs or Path(cfg.run_root) / "activation" / "vectors.pt"
    vecs_sha256 = _sha256(act.vecs) if act.vecs else None
    if given is not None and act.normalize:
        given = {L: normalize_vectors(v) for L, v in given.items()}

    def answer(logger, condition):
        answered = answer_questions(cfg, model, tokenizer, questions)
        logger.log("answered", condition=condition, n_truncated=answered.n_truncated)
        return answered

    def evaluate(tag):
        result = evaluate_heldout(model, books, cfg.eval_batch_size, tokenizer.pad_token_id, tag)
        release_memory()
        return result

    base = base or answer_questions(cfg, model, tokenizer, questions)
    base_nll = evaluate(":base") if nll else None
    all_vecs = None
    shared = {}
    run_dirs = []
    for i, t in enumerate(targets):
        logger = _answer_logger(cfg, method, t, summary)
        if i == 0:
            logger.log("answered", condition="base", n_truncated=base.n_truncated)
        if given is not None:
            vecs = {L: given[L][t if t in given[L] else t.split("--")[0]] for L in act.layers}
        else:
            if all_vecs is None:
                stats = fit_stats(model, tokenizer, books, cfg, logger)
                all_vecs = {L: steering_vectors(stats, L, act.normalize) for L in act.layers}
                del stats
                vecs_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(all_vecs, vecs_path)
                vecs_sha256 = _sha256(vecs_path)
            vecs = {L: all_vecs[L][t] for L in act.layers}
        logger.log("vectors", source="given" if given is not None else "computed", path=str(vecs_path),
                   sha256=vecs_sha256, norms={L: v.norm().item() for L, v in vecs.items()})
        variants = [("contrastive", vecs)]
        if act.random_control:
            variants.append(("random", {L: random_like(v, cfg.seed, L) for L, v in vecs.items()}))
        answers, results = {"base": base}, []
        for L, s in itertools.product(act.layers, act.strengths):
            for kind, variant_vecs in variants:
                condition = f"L{L}_s{s:g}_{kind}"
                if condition in shared:
                    answers[condition], edited, source = shared[condition]
                    logger.log("reused", condition=condition, target=source)
                else:
                    with steer(model, L, variant_vecs[L], s):
                        answers[condition] = answer(logger, condition)
                        edited = evaluate(f":{condition}") if nll else None
                    if kind == "random":
                        shared[condition] = answers[condition], edited, t
                if nll:
                    cmp = compare(base_nll, edited, t)
                    results.append({"condition": condition, "layer": L, "strength": s, "vector": kind, **cmp})
                    _log_eval(logger, condition, cmp)
                    logger.save_json("results.json", results)
        _save_answers(cfg, logger, questions, answers)
        logger.log("done", run_dir=str(logger.dir))
        logger.close()
        run_dirs.append(logger.dir)
    return run_dirs


def answer_gaas_targets(cfg: Config, model, tokenizer, targets: list[str], questions: list[str],
                        base: tuple[list, int] | None = None) -> list[Path]:
    """answer_activation_targets with each gaas.k's GAAS vectors (gaas_vectors; logged in <run_root>/<stamp>_gaas),
    in run dirs gaas_k<k>_answers_<target>; the random control only with gaas.random_control (it would repeat
    activation steering's: a direction seeded by layer, and the same mean norm). The books are gaas_books'."""
    books, paired = gaas_books(*load_bundle(cfg.data_dir, cfg))
    assert set(targets) <= set(books), "GAAS on a survey steers toward its targets only"
    logger = RunLogger(cfg.run_root, "gaas", asdict(cfg))
    paths = gaas_vectors(cfg, model, tokenizer, books, logger, paired)
    logger.log("done", run_dir=str(logger.dir))
    logger.close()
    del books
    base = base or answer_questions(cfg, model, tokenizer, questions)
    run_dirs = []
    for k, path in paths.items():
        sub = replace(cfg, activation=replace(cfg.activation, vecs=str(path), random_control=cfg.gaas.random_control))
        run_dirs += answer_activation_targets(sub, model, tokenizer, targets, questions, base, method=f"gaas_k{k}")
    return run_dirs


def answer_lora_targets(cfg: Config, model, tokenizer, targets: list[str], questions: list[str],
                        base: tuple[list, int] | None = None) -> list[Path]:
    """Answers from the base model (`base`, else answered here) and with each target's LoRA adapter (from
    lora.run_dir; trained on the bundle, with the same heldout, for the model at the bundle's revision). The model is
    restored when done. One run dir per target, with answers.json, and with answer.nll (and heldout) results.json:
    every book's held-out NLL with the adapter, against the base model."""
    nll = cfg.answer.nll
    assert cfg.heldout or not nll, "answer.nll needs heldout"
    books, summary = load_bundle(cfg.data_dir, cfg)
    root = Path(cfg.lora.run_dir) / "adapters"
    missing = [t for t in targets if not (root / t / "adapter").is_dir()]
    assert targets and not missing, f"no adapters in {root}: {missing[:5]}"
    plan = json.loads((root.parent / "plan.json").read_text())
    assert plan["heldout"] == cfg.heldout and plan["summary_sha256"] == _summary_sha256(cfg.data_dir), \
        f"the adapters in {root} were not trained on {cfg.data_dir} with heldout={cfg.heldout}"
    expected = summary["checkpoint"], summary["revision"]
    for t in targets:
        config = json.loads((root / t / "adapter" / "adapter_config.json").read_text())
        assert (config["base_model_name_or_path"], config["revision"]) == expected, \
            f"{t} was trained on {config['base_model_name_or_path']}@{config['revision']}"

    def evaluate(m, tag):
        result = evaluate_heldout(m, books, cfg.eval_batch_size, tokenizer.pad_token_id, tag)
        release_memory()
        return result

    base = base or answer_questions(cfg, model, tokenizer, questions)
    base_nll = evaluate(model, ":base") if nll else None
    peft, previous = None, None
    run_dirs = []
    for i, t in enumerate(targets):
        path = root / t / "adapter"
        logger = _answer_logger(cfg, "lora", t, summary, adapter=str(path))
        if i == 0:
            logger.log("answered", condition="base", n_truncated=base.n_truncated)
        if peft is None:
            peft = PeftModel.from_pretrained(model, path, adapter_name=t).eval()
        else:
            peft.load_adapter(path, adapter_name=t)
            peft.set_adapter(t)
            peft.delete_adapter(previous)
        previous = t
        lora = answer_questions(cfg, peft, tokenizer, questions)
        logger.log("answered", condition="lora", n_truncated=lora.n_truncated)
        if nll:
            cmp = compare(base_nll, evaluate(peft, ":lora"), t)
            logger.save_json("results.json", [{"condition": "lora", **cmp}])
            _log_eval(logger, "lora", cmp)
        _save_answers(cfg, logger, questions, {"base": base, "lora": lora})
        logger.log("done", run_dir=str(logger.dir))
        logger.close()
        run_dirs.append(logger.dir)
    if peft is not None:
        peft.unload()
    return run_dirs


@dataclass
class SurveyConfig(Config):
    """Twin-2K-500: (data_dir: <dir>/<pid>/wave1_3.txt).

    One sequence per answer (the question alone, then the answer); activation stats count answer tokens only.
    Stats are computed for a `stats_frac` of people; the contrast is all other people in that set (or a random
    `contrast_k` of them); evaluation is on a fixed  panel of `panel_size` people from that set."""
    data_dir: str = "data/twin2k/people"
    stats_frac: float = 1 / 3
    panel_size: int = 64
    contrast_k: int | None = None
    eval_batch_size: int = 16
    heldout_frac: float = 0.1  # fraction of survey items held out (by a hash of the prompt)
    max_len: int = 512  # survey sequences
    mask_score: str = "ref"  # "ref": rank weights by their effect on question-only prompts; "contrast": on the stats
    questions: str = "all"  # question types whose answers count (stats, evaluation, reference prompts): "all", "choice"


def _stats_rel_diff(a: ActivationStats, b: ActivationStats) -> dict:
    """Largest relative differences between two stats' means / mean squares (over layers), and exact count match."""
    def rel(x, y):
        return max(((x(k) - y(k)).abs().max() / y(k).abs().max().clamp_min(1e-300)).item() for k in a.sum_sq)
    return {"max_rel_diff_mean": rel(a.mean, b.mean), "max_rel_diff_mean_sq": rel(a.mean_sq, b.mean_sq),
            "counts_equal": a.count == b.count and a.n_tokens == b.n_tokens}


def collect_ref_stats(model, tokenizer, layers, prompts: list[str], batch_size: int,
                      pad_id: int) -> ActivationStats:
    """Inputs at the last token of each question-only prompt (the position that predicts the answer), encoded as
    in evaluation."""
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    ids = [bos + t for t in tokenizer(prompts, add_special_tokens=False)["input_ids"]]
    last = [[0] * (len(t) - 1) + [1] for t in ids]
    return collect_activation_stats(model, layers, make_batches(ids, batch_size, pad_id, last),
                                    desc="stats:ref", total=n_batches(ids, batch_size))


def run_survey(cfg: SurveyConfig, model, tokenizer, corpus: dict | None = None) -> Path:
    return run_survey_targets(cfg, model, tokenizer, [cfg.target], corpus)[0]


def run_survey_targets(cfg: SurveyConfig, model, tokenizer, targets: list[str],
                       corpus: dict | None = None) -> list[Path]:
    """Run several targets in one process.
    Each person's data and activation stats are built (or loaded from the cache) once and kept in
    memory across targets."""
    assert cfg.weight.contrast == "others", "survey runs contrast against other people"
    assert cfg.mask_score in ("ref", "contrast"), cfg.mask_score
    corpus = corpus if corpus is not None else load_corpus(cfg.data_dir)
    missing = [target for target in targets if target not in corpus]
    assert not missing, f"targets not in {cfg.data_dir}: {missing[:5]}"
    base_stats_set, base_panel = select_people(list(corpus), cfg.stats_frac, cfg.panel_size, cfg.seed)
    pad_id = tokenizer.pad_token_id
    layers = get_linear_layers(model, cfg.include, cfg.exclude)
    n_params_steerable = sum(module.weight.numel() for module in layers.values())
    n_params_total = sum(param.numel() for param in model.parameters())
    data, items, person_info, stats = {}, {}, {}, {}
    pool: StatsPool | None = None
    ref: ActivationStats | None = None
    run_dirs = []
    for target in targets:
        tcfg = replace(cfg, target=target)
        torch.manual_seed(cfg.seed)
        stats_set = sorted(set(base_stats_set) | {target})
        eval_panel = sorted(set(base_panel) | {target})
        others = [name for name in stats_set if name != target]
        if cfg.contrast_k is not None:
            others = sorted(random.Random(cfg.seed + 2).sample(others, cfg.contrast_k))
        logger = RunLogger(cfg.run_root, _slug(f"twin2k_{target}"), asdict(tcfg))
        logger.save_json("people.json", {"stats_set": stats_set, "panel": eval_panel, "contrast": others})
        logger.log("layers", n_layers=len(layers), n_params_steerable=n_params_steerable,
                   n_params_total=n_params_total)

        # STEP: Data (built once per person)
        for name in sorted({target, *others, *eval_panel}):
            if name not in data:
                (_, text), = corpus[name]
                data[name], items[name] = build_person_data(tokenizer, text, name, cfg.heldout_frac,
                                                            cfg.seed, cfg.questions)
                person_info[name] = {"n_train_seqs": len(data[name].train),
                                     "n_answer_tokens": sum(map(sum, data[name].train_masks)),
                                     "n_items": len(items[name])}
            logger.log("person_data", quiet=True, person=name, **person_info[name])
        logger.log("data", n_people=len({target, *others, *eval_panel}), n_contrast=len(others),
                   n_panel=len(eval_panel), n_items_target=len(items[target]))

        # STEP: Collect Activations (on answer tokens; once per person, then held in memory)
        def person_stats(name):
            if name not in stats:
                stats[name] = get_stats(model, layers, data[name], tcfg, logger, pad_id,
                                        f"twin2k_{name}")
            return stats[name]

        n_cached = sum(name in stats for name in [target, *others])
        pos = person_stats(target)
        if cfg.contrast_k is None:
            first = pool is None
            if first:
                pool = StatsPool((person_stats(name) for name in base_stats_set), cfg.weight.pool)
            neg = pool.without(pos if target in base_stats_set else None)
            if first:  # Sanity Check (once): leave-one-out vs. direct combination.
                logger.log("contrast_check", **_stats_rel_diff(
                    neg, combine_stats((person_stats(name) for name in others), cfg.weight.pool)))
        else:
            neg = combine_stats((person_stats(name) for name in others), cfg.weight.pool)
        logger.log("contrast", pos_tokens=pos.n_tokens, neg_tokens=neg.n_tokens, mode=cfg.weight.contrast,
                   pool=cfg.weight.pool, n_stats_in_memory=n_cached)

        def evaluate(tag, names=None):
            sets = {name: items[name] for name in (eval_panel if names is None else names)}
            return evaluate_items(model, tokenizer, sets, cfg.eval_batch_size, pad_id, tag=tag)

        # STEP: Reference inputs (once): question-only prompts of the stats set's non-held-out items
        if cfg.mask_score == "ref" and ref is None:
            prompts = sorted({prompt for name in base_stats_set
                              for prompt in question_prompts(corpus[name][0][1], cfg.heldout_frac, cfg.seed,
                                                                cfg.questions)})
            ref = collect_ref_stats(model, tokenizer, layers, prompts, cfg.eval_batch_size, pad_id)
            release_memory()
            logger.log("ref_stats", n_prompts=len(prompts), n_tokens=ref.n_tokens)

        weight_sweep(tcfg, logger, model, tokenizer, layers, pos, neg, evaluate, ref)
        run_dirs.append(logger.dir)
    return run_dirs
