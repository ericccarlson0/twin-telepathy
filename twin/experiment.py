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
import random
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from .activation import residual_modules
from .data import AuthorData, load_corpus, load_memoirs, make_batches, n_batches
from .evaluate import chat_answers, compare, compare_acc, evaluate_authors, evaluate_items, generate
from .importance import ActivationStats, StatsPool, collect_activation_stats, combine_stats
from .models import DEFAULT_EXCLUDE, get_linear_layers, model_revision, release_memory, weights_checksum
from .monitor import RunLogger
from .weight_steering import apply_edit, compute_masks, random_masks_like
from .survey import build_person_data, question_prompts


@dataclass
class Config:
    model: str = "Qwen/Qwen3-4B"
    data_dir: str = "data/memoirs"  # a bundle prepared by twin/memoir_prep.py
    target: str = ""  # book ID (author--title)
    heldout: bool = False  # hold out each book's test chunks (for the NLL sanity check); else fit on the full text
    contrast: str = "others"  # "others" or a path to another prepared bundle (all of its books' train chunks)
    pool: str = "balanced"  # how other authors' stats are merged: balanced | pooled
    rho: list[float] = field(default_factory=lambda: [0.01])
    alpha: list[float] = field(default_factory=lambda: [0.10])
    beta: list[float] = field(default_factory=lambda: [0.10])
    batch_size: int = 8
    eval_batch_size: int = 4
    device: str | None = None
    device_map: str | None = None  # "auto" to shard across GPUs (overrides device)
    dtype: str = "bfloat16"
    include: list[str] | None = None
    exclude: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDE))
    random_control: bool = True
    standardize: bool = True  # divide mu_pos - mu_neg by its standard error before scoring weights
    gen_prompts: list[str] = field(default_factory=list)
    gen_max_new_tokens: int = 80
    save_deltas: bool = False
    seed: int = 0
    run_root: str = "runs"
    cache_dir: str = ".cache/stats"


STATS_VERSION = 2  # 2: ActivationStats also stores signed sum(x)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def stats_cache_key(cfg: Config, layers, data: AuthorData) -> tuple[str, dict]:
    """hash over stats format version, model name + revision, dtype, layer names, and training chunks.
    Returns (key, readable metadata)."""
    meta = {"stats_version": STATS_VERSION, "model": cfg.model, "revision": model_revision(cfg.model), "dtype": cfg.dtype,
            "layers": list(layers), "data_fingerprint": data.fingerprint()}
    hasher = hashlib.sha1()
    for part in (str(meta["stats_version"]), meta["model"], str(meta["revision"]), meta["dtype"], "|".join(meta["layers"]),
                 meta["data_fingerprint"]):
        hasher.update(part.encode())
        hasher.update(b"\0")
    return hasher.hexdigest()[:16], meta


def get_stats(model, layers, data: AuthorData, cfg: Config, logger: RunLogger, pad_id: int,
              cache_tag: str) -> ActivationStats:
    key, meta = stats_cache_key(cfg, layers, data)
    path = Path(cfg.cache_dir) / f"{_slug(cache_tag)}_{key}.pt"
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
    """Every book's stats for both steering methods: one pass over each book not in the cache."""
    modules = stat_modules(model, cfg)
    return {name: get_stats(model, modules, book, cfg, logger, tokenizer.pad_token_id, name)
            for name, book in books.items()}


def load_bundle(path: str, cfg: Config) -> tuple[dict[str, AuthorData], dict]:
    """load_memoirs, checking that the bundle was tokenized for the model being steered."""
    books, summary = load_memoirs(path, heldout=cfg.heldout)
    expected = (cfg.model, model_revision(cfg.model))
    if (summary["checkpoint"], summary["revision"]) != expected:
        raise ValueError(f"{path} was tokenized for {summary['checkpoint']}@{summary['revision']}, "
                         f"not {expected[0]}@{expected[1]}; re-run twin.memoir_prep")
    return books, summary


def evaluate_heldout(model, books: dict[str, AuthorData], batch_size: int, pad_id: int, tag: str = "") -> dict:
    """NLL of every book's held-out chunks, each in the context of the previous chunk."""
    return evaluate_authors(model, {n: b.heldout for n, b in books.items()}, batch_size, pad_id, tag,
                            {n: b.heldout_masks for n, b in books.items()})


def _summary_sha256(path: str) -> str:
    return hashlib.sha256((Path(path) / "summary.json").read_bytes()).hexdigest()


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
    targets, and the unedited model is evaluated once.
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
    if cfg.contrast != "others":
        contrast_books, contrast_summary = load_bundle(cfg.contrast, cfg)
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
        if cfg.contrast == "others":
            assert len(books) > 1, "need at least one other book for contrast='others'"
            first = pool is None
            if first:
                pool = StatsPool((book_stats(name) for name in books), cfg.pool)
            neg = pool.without(pos)
            if first:  # Sanity Check (once): leave-one-out vs. direct combination.
                logger.log("contrast_check", **_stats_rel_diff(
                    neg, combine_stats((book_stats(name) for name in books if name != target), cfg.pool)))
        else:
            logger.save_json("contrast_data.json", {"data_dir": cfg.contrast,
                                                    "summary_sha256": _summary_sha256(cfg.contrast),
                                                    **contrast_summary})
            if contrast is None:
                contrast = get_stats(model, modules, contrast_data, tcfg, logger, pad_id,
                                     "contrast_" + Path(cfg.contrast).name)
            neg = contrast
        logger.log("contrast", pos_tokens=pos.n_tokens, neg_tokens=neg.n_tokens, mode=cfg.contrast,
                   pool=cfg.pool)

        # STEP: Baseline (once), Modify + Evaluate, Restore
        if baseline is None:
            nll, acc = evaluate(":base")
            gens = {"base": generate(model, tokenizer, cfg.gen_prompts, cfg.gen_max_new_tokens)} \
                if cfg.gen_prompts else {}
            baseline = Baseline(nll, acc, gens, target)
            release_memory()
        weight_sweep(tcfg, logger, model, tokenizer, layers, pos, neg, evaluate, baseline=baseline,
                     recheck=i == len(targets) - 1)
        run_dirs.append(logger.dir)
    return run_dirs


def weight_sweep(cfg: Config, logger: RunLogger, model, tokenizer, layers, pos: ActivationStats,
                 neg: ActivationStats, evaluate, ref: ActivationStats | None = None, baseline: Baseline | None = None,
                 recheck: bool = True) -> list[dict]:
    """Edit + Evaluate + Revert.
    `baseline`: the unedited model's evaluation, if already computed."""
    checksum = weights_checksum(layers)
    if baseline is None:
        nll, acc = evaluate(":base")
        gens = {"base": generate(model, tokenizer, cfg.gen_prompts, cfg.gen_max_new_tokens)} \
            if cfg.gen_prompts else {}
        baseline = Baseline(nll, acc, gens, cfg.target)
        release_memory()
    reused = baseline.target != cfg.target
    baseline, base_acc, gens = baseline.nll, baseline.acc, dict(baseline.gens)
    logger.log("baseline", reused=reused, **{f"nll/{author}": nll.mean for author, nll in baseline.items()})
    np.savez(logger.dir / "nll_base.npz", **{author: nll.per_chunk for author, nll in baseline.items()})
    do_generate = bool(cfg.gen_prompts)

    results = []
    for rho in cfg.rho:
        masks, mask_diags = compute_masks(layers, pos, neg, rho, ref, cfg.standardize)
        logger.save_jsonl(f"layers/masks_rho{rho:g}.jsonl", mask_diags)
        logger.log("masks", rho=rho, n_amp=sum(diag["n_amp"] for diag in mask_diags),
                   n_sup=sum(diag["n_sup"] for diag in mask_diags))
        random_masks = random_masks_like(layers, masks, cfg.seed) if cfg.random_control else None
        release_memory()
        for alpha, beta in itertools.product(cfg.alpha, cfg.beta):
            tag = f"rho{rho:g}_a{alpha:g}_b{beta:g}"
            variants = [("contrastive", masks)] + ([("random", random_masks)] if random_masks else [])
            for kind, variant_masks in variants:
                edit_rec = apply_edit(layers, variant_masks, alpha, beta)
                try:
                    # Evaluate the edited model on the held-out data; compare to the baseline.
                    edited, edited_acc = evaluate(f":{tag}")
                    cmp = compare(baseline, edited, cfg.target)
                    if base_acc:
                        cmp.update(compare_acc(base_acc, edited_acc, cfg.target))
                        for author, row in cmp["per_author"].items():
                            row.update(acc_base=base_acc[author], acc_edit=edited_acc[author])
                    row = {"rho": rho, "alpha": alpha, "beta": beta, "masks": kind, **cmp,
                           "rel_fro_change_mean": float(np.mean([diag["rel_fro_change"]
                                                                 for diag in edit_rec.diags]))}
                    results.append(row)
                    logger.log("eval", rho=rho, alpha=alpha, beta=beta, masks=kind,
                               target_delta=cmp["target_delta"],
                               other_delta=cmp["other_delta_mean"],
                               selectivity=cmp["selectivity"], auroc=cmp["auroc"],
                               **({"acc_selectivity": cmp["acc_selectivity"]} if base_acc else {}))
                    np.savez(logger.dir / f"nll_{tag}_{kind}.npz",
                             **{author: nll.per_chunk for author, nll in edited.items()})
                    if kind == "contrastive":
                        logger.save_jsonl(f"layers/edit_{tag}.jsonl", edit_rec.diags)
                        if do_generate:
                            gens[tag] = generate(model, tokenizer, cfg.gen_prompts,
                                                        cfg.gen_max_new_tokens)
                        if cfg.save_deltas:
                            edit_rec.save_delta(logger.dir / f"delta_{tag}.pt")
                finally:
                    edit_rec.revert()
                    del edit_rec
                    release_memory()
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
        logger.save_json("generations.json", {"prompts": cfg.gen_prompts, "outputs": gens})
    logger.save_json("results.json", results)
    logger.log("done", run_dir=str(logger.dir))
    logger.close()
    return results


@dataclass
class WeightAnswerConfig(Config):
    questions: list[str] = field(default_factory=list)
    n_samples: int = 1  # answers per question
    do_sample: bool = False
    max_new_tokens: int = 512


def answer_weight_targets(cfg: WeightAnswerConfig, model, tokenizer, targets: list[str]) -> list[Path]:
    """Answers to cfg.questions from the unedited model (once) and from each target's edit (and its random-mask
    control); no evaluation. One run dir per target, with answers.json."""
    assert cfg.contrast == "others" and cfg.questions
    books, summary = load_bundle(cfg.data_dir, cfg)
    missing = [target for target in targets if target not in books]
    assert targets and not missing, f"targets not in {cfg.data_dir}: {missing[:5]}"
    layers = get_linear_layers(model, cfg.include, cfg.exclude)
    stats: dict[str, ActivationStats] = {}
    pool: StatsPool | None = None
    base = None

    def answer(logger, condition):
        answers, n_truncated = chat_answers(model, tokenizer, cfg.questions, cfg.n_samples, cfg.max_new_tokens,
                                            cfg.do_sample, cfg.seed)
        release_memory()
        logger.log("answered", condition=condition, n_truncated=n_truncated)
        return answers

    run_dirs = []
    for target in targets:
        tcfg = replace(cfg, target=target)
        logger = RunLogger(cfg.run_root, _slug(f"weight_answers_{target}"), asdict(tcfg))
        logger.save_json("data.json", {"data_dir": cfg.data_dir, "summary_sha256": _summary_sha256(cfg.data_dir),
                                       **summary})
        if pool is None:
            stats = fit_stats(model, tokenizer, books, cfg, logger)
            pool = StatsPool(stats.values(), cfg.pool)
        pos = stats[target]
        neg = pool.without(pos)
        checksum = weights_checksum(layers)
        if base is None:
            base = answer(logger, "base")
        answers = {"base": base}
        for rho in cfg.rho:
            masks, _ = compute_masks(layers, pos, neg, rho, None, cfg.standardize)
            random_masks = random_masks_like(layers, masks, cfg.seed) if cfg.random_control else None
            release_memory()
            variants = [("contrastive", masks)] + ([("random", random_masks)] if random_masks else [])
            for alpha, beta in itertools.product(cfg.alpha, cfg.beta):
                for kind, variant_masks in variants:
                    condition = f"rho{rho:g}_a{alpha:g}_b{beta:g}_{kind}"
                    edit_rec = apply_edit(layers, variant_masks, alpha, beta)
                    try:
                        answers[condition] = answer(logger, condition)
                    finally:
                        edit_rec.revert()
                        del edit_rec
                        release_memory()
            del masks, random_masks
        changed = [name for name, value in weights_checksum(layers).items() if value != checksum[name]]
        logger.log("weights_check", n_layers_changed=len(changed), changed=changed[:5])
        if changed:
            logger.log("WARNING_weights_not_restored", n_layers_changed=len(changed))
        logger.save_json("answers.json", {"questions": cfg.questions, "answers": answers})
        logger.log("done", run_dir=str(logger.dir))
        logger.close()
        run_dirs.append(logger.dir)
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


def select_people(names: list[str], stats_frac: float, panel_size: int,
                  seed: int) -> tuple[list[str], list[str]]:
    stats_set = sorted(random.Random(seed).sample(sorted(names), round(stats_frac * len(names))))
    eval_panel = sorted(random.Random(seed + 1).sample(stats_set, panel_size))
    return stats_set, eval_panel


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
    assert cfg.contrast == "others", "survey runs contrast against other people"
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
                pool = StatsPool((person_stats(name) for name in base_stats_set), cfg.pool)
            neg = pool.without(pos if target in base_stats_set else None)
            if first:  # Sanity Check (once): leave-one-out vs. direct combination.
                logger.log("contrast_check", **_stats_rel_diff(
                    neg, combine_stats((person_stats(name) for name in others), cfg.pool)))
        else:
            neg = combine_stats((person_stats(name) for name in others), cfg.pool)
        logger.log("contrast", pos_tokens=pos.n_tokens, neg_tokens=neg.n_tokens, mode=cfg.contrast,
                   pool=cfg.pool, n_stats_in_memory=n_cached)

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
