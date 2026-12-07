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

from .data import AuthorData, build_author_data, load_corpus, make_batches, n_batches
from .evaluate import compare, compare_acc, evaluate_authors, evaluate_items, generate
from .importance import ActivationStats, StatsPool, collect_activation_stats, combine_stats
from .models import DEFAULT_EXCLUDE, get_linear_layers, model_revision
from .monitor import RunLogger
from .steering import apply_edit, compute_masks, random_masks_like
from .survey import build_person_data, question_prompts


@dataclass
class Config:
    model: str = "Qwen/Qwen3-4B"
    data_dir: str = "data/authors"
    target: str = ""
    contrast: str = "others"  # "others" or a path to a <dir>/<name>/*.txt general corpus
    pool: str = "balanced"  # how other authors' stats are merged: balanced | pooled
    rho: list[float] = field(default_factory=lambda: [0.01])
    alpha: list[float] = field(default_factory=lambda: [0.10])
    beta: list[float] = field(default_factory=lambda: [0.10])
    max_len: int = 512
    heldout_frac: float = 0.1
    max_heldout_chunks: int = 64  # per author, for eval
    batch_size: int = 8
    eval_batch_size: int = 4
    device: str | None = None
    device_map: str | None = None  # "auto" to shard across GPUs (overrides device)
    dtype: str = "float32"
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
    stats.save(path)
    meta.update(corpus=cache_tag, max_len=cfg.max_len, n_chunks=len(data.train),
                n_tokens=stats.n_tokens, n_layers=len(meta.pop("layers")))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    logger.log("stats_collected", corpus=cache_tag, n_tokens=stats.n_tokens, path=str(path))
    return stats


def run(cfg: Config, model, tokenizer, corpus: dict | None = None) -> Path:
    torch.manual_seed(cfg.seed)
    corpus = corpus if corpus is not None else load_corpus(cfg.data_dir)
    assert cfg.target in corpus, f"target {cfg.target!r} not in {sorted(corpus)}"
    logger = RunLogger(cfg.run_root, _slug(cfg.target), asdict(cfg))
    pad_id = tokenizer.pad_token_id
    layers = get_linear_layers(model, cfg.include, cfg.exclude)
    logger.log("layers", n_layers=len(layers),
               n_params_steerable=sum(module.weight.numel() for module in layers.values()),
               n_params_total=sum(param.numel() for param in model.parameters()))

    # STEP: Data
    authors: dict[str, AuthorData] = {}
    for author, docs in corpus.items():
        authors[author] = build_author_data(tokenizer, docs, author, cfg.max_len, cfg.heldout_frac,
                                            cfg.max_heldout_chunks, cfg.seed)
        logger.log("author_data", author=author, n_docs=len(docs),
                   n_train_chunks=len(authors[author].train),
                   n_train_tokens=authors[author].n_train_tokens,
                   n_heldout_chunks=len(authors[author].heldout))
    heldout = {author: author_data.heldout for author, author_data in authors.items()
               if author_data.heldout}
    assert cfg.target in heldout, "target has no held-out chunks"

    # STEP: Collect Activations
    pos = get_stats(model, layers, authors[cfg.target], cfg, logger, pad_id, cfg.target)
    if cfg.contrast == "others":
        others = [author for author in authors if author != cfg.target]
        assert others, "need at least one other author for contrast='others'"
        neg = combine_stats([get_stats(model, layers, authors[author], cfg, logger, pad_id, author)
                             for author in others], cfg.pool)
    else:
        contrast_corpus = load_corpus(cfg.contrast)
        contrast_docs = [doc for docs in contrast_corpus.values() for doc in docs]
        contrast_data = build_author_data(tokenizer, contrast_docs, "contrast", cfg.max_len, 0.0,
                                          0, cfg.seed)
        neg = get_stats(model, layers, contrast_data, cfg, logger, pad_id,
                        "contrast_" + Path(cfg.contrast).name)
    logger.log("contrast", pos_tokens=pos.n_tokens, neg_tokens=neg.n_tokens, mode=cfg.contrast,
               pool=cfg.pool)

    # STEP: Baseline, Modify + Evaluate, Restore
    def evaluate(tag, names=None):
        sets = heldout if names is None else {name: heldout[name] for name in names}
        return evaluate_authors(model, sets, cfg.eval_batch_size, pad_id, tag=tag), {}

    sweep(cfg, logger, model, tokenizer, layers, pos, neg, evaluate)
    return logger.dir


def sweep(cfg: Config, logger: RunLogger, model, tokenizer, layers, pos: ActivationStats,
          neg: ActivationStats, evaluate, ref: ActivationStats | None = None) -> list[dict]:
    baseline, base_acc = evaluate(":base")
    logger.log("baseline", **{f"nll/{author}": nll.mean for author, nll in baseline.items()})
    np.savez(logger.dir / "nll_base.npz", **{author: nll.per_chunk for author, nll in baseline.items()})
    gens = {}
    do_generate = bool(cfg.gen_prompts)
    if do_generate:
        gens["base"] = generate(model, tokenizer, cfg.gen_prompts, cfg.gen_max_new_tokens)

    results = []
    for rho in cfg.rho:
        masks, mask_diags = compute_masks(layers, pos, neg, rho, ref, cfg.standardize)
        logger.save_jsonl(f"layers/masks_rho{rho:g}.jsonl", mask_diags)
        logger.log("masks", rho=rho, n_amp=sum(diag["n_amp"] for diag in mask_diags),
                   n_sup=sum(diag["n_sup"] for diag in mask_diags))
        random_masks = random_masks_like(layers, masks, cfg.seed) if cfg.random_control else None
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
            logger.save_json("results.json", results)  # incremental: safe to inspect mid-run

    # STEP: Sanity Check (Restore)
    target = cfg.target
    recheck, _ = evaluate(":recheck")
    drifts = {name: abs(recheck[name].mean - baseline[name].mean) for name in baseline}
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
class SurveyConfig(Config):
    """Twin-2K-500: (data_dir: <dir>/<pid>/wave1_3.txt).

    Activation stats count answer tokens only.
    Stats are computed for a `stats_frac` of people; the contrast is all other people in that set (or a random
    `contrast_k` of them); evaluation is on a fixed  panel of `panel_size` people from that set."""
    data_dir: str = "data/twin2k/people"
    stats_frac: float = 1 / 3
    panel_size: int = 64
    contrast_k: int | None = None
    eval_batch_size: int = 16
    mask_score: str = "ref"  # "ref": rank weights by their effect on question-only prompts; "contrast": on the stats
    stat_positions: str = "predicting"  # stats at the positions that predict answer tokens ("predicting") or "answer"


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
                data[name], items[name] = build_person_data(tokenizer, text, name, cfg.max_len,
                                                            cfg.heldout_frac, cfg.seed, cfg.stat_positions)
                person_info[name] = {"n_train_chunks": len(data[name].train),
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
                              for prompt in question_prompts(corpus[name][0][1], cfg.heldout_frac, cfg.seed)})
            ref = collect_ref_stats(model, tokenizer, layers, prompts, cfg.eval_batch_size, pad_id)
            logger.log("ref_stats", n_prompts=len(prompts), n_tokens=ref.n_tokens)

        sweep(tcfg, logger, model, tokenizer, layers, pos, neg, evaluate, ref)
        run_dirs.append(logger.dir)
    return run_dirs
