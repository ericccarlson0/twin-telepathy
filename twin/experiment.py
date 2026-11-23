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
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data import AuthorData, build_author_data, load_corpus, make_batches, n_batches
from .evaluate import compare, evaluate_authors, generate
from .importance import ActivationStats, collect_activation_stats, combine_stats
from .models import DEFAULT_EXCLUDE, get_linear_layers, model_revision
from .monitor import RunLogger
from .steering import apply_edit, compute_masks, random_masks_like


@dataclass
class Config:
    model: str = "Qwen/Qwen3.5-2B"
    data_dir: str = "data/authors"
    target: str = ""
    contrast: str = "others"  # "others" or a path to a <dir>/<name>/*.txt general corpus
    pool: str = "pooled"  # how other authors' stats are merged: pooled | balanced
    rho: list[float] = field(default_factory=lambda: [0.01])
    alpha: list[float] = field(default_factory=lambda: [0.10])
    beta: list[float] = field(default_factory=lambda: [0.10])
    max_len: int = 512
    heldout_frac: float = 0.1
    max_train_tokens: int = 200_000  # per author, for stats
    max_heldout_chunks: int = 64  # per author, for eval
    batch_size: int = 8
    eval_batch_size: int = 4
    device: str | None = None
    device_map: str | None = None  # "auto" to shard across GPUs (overrides device)
    dtype: str = "float32"
    include: list[str] | None = None
    exclude: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDE))
    random_control: bool = True
    gen_prompts: list[str] = field(default_factory=list)
    gen_max_new_tokens: int = 80
    save_deltas: bool = False
    seed: int = 0
    run_root: str = "runs"
    cache_dir: str = ".cache/stats"


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def stats_cache_key(cfg: Config, layers, data: AuthorData) -> tuple[str, dict]:
    """hash over model name + revision, dtype, layer names, and training chunks.
    Returns (key, readable metadata)."""
    meta = {"model": cfg.model, "revision": model_revision(cfg.model), "dtype": cfg.dtype,
            "layers": list(layers), "data_fingerprint": data.fingerprint()}
    hasher = hashlib.sha1()
    for part in (meta["model"], str(meta["revision"]), meta["dtype"], "|".join(meta["layers"]),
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
        model, layers, make_batches(data.train, cfg.batch_size, pad_id),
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
                                            cfg.max_train_tokens, cfg.max_heldout_chunks, cfg.seed)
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
                                          cfg.max_train_tokens * max(1, len(authors) - 1), 0, cfg.seed)
        neg = get_stats(model, layers, contrast_data, cfg, logger, pad_id,
                        "contrast_" + Path(cfg.contrast).name)
    logger.log("contrast", pos_tokens=pos.n_tokens, neg_tokens=neg.n_tokens, mode=cfg.contrast,
               pool=cfg.pool)

    # STEP: Baseline
    baseline = evaluate_authors(model, heldout, cfg.eval_batch_size, pad_id, tag=":base")
    logger.log("baseline", **{f"nll/{author}": nll.mean for author, nll in baseline.items()})
    np.savez(logger.dir / "nll_base.npz", **{author: nll.per_chunk for author, nll in baseline.items()})
    gens = {}
    do_generate = bool(cfg.gen_prompts)
    if do_generate:
        gens["base"] = generate(model, tokenizer, cfg.gen_prompts, cfg.gen_max_new_tokens)

    # STEP: Modify + Evaluate 
    results = []
    for rho in cfg.rho:
        masks, mask_diags = compute_masks(layers, pos, neg, rho)
        logger.save_jsonl(f"layers/masks_rho{rho:g}.jsonl", mask_diags)
        logger.log("masks", rho=rho, n_amp=sum(diag["n_amp"] for diag in mask_diags),
                   n_sup=sum(diag["n_sup"] for diag in mask_diags),
                   mean_jaccard=float(np.mean([diag["jaccard"] for diag in mask_diags])))
        random_masks = random_masks_like(layers, masks, cfg.seed) if cfg.random_control else None
        for alpha, beta in itertools.product(cfg.alpha, cfg.beta):
            tag = f"rho{rho:g}_a{alpha:g}_b{beta:g}"
            variants = [("contrastive", masks)] + ([("random", random_masks)] if random_masks else [])
            for kind, variant_masks in variants:
                edit_rec = apply_edit(layers, variant_masks, alpha, beta)
                try:
                    # Evaluate the edited model on the held-out chunks.
                    edited = evaluate_authors(model, heldout, cfg.eval_batch_size, pad_id, tag=f":{tag}")
                    # Compare the edited results to the baseline.
                    cmp = compare(baseline, edited, cfg.target)
                    row = {"rho": rho, "alpha": alpha, "beta": beta, "masks": kind, **cmp,
                           "rel_fro_change_mean": float(np.mean([diag["rel_fro_change"]
                                                                 for diag in edit_rec.diags]))}
                    results.append(row)
                    logger.log("eval", rho=rho, alpha=alpha, beta=beta, masks=kind,
                               target_delta=cmp["target_delta"],
                               other_delta=cmp["other_delta_mean"],
                               selectivity=cmp["selectivity"], auroc=cmp["auroc"])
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
    recheck = evaluate_authors(model, {target: heldout[target]}, cfg.eval_batch_size, pad_id,
                               tag=":recheck")
    drift = abs(recheck[target].mean - baseline[target].mean)
    logger.log("revert_check", nll_drift=drift)
    if drift > 1e-4:
        logger.log("WARNING_revert_mismatch", drift=drift)

    if gens:
        logger.save_json("generations.json", {"prompts": cfg.gen_prompts, "outputs": gens})
    logger.save_json("results.json", results)
    logger.log("done", run_dir=str(logger.dir))
    logger.close()
    return logger.dir
