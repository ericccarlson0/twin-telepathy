from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .data import make_batches, n_batches


@dataclass
class ChunkNLL:
    nll: np.ndarray  # float64 [n_chunks]
    ntok: np.ndarray  # int64 [n_chunks]

    @property
    def mean(self) -> float:  # token-weighted mean NLL (nats/token)
        return float(self.nll.sum() / self.ntok.sum())

    @property
    def per_chunk(self) -> np.ndarray:
        return self.nll / self.ntok


@torch.no_grad()
def chunk_nll(model, chunks: list[list[int]], batch_size: int, pad_id: int,
              desc: str = "eval") -> ChunkNLL:
    device = next(model.parameters()).device
    nlls, ntoks = [], []
    for b in tqdm(make_batches(chunks, batch_size, pad_id), total=n_batches(chunks, batch_size),
                  desc=desc, leave=False):
        ids = b["input_ids"].to(device)
        attention_mask = b["attention_mask"].to(device)
        logits = model(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1].float()
        tgt = ids[:, 1:]
        mask = attention_mask[:, 1:].bool()
        tok_nll = F.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
        nlls.append((tok_nll * mask).sum(1).cpu().double())
        ntoks.append(mask.sum(1).cpu())
    return ChunkNLL(torch.cat(nlls).numpy(), torch.cat(ntoks).numpy())


def evaluate_authors(model, heldout: dict[str, list[list[int]]], batch_size: int, pad_id: int,
                     tag: str = "") -> dict[str, ChunkNLL]:
    return {author: chunk_nll(model, chunk, batch_size, pad_id, desc=f"eval{tag}:{author}")
            for author, chunk in heldout.items()}


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    n_sorted = np.sort(neg)
    lo = np.searchsorted(n_sorted, pos, "left")
    hi = np.searchsorted(n_sorted, pos, "right")
    # lo: how many negs are below pos
    # hi-lo: how many negs tie with pos
    return float((lo + 0.5 * (hi - lo)).mean() / len(neg))


def compare(base: dict[str, ChunkNLL], edited: dict[str, ChunkNLL], target: str) -> dict:
    """
    selectivity: mean_other_delta - target_delta   (> 0 is the goal)
    AUROC: can 'improvement due to the edit' distinguish target chunks from other chunks?
           0.5 = no effect;
           1.0 = perfectly selective.
    """
    per_author = {}
    for author in base:
        delta = edited[author].per_chunk - base[author].per_chunk
        per_author[author] = {
            "nll_base": base[author].mean,
            "nll_edit": edited[author].mean,
            "ppl_base": math.exp(base[author].mean),
            "ppl_edit": math.exp(edited[author].mean),
            "delta": edited[author].mean - base[author].mean,
            "delta_se": float(delta.std(ddof=1) / math.sqrt(len(delta))) if len(delta) > 1 else float("nan"),
            "frac_chunks_improved": float((delta < 0).mean()),
            "n_chunks": int(len(delta)),
        }
    others = [a for a in base if a != target]
    other_delta = float(np.mean([per_author[a]["delta"] for a in others])) if others else float("nan")
    improve_t = -(edited[target].per_chunk - base[target].per_chunk)
    improve_o = (np.concatenate([-(edited[a].per_chunk - base[a].per_chunk) for a in others])
                 if others else np.array([]))
    return {
        "target": target,
        "target_delta": per_author[target]["delta"],
        "other_delta_mean": other_delta,
        "selectivity": other_delta - per_author[target]["delta"],
        "auroc": auroc(improve_t, improve_o),
        "per_author": per_author,
    }


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = 80,
             do_sample: bool = False, seed: int = 0) -> list[str]:
    device = next(model.parameters()).device
    outs = []
    for prompt in prompts:
        torch.manual_seed(seed)
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                           temperature=0.8 if do_sample else None, top_p=0.95 if do_sample else None,
                           top_k=None, pad_token_id=tokenizer.pad_token_id)
        outs.append(tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return outs
