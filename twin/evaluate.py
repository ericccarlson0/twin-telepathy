from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import StoppingCriteria, StoppingCriteriaList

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
              desc: str = "eval", masks: list[list[int]] | None = None) -> ChunkNLL:
    """NLL per sequence, summed over the scored tokens: those with mask 1 (`masks`, e.g. a chunk after its context)
    or, without masks, every token but the first."""
    device = next(model.parameters()).device
    nlls, ntoks = [], []
    for b in tqdm(make_batches(chunks, batch_size, pad_id, masks), total=n_batches(chunks, batch_size),
                  desc=desc, leave=False):
        ids = b["input_ids"].to(device)
        attention_mask = b["attention_mask"].to(device)
        logits = model(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1].float()
        tgt = ids[:, 1:]
        mask = (b["stat_mask"] if masks is not None else attention_mask)[:, 1:].to(device).bool()
        tok_nll = F.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
        nlls.append((tok_nll * mask).sum(1).cpu().double())
        ntoks.append(mask.sum(1).cpu())
    return ChunkNLL(torch.cat(nlls).numpy(), torch.cat(ntoks).numpy())


def evaluate_authors(model, heldout: dict[str, list[list[int]]], batch_size: int, pad_id: int,
                     tag: str = "", masks: dict[str, list[list[int]]] | None = None) -> dict[str, ChunkNLL]:
    return {author: chunk_nll(model, chunks, batch_size, pad_id, desc=f"eval{tag}:{author}",
                              masks=None if masks is None else masks[author])
            for author, chunks in heldout.items()}


@torch.no_grad()
def answer_logprobs(model, tokenizer, pairs: list[tuple[str, str]], batch_size: int, pad_id: int,
                    desc: str = "eval") -> dict[tuple[str, str], tuple[float, int]]:
    """{(prompt, answer): (sum of log p(answer tokens | prompt), n answer tokens)}"""
    device = next(model.parameters()).device
    pairs = sorted(set(pairs))
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    prompt_ids = [bos + ids for ids in
                  tokenizer([prompt for prompt, _ in pairs], add_special_tokens=False)["input_ids"]]
    answer_ids = tokenizer([answer for _, answer in pairs], add_special_tokens=False)["input_ids"]
    # pairs in order of total length (minimal padding for each batch).
    pair_order = sorted(range(len(pairs)),
                        key=lambda pair_idx: len(prompt_ids[pair_idx]) + len(answer_ids[pair_idx]))
    scores = {}
    for start in tqdm(range(0, len(pair_order), batch_size), desc=desc, leave=False):
        batch_pair_idxs = pair_order[start:start + batch_size]
        sequences = [prompt_ids[pair_idx] + answer_ids[pair_idx] for pair_idx in batch_pair_idxs]
        batch = next(make_batches(sequences, len(sequences), pad_id))
        logprobs = model(input_ids=batch["input_ids"].to(device),
                         attention_mask=batch["attention_mask"].to(device),
                         use_cache=False).logits.float().log_softmax(-1)  # [batch, seq, vocab]
        for row, pair_idx in enumerate(batch_pair_idxs):
            n_prompt, n_answer = len(prompt_ids[pair_idx]), len(answer_ids[pair_idx])
            # The logits at position t predict token t + 1, so the answer tokens
            # (positions n_prompt .. n_prompt + n_answer - 1) are predicted one position earlier.
            predicting_positions = torch.arange(n_prompt - 1, n_prompt + n_answer - 1, device=device)
            answer_tokens = torch.tensor(answer_ids[pair_idx], device=device)
            answer_logprob = logprobs[row, predicting_positions, answer_tokens].sum()
            scores[pairs[pair_idx]] = (float(answer_logprob), n_answer)
    return scores


def evaluate_items(model, tokenizer, items: dict[str, list], batch_size: int, pad_id: int,
                   tag: str = "") -> tuple[dict[str, "ChunkNLL"], dict[str, float]]:
    """per-person: answer NLL per item, and accuracy over choice items (argmax of the log-prob of each option).
    `items` maps person to a list of `survey.Item`.
    Note that prompts are shared across people; each (prompt, answer) is scored once."""
    pairs = {(item.prompt, candidate)
             for person_items in items.values() for item in person_items
             for candidate in (item.options or (item.answer,))}
    scores = answer_logprobs(model, tokenizer, list(pairs), batch_size, pad_id, desc=f"eval{tag}")
    nll, acc = {}, {}
    for person, person_items in items.items():
        answer_scores = [scores[(item.prompt, item.answer)] for item in person_items]
        nll[person] = ChunkNLL(np.array([-logprob for logprob, _ in answer_scores], dtype=np.float64),
                               np.array([n_tokens for _, n_tokens in answer_scores], dtype=np.int64))
        correct = []
        for item in person_items:
            if item.options:
                predicted = max(item.options, key=lambda option: scores[(item.prompt, option)][0])
                correct.append(predicted == item.answer)
        acc[person] = float(np.mean(correct)) if correct else float("nan")
    return nll, acc


def compare_acc(base: dict[str, float], edited: dict[str, float], target: str) -> dict:
    """analogue of compare()"""
    delta = {a: edited[a] - base[a] for a in base}
    others = [a for a in base if a != target]
    other = float(np.mean([delta[a] for a in others])) if others else float("nan")
    return {"target_acc_base": base[target], "target_acc_edit": edited[target],
            "target_acc_delta": delta[target], "other_acc_delta_mean": other,
            "acc_selectivity": delta[target] - other}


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


END_OF_TURN = "<|im_end|>"
QA_STOP = "\nQ:"  # a Q/A answer ends where the model starts the next question


@torch.no_grad()
def chat_prompt_ids(tokenizer, questions: list[str], prompt: str = "chat") -> list[list[int]]:
    """Each question as a single user turn (chat template, generation prompt, thinking off)
    ... or with prompt="qa" as "Q: <question>\nA:" (for a base model; the prompt ends at "A:", before the answer)."""
    if prompt == "qa":
        return [tokenizer(f"Q: {q}\nA:", add_special_tokens=False)["input_ids"] for q in questions]
    assert prompt == "chat", f"prompt is chat or qa, not {prompt}"
    return [tokenizer.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                          enable_thinking=False, return_dict=False) for q in questions]


def eos_ids(model, tokenizer) -> list[int]:
    """The model's end-of-sequence tokens and the chat template's end of turn."""
    eos = model.generation_config.eos_token_id
    eos = list(eos) if isinstance(eos, list) else [eos]
    turn = tokenizer.get_vocab().get(END_OF_TURN) if hasattr(tokenizer, "get_vocab") else None
    return eos + ([turn] if turn is not None and turn not in eos else [])


class StopAtText(StoppingCriteria):
    """per row, once the last few tokens (after the prompts, `width`) contain `text`."""

    def __init__(self, tokenizer, text: str, width: int):
        self.tokenizer, self.text, self.width = tokenizer, text, width

    def __call__(self, input_ids, scores, **kwargs):
        tail = input_ids[:, max(self.width, input_ids.shape[1] - 8):]
        return torch.tensor([self.text in self.tokenizer.decode(row) for row in tail], device=input_ids.device)


def chat_answers(model, tokenizer, questions: list[str], n: int = 1, max_new_tokens: int = 512,
                 do_sample: bool = False, seed: int = 0, prompt: str = "chat",
                 repetition_penalty: float = 1.0) -> tuple[list[list[str]], int]:
    """n answers per question (prompted as in chat_prompt_ids), all questions in one batch; an answer ends at an
    end-of-sequence or end-of-turn token, or with prompt="qa" before the next "Q:". Sampling uses Qwen3's suggested
    non-thinking settings. Returns the answers and how many ran into max_new_tokens."""
    device = next(model.parameters()).device
    ids = chat_prompt_ids(tokenizer, questions, prompt)
    width = max(map(len, ids))
    input_ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(t)) + t for t in ids], device=device)
    attention_mask = torch.tensor([[0] * (width - len(t)) + [1] * len(t) for t in ids], device=device)
    eos = eos_ids(model, tokenizer)
    stop = QA_STOP if prompt == "qa" else None
    criteria = StoppingCriteriaList([StopAtText(tokenizer, stop, width)]) if stop else None
    answers, n_truncated = [[] for _ in questions], 0
    for k in range(n):
        torch.manual_seed(seed + k)
        out = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=max_new_tokens,
                             do_sample=do_sample, temperature=0.7 if do_sample else None,
                             top_p=0.8 if do_sample else None, top_k=20 if do_sample else None,
                             repetition_penalty=repetition_penalty,
                             pad_token_id=tokenizer.pad_token_id, eos_token_id=eos,
                             stopping_criteria=criteria)[:, width:]
        for i, row in enumerate(out):
            text = tokenizer.decode(row, skip_special_tokens=True)
            stopped = torch.isin(row, torch.tensor(eos, device=row.device)).any().item() or bool(stop and stop in text)
            answers[i].append((text.split(stop)[0] if stop else text).strip())
            n_truncated += not stopped
    return answers, n_truncated
