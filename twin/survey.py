"""Twin-2K-500 survey text -> answer-masked training chunks + held-out question items.

Input: one person's `wave1_3_persona_text`, a sequence of blank-line-separated blocks, e.g.
Choice options are relabelled with letters, and a choice answer is its letter ("Answer: A").
Free-text answers are kept verbatim. Blocks without a "Question Type:" line (instructions) are context."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from .data import AuthorData

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NO_ANSWER = "[No Answer Provided]"
_CHOICE_OPT = re.compile(r"^  (-?\d+) - (.*)$")
_MATRIX_OPT = re.compile(r"^  (-?\d+) = (.*)$")
_CODED_ANSWER = re.compile(r"^Answer: (-?\d+) - ")
_FORM_ROW = re.compile(r"^([^:]*):(.*)$")


@dataclass(frozen=True)
class Item:
    """One answer (scored only with the question provided)."""
    prompt: str  # question text, ending in "Answer:"
    answer: str
    options: tuple[str, ...] = ()


@dataclass
class Block:
    # (text, is_answer, owner)
    # owner indexes `items` (-1: shared by the block); holding out an item removes exactly its own text.
    segments: list[tuple[str, bool, int]]
    items: list[Item] = field(default_factory=list)  # evaluation items


class ParseError(ValueError):
    pass


def _options(lines: list[str], pattern: re.Pattern) -> tuple[dict[str, str], list[str], int]:
    """Parse "Options:" + coded lines; returns ({code: letter}, relabelled lines, n lines consumed)."""
    if not lines or lines[0] != "Options:":
        raise ParseError("expected 'Options:'")
    codes, out, i = {}, ["Options:"], 1
    while i < len(lines) and (m := pattern.match(lines[i])):
        letter = LETTERS[len(codes)]
        codes[m.group(1)] = letter
        sep = " - " if pattern is _CHOICE_OPT else " = "
        out.append(f"  {letter}{sep}{m.group(2)}")
        i += 1
    if not codes:
        raise ParseError("no options")
    return codes, out, i


def _letter(line: str, codes: dict[str, str]) -> str:
    m = _CODED_ANSWER.match(line)
    if not m or m.group(1) not in codes:
        raise ParseError(f"bad coded answer {line!r}")
    return codes[m.group(1)]


def parse_block(text: str) -> Block:
    lines = text.split("\n")
    qt = next((i for i, line in enumerate(lines) if line.startswith("Question Type: ")), None)
    if qt is None:
        return Block([(text, False, -1)])
    head, qtype, rest = "\n".join(lines[:qt + 1]), lines[qt][len("Question Type: "):], lines[qt + 1:]

    if qtype == "Single Choice":
        codes, opt_lines, n = _options(rest, _CHOICE_OPT)
        if len(rest) != n + 1:
            raise ParseError("expected exactly one answer line after options")
        prompt = "\n".join([head, *opt_lines, "Answer:"])
        letter = " " + _letter(rest[n], codes)
        return Block([(prompt, False, 0), (letter, True, 0)],
                     [Item(prompt, letter, tuple(" " + c for c in codes.values()))])

    if qtype == "Multiple Choice":
        codes, opt_lines, n = _options(rest, _CHOICE_OPT)
        if len(rest) == n:
            raise ParseError("no answer")
        segments = [("\n".join([head, *opt_lines]), False, -1)]
        for line in rest[n:]:
            segments += [("\nAnswer:", False, -1), (" " + _letter(line, codes), True, -1)]
        return Block(segments)

    if qtype == "Matrix":
        codes, opt_lines, n = _options(rest, _MATRIX_OPT)
        question = "\n".join([head, *opt_lines])
        options = tuple(" " + c for c in codes.values())
        segments, items, row = [(question, False, -1)], [], []
        for line in rest[n:]:
            if not line.startswith("Answer:"):
                row.append(line)
                continue
            row_text, row = "\n".join(row), []
            if line == f"Answer: {NO_ANSWER}":
                continue  # unanswered row (drop)
            letter = " " + _letter(line, codes)
            segments += [("\n" + row_text + "\nAnswer:", False, len(items)),
                         (letter, True, len(items))]
            items.append(Item(f"{question}\n{row_text}\nAnswer:", letter, options))
        if row:
            raise ParseError("matrix row without answer")
        return Block(segments, items)

    if qtype == "Text Entry":
        if not rest or not rest[0].startswith("Answer:"):
            raise ParseError("expected 'Answer:'")
        answer = "\n".join([rest[0][len("Answer:"):], *rest[1:]]).rstrip()
        prompt = head + "\nAnswer:"
        if not answer.strip():
            return Block([(prompt, False, -1)])
        return Block([(prompt, False, 0), (answer, True, 0)], [Item(prompt, answer)])

    if qtype == "Text Entry (Form)":
        # Answers count for activation stats, but Forms are not evaluated.
        segments = [(head, False, -1)]
        for line in rest:
            m = _FORM_ROW.match(line)
            if not m:
                raise ParseError(f"bad form row {line!r}")
            segments.append(("\n" + m.group(1) + ":", False, -1))
            if m.group(2).strip():
                segments.append((m.group(2).rstrip(), True, -1))
        return Block(segments)

    raise ParseError(f"unknown question type {qtype!r}")


def parse_survey(text: str) -> tuple[list[Block], int]:
    """Returns (blocks, n_unparsed). Note that a block that fails to parse is kept as unanswered context."""
    blocks, n_bad = [], 0
    for piece in re.split(r"\n\s*\n", text.strip()):
        try:
            blocks.append(parse_block(piece))
        except ParseError:
            blocks.append(Block([(piece, False, -1)]))
            n_bad += 1
    return blocks, n_bad


def is_heldout(item: Item, frac: float, seed: int) -> bool:
    h = hashlib.sha1(f"{seed}\0{item.prompt}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < frac


def question_prompts(text: str, heldout_frac: float = 0.1, seed: int = 0) -> list[str]:
    """Question-only prompts (as evaluated, ending in "Answer:") of the survey's items that are not held out."""
    blocks, _ = parse_survey(text)
    return [item.prompt for b in blocks for item in b.items if not is_heldout(item, heldout_frac, seed)]


def _encode(tokenizer, texts: list[str]) -> list[list[int]]:
    return tokenizer(texts, add_special_tokens=False)["input_ids"] if texts else []


def build_person_data(tokenizer, text: str, name: str, max_len: int = 512,
                      heldout_frac: float = 0.1, seed: int = 0,
                      stat_positions: str = "answer") -> tuple[AuthorData, list[Item]]:
    """Survey minus held-out items -> one continuous text, tokenized segment by segment and cut into max_len 
    chunks (chunks without answers are dropped).
    Held-out items -> evaluation items (question-only prompts).

    stat_positions: which tokens count toward activation stats (`train_masks`): "answer" (the answer tokens) or
    "predicting" (the positions whose next token is an answer token, i.e. one earlier)."""
    if stat_positions not in ("answer", "predicting"):
        raise ValueError(stat_positions)
    blocks, _ = parse_survey(text)
    items, train = [], []
    for b in blocks:
        held = {i for i, it in enumerate(b.items) if is_heldout(it, heldout_frac, seed)}
        items += [b.items[i] for i in sorted(held)]
        kept = [(s, is_answer) for s, is_answer, owner in b.segments if owner not in held]
        if kept:
            train.append(kept)

    # tokenizer should see natural spans; merge adjacent context segments.
    segs: list[tuple[str, bool]] = []
    for i, kept in enumerate(train):
        for s, is_answer in ([("\n\n", False)] if i else []) + kept:
            if segs and not is_answer and not segs[-1][1]:
                segs[-1] = (segs[-1][0] + s, False)
            else:
                segs.append((s, is_answer))
    ids, mask = [], []
    for (_, is_answer), t in zip(segs, _encode(tokenizer, [s for s, _ in segs])):
        ids += t
        mask += [int(is_answer)] * len(t)

    if stat_positions == "predicting":
        mask = mask[1:] + [0]

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    body = max_len - len(bos)
    chunks, answer_masks = [], []
    for i in range(0, len(ids), body):
        if any(mask[i:i + body]):
            chunks.append(bos + ids[i:i + body])
            answer_masks.append([0] * len(bos) + mask[i:i + body])
    return AuthorData(name, chunks, [], [name], answer_masks), items
