"""Twin-2K-500 survey text -> one (question, answer) sequence per answer + held-out question items.

Input: one person's `wave1_3_persona_text`, a sequence of blank-line-separated blocks.
Each answer becomes its own sequence: the question alone (no other questions or answers in context), then the
answer. Choice options are relabelled with letters, and a choice answer is its letter ("Answer: A").
Free-text answers are kept verbatim. Blocks without a "Question Type:" line (instructions) and blocks that fail
to parse are dropped."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field

from .data import AuthorData

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
QUESTION_TYPES = {"all": None, "choice": ("Single Choice", "Multiple Choice", "Matrix")}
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


@dataclass(frozen=True)
class Example:
    """One training sequence: prompt + answer; only the answer tokens count toward activation stats."""
    prompt: str
    answer: str
    item: int = -1  # index into the block's `items` (-1: not evaluated, never held out)


@dataclass
class Block:
    examples: list[Example] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)  # evaluation items
    qtype: str | None = None  # None: context (no "Question Type:" line, or unparseable)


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
        return Block()
    head, qtype, rest = "\n".join(lines[:qt + 1]), lines[qt][len("Question Type: "):], lines[qt + 1:]

    if qtype == "Single Choice":
        codes, opt_lines, n = _options(rest, _CHOICE_OPT)
        if len(rest) != n + 1:
            raise ParseError("expected exactly one answer line after options")
        prompt = "\n".join([head, *opt_lines, "Answer:"])
        letter = " " + _letter(rest[n], codes)
        return Block([Example(prompt, letter, 0)],
                     [Item(prompt, letter, tuple(" " + c for c in codes.values()))], qtype)

    if qtype == "Multiple Choice":
        codes, opt_lines, n = _options(rest, _CHOICE_OPT)
        if len(rest) == n:
            raise ParseError("no answer")
        prompt = "\n".join([head, *opt_lines, "Answer:"])
        # one sequence per selected option; not evaluated
        return Block([Example(prompt, " " + _letter(line, codes)) for line in rest[n:]], qtype=qtype)

    if qtype == "Matrix":
        codes, opt_lines, n = _options(rest, _MATRIX_OPT)
        question = "\n".join([head, *opt_lines])
        options = tuple(" " + c for c in codes.values())
        examples, items, row = [], [], []
        for line in rest[n:]:
            if not line.startswith("Answer:"):
                row.append(line)
                continue
            row_text, row = "\n".join(row), []
            if line == f"Answer: {NO_ANSWER}":
                continue  # unanswered row (drop)
            letter = " " + _letter(line, codes)
            examples.append(Example(f"{question}\n{row_text}\nAnswer:", letter, len(items)))
            items.append(Item(f"{question}\n{row_text}\nAnswer:", letter, options))
        if row:
            raise ParseError("matrix row without answer")
        return Block(examples, items, qtype)

    if qtype == "Text Entry":
        if not rest or not rest[0].startswith("Answer:"):
            raise ParseError("expected 'Answer:'")
        answer = "\n".join([rest[0][len("Answer:"):], *rest[1:]]).rstrip()
        prompt = head + "\nAnswer:"
        if not answer.strip():
            return Block(qtype=qtype)
        return Block([Example(prompt, answer, 0)], [Item(prompt, answer)], qtype)

    if qtype == "Text Entry (Form)":
        # One sequence per filled-in row (question + that row's label); not evaluated.
        block = Block(qtype=qtype)
        for line in rest:
            m = _FORM_ROW.match(line)
            if not m:
                raise ParseError(f"bad form row {line!r}")
            if m.group(2).strip():
                block.examples.append(Example(f"{head}\n{m.group(1)}:", m.group(2).rstrip()))
        return block

    raise ParseError(f"unknown question type {qtype!r}")


def parse_survey(text: str) -> tuple[list[Block], int]:
    """Returns (blocks, n_unparsed). A block that fails to parse is kept as an empty (dropped) block."""
    blocks, n_bad = [], 0
    for piece in re.split(r"\n\s*\n", text.strip()):
        try:
            blocks.append(parse_block(piece))
        except ParseError:
            blocks.append(Block())
            n_bad += 1
    return blocks, n_bad


def is_heldout(item: Item, frac: float, seed: int) -> bool:
    h = hashlib.sha1(f"{seed}\0{item.prompt}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < frac


def _counts(block: Block, questions: str) -> bool:
    """Whether the block's answers count (stats, evaluation, reference prompts) under `questions`."""
    types = QUESTION_TYPES[questions]
    return types is None or block.qtype in types


def question_prompts(text: str, heldout_frac: float = 0.1, seed: int = 0, questions: str = "all") -> list[str]:
    """Question-only prompts (as evaluated, ending in "Answer:") of the survey's items that are not held out."""
    blocks, _ = parse_survey(text)
    return [item.prompt for b in blocks if _counts(b, questions)
            for item in b.items if not is_heldout(item, heldout_frac, seed)]


def _encode(tokenizer, texts: list[str]) -> list[list[int]]:
    return tokenizer(texts, add_special_tokens=False)["input_ids"] if texts else []


def build_person_data(tokenizer, text: str, name: str, heldout_frac: float = 0.1, seed: int = 0,
                      questions: str = "all") -> tuple[AuthorData, list[Item]]:
    """Survey minus held-out items -> one sequence per answer: [BOS] + question + answer, with only the answer
    tokens in `train_masks`. Prompt and answer are tokenized separately, as in evaluation. Sequences are not
    truncated (the longest Twin-2K question is ~560 tokens).
    Held-out items -> evaluation items (question-only prompts).

    questions: which question types count (see QUESTION_TYPES); answers to other types are dropped and not
    evaluated (held-out items are chosen the same way regardless, so the split does not depend on `questions`)."""
    if questions not in QUESTION_TYPES:
        raise ValueError(questions)
    blocks, _ = parse_survey(text)
    items, examples = [], []
    for b in blocks:
        if not _counts(b, questions):
            continue
        held = {i for i, it in enumerate(b.items) if is_heldout(it, heldout_frac, seed)}
        items += [b.items[i] for i in sorted(held)]
        examples += [ex for ex in b.examples if ex.item not in held]

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    prompts = _encode(tokenizer, [ex.prompt for ex in examples])
    answers = _encode(tokenizer, [ex.answer for ex in examples])
    seqs = [bos + p + a for p, a in zip(prompts, answers)]
    masks = [[0] * (len(bos) + len(p)) + [1] * len(a) for p, a in zip(prompts, answers)]
    return AuthorData(name, seqs, [], [name], masks), items


def select_people(names: list[str], stats_frac: float, panel_size: int,
                  seed: int) -> tuple[list[str], list[str]]:
    """(stats set: a seeded `stats_frac` of `names`, panel: a seeded `panel_size` of the stats set)."""
    stats_set = sorted(random.Random(seed).sample(sorted(names), round(stats_frac * len(names))))
    eval_panel = sorted(random.Random(seed + 1).sample(stats_set, panel_size))
    return stats_set, eval_panel
