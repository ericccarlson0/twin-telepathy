import json

import pytest
import torch
import torch.nn.functional as F

from twin.config import AnswerConfig, WeightConfig
from twin.data import load_memoirs, make_batches
from twin.evaluate import chunk_nll
from twin.memoir_prep import chunk_spans, partition_train_test, prepare_bundle


class CharTokenizer:
    """One token per (ASCII) character, with offsets, like a fast tokenizer."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, verbose=False):
        ids = [ord(c) for c in text]
        return {"input_ids": ids, "offset_mapping": [(i, i + 1) for i in range(len(ids))]}


def _paragraphs(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    words = ["alpha", "beta", "gamma", "delta", "epsilon"]
    return "\n\n".join(" ".join(words[int(i)] for i in torch.randint(0, 5, (int(torch.randint(2, 9, (1,), generator=g)),),
                                                                       generator=g))
                       for _ in range(n)) + "\n"


def _bundle(root, books, limit=48, checkpoint="tiny", revision=None):
    for i, name in enumerate(books):
        (root / name).mkdir(parents=True)
        (root / name / "draft.txt").write_text(_paragraphs(30, seed=i))
    return prepare_bundle(root, CharTokenizer(), checkpoint=checkpoint, revision=revision,
                          tokenizer_sha256="x", limit=limit)


def test_chunk_spans_cut_at_last_paragraph_break_else_hard():
    assert list(chunk_spans(25, [0, 4, 9, 25], limit=10)) == [(0, 9), (9, 19), (19, 25)]
    assert list(chunk_spans(12, [0, 12], limit=5)) == [(0, 5), (5, 10), (10, 12)]


def test_partition_at_chunk_boundary_nearest_train_frac():
    ends = [30, 60, 85, 92, 100]
    chunks = [{"token_end": e} for e in ends]
    split = partition_train_test(chunks)
    assert [c["token_end"] for c in split["train"]] == [30, 60, 85, 92]  # 92 is nearest 90
    assert split["test"] == chunks[4:]


def test_load_memoirs_previous_chunk_is_context(tmp_path):
    summary = _bundle(tmp_path, ["a--one", "b--two"])
    books, loaded = load_memoirs(tmp_path)
    assert loaded == summary and sorted(books) == ["a--one", "b--two"]
    ids = json.loads((tmp_path / "a--one" / "tokens.json").read_text())
    chunks = json.loads((tmp_path / "a--one" / "chunks.json").read_text())
    spans = [(c["token_start"], c["token_end"]) for c in chunks["train"] + chunks["test"]]
    book = books["a--one"]
    seqs, masks = book.train + book.heldout, book.train_masks + book.heldout_masks
    assert len(seqs) == len(spans) and len(book.heldout) == len(chunks["test"])
    for i, ((start, end), seq, mask) in enumerate(zip(spans, seqs, masks)):
        ctx = spans[i - 1][0] if i else start
        assert seq == ids[ctx:end] and mask == [0] * (start - ctx) + [1] * (end - start)
    # the first test chunk is read after the last train chunk; every token is counted exactly once
    assert book.heldout[0][: book.heldout_masks[0].index(1)] == ids[slice(*spans[len(book.train) - 1])]
    assert sum(map(sum, masks)) == len(ids) == book.n_train_tokens + sum(map(sum, book.heldout_masks))
    assert all(len(c["token_sha256"]) == 64 for c in chunks["train"])


def test_load_memoirs_without_heldout_trains_on_every_chunk(tmp_path):
    _bundle(tmp_path, ["a--one", "b--two"])
    split, _ = load_memoirs(tmp_path)
    full, _ = load_memoirs(tmp_path, heldout=False)
    for name in split:
        a, b = split[name], full[name]
        assert b.heldout == [] and b.train == a.train + a.heldout
        assert b.train_masks == a.train_masks + a.heldout_masks


def test_load_memoirs_rejects_changed_files(tmp_path):
    _bundle(tmp_path, ["a--one"])
    draft = tmp_path / "a--one" / "draft.txt"
    draft.write_text(draft.read_text() + "more\n")
    with pytest.raises(ValueError, match="draft.txt does not match"):
        load_memoirs(tmp_path)


def test_chunk_nll_scores_only_masked_tokens(llama):
    seqs = [[5, 6, 7, 8, 9, 10], [11, 12, 13, 14]]
    masks = [[0, 0, 1, 1, 1, 1], [1, 1, 1, 1]]
    out = chunk_nll(llama, seqs, batch_size=2, pad_id=257, masks=masks)
    assert out.ntok.tolist() == [4, 3]  # the first token of a sequence has no prediction
    with torch.no_grad():
        for seq, mask, nll in zip(seqs, masks, out.nll):
            ids = torch.tensor([seq])
            tok = F.cross_entropy(llama(ids).logits[0, :-1], ids[0, 1:], reduction="none")
            assert nll == pytest.approx(float((tok * torch.tensor(mask[1:])).sum()), rel=1e-5)
    batch = next(make_batches(seqs, 2, 257, masks))
    assert batch["stat_mask"][1].tolist() == [1, 1, 1, 1, 0, 0]


def test_run_on_memoir_bundle(llama, tokenizer, tmp_path):
    from twin.experiment import Config, run_weight

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _bundle(tmp_path / "memoirs", ["a--one", "b--two", "c--three"], checkpoint=str(model_dir), revision="local")
    cfg = Config(model=str(model_dir), data_dir=str(tmp_path / "memoirs"), target="b--two", heldout=True, batch_size=2,
                 weight=WeightConfig(rho=[0.1]), run_root=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    run_dir = run_weight(cfg, llama, tokenizer)
    results = json.loads((run_dir / "results.json").read_text())
    books, _ = load_memoirs(tmp_path / "memoirs")
    per_author = results[0]["per_author"]
    assert per_author["b--two"]["n_chunks"] == len(books["b--two"].heldout)
    assert json.loads((run_dir / "data.json").read_text())["books"][1]["id"] == "b--two"

    with pytest.raises(ValueError, match="tokenized for"):
        run_weight(Config(**{**cfg.__dict__, "model": str(tmp_path)}), llama, tokenizer)
    with pytest.raises(ValueError, match="tokenized for"):
        run_weight(Config(**{**cfg.__dict__, "revision": "other"}), llama, tokenizer)


def test_run_targets_matches_single_runs_and_scores_baseline_once(llama, tokenizer, tmp_path, monkeypatch):
    import twin.experiment as ex

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _bundle(tmp_path / "memoirs", ["a--one", "b--two", "c--three"], checkpoint=str(model_dir), revision="local")
    cfg = ex.Config(model=str(model_dir), data_dir=str(tmp_path / "memoirs"), heldout=True, batch_size=2,
                    weight=WeightConfig(rho=[0.1], alpha=[0.05, 0.1], beta=[0.1], gen_prompts=["alpha beta"],
                                        gen_max_new_tokens=3),
                    run_root=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    tags = []
    evaluate_authors = ex.evaluate_authors
    monkeypatch.setattr(ex, "evaluate_authors", lambda *a, tag="", **k: tags.append(tag) or evaluate_authors(*a, tag=tag, **k))
    many = ex.run_weight_targets(cfg, llama, tokenizer, ["a--one", "c--three"])
    assert tags.count(":base") == 1 and tags.count(":recheck") == 1
    assert all(tags.count(f":rho0.1_a{a:g}_b0.1") == 3 for a in (0.05, 0.1))  # 2 targets' edits + 1 random
    for i, (run_dir, target) in enumerate(zip(many, ["a--one", "c--three"])):
        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
        kinds = {e["event"]: e for e in events}
        assert kinds["baseline"]["reused"] == (i > 0)
        assert [e["tag"] for e in events if e["event"] == "reused"] == ([] if i == 0 else ["rho0.1_a0.05_b0.1",
                                                                                         "rho0.1_a0.1_b0.1"])
        assert kinds["weights_check"]["n_layers_changed"] == 0
        assert ("revert_check" in kinds) == (i == 1)  # re-evaluated after the last target only
        if i == 0:
            check = kinds["contrast_check"]
            assert check["counts_equal"] and check["max_rel_diff_mean"] < 1e-10
        single = ex.run_weight(ex.Config(**{**cfg.__dict__, "target": target}), llama, tokenizer)
        assert (json.loads((run_dir / "results.json").read_text())
                == json.loads((single / "results.json").read_text()))
        assert (json.loads((run_dir / "generations.json").read_text())
                == json.loads((single / "generations.json").read_text()))


def test_weights_checksum_detects_an_unreverted_edit(llama):
    from twin.models import get_linear_layers, weights_checksum

    layers = get_linear_layers(llama)
    before = weights_checksum(layers)
    name = next(iter(layers))
    w = layers[name].weight.data.view(-1)
    old = w[7].clone()
    w[7] = torch.nextafter(old, torch.tensor(float("inf")))
    after = weights_checksum(layers)
    assert [n for n in layers if after[n] != before[n]] == [name]
    w[7] = old
    assert weights_checksum(layers) == before


def test_answer_weight_targets_answers_base_and_random_once_and_per_edit(llama, tokenizer, tmp_path):
    import twin.experiment as ex
    from twin.evaluate import chat_answers

    class ChatTokenizer(type(tokenizer)):
        def apply_chat_template(self, messages, add_generation_prompt, enable_thinking, return_dict):
            return self(f"<u>{messages[0]['content']}<a>")["input_ids"]

    chat = ChatTokenizer()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _bundle(tmp_path / "memoirs", ["a--one", "b--two", "c--three"], checkpoint=str(model_dir), revision="local")
    questions = ["Who?", "Why did you leave home?"]
    cfg = ex.Config(model=str(model_dir), data_dir=str(tmp_path / "memoirs"), batch_size=2,
                    weight=WeightConfig(rho=[0.1], alpha=[0.1], beta=[0.1]),
                    answer=AnswerConfig(max_new_tokens=4, n_samples=2, do_sample=True, capture_layers=None),
                    run_root=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    run_dirs = ex.answer_weight_targets(cfg, llama, chat, ["a--one", "c--three"], questions)
    for i, run_dir in enumerate(run_dirs):
        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
        answered = [e["condition"] for e in events if e["event"] == "answered"]
        reused = [e["condition"] for e in events if e["event"] == "reused"]
        assert answered == (["base", "rho0.1_a0.1_b0.1_contrastive", "rho0.1_a0.1_b0.1_random"] if i == 0
                            else ["rho0.1_a0.1_b0.1_contrastive"])
        assert reused == ([] if i == 0 else ["rho0.1_a0.1_b0.1_random"])
        assert next(e for e in events if e["event"] == "weights_check")["n_layers_changed"] == 0
        saved = json.loads((run_dir / "answers.json").read_text())
        assert saved["questions"] == questions and len(saved["answers"]) == 3
        assert all(len(a) == 2 and len(a[0]) == 2 for a in saved["answers"].values())
    batched, _ = chat_answers(llama, chat, questions, max_new_tokens=4)  # left padding changes nothing
    assert batched == [chat_answers(llama, chat, [q], max_new_tokens=4)[0][0] for q in questions]


def test_answer_methods_share_one_base_answer_and_restore_the_model(llama, tokenizer, tmp_path):
    import copy

    import twin.experiment as ex
    from twin.config import ActivationConfig, LoraConfig
    from twin.lora import train_adapter
    from twin.models import get_linear_layers, weights_checksum

    class ChatTokenizer(type(tokenizer)):
        def apply_chat_template(self, messages, add_generation_prompt, enable_thinking, return_dict):
            return self(f"<u>{messages[0]['content']}<a>")["input_ids"]

    chat = ChatTokenizer()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    books = ["a--one", "b--two", "c--three"]
    _bundle(tmp_path / "memoirs", books, checkpoint=str(model_dir), revision="local")
    adapters = tmp_path / "lora" / "adapters"
    for t in books[::2]:
        student = copy.deepcopy(llama)
        student.name_or_path = str(model_dir)
        train_adapter(student, [[1, 2, 3, 4]] * 2, None, adapters / t / "adapter", "local", lr=0.02)
    (tmp_path / "lora" / "plan.json").write_text(json.dumps(
        {"heldout": False, "summary_sha256": ex._summary_sha256(str(tmp_path / "memoirs"))}))
    cfg = ex.Config(model=str(model_dir), revision="local", data_dir=str(tmp_path / "memoirs"), batch_size=2,
                    weight=WeightConfig(rho=[0.1], alpha=[0.1], beta=[0.1]),
                    activation=ActivationConfig(layers=[1], strengths=[2.0]),
                    lora=LoraConfig(run_dir=str(tmp_path / "lora")), answer=AnswerConfig(max_new_tokens=4, capture_layers=None),
                    run_root=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    questions = ["Who?", "Why did you leave home?"]
    before = weights_checksum(get_linear_layers(llama))
    base = ex.answer_questions(cfg, llama, chat, questions)
    for method, n_answers in [(ex.answer_activation_targets, 3), (ex.answer_lora_targets, 2)]:
        for i, run_dir in enumerate(method(cfg, llama, chat, books[::2], questions, base)):
            events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
            answered = [e["condition"] for e in events if e["event"] == "answered"]
            assert ("base" in answered) == (i == 0)
            saved = json.loads((run_dir / "answers.json").read_text())
            assert saved["answers"]["base"] == base.answers and len(saved["answers"]) == n_answers
    assert type(llama).__name__ == "LlamaForCausalLM" and weights_checksum(get_linear_layers(llama)) == before
    assert ex.answer_questions(cfg, llama, chat, questions).answers == base.answers


def test_qa_answers_stop_before_the_next_question_or_at_the_end_of_turn(tokenizer):
    from types import SimpleNamespace

    from twin.evaluate import END_OF_TURN, QA_STOP, StopAtText, chat_answers, chat_prompt_ids, eos_ids

    class Vocab(type(tokenizer)):
        def get_vocab(self):
            return {END_OF_TURN: 259}

    tok = Vocab()
    questions = ["Who?", "Why did you leave home?"]
    ids = chat_prompt_ids(tok, questions, "qa")
    assert [tok.decode(t) for t in ids] == ["Q: Who?\nA:", "Q: Why did you leave home?\nA:"]

    class Model(torch.nn.Module):
        generation_config = SimpleNamespace(eos_token_id=258)

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def generate(self, input_ids, eos_token_id, stopping_criteria, **kwargs):
            self.kwargs = dict(eos=eos_token_id, criteria=stopping_criteria, **kwargs)
            new = [tok(" Home." + QA_STOP + " Next", False)["input_ids"], tok(" On and on", False)["input_ids"]]
            width = max(map(len, new))
            return torch.cat([input_ids, torch.tensor([t + [257] * (width - len(t)) for t in new])], 1)

    model = Model()
    answers, n_truncated = chat_answers(model, tok, questions, prompt="qa", repetition_penalty=1.1)
    assert answers == [["Home."], ["On and on"]] and n_truncated == 1 and model.kwargs["repetition_penalty"] == 1.1
    assert model.kwargs["eos"] == [258, 259] == eos_ids(model, tok)
    stop = StopAtText(tok, QA_STOP, width=3)
    rows = torch.tensor([tok("x\nQ:", False)["input_ids"] + tok("a\nQ:", False)["input_ids"],
                         tok("x\nQ:", False)["input_ids"] + tok("abcd", False)["input_ids"]])
    assert stop(rows, None).tolist() == [True, False]  # the prompt's own "\nQ:" does not count
