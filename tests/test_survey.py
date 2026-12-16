import pytest
import torch

from twin.config import WeightConfig
from twin.data import make_batches
from twin.evaluate import evaluate_items
from twin.importance import collect_activation_stats
from twin.survey import Item, build_person_data, is_heldout, parse_survey, question_prompts

SURVEY = """Intro to the section.
[Descriptive Information]

How old are you?
Question Type: Single Choice
Options:
  1 - 18-29
  2 - 30-49
  3 - 50-64
Answer: 2 - 30-49

I see myself as someone who...
Question Type: Matrix
Options:
  1 = Disagree
  2 = Neutral
  3 = Agree
1. Is talkative
Answer: 3 - Agree
2. Is reserved
Answer: [No Answer Provided]
3. Is curious
Answer: 1 - Disagree

Question Type: Multiple Choice
Options:
  1 - Red
  2 - Blue
  3 - Green
Answer: 1 - Red
Answer: 3 - Green

What is the third daughter's name?
Question Type: Text Entry
Answer: Emily

Write words.
Question Type: Text Entry (Form)
word 1: bear
word 2:
"""


def test_parse_survey_letters_items_and_rendering():
    blocks, n_bad = parse_survey(SURVEY)
    assert n_bad == 0 and len(blocks) == 6
    items = [it for b in blocks for it in b.items]
    assert [it.answer for it in items] == [" B", " C", " A", " Emily"]
    choice, talkative, curious, text = items
    assert choice.options == (" A", " B", " C") and "  B - 30-49" in choice.prompt
    assert choice.prompt.endswith("Answer:") and "50-64\nAnswer:" in choice.prompt
    assert talkative.prompt.endswith("1. Is talkative\nAnswer:") and talkative.options == (" A", " B", " C")
    assert "Is talkative" not in curious.prompt
    assert text.options == ()
    assert not blocks[0].examples  # instructions are dropped
    multi = blocks[3].examples
    assert [ex.answer for ex in multi] == [" A", " C"] and not blocks[3].items  # one sequence per option
    assert multi[0].prompt == multi[1].prompt and multi[0].prompt.endswith("  C - Green\nAnswer:")
    form = blocks[5].examples
    assert [(ex.prompt, ex.answer) for ex in form] == [("Write words.\nQuestion Type: Text Entry (Form)\nword 1:", " bear")]
    assert not blocks[5].items  # forms: stats only


def test_parse_survey_drops_unparseable_block():
    blocks, n_bad = parse_survey("Q?\nQuestion Type: Single Choice\nAnswer: 1 - x")
    assert n_bad == 1 and not blocks[0].examples and not blocks[0].items


def answer_text(tokenizer, data):
    return [tokenizer.decode([t for t, m in zip(c, mk) if m]) for c, mk in zip(data.train, data.train_masks)]


def test_build_person_data_one_sequence_per_answer(tokenizer):
    data, items = build_person_data(tokenizer, SURVEY, "p", heldout_frac=0.0)
    assert items == []
    assert answer_text(tokenizer, data) == [" B", " C", " A", " A", " C", " Emily", " bear"]
    bos = [tokenizer.bos_token_id]
    examples = [ex for b in parse_survey(SURVEY)[0] for ex in b.examples]
    for seq, mask, ex in zip(data.train, data.train_masks, examples):
        p = tokenizer(ex.prompt, add_special_tokens=False)["input_ids"]
        a = tokenizer(ex.answer, add_special_tokens=False)["input_ids"]
        assert seq == bos + p + a and mask == [0] * (1 + len(p)) + [1] * len(a)  # as encoded in evaluation
    texts = [tokenizer.decode(seq) for seq in data.train]
    assert not any("Intro to the section" in t or "[No Answer Provided]" in t for t in texts)
    assert "Is talkative" not in texts[2] and "Is curious" in texts[2]  # matrix: one row per sequence


def test_heldout_items_are_removed_from_training_and_shared_across_people(tokenizer):
    other = SURVEY.replace("Answer: 2 - 30-49", "Answer: 1 - 18-29").replace("Emily", "Ann")
    seed = next(s for s in range(1000)
                if [is_heldout(it, 0.5, s) for b in parse_survey(SURVEY)[0] for it in b.items]
                == [False, True, False, True])
    data, items = build_person_data(tokenizer, SURVEY, "p", 0.5, seed)
    data2, items2 = build_person_data(tokenizer, other, "q", 0.5, seed)
    assert [it.answer for it in items] == [" C", " Emily"] and [it.answer for it in items2] == [" C", " Ann"]
    assert [it.prompt for it in items] == [it.prompt for it in items2]
    text = "".join(tokenizer.decode(seq) for seq in data.train)
    assert "Is talkative" not in text and "third daughter" not in text and "Is curious" in text
    assert answer_text(tokenizer, data) == [" B", " A", " A", " C", " bear"]
    all_prompts = [it.prompt for b in parse_survey(SURVEY)[0] for it in b.items]
    assert question_prompts(SURVEY, 0.5, seed) == [p for p in all_prompts if p not in {it.prompt for it in items}]


def test_build_person_data_choice_questions_only(tokenizer):
    data, items = build_person_data(tokenizer, SURVEY, "p", 0.0, questions="choice")
    assert answer_text(tokenizer, data) == [" B", " C", " A", " A", " C"]
    held, held_items = build_person_data(tokenizer, SURVEY, "p", 1.0, questions="choice")
    assert [it.answer for it in held_items] == [" B", " C", " A"]  # no text entry
    assert answer_text(tokenizer, held) == [" A", " C"]  # multiple choice is never held out
    assert question_prompts(SURVEY, 0.0, questions="choice") == [it.prompt for it in held_items]
    with pytest.raises(ValueError):
        build_person_data(tokenizer, SURVEY, "p", questions="text")


def test_fingerprint_depends_on_masks(tokenizer):
    data, _ = build_person_data(tokenizer, SURVEY, "p", 0.0)
    fp = data.fingerprint()
    data.train_masks[0][0] ^= 1
    assert data.fingerprint() != fp


def test_stat_mask_restricts_activation_stats(toy):
    chunks, answer_masks = [[1, 2, 3], [4, 5]], [[0, 1, 0], [1, 1]]
    stats = collect_activation_stats(toy, {"proj": toy.proj}, make_batches(chunks, 2, 0, answer_masks))
    x = toy.emb.weight[torch.tensor([2, 4, 5])].double()
    assert stats.count["proj"] == 3 == stats.n_tokens
    torch.testing.assert_close(stats.rms("proj"), x.square().mean(0).sqrt(), rtol=1e-5, atol=1e-7)


def test_evaluate_items_nll_and_accuracy(llama, tokenizer):
    q = "Q?\nOptions:\n  A - x\n  B - y\nAnswer:"
    items = {"p": [Item(q, " A", (" A", " B")), Item("Name?\nAnswer:", " Emily")],
             "q": [Item(q, " B", (" A", " B")), Item("Name?\nAnswer:", " Ann")]}
    nll, acc = evaluate_items(llama, tokenizer, items, batch_size=2, pad_id=tokenizer.pad_token_id)

    @torch.no_grad()
    def logp(prompt, answer):
        ids = tokenizer(prompt + answer)["input_ids"]
        n = len(tokenizer(answer, add_special_tokens=False)["input_ids"])
        lp = llama(torch.tensor([ids])).logits[0].log_softmax(-1)
        return sum(float(lp[i - 1, ids[i]]) for i in range(len(ids) - n, len(ids)))

    for name in items:
        expected = [-logp(it.prompt, it.answer) for it in items[name]]
        assert nll[name].nll.tolist() == pytest.approx(expected, abs=1e-4)
    best = max((" A", " B"), key=lambda o: logp(q, o))
    assert acc == {"p": float(best == " A"), "q": float(best == " B")}


def _people(n: int) -> dict:
    """n people with the same questions and different answers."""
    corpus = {}
    for i in range(n):
        text = (SURVEY.replace("Answer: 2 - 30-49", f"Answer: {1 + i % 3} - x")
                .replace("Answer: Emily", f"Answer: {'Emily Ann Joan Ruth'.split()[i % 4]}")
                .replace("1. Is talkative\nAnswer: 3 - Agree", f"1. Is talkative\nAnswer: {1 + (i + 1) % 3} - x")
                .replace("3. Is curious\nAnswer: 1 - Disagree", f"3. Is curious\nAnswer: {1 + (i * 2) % 3} - x"))
        corpus[f"p{i}"] = [("wave1_3.txt", text)]
    return corpus


def test_run_survey_targets_matches_single_target_runs(llama, tokenizer, tmp_path):
    import json

    from twin.experiment import SurveyConfig, run_survey, run_survey_targets

    corpus = _people(5)
    cfg = SurveyConfig(model=str(tmp_path), data_dir="unused", stats_frac=1.0, panel_size=4,
                       heldout_frac=0.5, batch_size=2, weight=WeightConfig(rho=[0.1]),
                       run_root=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    many = run_survey_targets(cfg, llama, tokenizer, ["p1", "p3"], corpus)
    assert len(many) == 2
    for run_dir, target in zip(many, ["p1", "p3"]):
        single = run_survey(SurveyConfig(**{**cfg.__dict__, "target": target}), llama, tokenizer, corpus)
        a, b = (json.loads((d / "results.json").read_text()) for d in (run_dir, single))
        assert a == b
        assert json.loads((run_dir / "config.json").read_text())["config"]["target"] == target


@pytest.mark.parametrize("stats_frac,targets", [(1.0, ["p1", "p3"]), (0.6, None)])
def test_run_survey_targets_leave_one_out_contrast(llama, tokenizer, tmp_path, stats_frac, targets):
    """The pooled leave-one-out contrast (logged once as contrast_check) matches combining the others directly,
    also for a target outside the stats set (nothing left out)."""
    import json

    from twin.experiment import SurveyConfig, run_survey_targets, select_people

    corpus = _people(5)
    cfg = SurveyConfig(model=str(tmp_path), data_dir="unused", stats_frac=stats_frac, panel_size=2,
                       heldout_frac=0.5, batch_size=2, weight=WeightConfig(rho=[0.1]),
                       run_root=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    stats_set, _ = select_people(list(corpus), cfg.stats_frac, cfg.panel_size, cfg.seed)
    if targets is None:  # one inside, one outside the stats set
        targets = [stats_set[0], next(p for p in sorted(corpus) if p not in stats_set)]
    run_dirs = run_survey_targets(cfg, llama, tokenizer, targets, corpus)
    events = [[json.loads(line) for line in (d / "events.jsonl").read_text().splitlines()] for d in run_dirs]
    checks = [e for e in events[0] if e["event"] == "contrast_check"]
    assert len(checks) == 1 and checks[0]["counts_equal"]
    assert checks[0]["max_rel_diff_mean"] < 1e-10 and checks[0]["max_rel_diff_mean_sq"] < 1e-10
    assert not any(e["event"] == "contrast_check" for e in events[1])
    for evs, d in zip(events, run_dirs):
        contrast = next(e for e in evs if e["event"] == "contrast")
        others = json.loads((d / "people.json").read_text())["contrast"]
        assert contrast["neg_tokens"] > 0 and len(others) == len(set(stats_set) - {d.name.split("_")[-1]})


def test_run_survey_targets_collects_ref_stats_once(llama, tokenizer, tmp_path):
    import json

    from twin.experiment import SurveyConfig, run_survey_targets

    corpus = _people(5)
    cfg = SurveyConfig(model=str(tmp_path), data_dir="unused", stats_frac=1.0, panel_size=4,
                       heldout_frac=0.5, batch_size=2, weight=WeightConfig(rho=[0.1]),
                       run_root=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    run_dirs = run_survey_targets(cfg, llama, tokenizer, ["p1", "p3"], corpus)
    refs = [[json.loads(line) for line in (d / "events.jsonl").read_text().splitlines()
             if json.loads(line)["event"] == "ref_stats"] for d in run_dirs]
    assert len(refs[0]) == 1 and refs[1] == []
    assert refs[0][0]["n_prompts"] == refs[0][0]["n_tokens"] > 0  # one (last) token per prompt
    diags = [json.loads(line) for line in (run_dirs[1] / "layers" / "masks_rho0.1.jsonl").read_text().splitlines()]
    assert all("ref_mean_absmean" in d for d in diags)


def _survey_people(root, n=6):
    for i in range(n):
        (root / str(i)).mkdir(parents=True)
        (root / str(i) / "wave1_3.txt").write_text(SURVEY.replace("Answer: 2 - 30-49", f"Answer: {1 + i % 3} - x"))


def test_survey_bundle_stats_set_targets_and_answer_sequences(tokenizer, tmp_path):
    from twin.data import bundle_targets, load_data
    from twin.survey import select_people
    from twin.survey_prep import prepare_survey

    _survey_people(tmp_path / "people")
    summary = prepare_survey(tmp_path / "b", tmp_path / "people", tokenizer, checkpoint="tiny", revision="local",
                             tokenizer_sha256="x", stats_frac=0.5, panel_size=2)
    people, loaded = load_data(tmp_path / "b")
    stats_set, panel = select_people([str(i) for i in range(6)], 0.5, 2, 0)
    assert sorted(people) == stats_set and bundle_targets(people, loaded) == panel == summary["targets"]
    data, _ = build_person_data(tokenizer, SURVEY, "p", 0.0, questions="choice")
    p = people[stats_set[0]]
    assert len(p.train) == len(data.train) and p.heldout == [] and answer_text(tokenizer, p)[1:] == [" C", " A", " A", " C"]
    with pytest.raises(ValueError):
        load_data(tmp_path / "b", heldout=True)
    (tmp_path / "b" / stats_set[0] / "wave1_3.txt").write_text(SURVEY)
    with pytest.raises(ValueError):
        load_data(tmp_path / "b")


def test_answer_methods_on_a_survey_bundle(llama, tokenizer, tmp_path):
    import json

    import twin.experiment as ex
    from dataclasses import replace

    from twin.config import ActivationConfig, AnswerConfig, GaasConfig
    from twin.survey_prep import prepare_survey

    class ChatTokenizer(type(tokenizer)):
        def apply_chat_template(self, messages, add_generation_prompt, enable_thinking, return_dict):
            return self(f"<u>{messages[0]['content']}<a>")["input_ids"]

    _survey_people(tmp_path / "people")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    summary = prepare_survey(tmp_path / "b", tmp_path / "people", tokenizer, checkpoint=str(model_dir),
                             revision="local", tokenizer_sha256="x", stats_frac=0.5, panel_size=2)
    cfg = ex.Config(model=str(model_dir), data_dir=str(tmp_path / "b"), batch_size=2,
                    weight=WeightConfig(rho=[0.1], alpha=[0.1], beta=[0.1]),
                    activation=ActivationConfig(layers=[1], strengths=[2.0]),
                    answer=AnswerConfig(max_new_tokens=4, capture_layers=None),
                    run_root=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    questions = ["Who?"]
    for method in (ex.answer_weight_targets, ex.answer_activation_targets):
        run_dirs = method(cfg, llama, ChatTokenizer(), summary["targets"], questions)
        assert len(run_dirs) == 2 and all((d / "answers.json").exists() for d in run_dirs)
    vecs = __import__("torch").load(tmp_path / "runs" / "activation" / "vectors.pt", weights_only=True)
    assert sorted(vecs[1]) == sorted(p["id"] for p in summary["people"])  # every person's vector, not only the targets'
    assert len(list((tmp_path / "runs" / "stats").glob("*.pt"))) == 3
    assert json.loads((run_dirs[0] / "data.json").read_text())["targets"] == summary["targets"]
    # GAAS: the targets alone are the contrast set (gradients for them only; their stats from the cache)
    run_dirs = ex.answer_gaas_targets(replace(cfg, gaas=GaasConfig(k=[1], subspace="chunks")), llama, ChatTokenizer(),
                                      summary["targets"], questions)
    assert len(run_dirs) == 2
    events = [json.loads(line) for line in next((tmp_path / "runs").glob("*_gaas")).joinpath(
        "events.jsonl").read_text().splitlines()]
    assert sorted(e["corpus"] for e in events if e["event"] == "grads_collected") == sorted(summary["targets"])
    assert not any(e["event"] == "stats_collected" for e in events)
    vecs = __import__("torch").load(tmp_path / "runs" / "gaas" / "vectors_k1.pt", weights_only=True)
    assert sorted(vecs[1]) == sorted(summary["targets"])
