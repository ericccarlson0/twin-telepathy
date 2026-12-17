import json
from types import SimpleNamespace

from judge import run
from judge.analyze import analyze
from judge.data import discovery_batches, load_responses

QUESTIONS = ["What is a good life?", "What do you fear?"]


def write_run(root, method, condition, books, base_prefix="base"):
    for book in books:
        path = root / f"20261216-000000_{method}_answers_{book}" / "answers.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(questions=QUESTIONS, answers={
            "base": [[f"{base_prefix} {q}"] for q in QUESTIONS],
            condition: [[f"{method} {book} {q}"] for q in QUESTIONS]})))


def make_config(tmp_path):
    write_run(tmp_path / "a", "lora", "lora", ["b1", "b2"])
    write_run(tmp_path / "a", "activation", "L16", ["b1", "b2"])
    write_run(tmp_path / "g", "gaas_k16", "L16", ["b1", "b2"], base_prefix="other base")
    sources = dict(lora=dict(glob=f"{tmp_path}/a/*_lora_answers_*/answers.json", condition="lora"),
                   activation=dict(glob=f"{tmp_path}/a/*_activation_answers_*/answers.json", condition="L16"),
                   gaas=dict(glob=f"{tmp_path}/g/*_gaas_k16_answers_*/answers.json", condition="L16"))
    return dict(sources=sources, discovery=dict(questions=0, books=2, batch_size=4, seed=1),
                consolidation=dict(max_factors=3), scoring=dict(books=0, seed=1),
                judge=dict(model="m", effort="low", workers=2))


def test_responses_and_batches(tmp_path):
    config = make_config(tmp_path)
    responses = load_responses(config["sources"])
    # 2 questions x (3 methods x 2 books + 2 distinct baselines: the gaas run has its own)
    assert len(responses) == 2 * (6 + 2)
    for r in responses.values():
        if r["method"] != "base":
            base = responses[r["baseline"]]
            assert base["question"] == r["question"]
            assert base["answer"].startswith("other base" if r["method"] == "gaas" else "base")
    only = load_responses(config["sources"], only=QUESTIONS[:1])
    assert {r["question"] for r in only.values()} == {QUESTIONS[0]} and len(only) == 6 + 2
    batches = discovery_batches(responses, config["discovery"])
    assert len(batches) == 2 * 2  # 6 answers per question in batches of 4
    for batch in batches:
        assert {responses[i]["question"] for i in batch["response_ids"]} == {batch["question"]}
        assert sum(responses[i]["method"] == "base" for i in batch["response_ids"]) == 2


class FakeJudge:
    """Stands in for the Anthropic client: answers by schema; scores gaas answers higher."""

    def __init__(self):
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, messages, output_config, **_):
        properties = output_config["format"]["schema"]["properties"]
        prompt = messages[0]["content"]
        if "strongest" in json.dumps(properties):
            result = dict(factors=[dict(name="vivid", description="Uses imagery.", strongest=[])])
        elif "factors" in properties:
            result = dict(factors=[dict(id="vivid", description="Uses imagery.")])
        else:
            result = {f: 3 if "gaas_k16" in prompt else 1 for f in properties}
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(result))])


def test_stages_end_to_end(tmp_path, capsys):
    config = make_config(tmp_path)
    responses = load_responses(config["sources"])
    out = tmp_path / "judge"
    out.mkdir()
    (out / "lookup.json").write_text(json.dumps(
        {rid: {k: v for k, v in r.items() if k != "answer"} for rid, r in responses.items()}))
    client = FakeJudge()
    run.call_api(client, config["judge"], *run.discover_jobs(config, responses, out))
    run.call_api(client, config["judge"], *run.consolidate_jobs(config, out))
    run.save_factors(out)
    run.call_api(client, config["judge"], *run.score_jobs(config, responses, out))
    run.call_api(client, config["judge"], *run.score_jobs(config, responses, out))  # resumes: nothing left to score
    assert len((out / "scores.jsonl").read_text().splitlines()) == len(responses)
    analyze(out)
    profiles = (out / "profiles.csv").read_text().splitlines()
    assert len(profiles) == 1 + 3 * 2  # header + methods x books, one factor
    gaas = [line for line in profiles if line.startswith("gaas,")]
    assert all(line.endswith(",3,2") for line in gaas)  # mean score 3, two above the baseline's 1


def test_agent_files(tmp_path):
    config = make_config(tmp_path)
    responses = load_responses(config["sources"])
    out, folder = tmp_path / "judge", tmp_path / "judge" / "agents" / "discover"
    out.mkdir()
    run.use_agents(*run.discover_jobs(config, responses, out), folder, per_file=3, seed=0)
    files = sorted((folder / "jobs").glob("*.md"))
    assert len(files) == 2  # 4 batches, 3 per file
    keys = [line.split()[-1] for line in files[0].read_text().splitlines() if line.startswith("## Item ")]
    assert len(keys) == 3
    result = dict(factors=[dict(name="vivid", description="Uses imagery.", strongest=[])])
    lines = [json.dumps(dict(key=k, result=result)) for k in keys] + ["not json", json.dumps(dict(key="b999", result=1))]
    (folder / "results" / "000.jsonl").write_text("\n".join(lines) + "\n")
    run.use_agents(*run.discover_jobs(config, responses, out), folder, per_file=3, seed=0)
    assert len((out / "discovery.jsonl").read_text().splitlines()) == 3
    assert [p.name for p in (folder / "jobs").glob("*.md")] == ["001.md"]  # numbered after the results
    assert "## Item" in (folder / "jobs" / "001.md").read_text()


def test_added_factors_are_scored_separately(tmp_path, capsys):
    config = make_config(tmp_path)
    responses = load_responses(config["sources"])
    out = tmp_path / "judge"
    out.mkdir()
    (out / "lookup.json").write_text(json.dumps(
        {rid: {k: v for k, v in r.items() if k != "answer"} for rid, r in responses.items()}))
    (out / "factors.json").write_text(json.dumps([dict(id="vivid", description="Uses imagery.")]))
    client = FakeJudge()
    run.call_api(client, config["judge"], *run.score_jobs(config, responses, out))
    factors = json.loads((out / "factors.json").read_text()) + [dict(id="terse", description="Is short.")]
    (out / "factors.json").write_text(json.dumps(factors))
    jobs, _ = run.score_jobs(config, responses, out)
    assert len(jobs) == len(responses) and all(k.endswith("+1") for k in jobs)
    assert all(set(schema["required"]) == {"terse"} for _, schema, _ in jobs.values())
    run.call_api(client, config["judge"], *run.score_jobs(config, responses, out))
    assert not run.score_jobs(config, responses, out)[0]
    analyze(out)
    assert len((out / "profiles.csv").read_text().splitlines()) == 1 + 3 * 2 * 2  # methods x books x factors
