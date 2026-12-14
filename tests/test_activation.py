import pytest
import torch

from conftest import random_chunks
from test_memoirs import _bundle
from twin.activation import normalize_vectors, random_like, residual_modules, steer, steering_vectors
from twin.data import load_memoirs, make_batches
from twin.evaluate import compare
from twin.experiment import Config, evaluate_heldout, stat_modules
from twin.importance import ActivationStats, collect_activation_stats
from twin.models import get_linear_layers


def test_residual_stats_are_decoder_layer_outputs(llama):
    chunks = random_chunks(5, seed=1)
    stats = collect_activation_stats(llama, residual_modules(llama), make_batches(chunks, 2, 257))
    n = len(llama.model.layers)
    assert set(stats.layer_names) == {f"resid.{i}" for i in range(n)}
    with torch.no_grad():
        hs = [llama(input_ids=torch.tensor([c]), output_hidden_states=True).hidden_states for c in chunks]
    for i in range(n - 1):  # HF's last hidden state is after the final norm; ours is before it
        expected = torch.cat([h[i + 1][0] for h in hs]).double().mean(0)
        torch.testing.assert_close(stats.mean(f"resid.{i}"), expected, rtol=1e-4, atol=1e-5)


def test_steering_vectors_subtract_mean_of_others():
    means = {"a": torch.tensor([3.0, 0.0]), "b": torch.tensor([1.0, 2.0]), "c": torch.tensor([-1.0, 4.0])}
    stats = {k: ActivationStats(sum={"resid.0": 2 * v.double()}, count={"resid.0": 2}) for k, v in means.items()}
    vecs = steering_vectors(stats, 0, normalize=False)
    torch.testing.assert_close(vecs["a"], torch.tensor([3.0, -3.0]))
    torch.testing.assert_close(vecs["c"], torch.tensor([-3.0, 3.0]))


def test_steer_adds_vector_and_is_removed(llama):
    # read layer 1's input directly: transformers' output_hidden_states records layer outputs before our hook runs
    ids = torch.tensor([random_chunks(1, seed=2)[0]])
    vec = torch.randn(llama.config.hidden_size)
    seen = []
    llama.model.layers[1].input_layernorm.register_forward_pre_hook(lambda m, args: seen.append(args[0].clone()))
    with torch.no_grad():
        before = llama(input_ids=ids).logits
        with steer(llama, 0, vec, 2.0):
            steered = llama(input_ids=ids).logits
        after = llama(input_ids=ids).logits
    torch.testing.assert_close(seen[1], seen[0] + 2.0 * vec)
    assert not torch.allclose(steered, before)
    assert torch.equal(seen[2], seen[0]) and torch.equal(after, before)


def test_one_pass_matches_separate_linear_and_residual_passes(llama):
    chunks = random_chunks(5, seed=3)
    both = collect_activation_stats(llama, stat_modules(llama, Config()), make_batches(chunks, 2, 257))
    for modules in (get_linear_layers(llama), residual_modules(llama)):
        alone = collect_activation_stats(llama, modules, make_batches(chunks, 2, 257))
        for name in modules:
            torch.testing.assert_close(both.sum[name], alone.sum[name])
            torch.testing.assert_close(both.sum_sq[name], alone.sum_sq[name])
            assert both.count[name] == alone.count[name]


def test_normalized_vectors_share_the_mean_norm():
    vecs = {"a": torch.tensor([3.0, 4.0]), "b": torch.tensor([0.0, 1.0])}
    out = normalize_vectors(vecs)
    assert [v.norm().item() for v in out.values()] == pytest.approx([3.0, 3.0])
    torch.testing.assert_close(out["b"], torch.tensor([0.0, 3.0]))


def test_random_control_has_the_norm_and_is_seeded_per_layer():
    vec = torch.tensor([3.0, 4.0, 0.0])
    r = random_like(vec, 0, 16)
    assert r.norm().item() == pytest.approx(5.0)
    assert torch.equal(r, random_like(vec, 0, 16))
    assert not torch.equal(r, random_like(vec, 0, 24)) and not torch.equal(r, random_like(vec, 1, 16))


def test_heldout_nll_is_unchanged_by_a_zero_vector_and_changed_by_steering(llama, tmp_path):
    _bundle(tmp_path, ["a--one", "b--two"])
    books, _ = load_memoirs(tmp_path)
    base = evaluate_heldout(llama, books, 2, 257)
    with steer(llama, 0, torch.zeros(llama.config.hidden_size), 3.0):
        assert compare(base, evaluate_heldout(llama, books, 2, 257), "a--one")["target_delta"] == 0
    with steer(llama, 0, torch.randn(llama.config.hidden_size), 3.0):
        assert compare(base, evaluate_heldout(llama, books, 2, 257), "a--one")["target_delta"] != 0


def _chat_tokenizer(tokenizer):
    class ChatTokenizer(type(tokenizer)):
        def apply_chat_template(self, messages, add_generation_prompt, enable_thinking, return_dict):
            return self(f"<u>{messages[0]['content']}<a>")["input_ids"]
    return ChatTokenizer()


QUESTIONS = ["Who?", "Why did you leave home?"]


def test_capture_matches_each_prompt_alone_and_ignores_decoding_steps(llama, tokenizer):
    from twin.activation import capture_prompts
    from twin.evaluate import chat_answers, chat_prompt_ids

    chat = _chat_tokenizer(tokenizer)
    ids = chat_prompt_ids(chat, QUESTIONS)
    with capture_prompts(llama, ids) as acts:
        chat_answers(llama, chat, QUESTIONS, n=2, max_new_tokens=3, do_sample=True)  # left-padded, then decoding
    n = len(llama.model.layers)
    assert acts["layers"] == list(range(n)) and acts["last"].shape == (2, n, llama.config.hidden_size)
    for q, t in enumerate(ids):
        with torch.no_grad():
            hs = llama(input_ids=torch.tensor([t]), output_hidden_states=True).hidden_states
        for L in range(n - 1):  # HF's last hidden state is after the final norm
            torch.testing.assert_close(acts["last"][q, L], hs[L + 1][0, -1], rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(acts["mean"][q, L], hs[L + 1][0, 1:].mean(0), rtol=1e-4, atol=1e-5)


def test_captured_delta_at_the_steered_layer_is_the_vector(llama, tokenizer):
    from twin.activation import capture_prompts
    from twin.evaluate import chat_answers, chat_prompt_ids

    chat = _chat_tokenizer(tokenizer)
    ids = chat_prompt_ids(chat, QUESTIONS)
    vec = torch.randn(llama.config.hidden_size)
    with capture_prompts(llama, ids) as base:
        chat_answers(llama, chat, QUESTIONS, max_new_tokens=1)
    with steer(llama, 0, vec, 2.0), capture_prompts(llama, ids) as steered:
        chat_answers(llama, chat, QUESTIONS, max_new_tokens=1)
    for key in ("last", "mean"):
        delta = steered[key] - base[key]
        torch.testing.assert_close(delta[:, 0], (2.0 * vec).expand(2, -1), rtol=1e-4, atol=1e-5)
        assert not torch.allclose(delta[:, 1], (2.0 * vec).expand(2, -1))  # later layers: propagated, not constant


def test_activations_only_match_the_answer_run_and_shared_conditions_are_saved_once(llama, tokenizer, tmp_path):
    import json
    import os

    import twin.experiment as ex
    from test_memoirs import _bundle
    from twin.config import ActivationConfig, AnswerConfig

    chat = _chat_tokenizer(tokenizer)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _bundle(tmp_path / "memoirs", ["a--one", "b--two", "c--three"], checkpoint=str(model_dir), revision="local")
    runs = {}
    for generate in (True, False):
        cfg = ex.Config(model=str(model_dir), revision="local", data_dir=str(tmp_path / "memoirs"), batch_size=2,
                        activation=ActivationConfig(layers=[0], strengths=[2.0]),
                        answer=AnswerConfig(max_new_tokens=4, generate=generate, capture_layers=[0, 1]),
                        run_root=str(tmp_path / f"runs{generate}"), cache_dir=str(tmp_path / "cache"))
        runs[generate] = ex.answer_activation_targets(cfg, llama, chat, ["a--one", "c--three"], QUESTIONS)
    for generate, run_dirs in runs.items():
        assert all(("_answers_" in d.name) == generate and (d / "answers.json").exists() == generate for d in run_dirs)
        index = [json.loads((d / "activations.json").read_text()) for d in run_dirs]
        assert index[0]["layers"] == [0, 1] and set(index[0]["conditions"]) == {"base", "L0_s2_contrastive",
                                                                                "L0_s2_random"}
        for condition in ("base", "L0_s2_random"):  # saved in the first run dir only
            paths = {os.path.normpath(d / i["conditions"][condition]) for d, i in zip(run_dirs, index)}
            assert paths == {os.path.normpath(run_dirs[0] / "activations" / f"{condition}.pt")}
        assert index[1]["conditions"]["L0_s2_contrastive"] == "activations/L0_s2_contrastive.pt"

    def load(generate, k, condition):
        d = runs[generate][k]
        return torch.load(d / json.loads((d / "activations.json").read_text())["conditions"][condition])

    for k in range(2):  # the prefill is the same with or without answers
        for condition in ("base", "L0_s2_contrastive"):
            assert torch.equal(load(True, k, condition)["last"], load(False, k, condition)["last"])
    assert not torch.equal(load(False, 0, "L0_s2_contrastive")["last"], load(False, 1, "L0_s2_contrastive")["last"])


def test_saved_vectors_steer_the_same_as_computed_ones(llama, tokenizer, tmp_path):
    import hashlib
    import json

    import twin.experiment as ex
    from test_memoirs import _bundle
    from twin.config import ActivationConfig, AnswerConfig

    chat = _chat_tokenizer(tokenizer)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    books = ["a--one", "b--two", "c--three"]
    _bundle(tmp_path / "memoirs", books, checkpoint=str(model_dir), revision="local")
    saved = tmp_path / "computed" / "activation" / "vectors.pt"
    answers = {}
    for name, vecs in (("computed", None), ("given", str(saved))):
        cfg = ex.Config(model=str(model_dir), revision="local", data_dir=str(tmp_path / "memoirs"), batch_size=2,
                        activation=ActivationConfig(layers=[0, 1], strengths=[2.0], vecs=vecs),
                        answer=AnswerConfig(max_new_tokens=4, capture=False),
                        run_root=str(tmp_path / name), cache_dir=str(tmp_path / "cache"))
        run_dirs = ex.answer_activation_targets(cfg, llama, chat, books[::2], QUESTIONS)
        for d in run_dirs:
            event = next(json.loads(line) for line in (d / "events.jsonl").read_text().splitlines()
                         if json.loads(line)["event"] == "vectors")
            assert (event["source"], event["path"]) == (name, str(saved))
            assert event["sha256"] == hashlib.sha256(saved.read_bytes()).hexdigest()
        answers[name] = [json.loads((d / "answers.json").read_text())["answers"] for d in run_dirs]
    assert not (tmp_path / "given" / "activation").exists()
    vectors = torch.load(saved, weights_only=True)
    assert set(vectors) == {0, 1} and all(set(v) == set(books) for v in vectors.values())
    assert answers["computed"] == answers["given"]
