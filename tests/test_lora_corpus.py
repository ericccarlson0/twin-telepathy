from types import SimpleNamespace

import pytest
from transformers import LlamaConfig, LlamaForCausalLM

from scripts import run_lora_corpus as launcher


def test_run_resumes_saved_adapters(tmp_path, monkeypatch):
    pytest.importorskip("peft")

    def model(*args, **kwargs):
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=16, hidden_size=8, intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
            max_position_embeddings=512,
        )).eval(), None

    monkeypatch.setattr(launcher, "load_model", model)
    books = {
        name: SimpleNamespace(
            author_data=SimpleNamespace(train=[[1, 2, 3]]),
        )
        for name in ("one", "two")
    }
    plan = {
        "config": {"device": "cpu", "dtype": "float32"}, "checkpoint": "tiny",
        "revision": "a" * 40, "seed": 42,
        "lora": {"rank": 2, "alpha": 4},
        "selections": {name: {"train_indices": [0]} for name in books},
    }
    launcher.run(tmp_path, plan, books)
    saved = tmp_path / "adapters" / "one" / "training.json"
    assert saved.is_file()
    before = saved.stat().st_mtime_ns

    launcher.run(tmp_path, plan, books)
    assert saved.stat().st_mtime_ns == before


def test_generate_uses_the_same_raw_prompt_for_base_and_adapter(tmp_path, monkeypatch):
    model, tokenizer, adapted = object(), object(), object()
    monkeypatch.setattr(launcher, "load_checkpoint", lambda plan: (model, tokenizer))
    monkeypatch.setattr(launcher, "load_adapter", lambda base, path: adapted)
    (tmp_path / "adapters" / "franklin" / "adapter").mkdir(parents=True)
    calls = []

    def generate(selected_model, tok, prompts, **kwargs):
        calls.append((selected_model, tok, prompts, kwargs))
        return ["continuation"]

    monkeypatch.setattr(launcher, "generate", generate)
    plan = {"authors": ["franklin"]}
    prompt = "On finding the rule unfair, I resolved to"
    for author in (None, "franklin"):
        assert launcher.generate_response(tmp_path, plan, prompt, author=author) == "continuation"
    assert [call[0] for call in calls] == [model, adapted]
    assert all(call[1:] == (tokenizer, [prompt], {"max_new_tokens": 80, "do_sample": False})
               for call in calls)
