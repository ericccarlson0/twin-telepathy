import copy

import pytest
import torch

from twin.lora import load_adapter, train_adapter


def test_adapter_training_leaves_base_frozen_and_reloads(llama, tmp_path):
    pytest.importorskip("peft")
    fresh = copy.deepcopy(llama)
    base_weights = [(param, param.detach().clone()) for param in llama.parameters()]
    ids = torch.tensor([[1, 11, 25, 33, 42, 17, 19, 5]])
    with torch.no_grad():
        baseline = fresh(ids, labels=ids).loss.item()

    path = tmp_path / "adapter"
    losses = train_adapter(llama, [ids[0].tolist()] * 12, path,
                           revision="tiny-test", dropout=0, learning_rate=0.02)

    assert len(losses) == 12
    assert all(not param.requires_grad and param.grad is None and torch.equal(param, before)
               for param, before in base_weights)
    # PEFT attaches the trained projections to the supplied model in place.
    with torch.no_grad():
        trained = llama.eval()(ids).logits
        reloaded = load_adapter(fresh, path)
        replay = reloaded(ids, labels=ids)
    assert replay.loss.item() < baseline
    assert all(not param.requires_grad for param in reloaded.parameters())
    torch.testing.assert_close(trained, replay.logits)
