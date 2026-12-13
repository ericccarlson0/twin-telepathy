import copy

import torch
from peft import PeftModel

from conftest import random_chunks
from twin.lora import train_adapter


def test_adapter_training_leaves_base_frozen_and_reloads(llama, tmp_path):
    fresh = copy.deepcopy(llama)
    base = [(p, p.detach().clone()) for p in llama.parameters()]
    llama.requires_grad_(False)
    ids = torch.tensor([random_chunks(1, seed=4)[0]])
    with torch.no_grad():
        baseline = fresh(ids, labels=ids).loss.item()
    losses = train_adapter(llama, [ids[0].tolist()] * 12, None, tmp_path / "adapter", "tiny", dropout=0, lr=0.02)
    assert len(losses) == 12
    assert all(p.grad is None and torch.equal(p, before) for p, before in base)
    with torch.no_grad():
        trained = llama.eval()(ids).logits
        reloaded = PeftModel.from_pretrained(fresh.requires_grad_(False), tmp_path / "adapter").eval()
        replay = reloaded(ids, labels=ids)
    assert replay.loss.item() < baseline
    torch.testing.assert_close(trained, replay.logits)


def test_context_tokens_are_not_trained_on(llama, tmp_path):
    seqs = random_chunks(3, seed=5)
    masks = [[0] * (len(s) // 2) + [1] * (len(s) - len(s) // 2) for s in seqs]
    expected = []
    with torch.no_grad():
        for s, m in zip(seqs, masks):
            ids = torch.tensor([s])
            labels = ids.masked_fill(torch.tensor([m]) == 0, -100)
            expected.append(llama(input_ids=ids, labels=labels).loss.item())
    losses = train_adapter(llama.requires_grad_(False), seqs, masks, tmp_path / "adapter", "tiny", dropout=0, lr=0)
    torch.testing.assert_close(torch.tensor(losses), torch.tensor(expected))
