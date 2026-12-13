"""LoRA adapters: one per book, trained on its chunks."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model


def train_adapter(model, seqs: list[list[int]], masks: list[list[int]] | None, out: str | Path, revision: str,
                  rank: int = 8, alpha: int = 32, dropout: float = 0.05, lr: float = 4e-4) -> list[float]:
    """One pass over `seqs`, one AdamW step per sequence, on LoRA adapters of the Q/V projections; tokens with mask 0
    (context) are not trained on. Wraps `model` in place, saves only the adapter to `out`, and returns the losses."""
    config = LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=alpha, lora_dropout=dropout,
                        target_modules=["q_proj", "v_proj"], bias="none", revision=revision)
    peft = get_peft_model(model, config)
    opt = torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad], lr=lr)
    device = model.get_input_embeddings().weight.device
    peft.train()
    losses = []
    for i, seq in enumerate(seqs):
        ids = torch.tensor([seq], device=device)
        labels = ids.clone()
        if masks is not None:
            labels[0, torch.tensor(masks[i], device=device) == 0] = -100
        loss = peft(input_ids=ids, labels=labels, use_cache=False).loss
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"nonfinite loss at sequence {i}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    peft.save_pretrained(out, save_embedding_layers=False)
    return losses
