"""Train and reload one author adapter on a dedicated causal language model."""

import math
from pathlib import Path

import torch


def train_adapter(model, chunks: list[list[int]], output: str | Path, *,
                  revision: str, rank: int = 8, alpha: int = 16,
                  dropout: float = 0.05, learning_rate: float = 2e-4) -> list[float]:
    """Fit one pass over selected token chunks and save an adapter-only checkpoint.

    PEFT wraps the supplied model in place. Pass a fresh, unadapted base.
    Each chunk is one optimizer step and its first token is context only.
    """
    from peft import LoraConfig, get_peft_model

    if not chunks or any(not 2 <= len(chunk) <= 512 for chunk in chunks):
        raise ValueError("expected nonempty training chunks with 2–512 tokens")
    output = Path(output)
    output.mkdir()
    config = LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=alpha, lora_dropout=dropout,
        target_modules=["q_proj", "v_proj"], bias="none", revision=revision,
    )
    adapted = get_peft_model(model.requires_grad_(False), config)
    trainable = [(name, param) for name, param in adapted.named_parameters()
                 if param.requires_grad]
    if not trainable or any(
        not {"lora_A", "lora_B"}.intersection(name.split(".")) for name, _ in trainable
    ):
        raise RuntimeError("expected only LoRA parameters to be trainable")
    optimizer = torch.optim.AdamW([param for _, param in trainable], lr=learning_rate)
    device = model.get_input_embeddings().weight.device
    adapted.train()
    losses = []
    for chunk in chunks:
        ids = torch.tensor([chunk], dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = adapted(input_ids=ids, labels=ids, use_cache=False).loss
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError("nonfinite LoRA training loss")
        loss.backward()
        optimizer.step()
        losses.append(value)

    adapted.save_pretrained(output, save_embedding_layers=False)
    return losses


def load_adapter(base, path: str | Path):
    """Load the saved adapter on a fresh copy of its base for evaluation."""
    from peft import PeftModel

    return PeftModel.from_pretrained(base.requires_grad_(False), path).eval()
