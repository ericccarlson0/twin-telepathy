import pytest
import torch
from torch import nn
from transformers import BatchEncoding, GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM


class ByteTokenizer:
    """A minimal byte-level tokenizer (no downloads)."""

    bos_token_id, pad_token_id, eos_token_id = 256, 257, 258
    vocab_size = 260

    def __call__(self, text, add_special_tokens=True, return_tensors=None):
        if isinstance(text, list):
            return {"input_ids": [self(t, add_special_tokens)["input_ids"] for t in text]}
        ids = ([self.bos_token_id] if add_special_tokens else []) + list(text.encode("utf-8"))
        if return_tensors == "pt":
            t = torch.tensor([ids])
            return BatchEncoding({"input_ids": t, "attention_mask": torch.ones_like(t)})
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        return bytes(int(i) for i in ids if int(i) < 256).decode("utf-8", "replace")


@pytest.fixture
def tokenizer():
    return ByteTokenizer()


@pytest.fixture
def llama():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=True, pad_token_id=257, bos_token_id=256, eos_token_id=258)
    return LlamaForCausalLM(cfg).eval()


@pytest.fixture
def gpt2():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=260, n_embd=32, n_layer=2, n_head=4, n_positions=256)
    return GPT2LMHeadModel(cfg).eval()


class ToyLM(nn.Module):
    """embedding -> Linear; the Linear's input is exactly emb[ids], so RMS is checkable by hand."""

    def __init__(self, vocab=32, d=12, out=6):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.proj = nn.Linear(d, out, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        return self.proj(self.emb(input_ids))


@pytest.fixture
def toy():
    torch.manual_seed(0)
    return ToyLM().eval()


def random_chunks(n, lo=8, hi=24, vocab=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (int(torch.randint(lo, hi + 1, (1,), generator=g)),),
                          generator=g).tolist() for _ in range(n)]


def snapshot_weights(layers):
    return {k: module.weight.detach().clone() for k, module in layers.items()}


def weights_equal(layers, snapshot):
    return all(torch.equal(snapshot[k], module.weight) for k, module in layers.items())
