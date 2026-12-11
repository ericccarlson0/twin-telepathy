from __future__ import annotations

import gc
import re
from collections.abc import Iterable
from pathlib import Path

import torch
from torch import nn

try:  # Note that GPT-2 style models use Conv1D (weight is [in, out]) instead of nn.Linear.
    from transformers.pytorch_utils import Conv1D
except Exception:  # pragma: no cover
    Conv1D = ()  # type: ignore[assignment]


DEFAULT_EXCLUDE = (r"(^|\.)lm_head$",)


def pick_device(pref: str | None = None) -> torch.device:
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "fp32": torch.float32, "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16}[name]


def weights_checksum(layers: dict[str, nn.Module]) -> dict[str, int]:
    ints = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return {name: int(m.weight.detach().view(ints[m.weight.element_size()]).sum(dtype=torch.int64))
            for name, m in layers.items()}


def release_memory() -> None:
    """Return cached, unused memory to the system.
    PyTorch CUDA / MPS allocators keep freed blocks for reuse; the reserved memory only expands with each step."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_model(name: str, device: str | None = None, dtype: str = "float32",
               device_map: str | None = None, *, revision: str | None = None):
    """HF causal LM + tokenizer in eval mode. Returns (model, tokenizer).
    device_map="auto" shards a model across all visible GPUs (overrides `device`)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model, info = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=parse_dtype(dtype), device_map=device_map,
        output_loading_info=True)
    if info.get("missing_keys"):
        missing = sorted(info["missing_keys"])
        raise RuntimeError(f"{len(missing)} weights missing from checkpoint: {missing[:5]}")
    if device_map is None:
        model.to(pick_device(device))
    model.eval()
    model.requires_grad_(False)
    return model, tok


def model_revision(name: str) -> str | None:
    if Path(name).is_dir():
        return "local"
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(name, "config.json")
    except Exception:
        return None
    if isinstance(path, str) and "/snapshots/" in path:
        return Path(path).parent.name
    return None


def is_steerable(module: nn.Module) -> bool:
    return isinstance(module, nn.Linear) or (bool(Conv1D) and isinstance(module, Conv1D))


def input_axis(module: nn.Module) -> int:
    """Axis of `module.weight` indexed by input features.

    nn.Linear: weight [out, in] -> axis 1.
    HF Conv1D: weight [in, out] -> axis 0.
    """
    if isinstance(module, nn.Linear):
        return 1
    if bool(Conv1D) and isinstance(module, Conv1D):
        return 0
    raise TypeError(f"unsupported layer type {type(module)}")


def get_linear_layers(
    model: nn.Module,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = DEFAULT_EXCLUDE,
) -> dict[str, nn.Module]:
    """Returns an ordered list of steerable linear layers {qualified_name: module}.

    `include`/`exclude` are regexes matched (re.search) against the qualified name.
    Weights shared between modules (e.g., tied embeddings) are kept only once."""
    inc = [re.compile(p) for p in include] if include else None
    exc = [re.compile(p) for p in exclude] if exclude else []
    seen: set[int] = set()
    out: dict[str, nn.Module] = {}
    for name, mod in model.named_modules():
        if not is_steerable(mod):
            continue
        if inc is not None and not any(p.search(name) for p in inc):
            continue
        if any(p.search(name) for p in exc):
            continue
        # Note that tied weights share one Parameter object.
        # And *do not* key on data_ptr(): it is 0 for meta / offloaded tensors.
        key = id(mod.weight)
        if key in seen:
            continue
        seen.add(key)
        out[name] = mod
    if not out:
        raise ValueError("no linear layers matched include/exclude filters")
    return out
