"""One config for the pipeline: shared settings, plus a section per method and one for answering.
Read from a TOML file (sections [weight], [activation], [gaas], [lora], [answer]) with `--set key=value` overrides."""

from __future__ import annotations

import argparse
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .models import DEFAULT_EXCLUDE


@dataclass
class WeightConfig:
    contrast: str = "others"  # "others" or a path to another prepared bundle (all of its books' train chunks)
    pool: str = "balanced"  # how other authors' stats are merged: balanced | pooled
    rho: list[float] = field(default_factory=lambda: [0.01])
    alpha: list[float] = field(default_factory=lambda: [0.10])
    beta: list[float] = field(default_factory=lambda: [0.10])
    standardize: bool = True  # divide mu_pos - mu_neg by its standard error before scoring weights
    graded: bool = True  # scale each selected weight's edit by its score (mean 1 per layer and tail)
    random_control: bool = True
    gen_prompts: list[str] = field(default_factory=list)
    gen_max_new_tokens: int = 80
    save_deltas: bool = False


@dataclass
class ActivationConfig:
    layers: list[int] = field(default_factory=lambda: [16, 24])  # decoder layers whose output is steered
    strengths: list[float] = field(default_factory=lambda: [3.0, 4.0])
    normalize: bool = True  # rescale each book's vector to the mean norm over books
    random_control: bool = True
    vecs: str | None = None  # torch file {layer: {book ID or author: vector}} to use instead of computed vectors


@dataclass
class GaasConfig:
    """Gradient-aligned activation steering: steered at activation.layers and activation.strengths, like activation
    steering (and, with activation.normalize, normalized the same way)."""
    k: list[int] = field(default_factory=lambda: [16, 32])  # projection ranks (each answered as its own method)
    batch_size: int = 2  # of the gradient pass
    random_control: bool = False  # the same direction and norm as activation steering's control (answered there)
    # "discriminant": the discriminant directions of all the books' chunk means, with the within-book scatter shrunk
    # by `shrinkage`; "chunks": each book's own chunk means (a survey: its paired differences)
    subspace: str = "discriminant"
    shrinkage: float = 0.1


@dataclass
class LoraConfig:
    run_dir: str = "runs/lora"  # plan.json and adapters/<book ID>/
    rank: int = 8
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 4e-4
    context: bool = True  # read each chunk after the previous one (not trained on)


@dataclass
class AnswerConfig:
    questions_files: list[str] = field(
        default_factory=lambda: ["questions/questions.txt", "questions/situational-questions.txt"])
    n_samples: int = 1  # answers per question
    do_sample: bool = False
    max_new_tokens: int = 1024
    repetition_penalty: float = 1.0  # generate's (1.0: none)
    nll: bool = False  # the NLL sanity check (needs heldout)
    prompt: str = "chat"  # chat (the chat template, thinking off) or qa ("Q: <question>\nA:", for a base model)
    capture: bool = True  # save the residual stream at the prompts (pre-answer)
    capture_layers: list[int] | None = field(default_factory=lambda: [24])  # decoder layers captured (None: all)
    generate: bool = True  # false: no answers, only the pre-answer activations (one forward pass per condition)


@dataclass
class Config:
    model: str = "Qwen/Qwen3-4B"
    revision: str | None = None  # None: the bundle's (the revision it was tokenized for)
    data_dir: str = "data/memoirs"  # a bundle prepared by twin/memoir_prep.py or twin/survey_prep.py
    target: str = ""  # book ID (author--title), or a person ID
    heldout: bool = False  # hold out each book's test chunks (for the NLL sanity check); else fit on the full text
    batch_size: int = 8
    eval_batch_size: int = 4
    device: str | None = None
    device_map: str | None = None  # "auto" to shard across GPUs (overrides device)
    dtype: str = "bfloat16"
    include: list[str] | None = None
    exclude: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDE))
    seed: int = 0
    run_root: str = "runs"
    cache_dir: str = ".cache/stats"
    weight: WeightConfig = field(default_factory=WeightConfig)
    activation: ActivationConfig = field(default_factory=ActivationConfig)
    gaas: GaasConfig = field(default_factory=GaasConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    answer: AnswerConfig = field(default_factory=AnswerConfig)


SECTIONS = {"weight": WeightConfig, "activation": ActivationConfig, "gaas": GaasConfig, "lora": LoraConfig,
            "answer": AnswerConfig}


def load_config(path: str | None = None, overrides: list[str] = ()) -> Config:
    """The TOML file at `path` (else the defaults), with overrides such as "heldout=true" or "weight.rho=[0.01]"."""
    raw = tomllib.loads(Path(path).read_text()) if path else {}
    for item in overrides:
        key, _, value = item.partition("=")
        try:
            value = tomllib.loads(f"v = {value}")["v"]
        except tomllib.TOMLDecodeError:
            pass
        *sections, name = key.split(".")
        section = raw
        for s in sections:
            section = section.setdefault(s, {})
        section[name] = value
    return Config(**{k: SECTIONS[k](**v) if k in SECTIONS else v for k, v in raw.items()})


def parse_args(description: str, targets: bool = True, **extra) -> tuple[Config, argparse.Namespace]:
    """--config and --set (plus --target / --all and any `extra` {flag: argparse kwargs}); returns (config, args)."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", help="TOML file (else the defaults)")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="e.g. heldout=true weight.rho=[0.01]")
    if targets:
        ap.add_argument("--target", nargs="+", default=[], help="book ID(s) (author--title) in data_dir")
        ap.add_argument("--all", action="store_true", help="every book in data_dir (a survey bundle: its targets)")
    for flag, kwargs in extra.items():
        ap.add_argument(flag, **kwargs)
    args = ap.parse_args()
    assert not targets or args.target or args.all, "--target or --all is required"
    return load_config(args.config, args.set), args
