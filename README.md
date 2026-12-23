# Twin Telepathy: Memoir-Based Language Model Personalization

**Columbia University · COMS 4705 (Natural Language Processing) · Fall 2026**

Can differences in how personalized language models answer questions be mapped to differences inside the model? This team research project compares four personalization methods on a corpus of 50 memoirs. We examine recurring response patterns with text embeddings and an LLM judge, then test whether those patterns correspond to changes in hidden states across questions.

| Research scale | Models | Personalization |
|---|---|---|
| 50 memoirs, approximately 6.35M Qwen tokens | Qwen3-4B, Qwen3-4B-Base, Gemma 3 4B pretrained | Contrastive weight steering, difference-of-means activation steering, GAAS, LoRA |
| Up to 53 common prompts | Shared unmodified model baseline | Per-author interventions and matched activation captures |

## Selected results

On Qwen3-4B-Base, we measured author-specific activation changes at layer 24 before generation. We compared pairwise author distances in activations on one question set with pairwise distances in judge-rated responses on the other. The original 39-question judge snapshot yielded the following Spearman rank correlations.

![Grouped bar chart showing cross-question correlations for four methods, with activation steering at 0.69 and 0.73 and GAAS at 0.31 and 0.30.](docs/figures/cross-question-agreement.png)

| Method | Activations on first set | Activations on second set |
|---|---:|---:|
| Activation steering | **0.685** | **0.728** |
| GAAS | 0.311 | 0.304 |
| LoRA | 0.005 | 0.119 |
| Contrastive weight steering | 0.013 | 0.046 |

Activation steering's same-question correlation remained 0.61 after screening flagged answers and 0.62 after removing five highly prompt-dependent factors (0.69 before screening). In a separate matched decoding experiment with three methods, a repetition penalty of 1.1 reduced repeated-phrase flags from **718/5,850 (12.3%) to 61/5,850 (1.0%)**, with the fitted interventions fixed.

The content and style embedding projections also revealed different patterns of change across methods. Activation-steered answers shifted in varied directions, while LoRA answers tended to shift in a shared direction. Era was an important dimension of separation in the post-trained Qwen activation-steering experiment.

These findings concern recurring response patterns across prompts. The judge's original rubric includes tone, register, content, and structure, and the study uses one memoir per author. The observed relationship therefore leaves the contribution of authorial voice open. See [results, methods, and limitations](docs/results.md) for definitions, robustness figures, and provenance of the numerical results.

## How it works

1. **Prepare data.** Read reviewed memoir text, tokenize with the selected model's tokenizer, and pack consecutive paragraphs into chunks of up to 512 tokens. Record data and tokenizer provenance.
2. **Fit interventions.** Collect shared activation/weight statistics and GAAS gradients; independently train LoRA adapters against the same frozen checkpoint.
3. **Generate.** Pose identical questions to the personalized and unmodified models, saving generated answers and pre-answer hidden-state captures.
4. **Evaluate.** Use held-out likelihood for development sanity checks, then use text embeddings and blinded judge scoring to characterize generated response differences.
5. **Analyze.** Compare behavioral profiles and baseline-relative activation changes across authors; generate clustering, cross-question, and sensitivity figures.

## Repository guide

| Component | Location |
|---|---|
| Corpus preparation, model loading, all four interventions | [twin/](twin/) |
| Fitting, generation, likelihood and representational analysis entry points | [scripts/](scripts/) |
| Judge input preparation, factor discovery, and scoring | [judge/](judge/README.md) |
| Reusable author profile and activation analysis, figure-report command | [judge/author_analysis/](judge/author_analysis/README.md) |
| Experiment configurations and runtime notes | [experiments/](experiments/) |
| Shared free-response prompts | [questions/](questions/) |
| Automated tests | [tests/](tests/) |

The [pipeline guide](PIPELINE.md), [project decisions](DECISIONS.md), and [original technical reference](docs/pipeline-reference.md) describe the implementation in more detail.

## Quick start

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and access to the model checkpoint. GPU memory and runtime depend on the selected model and experiment. The original full runs used cloud GPUs.

```sh
uv sync
uv run python -m twin.memoir_prep --help
uv run python scripts/fit_stats.py --help
uv run python scripts/train_lora.py --help
uv run python scripts/answer.py --help
```

For a new experiment, supply legally obtained and reviewed text as
`data/memoirs-base/<book-id>/draft.txt` for each book. Prepare the bundle for the base checkpoint, then use the registered Qwen Base configuration as a starting point:

```sh
uv run python -m twin.memoir_prep data/memoirs-base --model Qwen/Qwen3-4B-Base
bash scripts/pipeline.sh experiments/pipeline1-base/run.toml --all
```

The pipeline command fits statistics, trains adapters, and generates responses. It may be expensive on a full corpus. The registered two-pass LoRA experiment used separate launchers, as described in its [run record](experiments/pipeline1-base-lora-two-pass/README.md).

Use [the judge instructions](judge/README.md) to discover and score response factors for your own generation outputs. The [analysis package](judge/author_analysis/README.md) takes saved scores and activations and produces the corresponding result tables and figures. Its optional PDF report requires the additional dependencies documented there.

Run the local test suite with `uv run pytest -m "not slow"`.

## Data, artifacts, and credit

The source repository contains code, experiment configs, question files, and selected aggregate results. Memoir text, checkpoints, adapters, private judge lookups, and large generated artifacts are kept in separate storage. Reproducing the original results requires access to the associated research inputs.

This was a collaborative Columbia NLP course project. Contributions include the four personalization implementations, corpus preparation and shared experiments, judge evaluation, and representational and embedding analyses. See the [commit history](https://github.com/ericccarlson0/twin-telepathy/commits/main/) and experiment records for development provenance.
