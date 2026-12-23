# Twin Telepathy: Memoir-Based Language Model Personalization

**Columbia University · COMS 4705 (Natural Language Processing) · Fall 2026**

Can differences in how personalized language models answer questions be mapped to differences inside the model? This team research project compares four personalization methods on a corpus of 50 memoirs. We examine recurring response patterns with text embeddings and an LLM judge, then test whether those patterns correspond to changes in hidden states across questions.

| Research scale | Models | Personalization |
|---|---|---|
| 50 memoirs, approximately 6.35M Qwen tokens | Qwen3-4B, Qwen3-4B-Base, Gemma 3 4B pretrained | Contrastive weight steering, difference-of-means activation steering, GAAS, LoRA |
| Up to 53 common prompts | Shared unmodified model baseline | Per-author interventions and matched activation captures |

## Corpus

The 50 reviewed memoirs contain 6,352,711 usable Qwen tokens, with a median of 109,384 tokens per book. All four methods use a common corpus.

![Distribution of usable token counts across the 50 memoirs.](docs/figures/corpus-distribution.png)

## Selected results

### Cross-question behavioral agreement

On Qwen3-4B-Base, we measured author-specific activation changes at layer 24 before generation. We compared pairwise author distances in activations on one question set with pairwise distances in judge-rated responses on the other. The original 39-question judge snapshot yielded the following Spearman rank correlations.

![Grouped bar chart showing cross-question correlations for four methods, with activation steering at 0.69 and 0.73 and GAAS at 0.31 and 0.30.](docs/figures/cross-question-agreement.png)

| Method | Activations on first set | Activations on second set |
|---|---:|---:|
| Activation steering | **0.685** | **0.728** |
| GAAS | 0.311 | 0.304 |
| LoRA | 0.005 | 0.119 |
| Contrastive weight steering | 0.013 | 0.046 |

Activation steering's same-question correlation remained 0.61 after screening flagged answers and 0.62 after removing five highly prompt-dependent factors (0.69 before screening).

### Content and style embeddings

Activation-steered answers shifted in varied directions in content and style embedding projections, while LoRA answers tended to shift in a shared direction. In post-trained Qwen, layer-16 activation steering at strength 4 separated older and modern authors by about **1.38–1.42 pooled standard deviations** along the leading component across both embedding models.

![Final paper: baseline-relative style embeddings by method and metadata.](docs/figures/paper-figure-3-style-embeddings.png)

### Internal representations

The final paper also compares the four methods through induced layer-24 activation representations. On post-trained Qwen, activation steering and LoRA showed CKA of 0.45 and RSA of 0.46. Activation steering and GAAS showed 0.27 and 0.25, respectively.

![Final paper: internal representation agreement between methods.](docs/figures/paper-figure-1-representation-similarity.png)

### Generation quality

The team’s acceptability analysis found the highest rate for post-trained Qwen activation steering (9.0%, compared with 0.6% for its random control). Gemma generations were frequently repetitive and suffered high token-cap rates. These results motivate careful response screening and qualify the comparison across checkpoints.

![Acceptability rates for all four methods on both Qwen checkpoints.](docs/figures/acceptability.png)

A matched decoding experiment covering activation steering, weight steering, and LoRA reduced repeated-phrase flags from **718/5,850 (12.3%) to 61/5,850 (1.0%)** with a repetition penalty of 1.1 and fixed fitted interventions.

![Repetition flags across three methods before and after adding the penalty.](docs/figures/repetition-penalty.png)

The paper finds recurring response patterns across prompts, with activation steering providing the strongest evidence of a link between behavior and internal representations. Evidence for faithful person-specific digital twins remains limited. The judge's original rubric includes tone, register, content, and structure, and the study uses one memoir per author. The observed relationship therefore leaves the contribution of authorial voice open. See [results, methods, and limitations](docs/results.md) for definitions, robustness figures, and provenance of the numerical results.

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

The [current pipeline guide](docs/pipeline.md), [project decisions](DECISIONS.md), and [experiment registry](EXPERIMENTS.md) describe the implementation in more detail.

## Quick start

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and model access.
Start from the repository root with reviewed text for at least three
books at `data/demo-memoirs/<book-id>/draft.txt`. Each book should
contain at least three chunks. The [example config](docs/example-run.toml)
uses a small GAAS projection rank and writes to an independent demo
run directory.

```sh
uv sync
uv run python -m twin.memoir_prep data/demo-memoirs --model Qwen/Qwen3-4B-Base

# Shared statistics for weight/activation steering and gradients for GAAS
uv run python scripts/fit_stats.py --config docs/example-run.toml

# Train independent LoRA adapters
uv run python scripts/train_lora.py --config docs/example-run.toml --all

# Apply all four methods and save answers and prompt activation captures
uv run python scripts/answer.py --config docs/example-run.toml --all
```

Weight and activation steering derive their interventions from the
shared statistics, and GAAS derives a gradient-aligned steering vector.
LoRA has its own optimization step. The answer command constructs and
applies the steering interventions and loads the saved LoRA adapters.

The [pipeline guide](docs/pipeline.md) explains individual method
commands, settings, output files, judge scoring, and analysis. For a
full run, the shell driver executes the three fit/generation commands
above. The [historical two-pass LoRA run](experiments/pipeline1-base-lora-two-pass/README.md)
used separate launchers.

Run the local test suite with `uv run pytest -m "not slow"`.

## Data, artifacts, and credit

The source repository contains code, experiment configs, question files, and selected aggregate results. Memoir text, checkpoints, adapters, private judge lookups, and large generated artifacts are kept in separate storage. Reproducing the original results requires access to the associated research inputs.

This was a collaborative Columbia NLP course project by Eric Carlson, Nicole Leffler, and Ray Zhou.

See the [commit history](https://github.com/ericccarlson0/twin-telepathy/commits/main/) and experiment records for development provenance.
