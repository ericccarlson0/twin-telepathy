# Four-method pipeline

This guide describes the current executable research pipeline. The
[original integration plan](development/pipeline-integration-plan.md),
[diagram](development/pipeline-diagram.md), and
[branch decisions](development/branch-decisions.md) document how the
original branches were combined. For the final historical configurations,
see the [experiment registry](../EXPERIMENTS.md) and
[shared decisions](../DECISIONS.md).

## 1. Prepare data

Install the project dependencies with `uv sync`. Run the commands below
from the repository root.

Store legally obtained, reviewed memoir text as UTF-8 `draft.txt` files,
with consecutive paragraphs separated by blank lines. Use stable book IDs
such as `author--title`. For the example configuration, prepare at least
three books containing at least three chunks each.

```text
data/demo-memoirs/
  author-a--book-a/draft.txt
  author-b--book-b/draft.txt
  author-c--book-c/draft.txt
```

The [memoir cleaning module](../twin/memoir_clean.py) supports reviewed text
extraction. Review boundaries and extraction artifacts before preparing
the bundle.

```sh
uv run python -m twin.memoir_prep data/demo-memoirs --model Qwen/Qwen3-4B-Base
```

The preparation command writes token IDs, paragraph-aware chunks of up to
512 tokens, and a contiguous split of approximately 90/10 at a chunk
boundary. The bundle summary records hashes and the tokenizer checkpoint
revision. Use `--revision` to pin a specific checkpoint. The run
configuration must use the same model identity and revision as the bundle.

## 2. Fit the interventions

Copy [example-run.toml](example-run.toml) for your own experiment. Its
settings are chosen for a small demonstration and use distinct paths under
`runs/demo/`. Full-run recipes are in [experiments/](../experiments/).

| Method | What is fitted | Implementation |
|---|---|---|
| Contrastive weight steering | Linear-layer input statistics for the target and other books; derive amplification and suppression masks from those statistics. | [weight steering](../twin/weight_steering.py), [importance](../twin/importance.py) |
| Difference-of-means activation steering | Residual-stream means; subtract the mean of the other books, and optionally normalize the vector. | [activation](../twin/activation.py) |
| GAAS | Contrastive token-log-likelihood gradients projected into a selected activation subspace. | [activation](../twin/activation.py), [experiment](../twin/experiment.py) |
| LoRA | Low-rank trainable matrices on query/value projections, with a frozen checkpoint per author. | [LoRA](../twin/lora.py) |

The first command fits the shared weight and activation statistics in a
forward pass over each book, then collects GAAS gradients in a forward and
backward pass. Cache keys include the model and data fingerprint, and
statistics can be reused for matching settings.

```sh
uv run python scripts/fit_stats.py --config docs/example-run.toml
```

Use `--no-grads` if evaluating only weight steering and difference-of-means
activation steering. The standard shared steering methods create their
vectors or masks from the fitted statistics as part of answering.

LoRA fits one independent adapter per book and records a training plan.

```sh
uv run python scripts/train_lora.py --config docs/example-run.toml --all
```

The shared training entry point performs one pass over each book, with
one optimizer step per chunk. For the later standalone two-pass run,
see its [run record](../experiments/pipeline1-base-lora-two-pass/README.md).
The project used full available memoirs for final generation and held-out
book splits for likelihood checks.

## 3. Generate and capture

```sh
uv run python scripts/answer.py --config docs/example-run.toml --all
```

By default this command generates an unmodified model answer set and runs
all four methods. Controls and intervention parameters come from the TOML.
To generate for selected methods, use:

```sh
uv run python scripts/answer.py --config docs/example-run.toml --all --method weight activation gaas
uv run python scripts/answer.py --config docs/example-run.toml --all --method lora
```

Alternatively use `--target author--title` for selected book IDs. Contrast
statistics still use the corpus, so enough books must be prepared for the
selected steering method. The answer step can fit missing steering
statistics or gradients; the LoRA path loads an existing matching adapter.

The single-command driver performs the fitting and answering stages:

```sh
bash scripts/pipeline.sh docs/example-run.toml --all
```

Use a new run directory for a fresh experiment. The current example uses
14 prompts, a 256-token generation cap, and small GAAS rank for
demonstration; historical full runs used up to 53 prompts, a 1,024-token cap
and GAAS rank 16 or 32. For held-out likelihood experiments, set
`heldout = true` in a separate config and enable `nll = true` in
the `[answer]` table where supported. Keep fitted artifacts and output
paths distinct for the different data modes.

Selected artifacts:

| Path relative to configured run root | Contents |
|---|---|
| `stats/` | Shared statistics and optional GAAS gradients |
| `lora/adapters/<book-id>/adapter/` | Independent PEFT adapters (when using the example config) |
| `activation/vectors.pt` | Difference-of-means vectors |
| `gaas/vectors_k*.pt` | GAAS vectors at each configured rank |
| `<timestamp>_<method>_answers_<book-id>/answers.json` | Questions and generated answers by condition |
| `<timestamp>_<method>_answers_<book-id>/activations.json` | Index of saved pre-answer activation tensors |
| `config.json`, `events.jsonl`, `data.json` within stage directories | Runtime configuration, progress, and input provenance |

## 4. Evaluate and analyze

The [judge guide](../judge/README.md) documents the discovery,
consolidation, scoring, and baseline-join commands. Edit the judge TOML
to point to the experiment's answer files and matching baselines.
Claude execution requires its judge dependency group and credentials, or
the supported agent backend.

Compare model activation changes directly using the [similarity script](../scripts/similarity.py):

```sh
uv run python scripts/similarity.py --runs runs/demo
```

To compare judge-rated behavioral profiles with induced activation
changes, use the [author analysis package](../judge/author_analysis/README.md).
It generates profile diagnostics, cross-question correlations, robustness
tests, author clustering, and an optional captioned PDF. It consumes
saved score and capture files and can run without a model or judge call.

The [results page](results.md) includes the public aggregate outputs from
the original Qwen judge analysis. The full original corpus, checkpoints,
adapters, generated answers, and private lookups are held separately.
