# Historical pipeline integration plan

This document records the original three-method integration proposal. See the [current pipeline guide](../pipeline.md) for executable commands.

This doc covers getting contrastive weight steering, activation steering and LoRA onto one pipeline, adding as little to `main` as possible. The pipeline has three stages, run the same way for all three methods:

1. **Fit:** per-book statistics and LoRA adapters.
2. **Answer:** open-ended questions.
3. **Evaluate:** TBD (evaluation of the answers).

Every method is (re)trained by this pipeline: (the cached stats and the 50 existing LoRA adapters predate it and are not reused).

There are two data modes:

- **Held-out (`heldout = true`):** fit on each book's train split (90%); the held-out 10% is used for the NLL sanity check.
- **No Held-out (default):** fit on each book's full text; there is no NLL sanity check.


## Where things stand on main

| Stage | Weight Steering | Activation Steering | LoRA |
|---|---|---|---|
| Data | `twin.memoir_prep` to `data/memoirs`; `twin.data.load_memoirs` | same | same |
| Fit | `get_stats` on the linear-layer inputs, cached per book | `get_stats` on the residual stream (`residual_modules`), cached per book, in a **separate pass** | **none** (training is on the branch only) |
| Answer | `scripts/answer_weight.py` | `scripts/answer_activation.py` | `scripts/answer_lora.py` (base model and revision hard-coded) |
| NLL sanity check | `scripts/nll_weight.py` | none | none |

All three answer scripts already write the same format to `runs/<prefix>_<book>/answers.json`: `{questions, answers: {condition: [[str]]}}`; their defaults already match the protocol (greedy decoding, at most 1024 new tokens, the bare question in the chat template with thinking off).

## What to add to main

### 0. No-held-out mode (`twin/data.py`, `twin/experiment.py`, about 10 lines)

- `load_memoirs(..., heldout=True)`. With `heldout=False`, every chunk (train and test) becomes a train sequence, still with the previous chunk as masked context, and `heldout` is empty. The bundle itself doesn't change.
- `Config.heldout: bool = False`, read by every fit and answer script, passed through `load_bundle`. `nll_weight.py` always holds out.
- The stats cache key already includes the data fingerprint, so the two modes get separate cache files. The LoRA run's `plan.json` records the mode.

### 1. One frozen pass for both steering methods (`twin/experiment.py`, about 10 lines)

`collect_activation_stats` takes any `{name: module}` dict, and `ActivationStats` keys by name.
The steering methods can share a pass over the union of their modules (linear-layer inputs for weight steering and decoder-only outputs for activation steering):

```python
def stat_modules(model, cfg):
    return {**get_linear_layers(model, cfg.include, cfg.exclude), **residual_modules(model)}
```

- `get_stats(model, stat_modules(model, cfg), book, ...)` replaces the separate calls in `run_weight_targets`, `answer_weight_targets` and `answer_activation.py`; one cache file per book.
- `compute_masks` iterates over the linear `layers` it is given; it ignores the extra `resid.*` keys.
- Stats come from the bundle's token ids. Each train chunk is read with the previous chunk as context, and the context tokens are masked out of the stats. The means are over tokens.
- The Twin-2K survey path keeps linear-only stats.

### 2. Activation vectors: normalization, a random control and a sweep (`twin/activation.py`, about 15 lines)

- `steering_vectors` stays as it is: the book's mean minus the unweighted mean over the other books, at decoder layer L's output.
- `normalize: bool = True` rescales each book's vector to the mean norm across books at that layer. `--no-normalize` turns it off.
- **random-direction control:** `random_like`, a random direction with the same norm as the book's vector, seeded per book and layer. Note that the role is the same as the role weight steering's random-mask control plays (the same dose, but no author signal). `--no-random-control` turns it off.
- `answer_activation.py` already sweeps `--layer` by `--strength`, with one setting for every target.

### 3. LoRA training (`twin/lora.py` + `scripts/train_lora.py`, about 120 lines)

- **`twin/lora.py`:** Train Q/V projections only, one pass, one optimizer step per chunk, and save only the adapter.
  - The rank, alpha, lr and dropout default to 8, 32, 4e-4 and 0.05, all set from the config.
  - Take optional per-chunk masks. With masks, train on `main`'s (previous chunk + chunk) sequences with `labels = -100` on the context tokens, the same data view as the steering stats (default). Without masks (`lora.context = false`), it trains on each chunk without context (as the 50 existing adapters were).
- **`scripts/train_lora.py`:** a thin driver in the style of `answer_*.py`.
  - Use `load_memoirs`, and load the bundle's own model and revision (`summary.json`). Use each book's full text (its train split with `heldout`), with no equalizing across books.
  - Plan: before loading the model, write `<run>/plan.json` to hold the config, the bundle's `summary.json` hash, and each book's chunk and token counts; a resumed run must match it.
  - Per book: a fresh bf16 base, `torch.manual_seed(cfg.seed)`, gradient checkpointing, then `train_adapter`.
  - Output to `<run>/adapters/<book>/adapter/`, which is where `answer.py --method lora` reads them (`lora.run_dir`), plus `training.json` with the losses (in `<run>/staging/`; moved when done). Each invocation logs with `RunLogger` to `<run>/logs/`.
  - Skip books whose adapter already exists; runs can resume.

### 4. One model, revision and precision (about 20 lines)

- `twin/models.py`: `load_model(..., revision=None)`, passed to both `from_pretrained` calls.
- `Config.dtype` defaults to `bfloat16`, and so do the script defaults.
- `scripts/answer_lora.py`:
  - Drop the `MODEL` / `REVISION` constants.
  - Read `checkpoint` / `revision` from the bundle's `summary.json` (`--data-dir`) and load with `load_model`.
  - Check each adapter's `adapter_config.json` against the bundle.

### 5. NLL sanity check for all three (about 40 lines; held-out mode only)

`evaluate_authors` and `compare` work on any model.
- **Activation Steering:** evaluate for each layer-by-strength.
- **LoRA:** evaluate the `PeftModel` (and no random control); the adapters' `plan.json` must show they were trained with `heldout` on the same bundle.

In every case, the held-out chunks of every book are scored with the previous chunk as context, against the same unedited baseline (which is evaluated once). Output the same `results.json` rows as weight steering (target delta, selectivity against the other books, AUROC, one row per condition and control). `answer.nll` in `answer.py` (activation, lora).

### 6. Questions

- Add 15 situational questions as `questions/situational-questions.txt`.
- Keep `questions/questions.txt` (24 questions).
- Run both, with no dev/test split.

## The pipeline after these changes

```sh
# 0. data
python -m twin.memoir_prep data/memoirs

# 1. fit: one frozen pass per book (stats for both steering methods), then LoRA adapters
python scripts/fit_stats.py                  --config run.toml
python scripts/train_lora.py                 --config run.toml --all

# 2. answer questions.txt and situational-questions.txt (answer.questions_files)
python scripts/answer.py                     --config run.toml --all   # --method weight activation gaas lora (default: all)
python scripts/nll_weight.py                 --config run.toml --all   # weight steering NLL check, with the random control
```

For Twin-2K, `python -m twin.survey_prep data/twin2k-choice` produces a bundle for the same steps (`data_dir = "data/twin2k-choice"`): every person in it (the stats set) gets stats, and `--all` is its targets (a panel of the stats set). Note that each sequence is one question and its answer, and only the answer token is fit (stats) or trained on (LoRA).

The fit and answer steps above are for the final interventions (no held-out text). For the sanity check, run them with `--set heldout=true answer.nll=true` and another `lora.run_dir` (and `nll_weight.py`, which always holds out). `run.toml` holds the one config (`twin.config.Config`: shared settings and the `[weight]`, `[activation]`, `[lora]` and `[answer]` sections); every run dir's `config.json` records all of it.

Fitting costs, per book, one no-grad pass over the train split (shared by both steering methods), one gradient pass for gradient-aligned activation steering (GAAS; for a survey, the targets only; `fit_stats.py --no-grads` skips it), and one LoRA training pass. The masks and vectors are derived from the cached stats at answer time.

## Next

- **One answer entry point.** A `scripts/answer.py --method weight|activation|lora` with one `AnswerConfig` to ensure the same settings are used between methods. (And it would compute the base answers once.)
- **Answer evaluation.** This is the primary evaluation, using the answers in `answers.json`; it is independent of the method used to produce those answers. We will use a mix of more classical statistical methods as well as an LLM Judge. We would like to perform unsupervised analysis on the answers (clustering, for instance, authors whose answers are similar).
