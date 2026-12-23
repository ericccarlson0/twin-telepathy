# twin-telepathy

Contrastive Weight Steering for Digital Twins: **amplify** weights that are important on an author's writing but not on a contrast corpus; **suppress** those that are important on a contrast corpus but not on an author's writing.

```
D     = W * (mean(x | target author) - mean(x | contrast corpus))   # signed, per input feature
gap_i = sum_j D_ij                                                 # = E_target[y_i] - E_contrast[y_i]
A     = sign(gap_i) * D_ij
amp   = top_rho(A)  & (A > 0)  ->  W[amp] *= 1 + alpha
sup   = top_rho(-A) & (A < 0)  ->  W[sup] *= 1 - beta
```

To first order, both edits widen `|E_target[y_i] - E_contrast[y_i]|` for the edited output `y_i`, independent of which way the unit's sign is chosen. An RMS (Wanda-style) score can't tell a feature at +2 on the target from one at -2 on the contrast; this signed score can.

## Pseudo-Code

Collect activations.
Set scores to activation RMS (vector) broadcast over the output dim (axis=1, usually) of the weight matrix.
```
def collect_importance(texts):
    stats = { layer: { ... } for layer in layers }
    for layer in layers:
        register_pre_hook(layer, lambda layer, x:
                    # layer stats for "sum sq" += sum_over_tokens(x**2)
                    # layer stats for "count" += num_tokens(x)
        )
    for text in texts:
        model.forward(tokenize(text), no_grad=True)
    remove_hooks()
    scores = {}
    for layer in layers:
        rms = sqrt (stats[layer]["sum_sq"] / stats[layer]["count"])
    w = layer.weight
    scores[layer] = abs(w) * rms[None, :]
```

Modify model.
```
# positives = collect_importance(target_texts)
# negatives = collect_importance(contrast_texts)
rho = 0.01  # fraction of weights in each tail
alpha = 0.10    # amp
beta = 0.10 # sup

for layer in layers:
    w = layer.weight
    pos = positives[layer]
    neg = negatives[layer]

    pos_top = top_fraction_masks(pos, rho)
    neg_top = top_fraction_masks(neg, rho)

    amp = pos_top & ~neg_top
    sup = neg_top & ~pos_top

    w[amp] *= (1 + alpha)
    w[sup] *= (1 - beta)
```

Evaluate. etc.

## Layout

* `twin/config.py` one config for the pipeline (shared settings; `[weight]`, `[activation]`, `[lora]`, `[answer]` sections), from TOML with `--set` overrides
* `twin/models.py` loads HF model; finds steerable layers
* `twin/importance.py` forward pre-hooks; computes per-input-feature `sum(x)`, `sum(x^2)` and `count`; scores
* `twin/weight_steering.py` top-rho (topk) masks, amp/sup sets, in-place edit, random-mask control
* `twin/activation.py` residual-stream steering vectors (book minus the other books), normalization, random-direction control
* `twin/lora.py` trains one LoRA adapter (Q/V) per book
* `twin/memoir_clean.py` -> a reviewed `draft.txt`
* `twin/memoir_prep.py` `data/memoirs/<author--title>/draft.txt` -> `tokens.json`, `chunks.json` (paragraph-aware chunks of <= 512 tokens) + `summary.json` (checkpoint revision and various hashes)
* `twin/survey_prep.py` `data/twin2k/people/<pid>/wave1_3.txt` -> a pipeline bundle: the stats set (a subset of all of the people in Twin2K) with `sequences.json` (one sequence per answer, the answer masked; choice answers by default; nothing held out) + `summary.json` (revision, hashes, and the targets: a further subset, or panel, of the stats set)
* `twin/data.py` loads the prepared data bundle
* `twin/evaluate.py` per-chunk held-out NLL for every author, statistics (paired deltas, selectivity, AUROC, etc.)
* `twin/survey.py` Twin-2K-500 survey text -> answer-masked training chunks + held-out question items
* `twin/experiment.py` end-to-end pipeline over Hyperparameter Grid (rho, alpha, beta); `run_weight` (authors) and `run_survey` (Twin-2K-500 people) share `weight_sweep`; `fit_stats` collects the stats for both steering methods in one pass per book
* `twin/monitor.py` | run directory: `config.json`, `events.jsonl`, per-layer JSONL, results
* `scripts/fit_stats.py`, `scripts/train_lora.py` fit; `scripts/answer.py` answers questions with each `--method` (weight, activation, lora; `answer.nll` for the held-out NLL check); all take `--config` and `--set`; `scripts/nll_weight.py` weight steering's NLL sweep
* `scripts/pipeline.sh` the full pipeline (1. fit 2. answer; all three methods) for one config; experiments are registered in `EXPERIMENTS.md` (`experiments/<id>/`)

## Data

```
python -m twin.memoir_prep data/memoirs
python scripts/nll_weight.py --target benjamin-franklin--the-autobiography-of-benjamin-franklin
python -m twin.survey_prep data/twin2k-choice   # Twin-2K for the pipeline (data_dir = "data/twin2k-choice"; --all = its targets)
```

Each memoir has a bundle, and runs will refuse a bundle whose files are not reflected in `summary.json`; `data.json` in the run directory records the hashes of the bundle.

## Artifacts

- `config.json`: the full config (all sections) and the command line
- `events.jsonl`: one line per step (data sizes, stats, baseline, eval).
- `results.json`: per config × {contrastive, `random` control}: statistics computed using NLL (paired deltas, selectivity, AUROC, etc.); also written by `answer.py` (activation, lora) with `answer.nll`
- `answers.json`: `{questions, answers: {condition: [[answer]]}}`, from `answer.py`
- `.cache/stats/<book>_<key>.pt`: per-book stats, keyed by the model, dtype, modules and data
- `<run>/plan.json`, `<run>/adapters/<book>/{adapter/, training.json}`: from `train_lora.py`
- `<run_root>/activation/vectors.pt`: every book's activation steering vector, `{layer: {book: vector}}` (the `activation.vecs` format), from `answer.py`
- `layers/masks_rho*.jsonl`: per layer: amp/sup counts, RMS log-ratio, etc.
- `layers/edit_*.jsonl`: per layer
- `nll_*.npz`: per-chunk NLLs for any further paired analysis

Note that one of the **main comparisons** is the contrastive masks vs. the `random` control (the same number of amp/sup weights per layer, chosen at random).
