# LoRA memoir handoff

Run these commands from the shared repository root on macOS or Linux with Python 3.11+. The example uses a BF16-capable CUDA GPU. For Apple Silicon, set `device = "mps"` in your copy and use a PyTorch build that supports MPS BF16.

```sh
uv sync --locked
source .venv/bin/activate
```

Get the team’s tokenized bundle separately and verify it into `data/memoirs/` using [MEMOIR_DATA.md](MEMOIR_DATA.md). The loader expects the bundle's `summary.json` plus `tokens.json` and `chunks.json` under each book ID. The checkpoint revision in the config must match the bundle. The first model load needs access to that Hugging Face snapshot or a populated local cache.

```sh
python -m scripts.run_lora_corpus plan --config lora.example.toml
python -m scripts.run_lora_corpus run --run runs/lora-franklin-smoke
python -m scripts.run_lora_corpus generate --run runs/lora-franklin-smoke \
  --author benjamin-franklin--the-autobiography-of-benjamin-franklin \
  --prompt 'When I think back on the choices that shaped my life, I' --max-new-tokens 64
python -m scripts.run_lora_corpus generate --run runs/lora-franklin-smoke \
  --base --prompt 'When I think back on the choices that shaped my life, I' --max-new-tokens 64
```

`plan` records selected training chunks, actual token counts, data hashes, checkpoint revision, and settings before loading weights. `run` saves an independent PEFT adapter and a `training.json` loss trace under `adapters/<book-id>/` and skips completed adapters on restart. `generate` uses greedy continuation of the exact supplied prefix. Keep the prefix and token limit fixed when comparing outputs.

## Working recipe

- Each author starts from a fresh copy of the same frozen Qwen3-4B checkpoint. Only the LoRA parameters on attention `q_proj` and `v_proj` train. Each adapter learns next-token prediction from its author’s training text.
- Use rank 8, alpha 32 (`alpha / rank = 4`), dropout 0.05, AdamW at `4e-4`, and one pass with one optimizer step per selected chunk.
- Keep the existing contiguous 90/10 train/test split and chunks of up to 512 tokens. The planner samples whole chunks from across the training split with a fixed seed, restores book order, and records the resulting token counts. Held-out chunks stay fixed. For the full 50-book experiment, copy the config to a new filename and output path, omit `authors`, and replace `training_token_cap` with `full_training_split = true`. This selects every trainable chunk in each training split.

## Evidence for the recipe

1. **Learning rate and scale.** On Franklin and Beers, we screened settings one at a time, then ran a factorial comparison of learning rate (`2e-4` vs. `4e-4`), rank (8 vs. 16), and scale (`alpha / rank` of 2 vs. 4), with a 6,500-token training cap. On a separate confirmation set of development passages, moving from the rank-8 baseline to the working rank-8 recipe raised mean target NLL gain from 0.306 to 0.372 nats/token and selectivity from 0.026 to 0.087. Rank 16 at the higher rate and scale led that two-author comparison (0.378 gain, 0.113 selectivity).
2. **Rank.** On Baldwin, Didion, McConaughey, Noah, and Sacks, we compared ranks 8 and 16 at the same scale and learning rate, with seed 42, a 20,000-token cap, and one pass. Each adapter was scored on four reserved development blocks from its own book and four from each of two control books. A block had 512 context tokens followed by 128 scored tokens in one forward pass. These development scores use a different context protocol from the final rolling scorer.

| Rank / alpha | Mean target NLL gain (nats/token) | Mean selectivity (nats/token) | Mean AUROC |
|---|---:|---:|---:|
| 8 / 32 | 0.3064 | 0.0983 | 0.7750 |
| 16 / 64 | 0.3040 | 0.1066 | 0.8438 |

NLL gain is frozen-base NLL minus adapter NLL. Selectivity subtracts mean control-book gain from target-book gain. AUROC measures how well per-block gains distinguish target from control passages. Rank 8 gives nearly the same target NLL gain with half as many trainable LoRA parameters at the same projections. Rank 16 did better on both specificity measures. We are using rank 8 as the smaller working recipe based on this development tradeoff. The pilots used small development samples from one checkpoint and one training seed.

Dropout 0.05, AdamW, attention query/value projections, and one pass were fixed throughout these comparisons. Query/value targeting limits the scope of the update, and one pass keeps token exposure easy to account for. The pilot did not compare dropout, optimizers, target modules, or pass counts.

Local evidence to share with the handoff includes the registrations and result summaries in `runs/franklin-beers-lora-factorial/` and `runs/original-five-rank-pilot/`. The five-author summary also contains text generations. Share aggregate metrics separately if the rest of the run artifacts are kept local.

## What the team can reuse

- `twin/data.py` loads the shared tokenized corpus and held-out score ranges. `twin/models.py` loads the pinned checkpoint and tokenizer. These are shared across methods.
- `twin/lora.py` and `scripts/run_lora_corpus.py` are the LoRA training and prompting entry points. The rank pilot, sweep, and draft audit scripts are development tools. The handoff workflow uses the corpus launcher alone.

Share the code, example configuration, and tests in Git. Transfer the approved tokenized bundle and any needed run artifacts separately. Keep `plan.json` together with the adapter directories so recipients can identify exactly what was trained.
