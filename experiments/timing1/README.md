# timing1

**Status:** exploratory

**Procedure:** the full pipeline (fit, then answer with all three methods) at the defaults, on the smallest and the largest book (43k and 370k tokens); the stats are fit for all 50 books, which every target needs.

```sh
mkdir -p runs/timing1 && scripts/pipeline.sh experiments/timing1/run.toml \
  --target ben-barres--the-autobiography-of-a-transgender-scientist katharine-graham--personal-history \
  2>&1 | tee runs/timing1/pipeline.log
```

**Outputs:** `runs/timing1/` (each run dir's `config.json` records the full config, the commit, the GPUs and the library versions; `events.jsonl` the times and peak GPU memory).

## Costs

Ran 2026-12-14 at `4ee930d` on RunPod pod `1tyrldvwzsb05p`: 1× RTX PRO 6000 Blackwell Server Edition (96 GB), Secure Cloud, EUR-IS-2, $2.69/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. Pod up 02:41–03:17Z (36 min, about $1.60); pipeline 02:44–03:14Z (29.5 min, exit 0).

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| fit_stats (all 50 books, 6.35M tokens) | 15:00 | 8.8 / 13.9 GB |
| train_lora (43k + 370k tokens; 108 + 859 steps) | 3:30 | 9.5 / 23.2 GB |
| answer_weight (base, random once, 2 × contrastive) | 2:26 | 15.0 / 94.2 GB |
| answer_activation (base, 4 random once, 2 × 4 contrastive) | 6:36 | 13.4 / 94.2 GB |
| answer_lora (base, 2 × adapter) | 1:57 | 13.4 / 94.2 GB |

