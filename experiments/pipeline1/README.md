# pipeline1

**Status:** complete

**Procedure:** the full pipeline (fit, then answer with all three methods) at the defaults, on all 50 books. The stats are timing1's (`.cache/stats`, the same cache key), so `fit_stats` reads them from the cache.

```sh
mkdir -p runs/pipeline1 && scripts/pipeline.sh experiments/pipeline1/run.toml --all \
  2>&1 | tee runs/pipeline1/pipeline.log
```

**Outputs:** `runs/pipeline1/`, kept in `gs://e4705-twin-results/runs/pipeline1/` (each run dir's `config.json` records the full config, the commit, the GPUs and the library versions; `events.jsonl` the times and peak GPU memory).

## Costs

Ran 2026-12-14 at `93d0e12` on GCP VM `e4705-twin-northamerica-northeast2` (northamerica-northeast2-a): g2-standard-4, 1× NVIDIA L4 (24 GB), 100 GB pd-balanced, about $0.75/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. VM up from 03:49Z; pipeline 04:20–14:53Z (10 h 32 min, exit 0), about $8 to the end of the run.

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| fit_stats (all 50 books, from the cache) | 0:25 | 7.5 / 7.5 GB |
| train_lora (50 adapters) | 2:44:13 | 9.5 / 21.8 GB |
| answer_weight (base, random once, 50 × contrastive) | 1:21:40 | 15.2 / 21.8 GB |
| answer_activation (base, 4 random once, 50 × 4 contrastive) | 5:01:52 | 13.4 / 21.8 GB |
| answer_lora (base, 50 × adapter) | 1:24:06 | 13.4 / 21.8 GB |

## Prompt activations (captured afterwards)

pipeline1 ran before activation capture existed, so its prompt activations were captured afterwards by a separate capture-only run (not registered): the residual stream after layer 24 at the 39 question prompts, before any answer token, for every pipeline1 condition (`answer.generate=false`; the capture code, uncommitted at the time, was committed as `c00d2cc`).

```sh
scripts/answer.py --all --set run_root="runs/acts1" lora.run_dir="runs/pipeline1/lora" answer.generate=false
```

Ran 2026-12-14 16:52–17:01Z (exit 0) on GCP VM `e4705-twin-us-east4` (us-east4-c, the same machine type; no L4 capacity in northamerica-northeast2). Its 150 run dirs (`<method>_activations_<book>`) and log (`activations.log`) were moved from `runs/acts1` into `runs/pipeline1/`, along with the similarity analyses on them (`runs/pipeline1/similarity/`).
