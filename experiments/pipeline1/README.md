# pipeline1

**Status:** registered

**Procedure:** the full pipeline (fit, then answer with all three methods) at the defaults, on all 50 books. The stats are timing1's (`.cache/stats`, the same cache key), so `fit_stats` reads them from the cache.

```sh
mkdir -p runs/pipeline1 && scripts/pipeline.sh experiments/pipeline1/run.toml --all \
  2>&1 | tee runs/pipeline1/pipeline.log
```

**Outputs:** `runs/pipeline1/` (each run dir's `config.json` records the full config, the commit, the GPUs and the library versions; `events.jsonl` the times and peak GPU memory).

## Costs

