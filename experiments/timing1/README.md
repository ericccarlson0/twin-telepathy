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

