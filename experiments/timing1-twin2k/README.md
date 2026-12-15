# timing1-twin2k

**Status:** exploratory

**Procedure:** the full pipeline on Twin-2K at the pipeline1-twin2k config (activation steering at L16, strength 3), on 5 targets (the first 5 of the panel), to time each step and estimate the full run. The stats are fit for all 686 people in the bundle, which every target needs; on the same machine, pipeline1-twin2k then reads them from the cache (`.cache/stats`).

```sh
python -m twin.survey_prep data/twin2k-choice
mkdir -p runs/timing1-twin2k && scripts/pipeline.sh experiments/timing1-twin2k/run.toml \
  --target 1000 1022 1059 1065 1070 \
  2>&1 | tee runs/timing1-twin2k/pipeline.log
```

**Outputs:** `runs/timing1-twin2k/`.

## Costs
