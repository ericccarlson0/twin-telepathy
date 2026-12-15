# pipeline1-twin2k

**Status:** registered

**Procedure:** pipeline1 on Twin-2K-500 people instead of memoirs, with activation steering at L16, strength 3 only (as pipeline1-base); otherwise the pipeline1 parameterization (`Qwen/Qwen3-4B`, the chat template, the 39 open questions).

- Data: `python -m twin.survey_prep data/twin2k-choice`: the stats set (a seeded third of the 2,058 people, 686) and the targets (a seeded 64-person panel of the stats set; the panel of the earlier Twin-2K runs); choice answers only (single choice, multiple choice, matrix rows), one sequence per answer (the question, then its letter); no held-out items.
- Fit: stats for all 686 people at the answer tokens (the contrast pool for weight steering, and the other people's mean for the steering vectors); a LoRA adapter for each target, one step per answer, trained on the answer token only.
- Answer: the 39 open questions with each method, for each of the 64 targets (`--all`).

```sh
python -m twin.survey_prep data/twin2k-choice
mkdir -p runs/pipeline1-twin2k && scripts/pipeline.sh experiments/pipeline1-twin2k/run.toml --all \
  2>&1 | tee runs/pipeline1-twin2k/pipeline.log
```

The answer step holds all 686 people's stats in memory (about 15 MB each, so about 10 GB): use a machine with at least 32 GB of RAM (e.g. g2-standard-8).

**Outputs:** `runs/pipeline1-twin2k/`, kept in `gs://e4705-twin-results/runs/pipeline1-twin2k/`.

## Costs
