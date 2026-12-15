# pipeline1-shortlist

**Status:** registered

**Procedure:** pipeline1's answer step again (Qwen/Qwen3-4B, the chat template, all three methods, no repetition penalty), but with activation steering at L16, strength 3 only (as pipeline1-base), on the 14 questions of `questions/local-shortlist-questions.txt` (not answered in pipeline1), for all 50 books. Nothing is fit again: only the answer step runs, with `runs/pipeline1/{stats,lora}` and `data/memoirs` in place.

```sh
mkdir -p runs/pipeline1-shortlist && uv run python scripts/answer.py --config experiments/pipeline1-shortlist/run.toml --all \
  2>&1 | tee runs/pipeline1-shortlist/pipeline.log
```

**Outputs:** `runs/pipeline1-shortlist/`, kept in `gs://e4705-twin-results/runs/pipeline1-shortlist/`.

## Costs
