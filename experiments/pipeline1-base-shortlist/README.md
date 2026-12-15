# pipeline1-base-shortlist

**Status:** registered

**Procedure:** pipeline1-base's answer step again, unchanged (Qwen/Qwen3-4B-Base, Q/A prompts, all three methods, no repetition penalty), on the 14 questions of `questions/local-shortlist-questions.txt` (not answered in pipeline1-base), for all 50 books. Nothing is fit again: only the answer step runs, with `runs/pipeline1-base/{stats,lora}` and `data/memoirs-base` in place.

```sh
mkdir -p runs/pipeline1-base-shortlist && uv run python scripts/answer.py --config experiments/pipeline1-base-shortlist/run.toml --all \
  2>&1 | tee runs/pipeline1-base-shortlist/pipeline.log
```

**Outputs:** `runs/pipeline1-base-shortlist/`, kept in `gs://e4705-twin-results/runs/pipeline1-base-shortlist/`.

## Costs
