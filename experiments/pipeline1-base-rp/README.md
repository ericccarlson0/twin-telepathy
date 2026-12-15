# pipeline1-base-rp

**Status:** registered

**Procedure:** pipeline1-base's answers again (Qwen/Qwen3-4B-Base, Q/A prompts), with a repetition penalty of 1.1 (`answer.repetition_penalty`), for all 50 books; activation steering at L16, strength 3 only. Nothing is fit again: the stats are pipeline1-base's (`cache_dir = "runs/pipeline1-base/stats"`) and so are the LoRA adapters (`lora.run_dir = "runs/pipeline1-base/lora"`), so the answer step alone runs, with `runs/pipeline1-base/{stats,lora}` and `data/memoirs-base` in place.

```sh
mkdir -p runs/pipeline1-base-rp && uv run python scripts/answer.py --config experiments/pipeline1-base-rp/run.toml --all \
  2>&1 | tee runs/pipeline1-base-rp/pipeline.log
```

**Outputs:** `runs/pipeline1-base-rp/`, kept in `gs://e4705-twin-results/runs/pipeline1-base-rp/`.

## Costs
