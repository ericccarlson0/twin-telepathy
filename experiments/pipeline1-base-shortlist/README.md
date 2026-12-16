# pipeline1-base-shortlist

**Status:** complete

**Procedure:** pipeline1-base's answer step again, unchanged (Qwen/Qwen3-4B-Base, Q/A prompts, all three methods, no repetition penalty), on the 14 questions of `questions/local-shortlist-questions.txt` (not answered in pipeline1-base), for all 50 books. Nothing is fit again: only the answer step runs, with `runs/pipeline1-base/{stats,lora}` and `data/memoirs-base` in place.

```sh
mkdir -p runs/pipeline1-base-shortlist && uv run python scripts/answer.py --config experiments/pipeline1-base-shortlist/run.toml --all \
  2>&1 | tee runs/pipeline1-base-shortlist/pipeline.log
```

**Outputs:** `runs/pipeline1-base-shortlist/`, kept in `gs://e4705-twin-results/runs/pipeline1-base-shortlist/`.

## Costs

Ran 2026-12-15 at `ff2f777` on GCP VM `e4705-twin-us-central1` (us-central1-a): g2-standard-4, 1× NVIDIA L4 (24 GB), 100 GB pd-balanced, about $0.75/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. The two runs shared the VM, one after the other (pipeline1-shortlist, then pipeline1-base-shortlist); VM up 20:52Z–02:18Z (5 h 26 min), about $4 for both. Run 2026-12-15T23:31Z–2026-12-16T02:18Z (2 h 47 min, exit 0).

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| answer: weight (base, 50 × random and contrastive) | 0:51:57 | 10.9 / 20.9 GB |
| answer: activation (L16 s3, 50 × random and contrastive) | 0:47:11 | 10.9 / 20.9 GB |
| answer: lora (50 × adapter) | 1:05:13 | 10.9 / 20.9 GB |
