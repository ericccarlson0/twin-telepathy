# pipeline1-rp

**Status:** complete

**Procedure:** pipeline1's answers again (Qwen/Qwen3-4B, the chat template), with a repetition penalty of 1.1 (`answer.repetition_penalty`), for all 50 books; activation steering at L16, strength 3 only. Nothing is fit again: the stats are pipeline1's (`cache_dir = "runs/pipeline1/stats"`) and so are the LoRA adapters (`lora.run_dir = "runs/pipeline1/lora"`), so the answer step alone runs, with `runs/pipeline1/{stats,lora}` and `data/memoirs` in place.

```sh
mkdir -p runs/pipeline1-rp && uv run python scripts/answer.py --config experiments/pipeline1-rp/run.toml --all \
  2>&1 | tee runs/pipeline1-rp/pipeline.log
```

**Outputs:** `runs/pipeline1-rp/`, kept in `gs://e4705-twin-results/runs/pipeline1-rp/`.

## Costs

Ran 2026-12-15 at `dc64e89` on RunPod pod `5tymlpm1j74yau`: 1× NVIDIA A100-SXM4-80GB, Secure Cloud, US-KS-2, $2.19/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. Pod up 20:12–21:55Z (1 h 44 min, about $3.80; about 15 min of it a failed setup, a repo bundle without a checked-out branch); answer step about 20:28–21:42Z (exit 0). Stats were read from `runs/pipeline1/stats` (all 50 cache hits).

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| answer: weight (base, random once, 50 × contrastive) | about 0:27 | 14.7 / 78.7 GB |
| answer: activation (L16 s3: random once, 50 × contrastive) | 0:20:44 | 14.7 / 78.7 GB |
| answer: lora (50 × adapter) | 0:26:31 | 14.7 / 78.7 GB |
