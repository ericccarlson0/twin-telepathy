# pipeline1-base-rp

**Status:** complete

**Procedure:** pipeline1-base's answers again (Qwen/Qwen3-4B-Base, Q/A prompts), with a repetition penalty of 1.1 (`answer.repetition_penalty`), for all 50 books; activation steering at L16, strength 3 only. Nothing is fit again: the stats are pipeline1-base's (`cache_dir = "runs/pipeline1-base/stats"`) and so are the LoRA adapters (`lora.run_dir = "runs/pipeline1-base/lora"`), so the answer step alone runs, with `runs/pipeline1-base/{stats,lora}` and `data/memoirs-base` in place.

```sh
mkdir -p runs/pipeline1-base-rp && uv run python scripts/answer.py --config experiments/pipeline1-base-rp/run.toml --all \
  2>&1 | tee runs/pipeline1-base-rp/pipeline.log
```

**Outputs:** `runs/pipeline1-base-rp/`, kept in `gs://e4705-twin-results/runs/pipeline1-base-rp/`.

## Costs

Ran 2026-12-15 at `dc64e89` on RunPod pod `p4mn36p7no9sa6`: 1× NVIDIA A100-SXM4-80GB, Secure Cloud, US-MD-1, $2.19/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. Answer step 20:29:45–23:17:55Z (2 h 48 min, exit 0); the host's CPU was contended until about 22:10Z (load about 60, the GPU often idle), which slowed the weight step about 4× against pipeline1-rp's pod. Pod up 20:12Z–00:47Z (4 h 35 min, about $10; about 15 min of it a failed setup, and about 1.5 h idle after the run before it was fetched and deleted). Stats were read from `runs/pipeline1-base/stats`.

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| answer: weight (base, random once, 50 × contrastive) | about 1:43 | 15.1 / 78.7 GB |
| answer: activation (L16 s3: random once, 50 × contrastive) | 0:27:39 | 15.1 / 78.7 GB |
| answer: lora (50 × adapter) | 0:37:05 | 15.1 / 78.7 GB |
