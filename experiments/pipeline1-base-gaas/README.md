# pipeline1-base-gaas

**Status:** complete

**Procedure:** pipeline1-gaas on Qwen/Qwen3-4B-Base: gradient-aligned activation steering (GAAS, D17–D20 in `DECISIONS.md`) with pipeline1-base's settings (Q/A prompts, no repetition penalty), at k = 16, L16, strength 3, on all 53 questions (`questions.txt`, `situational-questions.txt` and `local-shortlist-questions.txt`), for all 50 books; with the unsteered answers again, and no random control of its own (pipeline1-base's and pipeline1-base-shortlist's L16 s3 random-direction answers are the same control). The difference-of-means stats are pipeline1-base's (in the cache); the gradient pass (layer 16, all 50 books) runs first, as none exists for Qwen3-4B-Base.

```sh
mkdir -p runs/pipeline1-base-gaas && uv run python scripts/answer.py --config experiments/pipeline1-base-gaas/run.toml --method gaas --all \
  2>&1 | tee runs/pipeline1-base-gaas/pipeline.log
```

**Outputs:** `runs/pipeline1-base-gaas/`, kept in `gs://e4705-twin-results/runs/pipeline1-base-gaas/`.

## Costs

Ran 2026-12-16 at `b438fa9` (now `82e2acb`; `subspace = "chunks"` was added to `run.toml` afterwards, in `6896c29`, to keep this run's subspace) on GCP VM `e4705-twin-base-gaas` (asia-east1-b; every US and EU L4 zone tried was out of stock): g2-standard-4, 1× NVIDIA L4 (24 GB), 100 GB pd-balanced, about $0.75/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. VM up 19:04Z–22:16Z for this run (3 h 12 min), about $2.40; the VM then ran pipeline1-base-gaas-discriminant. Run 19:07Z–22:16Z (exit 0, all 50 books done).

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| gradient pass (50 books, L16, batch 2) and GAAS vectors | 1:36:34 | 15.4 / 21.8 GB |
| answer: gaas (k = 16, L16 s3, 50 × base and contrastive) | about 1:29 | 15.4 / 21.8 GB |

The GAAS vectors are nearly orthogonal to the difference-of-means vectors, though less so than on Qwen3-4B: their mean cosine (`cos_dim`) is 0.189 at L16 (0.094 in pipeline1-gaas). 302 of the 2,650 GAAS answers hit the 1,024-token limit, against 395 for difference-of-means steering at L16 s3 (pipeline1-base and pipeline1-base-shortlist) and 4 of 53 unsteered.
