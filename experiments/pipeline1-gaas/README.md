# pipeline1-gaas

**Status:** complete

**Procedure:** gradient-aligned activation steering (GAAS, D17–D20 in `DECISIONS.md`) with pipeline1's settings (Qwen/Qwen3-4B, the chat template, no repetition penalty), at k = 16, L16, strength 3 only (as pipeline1-base), on all 53 questions (`questions.txt`, `situational-questions.txt` and `local-shortlist-questions.txt`), for all 50 books; with the unsteered answers again, and no random control of its own (pipeline1's and pipeline1-shortlist's L16 s3 random-direction answers are the same control). Nothing is fit again: pipeline1's stats are in the cache, and so are the gradients of the timing run timing1-gaas (its layer 16, from a pass over layers 16 and 24, re-keyed for layer 16 alone; the gradient at layer 16 does not depend on the other layer).

```sh
mkdir -p runs/pipeline1-gaas && uv run python scripts/answer.py --config experiments/pipeline1-gaas/run.toml --method gaas --all \
  2>&1 | tee runs/pipeline1-gaas/pipeline.log
```

**Outputs:** `runs/pipeline1-gaas/`, kept in `gs://e4705-twin-results/runs/pipeline1-gaas/`.

## Costs

Ran 2026-12-16 at `c9828c9` on GCP VM `e4705-twin-gaas` (us-east4-a): g2-standard-4, 1× NVIDIA L4 (24 GB), 200 GB pd-balanced, about $0.75/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. The VM first ran timing1-gaas (unregistered: timing1's two books, k = 16 and 32, L16/L24 × s3/s4, with the gradient pass over all 50 books), then this run; VM up 04:02Z–07:31Z (3 h 29 min), about $2.70 for both. Run 06:06Z–07:31Z (1 h 25 min, exit 0).

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| timing1-gaas: gradient pass (50 books, L16 and L24, batch 2) | 1:34:12 | 14.8 / 21.8 GB |
| GAAS vectors (gradients from the cache) | 0:00:15 | 15.5 / 21.8 GB |
| answer: gaas (k = 16, L16 s3, 50 × base and contrastive) | 1:22:24 | 15.5 / 21.8 GB |

The GAAS vectors are nearly orthogonal to the difference-of-means vectors: their mean cosine (`cos_dim`) is 0.094 at L16 (0.103 at L24 in timing1-gaas; 0.091 / 0.106 at k = 32).
