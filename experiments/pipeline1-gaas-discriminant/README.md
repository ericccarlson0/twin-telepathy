# pipeline1-gaas-discriminant

**Status:** complete

**Procedure:** pipeline1-gaas with the discriminant subspace (D23 in `DECISIONS.md`), as pipeline1-base-gaas-discriminant on the post-trained model: gradient-aligned activation steering on Qwen/Qwen3-4B with pipeline1's settings (the chat template, no repetition penalty), each book's contrastive gradient projected onto the top-k discriminant directions of all 50 books' chunk means at layer 16 (shrinkage 0.1), at k = 16 and k = 32 (D20; each its own condition set), L16, strength 3, on all 53 questions (`questions.txt`, `situational-questions.txt` and `local-shortlist-questions.txt`), for all 50 books; with the unsteered answers again, and no random control of its own (pipeline1's and pipeline1-shortlist's L16 s3 random-direction answers are the same control). Nothing is fit again: pipeline1-gaas's `stats/` holds pipeline1's stats and the layer-16 gradients (with their chunk means), and is the cache.

```sh
mkdir -p runs/pipeline1-gaas-discriminant && uv run python scripts/answer.py --config experiments/pipeline1-gaas-discriminant/run.toml --method gaas --all \
  2>&1 | tee runs/pipeline1-gaas-discriminant/pipeline.log
```

**Outputs:** `runs/pipeline1-gaas-discriminant/`, kept in `gs://e4705-twin-results/runs/pipeline1-gaas-discriminant/`.

## Costs

Ran 2026-12-17 at `407801c` on GCP VM `e4705-twin-gaas-disc` (us-central1-c): g2-standard-4, 1× NVIDIA L4 (24 GB), 100 GB pd-balanced, about $0.75/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. VM up 02:41Z–05:21Z (2 h 40 min), about $2.00. Run 02:44Z–05:20Z (exit 0, all 50 books done at both k).

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| GAAS vectors (stats and gradients from the cache) | 0:00:18 | 15.5 / 21.8 GB |
| answer: gaas (k = 16, L16 s3, 50 × base and contrastive) | 1:16:07 | 15.5 / 21.8 GB |
| answer: gaas (k = 32, L16 s3, 50 × base and contrastive) | 1:17:53 | 15.5 / 21.8 GB |

The discriminant GAAS vectors are nearly orthogonal to the difference-of-means vectors: their mean cosine (`cos_dim`) at L16 is 0.064 at k = 16 and 0.075 at k = 32 (0.094 in pipeline1-gaas; 0.202 and 0.216 on Base, in pipeline1-base-gaas-discriminant). 63 (k = 16) and 69 (k = 32) of the 2,650 GAAS answers hit the 1,024-token limit, against 68 in pipeline1-gaas and 1 of the 2,650 unsteered.
