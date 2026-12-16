# pipeline1-base-gaas-discriminant

**Status:** complete

**Procedure:** pipeline1-base-gaas with the discriminant subspace (D23 in `DECISIONS.md`): gradient-aligned activation steering on Qwen/Qwen3-4B-Base with pipeline1-base's settings (Q/A prompts, no repetition penalty), each book's contrastive gradient projected onto the top-k discriminant directions of all 50 books' chunk means at layer 16 (shrinkage 0.1), at k = 16 and k = 32 (D20; each its own condition set), L16, strength 3, on all 53 questions (`questions.txt`, `situational-questions.txt` and `local-shortlist-questions.txt`), for all 50 books; with the unsteered answers again, and no random control of its own (pipeline1-base's and pipeline1-base-shortlist's L16 s3 random-direction answers are the same control). Nothing is fit again: pipeline1-base's stats and pipeline1-base-gaas's gradients (layer 16) are in the cache; run on the same VM, after pipeline1-base-gaas.

```sh
mkdir -p runs/pipeline1-base-gaas-discriminant && uv run python scripts/answer.py --config experiments/pipeline1-base-gaas-discriminant/run.toml --method gaas --all \
  2>&1 | tee runs/pipeline1-base-gaas-discriminant/pipeline.log
```

**Outputs:** `runs/pipeline1-base-gaas-discriminant/`, kept in `gs://e4705-twin-results/runs/pipeline1-base-gaas-discriminant/`.

## Costs

Ran 2026-12-16 at `22fe659` (now `0037425`) on GCP VM `e4705-twin-base-gaas` (asia-east1-b), right after pipeline1-base-gaas: g2-standard-4, 1× NVIDIA L4 (24 GB), 100 GB pd-balanced, about $0.75/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. VM up 22:16Z–01:04Z for this run (2 h 48 min), about $2.10. Run 22:16Z–01:03Z (exit 0, all 50 books done at both k).

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| GAAS vectors (stats and gradients from the cache) | 0:00:15 | 15.4 / 21.8 GB |
| answer: gaas (k = 16, L16 s3, 50 × base and contrastive) | 1:20:37 | 15.4 / 21.8 GB |
| answer: gaas (k = 32, L16 s3, 50 × base and contrastive) | 1:23:51 | 15.4 / 21.8 GB |

The discriminant GAAS vectors are about as far from the difference-of-means vectors as the within-book ("chunks") ones: their mean cosine (`cos_dim`) at L16 is 0.202 at k = 16 and 0.216 at k = 32 (0.189 in pipeline1-base-gaas). 245 (k = 16) and 232 (k = 32) of the 2,650 GAAS answers hit the 1,024-token limit, against 302 in pipeline1-base-gaas and 4 of 53 unsteered.
