# pipeline1-base-s4

**Status:** complete

**Procedure:** difference-of-means activation steering at L16 with strength 4 (pipeline1-base, pipeline1-base-shortlist and pipeline1-base-rp used strength 3), with pipeline1-base's other settings (Qwen/Qwen3-4B-Base, Q/A prompts, normalized vectors, no repetition penalty), on all 53 questions (`questions.txt`, `situational-questions.txt` and `local-shortlist-questions.txt`), for all 50 books; with the unsteered answers again and the random-direction control at strength 4 (answered once, shared by every book). Nothing is fit again: only the answer step runs, with `runs/pipeline1-base/stats` and `data/memoirs-base` in place.

```sh
mkdir -p runs/pipeline1-base-s4 && uv run python scripts/answer.py --config experiments/pipeline1-base-s4/run.toml --method activation --all \
  2>&1 | tee runs/pipeline1-base-s4/pipeline.log
```

**Outputs:** `runs/pipeline1-base-s4/`, kept in `gs://e4705-twin-results/runs/pipeline1-base-s4/`.

## Costs

Ran 2026-12-16 at `9c2e524` on GCP VM `e4705-twin-s4` (asia-east1-b; no L4 capacity in any US or European zone that day): g2-standard-4, 1× NVIDIA L4 (24 GB), 100 GB disk, about $0.75/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. VM up about 16:58Z–18:36Z (about 1 h 40 min), about $1.30; the VM uploaded the run to the bucket and stopped itself. Run 17:02Z–18:35Z (1 h 33 min, exit 0).

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| answer: activation (L16 s4, random once, 50 × contrastive) | about 1:33 (about 110 s per book) | 15.4 / 21.8 GB |

601 of the 2,650 steered answers hit the 1,024-token limit (23%), against 395 at strength 3 (pipeline1-base and pipeline1-base-shortlist, 15%); the random control 16 of 53 (6 at strength 3), the unsteered answers 4 of 53.
