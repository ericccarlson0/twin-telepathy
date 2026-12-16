# pipeline1-base-graded

**Status:** complete

**Procedure:** weight steering with the graded edit (D21 in `DECISIONS.md`; each selected weight's strength proportional to its score) with pipeline1-base's settings (Qwen/Qwen3-4B-Base, Q/A prompts, rho = 0.01, alpha = beta = 0.1, no repetition penalty), on all 53 questions (`questions.txt`, `situational-questions.txt` and `local-shortlist-questions.txt`), for all 50 books; with the unsteered answers again, and no random control of its own (grading leaves the selected weights unchanged, so pipeline1-base's and pipeline1-base-shortlist's random-mask answers are the same control). Nothing is fit again: only the answer step runs, with `runs/pipeline1-base/stats` and `data/memoirs-base` in place.

```sh
mkdir -p runs/pipeline1-base-graded && uv run python scripts/answer.py --config experiments/pipeline1-base-graded/run.toml --method weight --all \
  2>&1 | tee runs/pipeline1-base-graded/pipeline.log
```

**Outputs:** `runs/pipeline1-base-graded/`, kept in `gs://e4705-twin-results/runs/pipeline1-base-graded/`.

## Costs

Ran 2026-12-16 at `a8a1390` on GCP VM `e4705-twin-graded` (us-east4-a): g2-standard-4, 1× NVIDIA L4 (24 GB), 100 GB pd-balanced, about $0.75/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. VM up 14:45Z–16:26Z (about 1 h 40 min), about $1.30; the VM uploaded the run to the bucket and stopped itself. Run 14:48Z–16:25Z (1 h 37 min, exit 0).

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| answer: weight (graded, 50 × base and contrastive) | about 1:37 | 16.9 / 21.8 GB |

291 of the 2,650 graded answers hit the 1,024-token limit, against 183 for the uniform edit (pipeline1-base and pipeline1-base-shortlist) and 4 of 53 unsteered; at the same alpha and beta, the graded edit is about 30% larger (mean relative Frobenius change per layer 0.040, against 0.031, on two books).
