# pipeline1-base

**Status:** complete

**Procedure:** pipeline1 with the base (not post-trained) checkpoint, `Qwen/Qwen3-4B-Base`, on all 50 books, with three changes:
- the questions are prompted as plain text, `Q: <question>\nA:` (`answer.prompt = "qa"`), and the activations are captured at the prompt, up to `A:`, before the answer;
- an answer ends at the next `\nQ:` (or at `<|endoftext|>` or `<|im_end|>`);
- activation steering uses one layer and strength, L16 at strength 3 (the one in pipeline1 that changed the answers with the least degeneration), not the 2 × 2 sweep.

The bundle is the same drafts, prepared for the base checkpoint (its token files are identical to `data/memoirs`'s); the stats and LoRA adapters are fit again.

```sh
for d in data/memoirs/*/; do mkdir -p data/memoirs-base/$(basename $d) && cp $d/draft.txt data/memoirs-base/$(basename $d)/; done
python -m twin.memoir_prep data/memoirs-base --model Qwen/Qwen3-4B-Base
mkdir -p runs/pipeline1-base && scripts/pipeline.sh experiments/pipeline1-base/run.toml --all \
  2>&1 | tee runs/pipeline1-base/pipeline.log
```

**Outputs:** `runs/pipeline1-base/`, kept in `gs://e4705-twin-results/runs/pipeline1-base/` (as pipeline1, plus `activation/vectors.pt` and each condition's prompt activations).

## Costs

Ran 2026-12-14 at `4db056b` on GCP VM `e4705-twin-l4` (europe-west3-a): g2-standard-4, 1× NVIDIA L4 (24 GB), 100 GB pd-balanced, about $0.75/h; torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0. Pipeline 2026-12-14T19:32Z–2026-12-15T03:59Z (8 h 27 min, exit 0), about $7; the VM uploaded the run to the bucket and stopped itself.

| Step | Wall time | Peak GPU memory (allocated / reserved) |
|---|---|---|
| fit_stats (all 50 books, not cached for this checkpoint) | 1:36:23 | 8.8 / 14.0 GB |
| train_lora (50 adapters) | 2:47:45 | 9.5 / 21.8 GB |
| answer: weight (base, 50 × random and contrastive) | 1:24:19 | 15.1 / 21.8 GB |
| answer: activation (L16 s3, 50 × random and contrastive) | 1:15:39 | 15.1 / 21.8 GB |
| answer: lora (50 × adapter) | 1:22:31 | 15.1 / 21.8 GB |

