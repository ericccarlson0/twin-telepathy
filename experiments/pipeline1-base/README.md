# pipeline1-base

**Status:** registered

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
