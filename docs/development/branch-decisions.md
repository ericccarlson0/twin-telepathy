# Historical branch integration decisions

These notes record the original branch settings. See [team decisions](../../DECISIONS.md) and the [experiment registry](../../EXPERIMENTS.md) for later configurations.

## LoRA (Ray)

- One adapter per book, trained from a fresh copy of the frozen Qwen3-4B.
- Targets **q_proj and v_proj only**.
- Rank 8, alpha 32 (scale 4), dropout 0.05, AdamW at lr 4e-4.
- **One pass**, batch size 1, one optimizer step per chunk, in book order, no warmup or schedule. bf16 with gradient checkpointing.
- Vanilla next-token loss (no chat format, no questions).

## Activation Steering (Nicole)

- The vector is the book's mean residual stream at decoder layer L's output, minus the unweighted mean over the other authors. It is added at **every position** (prompt and generated tokens).
- Explored layers 10 to 32 and strengths 0.5 to 8.
