# Decisions for consolidation of methods into main branch (activation steering + weight steering + LoRA)

## Data view and statistics

**D1. Context for each training chunk.**
We should see the previous chunk as context as in `main` (`2ebb9e8`). To that end, we should add an option to use masked labels for LoRA (weight steering and activation steering will use statistics extracted from the same forward pass, so they will have the same context for each training chunk anyways).

**D2. How the activation mean is averaged.**
We should average over tokens (over all train tokens), not over chunks; this falls out of the shared stats for free.
And the contrast should be each book minus the unweighted mean of the other books.

**D3. Normalizing activation vectors.** 
We should rescale each author's vector to the same size (but allow this to be configurable, toggled on or off), to the mean norm across authors at that layer.

**D4. Use one setting for every target, or the best per target.**
We should use one setting for every target; but allow a configurable sweep of layers and strengths (we are thinking of trying two-by-two: two layers, two strengths, such as L16/L24 and 3/4).
No need to codify the picking of the best (layer, alpha) for e.g. activation steering as part of the pipeline.

**D5. Numerical precision.**
The model should be 16-bit quantized. The default should be bf16, not fp32.

**D6. Input tokens for activation steering.**
We should use the bundle's token ids directly (instead of re-tokenizing for each method).

**D7. Keys.**
We should key by book ID (not e.g. author slug).

**D8. How much training data each target gets.**
The full text (full memoir) should be used for each author. No need to "equalize across authors".

## LoRA

**D9. LoRA recipe defaults disagree within the branch.**
Use *rank 8, alpha 32, lr 4e-4, dropout 0.05*, but add the hyperparameters to the pipeline config.

## Answering questions

**D10. Generation protocol** (this matters most for comparing methods).

We should sample greedy and cut off answers at 1024 new tokens (raised from 512, which over half of the answers hit); truncation beyond that is accepted. We can use the bare question for now.

**D11. Question set.**
`questions/questions.txt` (24, used in all main runs) and Nicole's 15 situational questions (DEV 10 / FINAL 5, two of the DEV questions used as "anchors" to detect collapse). And no need for a dev/test split of questions.

## Evaluation

**D12. Sanity check (metrics and NLL scoring protocol).**
For the sanity-check, we should use held-out NLL, with the previous chunk as context; report the target delta, selectivity against the other books, and AUROC, compared with a random-mask control. Note that these sanity checks are not the true/primary 'evaluation' of the method; those are the questions which are answered at the end.

**D16. Random control.**
One random control for every book, for both weight steering (random masks) and activation steering (a random direction with the vector's norm). The random control is answered (in the sanity check, evaluated) once and reused for every target.

## Infrastructure

**D13. Bundle format and prep tool.**
`memoir_prep` tokenizes from `draft.txt`, and records per-file hashes in `summary.json`.

**D14. Dependencies.**
- `peft`: a core dependency
- The `cuda` extra (commented it out on purpose)

**D15. What fitting saves, and how runs are recorded.**
`main` (`2ebb9e8`) caches stats only, derives masks and vectors when needed, and records runs with `RunLogger` (`config.json`, `events.jsonl`, `data.json`); we should have a file for the training plan/config as well, though.
No need to save dense weight deltas and vectors which can be re-derived when needed.

## Gradient-Aligned Activation Steering

**D17. Another Activation Steering Method (GAAS).**
We add gradient-aligned activation steering (GAAS; [arXiv:2612.10211](https://arxiv.org/abs/2612.10211)) beside weight steering, activation steering and LoRA. A book's steering vector is its gradient direction, projected onto a principal subspace of its activations and rescaled to the norm of its difference-of-means vector. Once the steering vector is extracted, GAAS is steered exactly as activation steering is (same layers, strengths and normalization). The difference-of-means vectors come from the shared stats and can be reused.

**D18. Gradient Objective: Contrastive.**
The gradient of the book's token log-likelihood (the tokens counted in the stats) with respect to a vector added to the steered layer's output at every position, averaged over tokens, minus the unweighted mean of the other books'. This is the analog of the "multiple-choice logit margin" in the GAAS paper; the contrast removes the generic direction.

**D19. Subspace: Within-Book Chunks.**
The top-k principal directions of the book's per-chunk mean activations (each chunk's counted tokens), centered; these are the "centered contrastive differences" of the paper (up to the other books' mean, which centering removes). Superseded as the default by D23 (`gaas.subspace = "chunks"`).

**D20. Projection Rank.**
k = 16 and k = 32, each answered as its own condition set. The paper selects k on a validation set; we have none.

**D22. GAAS on Twin-2K: Paired Subspace, Targets as the Contrast Set.**
On a survey bundle, with `gaas.subspace = "chunks"`, the subspace is the top-k principal directions of the target's per-question differences: their activation at their answer (repeated answers to a question averaged) minus the unweighted mean of the others' to the same question (paired by the question's tokens; questions no one else answered are dropped), centered. The contrast set (gradient, subspace and difference-of-means norm) is the bundle's targets (each target against the other 63); GAAS needs gradients for the 64 targets only.

**D23. Subspace: Discriminant (Default).**
The within-book subspace (D19) did not work well enough. (To center the book's chunk means is to remove the book's mean; the within-book subspace (D19) holds the book's topic variation, for the most part, and excludes the direction that sets it apart.) By default (`gaas.subspace = "discriminant"`; for a survey bundle too, over its targets), the subspace is instead the top-k discriminant directions of all the books' chunk means, (shared by every book): the generalized eigenvectors of the between-book scatter (of the book means, unweighted) against the within-book scatter (each book's chunk covariance, averaged unweighted), shrunk toward its mean eigenvalue by `gaas.shrinkage` = 0.1 (0: LDA; 1: the principal directions of the book means). The discriminant method can reuse the chunk means of the gradient pass. In an offline screen at layer 16, shrinkage 0.1 to 0.3 did best, and the vectors stay nearly orthogonal to the difference-of-means vectors.

## Weight Steering

**D21. Graded Edit Strength.**
As an option (`weight.graded`), each selected weight is edited in proportion to its score instead of by one shared alpha/beta: `W *= 1 + alpha * w` (amplified) and `W *= max(0, 1 - beta * w)` (suppressed), where `w = |A_ij|` normalized to mean 1 per layer and tail (the mean change per weight matches the uniform edit). The selection (top rho, sign-aware, standardized) is unchanged.
