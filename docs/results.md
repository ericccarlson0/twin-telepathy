# Results and reproducibility notes

## Corpus and intervention configurations

The reviewed Qwen corpus summary contained 50 memoirs (38 EPUB, 8 TXT, and 4 PDF sources), approximately 6.35M usable Qwen tokens, and a median book length of 109,384 tokens. Contiguous 90/10 book splits were prepared at chunk boundaries for held-out likelihood checks; generation-oriented fits used the full available memoir. Context-enabled training uses the previous chunk's tokens as masked context.

The standard LoRA configuration was rank 8, alpha 32, dropout 0.05, AdamW learning rate 0.0004, and query/value projections. The later [two-pass run](../experiments/pipeline1-base-lora-two-pass/README.md) produced 50 adapters and 2,650 personalized responses to 53 prompts. Steering settings and GAAS variants are recorded in the [experiment registry](../experiments/).

The Gemma 3 4B pretrained comparison produced 10,600 personalized responses and 53 shared base responses. 9,209 personalized responses reached the 1,024-token cap. Repetition remained prevalent, which limits the usefulness of Gemma as a voice comparison.

## Judge and representation comparison

The figures on this page use the historical Qwen3-4B-Base Claude export with **50 authors, 39 shared questions, and 30 factors**. For behavioral profiles, five quality/format factors were excluded, leaving 25. This earlier export included one-pass LoRA, difference-of-means activation steering, contrastive weight steering, and the within-book GAAS k16 variant. Later cloud judge exports used a 43-factor rubric; the results here belong to the earlier snapshot.

For each question, Claude scored anonymized answers independently on a shared 0–3 rubric. Subtract the matched unmodified model's score from each personalized score and average across questions to obtain an author profile. For each model and question, subtract the base hidden state from the intervened hidden state at the last prompt token of layer 24. Center those activation changes over the authors, concatenate across the selected questions, and compute author-pair cosine distances. Compare those distances with Euclidean distances in judged response profiles using Spearman rank correlation.

The primary comparison uses disjoint 20- and 19-question sets in both directions. Author IDs were permuted 999 times for the reported permutation checks. The same author cohort appears in both sets.

### Robustness and author matching

![Two panels compare rank correlations before and after removing flagged answers or prompt-dependent factors.](figures/robustness.png)

The answer screen flagged repeated eight-word spans occurring three or more times, or a judge score of 2 or 3 for repetition, incoherence, or template artifacts. The shared screen retained 515 of 950 held-out author–question cells across methods. Each author pair was compared on its shared usable questions. The separate factor-ablation check removed the five factors with the largest share of raw score variation associated with prompt identity on the development questions.

![Profile stability across question splits, with all factors and with quality factors removed.](figures/profile-stability.png)

Profile stability was measured across 100 question splits as the difference between same-author and different-author cosine similarity. The median advantages after excluding quality/format factors were approximately 0.71 for activation steering, 0.59 for GAAS, 0.08 for LoRA, and 0.04 for weight steering.

For author retrieval, distances to a disjoint set of 25 reference authors were used to rank 25 candidate response profiles on different questions. The correct author appeared in the top five for 78% of activation-steering queries, 70% of GAAS queries, 26% of LoRA queries, and 21% of weight-steering queries, compared with approximately 20% under shuffled matches.

### Aggregate results included here

| File | Contents |
|---|---|
| [cross-question.csv](results/cross-question.csv) | Spearman correlations and author-label permutation comparisons |
| [screening.csv](results/screening.csv) | Coverage and correlation before and after shared response screening |
| [factor-ablation.csv](results/factor-ablation.csv) | Correlations after removing individual or highly prompt-dependent factors |
| [retrieval.csv](results/retrieval.csv) | Retrieval rates and shuffled comparisons across partitions |
| [split-half.csv](results/split-half.csv) | Profile similarity across question splits |

These tables are aggregate exports of the historical 30-factor analysis and contain no individual responses, memoir text, or private author lookups. They were generated with the reusable analysis in [judge/author_analysis](../judge/author_analysis/README.md), with seed 4705, the layer-24 last-prompt-token capture, 100 profile splits, and 999 author-label permutations for cross-question distance comparison.

## Related run records

- [Qwen Base main pipeline](../experiments/pipeline1-base/README.md)
- [Qwen Base repetition-penalty rerun](../experiments/pipeline1-base-rp/README.md)
- [Qwen Base GAAS](../experiments/pipeline1-base-gaas/README.md)
- [Qwen Base two-pass LoRA](../experiments/pipeline1-base-lora-two-pass/README.md)

Full research inputs and cloud artifacts require project access. The public aggregate tables make the displayed results inspectable without those inputs.
