# Results and reproducibility notes

## Corpus and intervention configurations

The reviewed Qwen corpus summary contained 50 memoirs (38 EPUB, 8 TXT, and 4 PDF sources), approximately 6.35M usable Qwen tokens in 14,899 chunks, and a median book length of 109,384 tokens. Contiguous 90/10 book splits were prepared at chunk boundaries for held-out likelihood checks; generation-oriented fits used the full available memoir. Context-enabled training uses the previous chunk's tokens as masked context.

![Distribution of usable Qwen token counts across 50 memoirs.](figures/corpus-distribution.png)

The reviewed corpus metadata records 6,352,711 tokens in total, with book lengths between 43,093 and 369,747 tokens. [Sorted book-level counts](results/corpus-token-counts.csv) are exported from the reviewed corpus summary without author names or source-file information.

Method-specific fitting settings, parameter explorations, and run variants
are documented in the [experiment registry](../EXPERIMENTS.md) and
[individual experiment records](../experiments/).

The Gemma 3 4B pretrained comparison produced 10,600 personalized responses and 53 shared base responses. 9,209 personalized responses reached the 1,024-token cap. Repetition remained prevalent, which limits the usefulness of Gemma as a voice comparison.

## Content and style embedding analysis

We examined response shifts in two complementary embedding spaces:
all-MiniLM-L6-v2 (384 dimensions, semantic content) and StyleDistance
(768 dimensions, style-oriented). For each question and condition, the
unmodified answer's embedding was subtracted from the personalized
answer's embedding. PCA visualized these differences in two dimensions.
The style-oriented model emphasizes stylistic variation, with possible
residual content effects.

The final paper compares all four methods in a shared PCA basis fitted to
activation-steered responses (39 common questions). Activation steering
produced diverse shifts, LoRA tended to shift responses in a common
direction, and GAAS remained closer to the origin in the displayed
dimensions.

![Final paper Figure 3: baseline-relative style embeddings by method and author metadata.](figures/paper-figure-3-style-embeddings.png)

For layer-16 activation steering at strength 4, Table 1 reports the
following group separations along PC1 in pooled standard deviations
(Cohen's d).

| Author metadata | Base content | Base style | Post-trained content | Post-trained style |
|---|---:|---:|---:|---:|
| Era | 0.02 | 0.36 | 1.42 | 1.38 |
| Political background | 0.07 | 0.41 | 1.06 | 0.94 |
| Gender | 0.04 | 0.21 | 0.51 | 0.69 |
| Writer | 0.27 | 0.57 | 0.31 | 0.24 |

![Group separation by embedding model and checkpoint.](figures/embedding-metadata.png)

Era is the strongest PC1 separation on post-trained Qwen. Its style
PC1 explains 25.0% of variance, compared with 4.7% for content.
Era, formality, profession, and other metadata may overlap. Distances in
the two-dimensional projection describe variation captured by those
components.

[Full Table 1 values, including PC2](results/embedding-metadata-summary.csv).
The original PCA coordinates and embedding experiment source are unavailable
in this repository snapshot.

## Agreement between internal representations

The final paper independently compares the methods' induced activation
representations (§4.1, §5.2). At layer 24, it subtracts the unmodified
model's residual stream, averages over the question tokens (excluding
template tokens) and over 39 questions, centers across authors, and
partials out log book length.

![Final paper Figure 1: between-method CKA and RSA with split-half reliability on the diagonal.](figures/paper-figure-1-representation-similarity.png)

Debiased linear CKA measures agreement between representation matrices.
Representational similarity analysis (RSA) measures Spearman correlation
between author-pair cosine distances. The paper uses 10,000 author-label
shuffles and Spearman–Brown corrected split-half reliability estimates.

| Method pair | Base CKA | Base RSA | Post-trained CKA | Post-trained RSA |
|---|---:|---:|---:|---:|
| Activation / LoRA | 0.15 | 0.19 | 0.45 | 0.46 |
| Activation / GAAS | 0.23 | 0.24 | 0.27 | 0.25 |

![Final paper Figure 2: principal angles between method subspaces and shuffled controls.](figures/paper-figure-2-principal-angles.png)

The post-trained top-three-PC subspaces also show first canonical
correlations of 0.85 for activation/LoRA and 0.74 for activation/GAAS.
Weight steering shows generally low agreement. Two-cluster post-trained
solutions have silhouette scores of 0.42 (activation), 0.25 (GAAS),
0.05 (LoRA), and 0.09 (weight), indicating stronger separation for
activation steering. These analyses compare internal representations
across methods. The later judge analysis compares internal and behavioral
distances across disjoint question sets.

## Generation quality and acceptability

The team's separate acceptability analysis required answers to pass
coherence, style, and content-similarity criteria. It used sliding
80-word windows to screen repeated three-word sequences (maximum share
0.05), author-specific stylometric checks (sentence length, sentence
length variation, and punctuation within one standard deviation of the
memoir statistics), and an all-MiniLM-L6-v2 cosine similarity window of
0.4–0.7 against the unmodified answer. This definition is deliberately
restrictive. The reported percentage is the fraction meeting all three
criteria.

![Comparison of reported post-trained and base Qwen answer acceptability rates.](figures/acceptability.png)

The highest reported acceptability was 9.0% for post-trained Qwen
activation steering, compared with 0.6% for its random control.
GAAS, LoRA, and weight steering gave 2.6%, 1.4%, and 1.3% respectively.
On Base Qwen, activation steering, GAAS, and LoRA were around 3%, with
weight steering at 1.5%. Gemma acceptability was reported as near zero.
The Base rates shown as approximately 3% are rounded descriptions in
the final paper, and exact denominator-level results are unavailable
in this snapshot.

[Summary values](results/acceptability-summary.csv).

A separate matched repetition experiment directly tested decoding with
the fitted Qwen Base interventions held fixed, across the same 50
authors and 39 questions per method.

![Repetition flags fell for all three methods after introducing a penalty of 1.1.](figures/repetition-penalty.png)

An answer was flagged if the same eight-word sequence occurred at least
three times. The combined flag rate across activation steering, weight
steering, and LoRA dropped from 718/5,850 (12.3%) to 61/5,850 (1.0%).
This repetition metric is distinct from the three-part acceptability
filter above. GAAS did not have a matched penalty rerun in this comparison.

[Counts](results/repetition-summary.csv) and
[re-answering run record](../experiments/pipeline1-base-rp/README.md).

## Judge and representation comparison

The figures on this page use the historical Qwen3-4B-Base Claude export with **50 authors, 39 shared questions, and 30 factors**. For behavioral profiles, five quality/format factors were excluded, leaving 25. This earlier export included one-pass LoRA, difference-of-means activation steering, contrastive weight steering, and the within-book GAAS k16 variant. Later cloud judge exports used a 43-factor rubric; the results here belong to the earlier snapshot.

For each question, Claude scored anonymized answers independently on a shared 0–3 rubric. Subtract the matched unmodified model's score from each personalized score and average across questions to obtain an author profile. For each model and question, subtract the base hidden state from the intervened hidden state at the last prompt token of layer 24. Center those activation changes over the authors, concatenate across the selected questions, and compute author-pair cosine distances. Compare those distances with Euclidean distances in judged response profiles using Spearman rank correlation.

The primary comparison uses disjoint 20- and 19-question sets in both directions. Author IDs were permuted 999 times for the reported permutation checks. The same author cohort appears in both sets.

![Final paper Figure 4: judge-based behavioral stability and activation agreement.](figures/paper-figure-4-judge.png)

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

## Source scope

The embedding, acceptability, and between-method representation summaries
are taken from the final course report (§4–5, Table 1 and Figures 1–4).
The paper figures are reproduced as cropped images, and the metadata
chart is redrawn from Table 1. The additional judge analysis tables and
repetition counts were derived from saved run artifacts. Original
embedding coordinates and acceptability datasets are unavailable in
this repository snapshot.
