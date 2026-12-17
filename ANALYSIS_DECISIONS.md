# Decisions for Analyses of Interventions

## Representational Similarity (CKA, RSA)

Code: `twin/similarity.py`, `scripts/similarity.py`.

### Compare What?
The induced activations (each condition's activation minus the unsteered model's, on the same input). Without subtracting the input-specific aspects of the activation, raw activations would look alike everywhere.

### Compare Where?
The residual stream after decoder layer 24 (the next layer's input, so after any steering hook), on the question prompts, before any answer token.
Note that, at layer 24, L24 activation steering's delta is exactly strength × vector; its geometry is the corpus contrast (each book's mean minus the others', normalized).

### Unit of Comparison (Authors).
For each condition, a matrix with one row per book (50). Each matrix is centered over books first; only what differs between books should be compared.

### Token Position and Pooling Over Questions.
Both are reported: `mean` (over each prompt's tokens but the first) and `last` (the last prompt token). Questions are averaged (the main result) or concatenated (a check).

### Measures.
CKA: debiased linear CKA, as there are far more features than inputs (50 memoirs).
RSA: Spearman correlation between the cosine-distance matrices.

### Outputs.
The pairwise values (`similarity.csv`), each condition's sizes (`norms.csv`), the centered Gram and cosine-distance matrices of each condition (`matrices_<position>_<pooling>.npz`, for clustering later), and `tables.md`.

### Decided Against.
No within-method reliability (split-half over questions). No author-matching test. No projection onto the vocabulary (logit lens).

### Clusters (Within-Method).
On the cosine distances between books (books as rows, all questions, each position and pooling): reliability of the distances over random halves of the questions (Spearman-Brown), then average-linkage clusters for k = 2..8 with silhouette and stability (ARI between the halves' clusterings), and each book's nearest neighbors. Code: `scripts/author_clusters.py`. Note that the average linkage, silhouette and split-half ARI were sensible defaults, not strong decisions (feel free to edit).

### Principal Angles (Shared Factors Between Methods).
To see which factors methods share (as e.g. CKA is dominated by each method's top factor), compare top-k: the books' scores on each condition's top k PCs (of the centered Gram), and the cosines of the principal angles between two conditions' score subspaces (canonical correlations). k = 3 (the most components that replicate over split halves in every condition). Code: `scripts/principal_angles.py`.

### GAAS (Discriminant Subspace).
Add GAAS with the discriminant subspace (k = 16 and 32, L16, strength 3) to every analysis above; two more conditions (`gaas-discriminant_k16:L16_s3`, `..._k32:...`). Note that its runs answered 53 questions (and we have answered the 14 on top of the original 39 post-hoc); every condition is compared on the 39 common to all runs in the previous analysis (without the 14 "shortlist" questions); the other conditions' results are unchanged. And the chunks-subspace GAAS runs (pipeline1-gaas, pipeline1-base-gaas) are ignored.

### Naming Factors
The books' attributes (`metadata/books.csv`): first publication year, gender, set mainly in the US, field (activism, arts, business, politics, science, sports, writing); plus length (tokens). For activation steering (L16 s3), GAAS (k = 16 and 32), LoRA, and weight steering, average pooling, both positions: each condition's top 3 PCs and the shared factors of each pair (the mean of the two canonical scores), correlated with the attributes (Spearman for year and length, point-biserial for the binary ones, eta^2 for field), permutation p uncorrected; and the books at either end. Code: `scripts/name_factors.py`. Note e.g. that field is confounded with era (activism's median year 1901, sports' 2021), and to a lesser degree gender and US setting (Spearman 0.27 and 0.32 with publication year); attribute effects need checking with era (and field) controlled for.

### Known Limits.
- With the chat template (pipeline1), most of a prompt's tokens are the template's and the same for every question, so `mean` is dominated by them: the books' geometry hardly changes between questions (median CKA between single questions 0.82 for LoRA, against 0.21 with the base model's Q/A prompts).
- CKA and RSA ignore scale, although the methods' delta sizes differ several-fold (`norms.csv`).
