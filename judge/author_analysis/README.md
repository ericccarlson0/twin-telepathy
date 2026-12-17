# Author profile analysis

Compare judge-rated response profiles with saved model activations for the
same authors and questions. The command produces four tests:

- **Cross-question prediction** measures whether author distances from
  activations on one question split predict response distances on the other.
- **Factor ablation** repeats the comparison after dropping individual judge
  factors and the factors most associated with prompt identity.
- **Answer screening** repeats the comparison on shared usable answers, using
  repeated text and optional judge quality ratings.
- **Author retrieval** ranks response profiles using activation distances to
  a separate set of reference authors and compares top-k accuracy with a
  shuffled baseline.

## Run

Use Python 3.11+ with NumPy, SciPy, Matplotlib, and PyTorch installed. From
the repository root, copy [the example config](sources.example.toml), set
your capture paths and conditions, and run:

```sh
python -m judge.author_analysis \
  --scores path/to/scores.jsonl \
  --lookup path/to/lookup.json \
  --sources path/to/sources.toml \
  --out path/to/new-output-directory
```

The output contains CSV result tables, a four-panel plot, and a JSON
record of the settings and exact question split.

## Input format

- **Scores** are JSONL records with `id` and `scores` fields, or a JSON
  object that maps response IDs to trait maps. Trait values are integers
  from 0 to 3, null, or objects with a `score` field.
- **Lookup** maps response IDs to `method`, `book` (the author identifier),
  exact `question` text, and the matched `baseline` response ID.
  Baseline records use `"book": null`. Use a complete matched panel for
  the selected traits.
- **Captures** live under the roots configured in the TOML. Each method
  needs one `*_<prefix>_answers_<book>/` directory per author with
  `answers.json`, `activations.json`, and the referenced tensors.
  All methods need the same capture layer and position. Defaults are
  layer 24 and the last prompt token.

Use `--split` to reuse a JSON file with `development_questions` and
`heldout_questions` arrays of exact question text. Otherwise, the command
creates a seeded split by question. Use `--exclude` to omit factors and
`--failure-factors` to add judge quality ratings to the text screen.
Run `--help` for all options. Retrieval requires at least six authors.

## Rebuild the complete figure packet

Install ReportLab and Pillow alongside the analysis dependencies. Use a
new output directory and select the method that defines the reference
groups:

```sh
python -m judge.author_analysis.report \
  --scores path/to/scores.jsonl \
  --lookup path/to/lookup.json \
  --sources path/to/sources.toml \
  --reference method_a \
  --out path/to/new-report-directory
```

This command creates the profile diagnostics, author clusters, internal
distance matrices, cross-question tests, centroid plots, and a captioned
PDF. It also saves a figure index, question split, and the result tables.
It uses saved answers and captures without calling a model.

Pass `--split` to replay a specific question split, `--exclude` to omit
quality or format factors from author profiles, and `--failure-factors`
to include available judge quality ratings in screening. Use
`--prompt-tags` with `--aliases` for the prompt-exclusion sensitivity
check.

For direct intervention plots, repeat
`--vectors METHOD LAYER FILE` for saved steering vectors and pass
`--adapters DIRECTORY` for saved PEFT adapters organized as
`<directory>/<book>/adapter/`. These options add figures to the same
PDF. The packet uses five development clusters, and the leave-one-out
centroid comparison needs at least two authors in each group.
