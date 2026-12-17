# Experiments

Each experiment is registered (committed) as `experiments/<id>/`:

- `run.toml`: the config, with `run_root = "runs/<id>"` (anything not set is the default at the registering commit).
- `README.md`: the status, the procedure (`scripts/pipeline.sh` with the config and the targets), and possibly, post-run, the outputs, costs, etc.

The registering commit adds the entry (`git log --diff-filter=A -- experiments/<id>`). The run dir under `runs/<id>/` records the full config, the commit, the GPUs and the `torch` / `transformers` / `peft` versions in its `config.json`.

A full experiment's `runs/<id>/` is kept in `gs://e4705-twin-results/runs/<id>/` (upload: `gcloud storage rsync -r runs/<id> gs://e4705-twin-results/runs/<id>`; download: `gcloud storage rsync -r gs://e4705-twin-results/runs/<id> runs/<id>`).

| ID | Status | Targets | Notes |
|---|---|---|---|
| [timing1](experiments/timing1/README.md) | EXPLORATORY | 2 books (smallest, largest) | check time + memory per step, to estimate the full run |
| [pipeline1](experiments/pipeline1/README.md) | COMPLETE | all 50 books | the first full run (all three methods) |
| [pipeline1-base](experiments/pipeline1-base/README.md) | COMPLETE | all 50 books | pipeline1 with the base checkpoint (Q/A prompts; activation steering at L16, strength 3) |
| [timing1-twin2k](experiments/timing1-twin2k/README.md) | EXPLORATORY | 5 people (of the panel) | check time + memory per step on Twin-2K, to estimate pipeline1-twin2k |
| [pipeline1-twin2k](experiments/pipeline1-twin2k/README.md) | REGISTERED | the 64-person panel | pipeline1 on Twin-2K (choice answers; stats for 686 people; activation steering at L16, strength 3) |
| [pipeline1-rp](experiments/pipeline1-rp/README.md) | COMPLETE | all 50 books | pipeline1's answers with a repetition penalty of 1.1 (its stats and adapters; activation steering at L16, strength 3) |
| [pipeline1-base-rp](experiments/pipeline1-base-rp/README.md) | COMPLETE | all 50 books | pipeline1-base's answers with a repetition penalty of 1.1 (its stats and adapters) |
| [pipeline1-shortlist](experiments/pipeline1-shortlist/README.md) | COMPLETE | all 50 books | pipeline1's answers to the 14 shortlist questions (its stats and adapters; activation steering at L16, strength 3) |
| [pipeline1-base-shortlist](experiments/pipeline1-base-shortlist/README.md) | COMPLETE | all 50 books | pipeline1-base's answers to the 14 shortlist questions (its stats and adapters; same settings) |
| [pipeline1-gaas](experiments/pipeline1-gaas/README.md) | COMPLETE | all 50 books | GAAS (k = 16, L16, strength 3) on all 53 questions (pipeline1's stats; timing1-gaas's gradients) |
| [pipeline1-base-graded](experiments/pipeline1-base-graded/README.md) | COMPLETE | all 50 books | pipeline1-base's weight steering with the graded edit (D21) on all 53 questions (pipeline1-base's stats) |
| [pipeline1-base-s4](experiments/pipeline1-base-s4/README.md) | COMPLETE | all 50 books | pipeline1-base's activation steering at L16, strength 4, on all 53 questions (pipeline1-base's stats) |
| [pipeline1-base-gaas](experiments/pipeline1-base-gaas/README.md) | COMPLETE | all 50 books | pipeline1-gaas on Qwen3-4B-Base: GAAS (k = 16, L16, strength 3) on all 53 questions (pipeline1-base's stats; its own gradient pass) |
| [pipeline1-base-gaas-discriminant](experiments/pipeline1-base-gaas-discriminant/README.md) | COMPLETE | all 50 books | pipeline1-base-gaas with the discriminant subspace (D23): GAAS (k = 16 and 32, L16, strength 3) on all 53 questions (pipeline1-base's stats; pipeline1-base-gaas's gradients) |
| [pipeline1-gaas-discriminant](experiments/pipeline1-gaas-discriminant/README.md) | COMPLETE | all 50 books | pipeline1-gaas with the discriminant subspace (D23): GAAS (k = 16 and 32, L16, strength 3) on all 53 questions (pipeline1-gaas's stats and gradients) |
