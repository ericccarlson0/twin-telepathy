# LLM-as-Judge for factors of variation

Finds the factors of variation in the free-text answers of the personalized models (LoRA, activation steering, contrastive weight steering, GAAS) and of the unmodified baseline, then scores every answer on them. All three stages call Claude (`[judge]` in the config).

1. **Discover.** For each question, the judge reads a shuffled batch of anonymous answers to that question: the baseline's answer and the answers of a few random books under each method. It names the properties along which those answers differ, with a one-sentence description of each.
2. **Consolidate.** One call merges every batch's proposals into at most `max_factors` distinct factors that recur across questions, each with an ID and a description (`factors.json`).
3. **Score.** The judge rates each answer, one per call, from 0 to 3 on every factor.
4. **Analyze.** Each personalized score is compared with the score of the baseline's answer to the same question from the same run. The result is a profile per method, book and factor.

The judge sees only the question and the answers. Answer IDs are opaque hashes; `lookup.json` maps them to method and book.

```sh
uv sync --group judge
python -m judge.run discover    --out runs/<id>/judge   # discovery.jsonl
python -m judge.run consolidate --out runs/<id>/judge   # factors.json
python -m judge.run score       --out runs/<id>/judge   # scores.jsonl
python -m judge.analyze         --out runs/<id>/judge   # scores.csv, profiles.csv
```

`judge/judge.toml` (pass another with `--config`) lists the runs to read, one table per method, and the sample sizes. Only questions that every source answered are used (and, if `questions_files` is set, that appear in those files). Add `--dry-run` to count the calls without making them. `discover` and `score` resume after an interruption, and rerunning them retries failed calls. You can edit `factors.json` by hand before scoring.

**Without the API.** With `--backend agents`, a stage makes no calls. It writes the same prompts to job files in `<out>/agents/<stage>/jobs/`, sized by `[agents]` in the config. An agent, such as a Claude Code subagent, does each job and appends its answers to the matching file in `results/`. Rerun the stage to collect and validate those answers; it writes new job files for anything still missing.
