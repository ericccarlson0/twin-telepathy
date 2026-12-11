# Shared memoir ingestion and training

## Prepare the corpus

For the reviewed 50-book bundle, supply the original bundle and the saved full-split LoRA plan. This copies the existing files into a new bundle and verifies the draft, token, and chunk hashes. Book text, token streams, chunk boundaries, and split membership stay identical.

```sh
mkdir -p data
python -m scripts.verify_memoir_bundle /path/to/reviewed-bundle /path/to/plan.json data/memoirs
```

For a new corpus, `twin.memoir_clean` can extract reviewed EPUB ranges or clean Gutenberg TXT. Review PDF text upstream. Run `python -m twin.memoir_prep /path/to/new-bundle --model Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c` on a working copy of the reviewed drafts. This preparation command writes tokens and split manifests in place.

## Build each intervention

| Method | Data view | Entry point |
|---|---|---|
| LoRA | Original training chunks, in book order | `scripts.run_lora_corpus plan` and `run`. Set `full_training_split = true` for the full split. See [LORA_HANDOFF.md](LORA_HANDOFF.md). |
| Activation steering | Original training token IDs. Average tokens per chunk, then chunks per author. Subtract the equally weighted mean of the other authors. | `python -m scripts.build_activation_vectors data/memoirs runs/activation-full --device mps`. Omit `--target` and `--max-chunks` for the full manuscript pool. |
| Weight steering | Original chunk targets with the preceding chunk as context. Context tokens are masked out of the statistics. | The existing weight pipeline collects statistics and builds masks from `twin.data.load_memoirs`. Its experiment CLI also performs evaluation. |

Activation extraction reads the pinned Qwen3-4B revision from the bundle and uses the token IDs directly. The notebook remains the reference for the original pipeline. The shared version takes complete chunks up to 512 tokens and uses an independent forward pass for each chunk. A run limited by `--target` changes the contrast pool and is for smoke checks only.

## Integration checks

Verify the 50-book corpus, compare LoRA selections against the saved plan, and check that masked steering tokens match the original chunks. Run one small training and extraction smoke before building full-run artifacts. Share the reviewed corpus and newly built interventions separately from the Git branch.
