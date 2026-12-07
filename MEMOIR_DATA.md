# Shared memoir data and LoRA handoff

## Review and merge shared data first

- `twin/memoir_clean.py` extracts approved EPUB spine ranges and cleans Gutenberg TXT with recognizable wrapper boundaries. Use explicit ranges so a source edition's table of contents does not silently decide the training boundaries. PDF extraction and OCR cleanup remain an upstream editorial step. Save the reviewed text, record the source and text hashes, and retain the page ranges or edition notes.
- `twin/memoir_prep.py` rebuilds the checked bundle from the reviewed UTF-8 drafts, their manifest, and the exact pinned tokenizer file. All three methods use the same token sequence, paragraph-aware chunks of up to 512 tokens, and contiguous 90/10 split at a chunk boundary.
- `twin.data.load_memoirs` validates the emitted chunks and exposes the train chunks, held-out token stream, and score ranges.

From the repository root:

```sh
python -m twin.memoir_clean INPUT.epub draft.txt --span FIRST_SPINE_PATH LAST_SPINE_PATH
python -m twin.memoir_clean GUTENBERG.txt draft.txt
python -m twin.memoir_prep data/memoir-corpus-reviewed-90-10 /path/to/tokenizer.json data/memoir-rebuilt
```

The rebuild takes the manifest and its `<book-id>/draft.txt` inputs. It ignores previously generated token and chunk files and verifies the draft and tokenizer hashes. A new edition or editorial cut needs an updated manifest and a new bundle version. Share the approved bundle separately from the Git PR, with the manifest alongside it.

## Review and merge LoRA second

Include `twin/lora.py`, `scripts/run_lora_corpus.py`, the LoRA tests, `lora.example.toml`, and [LORA_HANDOFF.md](LORA_HANDOFF.md). The example config is a smoke test. The reviewed 50-book run uses its separately registered config and plan. Keep pilot sweeps, raw books, downloaded weights, and run directories outside the PR.

For inference, hand over the completed `adapters/<book-id>/adapter/` folders containing `adapter_config.json` and `adapter_model.safetensors`. Include the run's `plan.json` and `registration.json`, plus each `training.json` when reproducing training matters. The adapters require the pinned Qwen3-4B base checkpoint. Record the adapter count at packaging time and use the same baseline prompt and decoding settings across methods.
