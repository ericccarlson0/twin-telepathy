# pipeline1-base-lora-two-pass

**Status:** complete. The local transfer passed verification and the GCP VM was stopped.

**Procedure:** Train each LoRA adapter on every available chunk of its memoir for two passes on Qwen3-4B-Base. Five matching two-pass pilot adapters were reused. Generate greedy Q/A responses with repetition penalty 1.1 for all 50 authors on the 53 questions pinned in `run.toml`. Run the unmodified checkpoint once on the same prompts. Capture layer-24 prompt activations for each adapter and the baseline.

The VM ran standalone JSON-driven launchers (`run.py` for training and `generate.py` for generation). The TOML records the executed settings for the experiment registry. It is a provenance record for these launchers, with no shared-pipeline invocation. The training registration reports code revision `a504c1a`, PyTorch 2.9.1+cu128, Transformers 5.22.2 and PEFT 0.22.0. The question-bank commit identifies the question files independently of the training code revision.

The historical queue ran these entry points on the VM after staging the original scripts, JSON registrations, tokenized memoirs, pilot adapters and cached model:

```sh
(cd ~/twin-lora-full-two-passes && ~/twin-pilot/.venv/bin/python -u run.py)
(cd ~/twin-lora-full-generation && bash queue.sh)
```

**Outputs:** `runs/gcp-full-two-pass-20261215/`. The verified local copy contains 50 final adapters, 2,650 LoRA responses, 53 baseline responses and 51 activation files. See `receipt.json` and the training and generation registration and completion manifests for details. The team artifact-store location is pending.

## Costs

Ran December 15–16, 2026 (UTC) on Google Compute Engine in `europe-west2-a` with one NVIDIA L4. The run records establish timings, and billing totals and peak allocated/reserved GPU memory remain unverified.

| Step | Wall time | Peak GPU memory (allocated / reserved) |
| --- | --- | --- |
| Train LoRA (45 newly trained adapters, 5 reused) | At least 5:21:23 from the first new adapter's pass-2 training record to the training completion manifest | Unrecorded |
| Answer and capture activations (shared baseline) | 1:07.8 | Unrecorded |
| Answer and capture activations (50 LoRA adapters) | 3:14:32.2 summed across authors | Unrecorded |

The answer queue finished at 07:17:29 UTC on December 16, 3:15:59 after the training completion manifest. The logs report 113 LoRA answers and zero baseline answers reaching the 1,024-token cap. The retrieval log confirms the VM stopped after the local transfer passed verification.
