# Pipeline Diagram

The main steps of the pipeline in `PIPELINE.md`, with functions calls.

```text
                        python -m twin.memoir_prep data/memoirs
                        └─> data/memoirs/{summary.json, <book>/chunks...}
                                         │
          load_model(ckpt, revision) ────┤   load_bundle() → load_memoirs(heldout=?)
                                         │       (checks bundle model/revision)
 ════════════════════════ 1. FIT ════════╪════════════════════════════════════════════
                                         │
   ┌─────────── steering (shared) ───────┴────────┐   ┌──────────── LoRA ─────────────┐
   │ stat_modules(model,cfg)                      │   │ scripts/train_lora.py         │
   │   = get_linear_layers() ∪ residual_modules() │   │  write/check <run>/plan.json  │
   │ for book in books:                           │   │  for book (not yet done):     │
   │   get_stats(model, modules, book, ...)       │   │    load_model()  (fresh bf16) │
   │     ├ cache hit → ActivationStats.load       │   │    torch.manual_seed(seed)    │
   │     └ miss → collect_activation_stats(       │   │    gradient_checkpointing     │
   │          make_batches(train, train_masks))   │   │    train_adapter(model, seqs, │
   │        → .cache/stats/<book>_<key>.pt        │   │        masks, ...)            │
   │   [~1 fwd pass over the corpus, no grad]     │   │      get_peft_model(q/v, r=8) │
   └──────────────────────┬───────────────────────┘   │      1 AdamW step / chunk     │
                          │                           │    → staging → adapters/<b>/  │
                          │                           │  [fwd+bwd over the corpus]    │
                          │                           └───────────────┬───────────────┘
 ═════════════════ 2. ANSWER (× questions.txt, situational-questions.txt) ════════════
                          │                                           │
 ┌──── answer_weight.py ──┴───────┐ ┌──── answer_activation.py ────┐ ┌─ answer_lora.py ─────┐
 │ answer_weight_targets()        │ │ stats → steering_vectors(L)  │ │ check adapter_config │
 │  StatsPool(stats).without(pos) │ │   (+ normalize_vectors)      │ │   vs summary.json    │
 │  base ← chat_answers() (once)  │ │ base ← chat_answers() (once) │ │ base ← chat_answers()│
 │  per target, per rho:          │ │ per target, L × s:           │ │ per target:          │
 │   compute_masks(pos, neg, rho) │ │   with steer(model,L,v,s):   │ │  PeftModel /         │
 │   per alpha × beta:            │ │     chat_answers()           │ │  load_adapter()      │
 │    apply_edit() → chat_answers │ │   with steer(random_like()): │ │  chat_answers(peft)  │
 │    → edit_rec.revert()         │ │     chat_answers()           │ │                      │
 │  weights_checksum() check      │ │                              │ │                      │
 └───────────────┬────────────────┘ └──────────────┬───────────────┘ └──────────┬───────────┘
                 └─────────────────────────────────┼───────────────────────────┘
                                                   ▼
                  runs/<method>_answers_<book>/answers.json
                  {questions, answers: {condition: [[str]]}}   (+ data.json, log)
                                                   │
 ══════════════════════════ 3. EVALUATE (shared, TBD) ═════════════════════════════
                                                   ▼
   LLM Judge, classical statistics, unsupervised clustering of answers, etc.
   interpretability on the fitted stats / vectors / adapters

 ─────────────── sanity check (all of the above with --heldout) ───────────────
  nll_weight.py → run_weight_targets()
     evaluate_authors(base) once → weight_sweep(): apply_edit → evaluate_authors
     → compare() (delta, selectivity, AUROC) → revert;  same for random_masks_like()
  answer_activation.py --nll / answer_lora.py --nll  ← PIPELINE step 5, not built:
     same evaluate_authors + compare rows, per condition / per adapter
```
