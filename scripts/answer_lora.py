#!/usr/bin/env python
"""Answer open-ended questions (one per line in each of answer.questions_files) with each target's LoRA adapter (from
lora.run_dir; chat template, thinking off), plus the base model. The model and revision are the bundle's (data_dir),
and must be the adapters'. Writes answers.json in each target's run dir, and with answer.nll (and heldout)
results.json: every book's held-out NLL with the adapter, against the base model."""
import json
from dataclasses import asdict
from pathlib import Path

from peft import PeftModel

from twin.config import parse_args
from twin.data import load_memoirs
from twin.evaluate import chat_answers, compare
from twin.experiment import _slug, _summary_sha256, evaluate_heldout, load_questions
from twin.models import load_model, release_memory
from twin.monitor import RunLogger


def main():
    cfg, args = parse_args(__doc__)
    ans = cfg.answer
    assert ans.do_sample or ans.n_samples == 1, "n_samples > 1 needs do_sample"
    assert cfg.heldout or not ans.nll, "answer.nll needs heldout"
    root = Path(cfg.lora.run_dir) / "adapters"
    targets = sorted(p.parent.name for p in root.glob("*/adapter")) if args.all else args.target
    missing = [t for t in targets if not (root / t / "adapter").is_dir()]
    assert targets and not missing, f"no adapters in {root}: {missing[:5]}"
    summary = json.loads((Path(cfg.data_dir) / "summary.json").read_text())
    model_id, revision = summary["checkpoint"], summary["revision"]
    cfg.revision = cfg.revision or revision
    assert (cfg.model, cfg.revision) == (model_id, revision), f"{cfg.data_dir} was tokenized for {model_id}@{revision}"
    plan = json.loads((root.parent / "plan.json").read_text())
    assert plan["heldout"] == cfg.heldout and plan["summary_sha256"] == _summary_sha256(cfg.data_dir), \
        f"the adapters in {root} were not trained on {cfg.data_dir} with heldout={cfg.heldout}"
    for t in targets:
        config = json.loads((root / t / "adapter" / "adapter_config.json").read_text())
        assert (config["base_model_name_or_path"], config["revision"]) == (model_id, revision), \
            f"{t} was trained on {config['base_model_name_or_path']}@{config['revision']}"
    if ans.nll:
        books, _ = load_memoirs(cfg.data_dir, heldout=True)
    questions = load_questions(cfg)

    model, tok = load_model(model_id, cfg.device, cfg.dtype, cfg.device_map, revision)

    def answer(m):
        answers, n_truncated = chat_answers(m, tok, questions, ans.n_samples, ans.max_new_tokens, ans.do_sample,
                                            cfg.seed)
        release_memory()
        return answers, n_truncated

    def evaluate(m, tag):
        nll = evaluate_heldout(m, books, cfg.eval_batch_size, tok.pad_token_id, tag)
        release_memory()
        return nll

    base, base_truncated = answer(model)
    base_nll = evaluate(model, ":base") if ans.nll else None
    peft, previous = None, None
    for t in targets:
        path = root / t / "adapter"
        logger = RunLogger(cfg.run_root, _slug(f"lora_answers_{t}"),
                           {**asdict(cfg), "target": t, "adapter": str(path), "revision": revision})
        logger.save_json("data.json", {"data_dir": cfg.data_dir, "summary_sha256": _summary_sha256(cfg.data_dir),
                                       **summary})
        logger.log("answered", condition="base", n_truncated=base_truncated)
        if peft is None:
            peft = PeftModel.from_pretrained(model, path, adapter_name=t).eval()
        else:
            peft.load_adapter(path, adapter_name=t)
            peft.set_adapter(t)
            peft.delete_adapter(previous)
        previous = t
        lora, n_truncated = answer(peft)
        logger.log("answered", condition="lora", n_truncated=n_truncated)
        if ans.nll:
            cmp = compare(base_nll, evaluate(peft, ":lora"), t)
            logger.save_json("results.json", [{"condition": "lora", **cmp}])
            logger.log("eval", condition="lora", target_delta=cmp["target_delta"],
                       other_delta=cmp["other_delta_mean"], selectivity=cmp["selectivity"], auroc=cmp["auroc"])
        logger.save_json("answers.json", {"questions": questions, "answers": {"base": base, "lora": lora}})
        logger.log("done", run_dir=str(logger.dir))
        logger.close()
        print("run dir:", logger.dir)


if __name__ == "__main__":
    main()
