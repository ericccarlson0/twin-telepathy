#!/usr/bin/env python
"""Answer open-ended questions (one per line in --questions-file) with each target's LoRA adapter (chat template,
thinking off), plus the base model. The model and revision are the bundle's (--data-dir), and must be the adapters'.
Writes answers.json in each target's run dir, and with --nll results.json: every book's held-out NLL with the
adapter, against the base model (the adapters must have been trained with --heldout on --data-dir)."""
import argparse
import json
from pathlib import Path

from peft import PeftModel

from twin.data import load_memoirs
from twin.evaluate import chat_answers, compare
from twin.experiment import Config, _slug, _summary_sha256, evaluate_heldout
from twin.models import load_model, release_memory
from twin.monitor import RunLogger


def main():
    d = Config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapters", required=True, help="directory of <book-id>/adapter/")
    ap.add_argument("--questions-file", required=True)
    ap.add_argument("--target", nargs="+", default=[], help="book ID(s) (author--title) in --adapters")
    ap.add_argument("--all", action="store_true", help="every book in --adapters")
    ap.add_argument("--data-dir", default=d.data_dir)
    ap.add_argument("--nll", action="store_true", help="the NLL sanity check")
    ap.add_argument("--eval-batch-size", type=int, default=d.eval_batch_size)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--sample", dest="do_sample", action="store_true", help="sample (else greedy)")
    ap.add_argument("--n", dest="n_samples", type=int, default=1, help="answers per question")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-root", default="runs")
    args = ap.parse_args()
    assert args.target or args.all, "--target or --all is required"
    assert args.do_sample or args.n_samples == 1, "--n > 1 needs --sample"
    root = Path(args.adapters).expanduser()
    targets = sorted(p.parent.name for p in root.glob("*/adapter")) if args.all else args.target
    missing = [t for t in targets if not (root / t / "adapter").is_dir()]
    assert targets and not missing, f"no adapters in {root}: {missing[:5]}"
    summary = json.loads((Path(args.data_dir) / "summary.json").read_text())
    model_id, revision = summary["checkpoint"], summary["revision"]
    for t in targets:
        config = json.loads((root / t / "adapter" / "adapter_config.json").read_text())
        assert (config["base_model_name_or_path"], config["revision"]) == (model_id, revision), \
            f"{t} was trained on {config['base_model_name_or_path']}@{config['revision']}"
    if args.nll:
        plan = json.loads((root.parent / "plan.json").read_text())
        assert plan["heldout"] and plan["summary_sha256"] == _summary_sha256(args.data_dir), \
            f"--nll needs adapters trained with --heldout on {args.data_dir}"
        books, _ = load_memoirs(args.data_dir, heldout=True)
    questions = [line.strip() for line in open(args.questions_file) if line.strip()]

    model, tok = load_model(model_id, args.device, args.dtype, revision=revision)

    def answer(m):
        answers, n_truncated = chat_answers(m, tok, questions, args.n_samples, args.max_new_tokens,
                                            args.do_sample, args.seed)
        release_memory()
        return answers, n_truncated

    def evaluate(m, tag):
        nll = evaluate_heldout(m, books, args.eval_batch_size, tok.pad_token_id, tag)
        release_memory()
        return nll

    base, base_truncated = answer(model)
    base_nll = evaluate(model, ":base") if args.nll else None
    peft, previous = None, None
    for t in targets:
        path = root / t / "adapter"
        logger = RunLogger(args.run_root, _slug(f"lora_answers_{t}"),
                           {**vars(args), "target": t, "adapter": str(path), "model": model_id, "revision": revision,
                            "questions": questions})
        logger.save_json("data.json", {"data_dir": args.data_dir, "summary_sha256": _summary_sha256(args.data_dir),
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
        if args.nll:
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
