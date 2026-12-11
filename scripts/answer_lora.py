#!/usr/bin/env python
"""Answer open-ended questions (one per line in --questions-file) with each target's LoRA adapter (chat template,
thinking off), plus the base model. Writes answers.json in each target's run dir."""
import argparse
import json
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from twin.evaluate import chat_answers
from twin.experiment import _slug
from twin.models import parse_dtype, pick_device, release_memory
from twin.monitor import RunLogger

MODEL = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"  # the adapters' base checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapters", required=True, help="directory of <book-id>/adapter/")
    ap.add_argument("--questions-file", required=True)
    ap.add_argument("--target", nargs="+", default=[], help="book ID(s) (author--title) in --adapters")
    ap.add_argument("--all", action="store_true", help="every book in --adapters")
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
    for t in targets:
        config = json.loads((root / t / "adapter" / "adapter_config.json").read_text())
        assert (config["base_model_name_or_path"], config["revision"]) == (MODEL, REVISION), \
            f"{t} was trained on {config['base_model_name_or_path']}@{config['revision']}"
    questions = [line.strip() for line in open(args.questions_file) if line.strip()]

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=parse_dtype(args.dtype))
    model.to(pick_device(args.device)).eval().requires_grad_(False)

    def answer(m):
        answers, n_truncated = chat_answers(m, tok, questions, args.n_samples, args.max_new_tokens,
                                            args.do_sample, args.seed)
        release_memory()
        return answers, n_truncated

    base, base_truncated = answer(model)
    peft, previous = None, None
    for t in targets:
        path = root / t / "adapter"
        logger = RunLogger(args.run_root, _slug(f"lora_answers_{t}"),
                           {**vars(args), "target": t, "adapter": str(path), "model": MODEL, "revision": REVISION,
                            "questions": questions})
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
        logger.save_json("answers.json", {"questions": questions, "answers": {"base": base, "lora": lora}})
        logger.log("done", run_dir=str(logger.dir))
        logger.close()
        print("run dir:", logger.dir)


if __name__ == "__main__":
    main()
