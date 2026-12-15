"""Prepare a Twin-2K-500 bundle for the pipeline: the stats set (a seeded `stats_frac` of the people in
<people>/<pid>/wave1_3.txt) copied to <root>/<pid>/wave1_3.txt, each with sequences.json (one (question, answer)
sequence per answer, the answer tokens masked; see twin.survey.build_person_data; nothing held out), and
<root>/summary.json (checkpoint, revision, the selection, the targets: a seeded `panel_size` of the stats set, and
file hashes). Every person in the bundle gets stats; the targets are the people steered toward.

    python -m twin.survey_prep data/twin2k-choice [--people data/twin2k/people] [--model Qwen/Qwen3-4B]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .data import load_corpus
from .memoir_prep import _write, digest_file, tokenizer_file
from .survey import QUESTION_TYPES, build_person_data, select_people

SURVEY = "wave1_3.txt"


def prepare_survey(root: Path, people: Path, tokenizer, *, checkpoint: str, revision: str | None,
                   tokenizer_sha256: str, questions: str = "choice", stats_frac: float = 1 / 3,
                   panel_size: int = 64, seed: int = 0) -> dict:
    corpus = load_corpus(people)
    stats_set, targets = select_people(list(corpus), stats_frac, panel_size, seed)
    entries = []
    for pid in stats_set:
        folder = root / pid
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(people / pid / SURVEY, folder / SURVEY)
        data, _ = build_person_data(tokenizer, (folder / SURVEY).read_text(encoding="utf-8"), pid, 0.0, seed,
                                    questions)
        _write(folder / "sequences.json", {"seqs": data.train, "masks": data.train_masks})
        entries.append({"id": pid, "n_seqs": len(data.train), "n_answer_tokens": data.n_train_tokens,
                        "survey_sha256": digest_file(folder / SURVEY),
                        "sequences_sha256": digest_file(folder / "sequences.json")})
    summary = {"kind": "survey", "checkpoint": checkpoint, "revision": revision,
               "tokenizer_json_sha256": tokenizer_sha256, "people_dir": str(people), "n_people_dir": len(corpus),
               "questions": questions, "stats_frac": stats_frac, "panel_size": panel_size, "seed": seed,
               "targets": targets, "people": entries}
    _write(root / "summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--people", type=Path, default=Path("data/twin2k/people"))
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--revision", help="Hugging Face commit (default: the cached / current main)")
    ap.add_argument("--questions", default="choice", choices=list(QUESTION_TYPES))
    ap.add_argument("--stats-frac", type=float, default=1 / 3)
    ap.add_argument("--panel-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    path, revision = tokenizer_file(args.model, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=None if revision == "local" else revision)
    summary = prepare_survey(args.root, args.people, tokenizer, checkpoint=args.model, revision=revision,
                             tokenizer_sha256=digest_file(path), questions=args.questions,
                             stats_frac=args.stats_frac, panel_size=args.panel_size, seed=args.seed)
    people = summary["people"]
    print(f"{len(people)} people ({len(summary['targets'])} targets), "
          f"{sum(p['n_seqs'] for p in people):,} sequences; revision {revision}")


if __name__ == "__main__":
    main()
