"""Copy a reviewed bundle with file hashes verified against a saved training plan."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from twin.data import load_memoirs


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = args.source / "summary.json"
    summary = json.loads(manifest.read_text())
    plan = json.loads(args.plan.read_text())
    if digest(manifest) != plan["bundle_summary_sha256"]:
        raise ValueError("summary file does not match the saved plan")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        for book in summary["books"]:
            key = book["id"]
            if key in {"", ".", ".."} or Path(key).name != key:
                raise ValueError(f"invalid ID: {key}")
            folder = staged / key
            folder.mkdir()
            for kind, filename in (("draft", "draft.txt"), ("tokens", "tokens.json"), ("chunks", "chunks.json")):
                path = folder / filename
                shutil.copyfile(args.source / key / filename, path)
                expected = book["draft_sha256"] if kind == "draft" else plan["selections"][key][f"{kind}_sha256"]
                if digest(path) != expected:
                    raise ValueError(f"hash mismatch: {key}/{filename}")
                book[f"{kind}_sha256"] = expected
        (staged / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        books, _ = load_memoirs(staged, with_previous_chunk=False)
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(args.output)
        staged.rename(args.output)
    print(f"Verified {len(books)} books")


if __name__ == "__main__":
    main()
