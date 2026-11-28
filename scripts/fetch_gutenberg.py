#!/usr/bin/env python
"""Download the memoirs in scripts/gutenberg_books.toml from Project Gutenberg, cut each one down to the
memoirist's own words (see the TOML for the cuts and the policy), and write data/authors/<author>/pg<id>.txt.

Raw downloads are cached in data/gutenberg/, so changing the cuts only requires re-running this script.
NOTE: these are certainly in the pretraining data!
"""

import argparse
import re
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

CONFIG = Path(__file__).with_name("gutenberg_books.toml")
# Official Project Gutenberg mirror
MIRROR = "https://gutenberg.pglaf.org"
START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.I)


def strip(text: str) -> str:
    s, e = START.search(text), END.search(text)
    if not s or not e:
        raise ValueError("Gutenberg START/END markers not found")
    return text[s.end():e.start()].strip()


def fetch(bid: int, cache: Path) -> str:
    """Raw Gutenberg text (with header), cached."""
    p = cache / f"pg{bid}.txt"
    if not p.exists():
        url = f"{MIRROR}/cache/epub/{bid}/pg{bid}.txt"
        p.write_text(urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "replace"))
        time.sleep(1)
    return p.read_text()


def _unique(pattern: str, text: str, what: str) -> re.Match:
    ms = list(re.finditer(pattern, text, re.M))
    if len(ms) != 1:
        raise ValueError(f"{what} {pattern!r} matched {len(ms)} times (expected 1)")
    return ms[0]


def trim(text: str, book: dict) -> tuple[str, list[str]]:
    """Apply start / end / drop; returns (text, errors) where errors lists drop-count mismatches."""
    text = text.replace("\r\n", "\n")
    if "start" in book:
        text = text[_unique(book["start"], text, "start").start():]
    if "end" in book:
        text = text[:_unique(book["end"], text, "end").start()]
    errors = []
    for d in book.get("drop", []):
        text, n = re.subn(d["re"], "", text, flags=re.M | re.S)
        if n != d["n"]:
            errors.append(f"drop {d['re']!r}: {n} matches (expected {d['n']})")
    text = re.sub(r"\n{4,}", "\n\n\n", text)  # collapse the gaps left by cuts
    return text.strip() + "\n", errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/authors")
    ap.add_argument("--cache", default="data/gutenberg")
    books = tomllib.loads(CONFIG.read_text())
    ap.add_argument("--authors", nargs="*", default=list(books))
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    failed = False
    for author in a.authors:
        book = books[author]
        raw = fetch(book["id"], cache)
        try:
            text, errors = trim(strip(raw), book)
        except ValueError as e:
            errors = [str(e)]
        if errors:
            failed = True
            print(f"FAIL {author}/{book['id']}:\n  " + "\n  ".join(errors))
            continue
        out = Path(a.out) / author
        out.mkdir(parents=True, exist_ok=True)
        (out / f"pg{book['id']}.txt").write_text(text)
        print(f"{author}/{book['id']}: {len(strip(raw)):,} -> {len(text):,} chars")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
