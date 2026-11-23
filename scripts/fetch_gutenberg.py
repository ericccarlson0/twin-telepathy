#!/usr/bin/env python
"""Download a multi-author corpus from Project Gutenberg into data/authors/.
NOTE: these are certainly in the pretraining data!
"""

import argparse
import re
import time
import urllib.request
from pathlib import Path

BOOKS = {
    "austen": [1342, 161, 158],  # Pride and Prejudice, Sense and Sensibility, Emma
    "dickens": [98, 1400, 730],  # A Tale of Two Cities, Great Expectations, Oliver Twist
    "twain": [76, 74, 86],  # Huckleberry Finn, Tom Sawyer, A Connecticut Yankee
    "doyle": [1661, 2852, 244],  # Adventures of Sherlock Holmes, Hound of the Baskervilles, A Study in Scarlet
    "hardy": [110, 153, 107],  # Tess, Jude the Obscure, Far from the Madding Crowd
}
# Official Project Gutenberg mirror
MIRROR = "https://gutenberg.pglaf.org"
START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.I)


def strip(text: str) -> str:
    s, e = START.search(text), END.search(text)
    if not s or not e:
        raise ValueError("Gutenberg START/END markers not found")
    return text[s.end():e.start()].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/authors")
    ap.add_argument("--authors", nargs="*", default=list(BOOKS))
    a = ap.parse_args()
    for author in a.authors:
        dir = Path(a.out) / author
        dir.mkdir(parents=True, exist_ok=True)
        for bid in BOOKS[author]:
            p = dir / f"pg{bid}.txt"
            if p.exists():
                continue
            url = f"{MIRROR}/cache/epub/{bid}/pg{bid}.txt"
            raw = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "replace")
            try:
                body = strip(raw)
            except ValueError as e:
                print(f"SKIP {author}/{bid}: {e} (first bytes: {raw[:80]!r})")
                continue
            title = re.search(r"^Title:\s*(.+)$", raw, re.M)
            p.write_text(body)
            print(f"{author}/{bid}: {title.group(1).strip() if title else '?'} ({len(body):,} chars)")
            time.sleep(1)


if __name__ == "__main__":
    main()
