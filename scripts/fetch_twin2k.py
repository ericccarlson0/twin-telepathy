#!/usr/bin/env python
"""Download the Twin-2K-500 persona parquet files (configs full_persona and wave_split) from Hugging Face,
pinned to one dataset commit, into data/twin2k/<config>/chunks/*.parquet. Existing files are skipped.

https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500  (paper: https://arxiv.org/abs/2505.17479)
"""

import argparse
import urllib.request
from pathlib import Path

REPO = "https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500"
REVISION = "f883165a3026fde855dfd448e0cd16443ab257b6"
FILES = [f"full_persona/chunks/persona_chunk_{i:03d}.parquet" for i in range(1, 8)] + [
    f"wave_split/chunks/wave_persona_chunk_{i:03d}.parquet" for i in range(1, 8)
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/twin2k")
    ap.add_argument("--revision", default=REVISION)
    a = ap.parse_args()
    for f in FILES:
        p = Path(a.out) / f
        if p.exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(f"{REPO}/resolve/{a.revision}/{f}", tmp)
        tmp.rename(p)
        print(f"{f}: {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
