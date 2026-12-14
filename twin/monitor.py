"""Run logging: config, JSONL event stream, JSON artifacts."""

from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, Path):
        return str(o)
    return o


def _git_rev() -> str | None:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], stderr=subprocess.DEVNULL) != 0
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return None


class RunLogger:
    def __init__(self, root: str | Path, name: str, config: dict):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        Path(root).mkdir(parents=True, exist_ok=True)
        # 1024 arbitrary high number of attempts
        for i in range(1024):
            self.dir = Path(root) / (f"{stamp}_{name}" + (f"_{i}" if i else ""))
            try:
                self.dir.mkdir()
                break
            except FileExistsError:
                continue
        self.t0 = time.time()
        import torch

        gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        meta = {"argv": sys.argv, "git": _git_rev(), "python": sys.version.split()[0],
                "torch": torch.__version__, "transformers": version("transformers"), "peft": version("peft"),
                "platform": platform.platform(), "gpus": gpus, "cuda": torch.version.cuda}
        self.save_json("config.json", {"config": config, "meta": meta})
        self._events = open(self.dir / "events.jsonl", "a")

    def log(self, event: str, quiet: bool = False, **data) -> None:
        rec = {"t": round(time.time() - self.t0, 2), "event": event, **data}
        self._events.write(json.dumps(_jsonable(rec)) + "\n")
        self._events.flush()
        if not quiet:
            msg = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in data.items()
                     if not isinstance(v, (dict, list))}
            print(f"[{rec['t']:8.1f}s] {event} {msg}", flush=True)

    def save_json(self, name: str, obj) -> Path:
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_jsonable(obj), indent=2))
        return p

    def save_jsonl(self, name: str, rows: list[dict]) -> Path:
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(_jsonable(r)) + "\n")
        return p

    def close(self) -> None:
        import torch

        if torch.cuda.is_available():
            self.log("gpu_memory", max_allocated_gb=torch.cuda.max_memory_allocated() / 2**30,
                     max_reserved_gb=torch.cuda.max_memory_reserved() / 2**30)
        self._events.close()
