"""Measure author similarity in effective LoRA updates without materializing dense weights."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from .profiles import heatmap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("adapters", "groups", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    with args.groups.open() as file:
        rows = list(csv.DictReader(file))
    states, scaling = [], []
    for row in rows:
        directory = args.adapters / row["author"] / "adapter"
        cfg = json.loads((directory / "adapter_config.json").read_text())
        if cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            raise ValueError("Expected standard LoRA or RS-LoRA with uniform ranks and alpha")
        scale = cfg["lora_alpha"] / (np.sqrt(cfg["r"]) if cfg.get("use_rslora") else cfg["r"])
        scaling.append(scale)
        states.append(load_file(directory / "adapter_model.safetensors"))
    keys = sorted(states[0])
    if any(sorted(state) != keys for state in states) or any("lora_A" not in k and "lora_B" not in k for k in keys):
        raise ValueError("Expected identical LoRA tensor keys across adapters")
    gram = np.zeros((len(rows), len(rows)), dtype=float)
    for key in keys:
        if "lora_A" not in key:
            continue
        factor_a = np.stack([state[key].astype(np.float32) for state in states])
        factor_b = np.stack([state[key.replace("lora_A", "lora_B")].astype(np.float32) for state in states])
        # <B_i A_i, B_j A_j> equals the dot product of the two r × r factor cross-products.
        product_a = factor_a.reshape(-1, factor_a.shape[-1])
        product_b = factor_b.transpose(0, 2, 1).reshape(-1, factor_b.shape[1])
        gram += ((product_a @ product_a.T) * (product_b @ product_b.T)).reshape(
            len(rows), factor_a.shape[1], len(rows), factor_a.shape[1]).sum(axis=(1, 3))
    gram *= np.outer(scaling, scaling)
    norms = np.sqrt(gram.diagonal())
    distances = 1 - gram / np.outer(norms, norms)
    if not np.isfinite(distances).all():
        raise ValueError("Non-finite effective update distances")
    labels = [f"{row['reference_cluster']} · {row['author'].split('--')[0]}" for row in rows]
    groups = np.array([row["reference_cluster"] for row in rows])
    pairs = np.triu_indices(len(rows), 1)
    same = groups[pairs[0]] == groups[pairs[1]]
    args.out.mkdir(exist_ok=False)
    heatmap(args.out / "effective-lora-updates.png", distances, labels, labels,
            "Effective LoRA ΔW cosine distance · behavioral group order")
    np.save(args.out / "distances.npy", distances)
    (args.out / "summary.json").write_text(json.dumps({
        "authors": len(rows), "within": float(distances[pairs][same].mean()),
        "between": float(distances[pairs][~same].mean()),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
