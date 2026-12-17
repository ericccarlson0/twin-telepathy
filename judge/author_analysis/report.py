"""Rebuild the figure packet and its underlying author-analysis tables."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial.distance import pdist, squareform
import torch

from .__main__ import load_capture, question_split, read_scores, read_sources
from .profiles import heatmap
from .scores import build_arrays


def run_module(module, *args):
    name = "judge.author_analysis" + (f".{module}" if module else "")
    subprocess.run([sys.executable, "-B", "-m", name, *map(str, args)], check=True)


def combine(paths, target):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    w = max(image.width for image in images)
    h = max(image.height for image in images)
    canvas = Image.new("RGB", (w * 2, h * ((len(images) + 1) // 2)), "white")
    for i, image in enumerate(images):
        canvas.paste(image, (i % 2 * w, i // 2 * h))
    with target.open("xb") as file:
        canvas.save(file, format="PNG")


def plot_vectors(method, path, layer, groups, out):
    vectors = torch.load(path, map_location="cpu", weights_only=True)
    rows = list(csv.DictReader(groups.open()))
    labels = [f"{row['reference_cluster']} · {row['author'].split('--')[0]}" for row in rows]
    features = torch.stack([vectors[layer][row["author"]] for row in rows]).float().numpy().reshape(len(rows), -1)
    distances = pdist(features, metric="cosine")
    if not np.isfinite(distances).all():
        raise ValueError(f"Non-finite cosine distances for {method}")
    heatmap(out / f"{method}-vectors.png", squareform(distances), labels, labels,
            f"{method} · layer {layer} steering-vector distances")
    assignments = np.array([r["reference_cluster"] for r in rows])
    i, j = np.triu_indices(len(rows), 1)
    same = assignments[i] == assignments[j]
    return {"within": float(distances[same].mean()), "between": float(distances[~same].mean())}


def plot_centroid_accuracy(summary, out):
    methods = list(summary["methods"])
    observed = [summary["methods"][m]["nearest_centroid_accuracy"] for m in methods]
    shuffled = [summary["methods"][m]["shuffled_accuracy"] for m in methods]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    y = np.arange(len(methods))
    for offset, values, label, color in [
        (-.17, observed, "Observed", "#147d78"), (.17, shuffled, "Shuffled group labels", "#9aacb7")
    ]:
        bars = ax.barh(y + offset, values, height=.29, label=label, color=color)
        ax.bar_label(bars, labels=[f"{value:.0%}" for value in values], padding=3)
    ax.set(yticks=y, yticklabels=methods, xlim=(0, 1.1), xlabel="Fraction matched",
           title="Nearest held-out activation centroid")
    ax.invert_yaxis()
    ax.legend()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def make_pdf(path, figures, authors, dev, heldout, methods):
    from reportlab.lib.colors import HexColor
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import Paragraph

    w, h = 864, 700
    ink, accent = HexColor("#172b3a"), HexColor("#147d78")
    style = ParagraphStyle("caption", fontName="Helvetica", fontSize=12, leading=17, textColor=ink)
    with path.open("xb") as file:
        pdf = Canvas(file, pagesize=(w, h), pageCompression=1)
        pdf.setTitle("Author profiles and model representations")
        pdf.setFillColor(ink)
        pdf.setFont("Helvetica-Bold", 36)
        pdf.drawString(42, 552, "Author profiles and model representations")
        pdf.setFont("Helvetica", 15)
        pdf.drawString(42, 511, f"{authors} authors   /   {dev + heldout} questions   /   {len(methods)} methods")
        for i, line in enumerate((
            f"Development questions: {dev}    Held-out questions: {heldout}",
            "The figures cover judge scores, behavioral groups, and saved internal representations.",
            "Each caption describes the measurement. These comparisons test associations."
        )):
            pdf.drawString(42, 455 - 24 * i, line)
        pdf.showPage()
        for i, (section, title, image_path, caption) in enumerate(figures, 1):
            pdf.bookmarkPage(f"figure-{i}")
            pdf.addOutlineEntry(f"{i:02d}  {title}", f"figure-{i}")
            pdf.setFillColor(accent)
            pdf.setFont("Helvetica-Bold", 11)
            pdf.drawString(42, 665, section.upper())
            pdf.setFillColor(ink)
            pdf.setFont("Helvetica-Bold", 25)
            pdf.drawString(42, 624, title)
            with Image.open(image_path) as image:
                scale = min((w - 84) / image.width, 480 / image.height)
                width, height = image.width * scale, image.height * scale
                pdf.drawImage(ImageReader(image), (w - width) / 2, 120 + (480 - height) / 2, width, height)
            paragraph = Paragraph(f"<b>Figure {i:02d}.</b> {caption}", style)
            _, height = paragraph.wrap(w - 84, 80)
            paragraph.drawOn(pdf, 42, 109 - height)
            pdf.setFont("Helvetica", 9)
            pdf.drawRightString(w - 42, 23, f"{i + 1} / {len(figures) + 1}")
            pdf.showPage()
        pdf.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "lookup", "sources", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("split", "prompt-tags", "aliases", "adapters"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--failure-factors", nargs="*", default=[])
    parser.add_argument("--layer", type=int, default=24)
    parser.add_argument("--position", choices=("last", "mean"), default="last")
    parser.add_argument("--vectors", action="append", nargs=3, metavar=("METHOD", "LAYER", "FILE"), default=[])
    args = parser.parse_args()

    methods, authors, questions, traits, _, _ = build_arrays(
        read_scores(args.scores), json.loads(args.lookup.read_text()))
    if args.reference not in methods:
        parser.error("Reference method must be present in the scored panel")
    unknown = (set(args.exclude) | set(args.failure_factors)) - set(traits)
    if unknown:
        parser.error(f"Unknown factor IDs: {', '.join(sorted(unknown))}")
    sources = read_sources(args.sources, methods)
    dev, test = question_split(args.split, questions, 4705)
    heldout = [questions[i] for i in test]
    args.out.mkdir(parents=True, exist_ok=False)
    split_path = args.out / "question-split.json"
    split_path.write_text(json.dumps({
        "development_questions": [questions[i] for i in dev], "heldout_questions": heldout,
    }, indent=2) + "\n")
    matrices = []
    for method in methods:
        capture, _ = load_capture(*sources[method], authors, heldout, args.layer, args.position)
        matrices.append(squareform(pdist(capture.reshape(len(authors), -1), metric="cosine")))
    internal = args.out / "internal-distances.npz"
    np.savez_compressed(internal, authors=authors, methods=methods, distances=np.stack(matrices))

    inputs = ["--scores", args.scores, "--lookup", args.lookup]
    captures = ["--sources", args.sources, "--layer", args.layer, "--position", args.position]
    excluded = ["--exclude", *args.exclude] if args.exclude else []
    quality = ["--quality", *args.exclude] if args.exclude else []
    tag_args = [value for key in ("prompt_tags", "aliases") if getattr(args, key)
                for value in (f"--{key.replace('_', '-')}", getattr(args, key))]
    profiles, clusters, followups, centroids = (args.out / name for name in ("profiles", "clusters", "followups", "centroids"))
    run_module("profiles", *inputs, *tag_args, *quality, "--out", profiles)
    run_module("clusters", *inputs, *excluded, "--out", clusters, "--reference", args.reference,
               "--split", split_path, "--internal", internal)
    run_module("", *inputs, *captures, *excluded, "--failure-factors", *args.failure_factors,
               "--split", split_path, "--out", followups)
    run_module("centroids", *inputs, *captures, "--groups", clusters / "groups.csv",
               "--split", clusters / "summary.json", "--out", centroids)
    centroid_summary = json.loads((centroids / "summary.json").read_text())
    plot_centroid_accuracy(centroid_summary, centroids / "centroid-accuracy.png")

    figures = []
    def add(section, title, path, caption):
        figures.append((section, title, path, caption))

    for name, title, caption in [
        ("prompt-dependence", "How much does the question drive the scores?", "Share of score variation explained by pooled question means. Compare raw scores with matched-base deltas."),
        ("question-deltas", "Which prompts drive the remaining shifts?", "Each cell is mean personalized-minus-base intensity for one question and factor."),
        ("split-half", "Are profiles stable across questions?", "Same-author minus different-author cosine similarity over question splits. Bars span the 10th to 90th percentiles across splits."),
        ("author-method", "Does the same author look similar across methods?", "The same-author similarity advantage for each pair of methods."),
        ("quality", "Which methods show more response artifacts?", "Mean judge scores for the configured quality and format factors."),
        ("cluster-sensitivity", "How sensitive are the clusters?", "Jaccard overlap between author pairs grouped together under each analysis choice."),
    ]:
        path = profiles / f"{name}.png"
        if path.exists():
            add("Judge profiles", title, path, caption)
    for name, section, title, caption in [
        ("heldout", "Behavioral groups", "Do groups persist on held-out questions?", "Author distances on held-out questions. All panels use the reference method's development-group ordering."),
        ("co-clustering", "Behavioral groups", "How often do author pairs group together?", "Fraction of development-question resamples placing an author pair in the same group."),
        ("internal", "Internal representations", "Do internal distances follow the behavioral groups?", f"Cosine distance in the induced layer-{args.layer} activation changes. Author order is held constant."),
        ("distance-comparison", "Internal representations", "How closely do response and activation distances agree?", "Each dot is an author pair. The correlation measures rank agreement between behavioral and activation distances."),
    ]:
        panel = clusters / f"panel-{name}.png"
        combine([clusters / f"{method}-{name}.png" for method in methods], panel)
        add(section, title, panel, caption)
        if name == "co-clustering":
            add(section, "What behaviors distinguish the groups?", centroids / "cluster-behavior-profiles.png",
                "Mean changes from baseline for up to ten factors with the largest between-group ranges on held-out questions.")
    add("Internal representations", "What carries across disjoint questions?", followups / "followups.png",
        "Cross-question transfer in both directions, sensitivity to screening and factor selection, and author retrieval against shuffled matches.")
    add("Internal representations", "Which activation centroid matches each group?", centroids / "cluster-activation-centroids.png",
        "Rows are behavioral groups. Columns are group-average held-out activation changes. Each author is excluded from their own group centroid.")
    add("Internal representations", "How often does the closest centroid match?", centroids / "centroid-accuracy.png",
        "Nearest-centroid accuracy compared with size-preserving shuffled behavioral group labels.")

    direct_results = {}
    for method, layer, path in args.vectors:
        if method not in methods or method in direct_results:
            parser.error(f"Use one vector file per scored method: {method}")
        result = plot_vectors(method, Path(path), int(layer), clusters / "groups.csv", args.out)
        direct_results[method] = result
        add("Direct interventions", f"How similar are the {method} vectors?", args.out / f"{method}-vectors.png",
            f"Cosine distances between saved layer-{layer} vectors. Mean distance is {result['within']:.2f} within behavioral groups and {result['between']:.2f} between groups.")
    if args.adapters:
        adapters = args.out / "adapters"
        run_module("adapters", "--adapters", args.adapters, "--groups", clusters / "groups.csv", "--out", adapters)
        result = json.loads((adapters / "summary.json").read_text())
        add("Direct interventions", "Do LoRA updates align with the behavioral groups?", adapters / "effective-lora-updates.png",
            f"Cosine distances over effective scaled B A updates. Mean distance is {result['within']:.3f} within behavioral groups and {result['between']:.3f} between groups.")
    (args.out / "figure-index.json").write_text(json.dumps({
        "reference": args.reference, "settings": vars(args), "vectors": direct_results,
        "figures": [{"section": section, "title": title, "file": str(path.relative_to(args.out)), "caption": caption}
                    for section, title, path, caption in figures],
    }, default=str, indent=2) + "\n")
    make_pdf(args.out / "author-representation-figures.pdf", figures, len(authors), len(dev), len(test), methods)


if __name__ == "__main__":
    main()
