"""Extract reviewed memoir text from EPUB spine ranges or Gutenberg TXT."""

import argparse
from pathlib import Path
import posixpath
import re
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile


def clean_text(text):
    """Trim line ends while retaining paragraph order."""
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


BLOCKS = set("article aside blockquote div h1 h2 h3 h4 h5 h6 li p section tr".split())


def read_package(epub):
    container = ET.fromstring(epub.read("META-INF/container.xml"))
    rootfile = container.find(".//{*}rootfile")
    if rootfile is None:
        raise ValueError("EPUB container has no package rootfile")
    package = rootfile.attrib["full-path"]
    return package, ET.fromstring(epub.read(package))


def spine_paths(epub):
    package, opf = read_package(epub)
    hrefs = {item.attrib["id"]: item.attrib["href"]
             for item in opf.findall("./{*}manifest/{*}item")}
    for item in opf.findall("./{*}spine/{*}itemref"):
        yield archive_path(package, hrefs[item.attrib["idref"]])


def archive_path(document, href):
    path = unquote(urlsplit(href).path)
    return posixpath.normpath(posixpath.join(posixpath.dirname(document), path))


def html_text(node):
    tag = node.tag.rsplit("}", 1)[-1]
    if tag in {"script", "style", "nav"}:
        return ""
    if tag == "br":
        return "\n"

    parts = [re.sub(r"\s+", " ", node.text or "")]
    for child in node:
        parts.extend((html_text(child), re.sub(r"\s+", " ", child.tail or "")))
    text = "".join(parts)
    return f"\n\n{text}\n\n" if tag in BLOCKS else text


def extract(source, first, last, *, section_review=None):
    with ZipFile(source) as epub:
        paths = list(spine_paths(epub))
        for boundary in (first, last):
            if paths.count(boundary) != 1:
                raise ValueError(f"{source.name}: expected one spine entry for {boundary}")
        start, end = paths.index(first), paths.index(last)
        if start > end:
            raise ValueError(f"reversed narrative range in {source.name}")

        sections = []
        empty = []
        for path in paths[start : end + 1]:
            body = ET.fromstring(epub.read(path)).find(".//{*}body")
            if body is None:
                raise ValueError(f"missing body in {path}")
            text = clean_text(html_text(body))
            text = re.sub(r"\n{3,}", "\n\n", text)
            if section_review is not None:
                section_review.append({"path": path, "characters": len(text)})
            if text:
                sections.append((path, text))
            else:
                empty.append(path)

    if not sections:
        raise ValueError(f"no text extracted from {source.name}")
    text = "\n\n".join(text for _, text in sections) + "\n"
    return text, {
        "source": str(source),
        "included": [path for path, _ in sections],
        "skipped_no_text": empty,
        "outside_narrative_range": paths[:start] + paths[end + 1 :],
        "characters": len(text),
    }


START = re.compile(r"^\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b[\s\S]*?\*{3}", re.M | re.I)
END = re.compile(r"^\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b", re.M | re.I)
LEGACY_START = re.compile(r"^\*END\*?\s*THE SMALL PRINT!.*$", re.M | re.I)
LEGACY_END = re.compile(r"^End of (?:the )?Project Gutenberg", re.M | re.I)


def draft_text(source):
    text = clean_text(source.read_text(encoding="utf-8-sig").lstrip("\ufeff"))
    start = START.search(text)
    end = END.search(text)
    if not (start and end):
        start, end = LEGACY_START.search(text), LEGACY_END.search(text)
    if not (start and end and start.end() < end.start()):
        raise ValueError("Gutenberg wrapper boundaries could not be verified")
    # Gutenberg commonly wraps lines within paragraphs. Keep blank-line boundaries.
    paragraphs = re.split(r"\n\s*\n", text[start.end():end.start()].strip())
    return "\n\n".join(" ".join(p.splitlines()) for p in paragraphs)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--span", nargs=2, action="append", metavar=("FIRST", "LAST"),
                        help="Approved inclusive EPUB spine paths, in source order")
    args = parser.parse_args()
    if args.source.suffix.lower() == ".epub" and args.span:
        with ZipFile(args.source) as epub:
            if "META-INF/encryption.xml" in epub.namelist():
                parser.error("import a readable EPUB with reviewed encryption metadata first")
            spine = list(spine_paths(epub))
        offsets = [(spine.index(first), spine.index(last)) for first, last in args.span]
        if any(start > end for start, end in offsets) or any(
            left_end >= right_start for (_, left_end), (right_start, _) in zip(offsets, offsets[1:])
        ):
            parser.error("EPUB spans must be disjoint and listed in source order")
        text = "\n\n".join(extract(args.source, first, last)[0].strip()
                             for first, last in args.span)
    elif args.source.suffix.lower() == ".txt" and not args.span:
        text = draft_text(args.source)
    else:
        parser.error("provide EPUB spine spans or a Gutenberg TXT")
    with args.output.open("x", encoding="utf-8") as file:
        file.write(text.rstrip() + "\n")


if __name__ == "__main__":
    main()
