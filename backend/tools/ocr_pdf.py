"""[Linux] OCR a scanned PDF with Tesseract: the counterpart of ocr_pdf.swift.

    sudo dnf install tesseract tesseract-langpack-eng          # once
    ../.venv/bin/python tools/ocr_pdf.py "data/raw_pdfs/<file>.pdf"

Writes <pdf>.ocr.json in the same format as the macOS tool, so ingest.py and
structured_pdf.py read either: "pages" (one string per page) and "lines" (text,
confidence 0-1, and the box as fractions of the page, origin top-left).

The two engines do not read a page identically. An existing sidecar is therefore
kept unless --force is given: the corpus was built from the Apple Vision ones.
"""
import argparse
import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pymupdf

DPI = 220  # about the 2.5x scale of the macOS tool, which reads small table print


def read_page(png: bytes, width: int, height: int, lang: str) -> list[dict]:
    run = subprocess.run(["tesseract", "stdin", "stdout", "-l", lang, "--dpi", str(DPI), "tsv"],
                         input=png, capture_output=True, check=True)
    lines: dict[tuple, list[dict]] = {}
    for r in csv.DictReader(io.StringIO(run.stdout.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r["level"] == "5" and r["text"].strip():
            lines.setdefault((r["block_num"], r["par_num"], r["line_num"]), []).append(r)
    out = []
    for words in lines.values():
        x0 = min(int(w["left"]) for w in words)
        y0 = min(int(w["top"]) for w in words)
        x1 = max(int(w["left"]) + int(w["width"]) for w in words)
        y1 = max(int(w["top"]) + int(w["height"]) for w in words)
        out.append({"t": " ".join(w["text"] for w in words),
                    "c": sum(float(w["conf"]) for w in words) / len(words) / 100,
                    "x": x0 / width, "y": y0 / height, "w": (x1 - x0) / width, "h": (y1 - y0) / height})
    # Same reading order as the macOS tool: rows of ~0.6% of the page height, then left to right.
    return sorted(out, key=lambda ln: (int((ln["y"] + ln["h"] / 2) * 160), ln["x"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--out", type=Path, help="default: <pdf>.ocr.json")
    ap.add_argument("--force", action="store_true", help="replace an existing sidecar")
    args = ap.parse_args()
    out = args.out or args.pdf.with_name(args.pdf.name + ".ocr.json")
    if not shutil.which("tesseract"):
        sys.exit("tesseract is not installed: sudo dnf install tesseract tesseract-langpack-eng")
    if out.exists() and not args.force:
        sys.exit(f"{out} exists; pass --force to replace it")
    pages, lines = [], []
    with pymupdf.open(args.pdf) as doc:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
            found = read_page(pix.tobytes("png"), pix.width, pix.height, args.lang)
            lines.append(found)
            pages.append("\n".join(ln["t"] for ln in found))
            print(f"page {i}/{len(doc)}: {len(pages[-1])} chars", file=sys.stderr)
    out.write_text(json.dumps({"engine": "Tesseract", "pages": pages, "lines": lines},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(pages)} pages -> {out}")


if __name__ == "__main__":
    main()
