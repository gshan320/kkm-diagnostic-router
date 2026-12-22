"""Which chapter of a multi-topic book a passage was printed in.

Why this exists
---------------
Measured 2026-11-15 (6-year-old, dengue shock, Qwen3.5-9B): the first immediate
action was "Fluid bolus 5% albumin 20 ml/kg over 20-30 minutes without
diuretic", cited to Paediatric Protocols p375. That page is Section 11
NEPHROLOGY, chapter 65 "Nephrotic Syndrome" - the hypovolaemia of nephrotic
syndrome, not dengue. The dengue CPG gives crystalloid 10 - 20 ml/kg. Every
check passed: the quote was on the page, the numbers were on the page, and the
book is general-purpose, so the topic gate let all of it through.

A single-topic CPG is about its title. A compendium - the Paediatric
Protocols, the ICU protocols, the AMO practice guidelines, the antidote guide,
the perinatal manual - is about whatever CHAPTER the page sits in, and nothing
in the index recorded that. This module recovers it from the PDF itself.

How a chapter is found
----------------------
From the typography, not from a per-book table, so a new edition or a new
compendium needs no code:

  1. the body font size is the size most characters are set in;
  2. heading candidates are lines set well above it (>= body + 4 pt);
  3. a line repeated on three or more pages is a running header ("Section 11
     NEPHROLOGY", "PAEDIATRIC PROTOCOLS"), never a chapter title;
  4. the chapter tier is the largest candidate size that opens at least three
     chapters - smaller tiers are sub-headings inside a chapter;
  5. consecutive chapter-tier lines on one page are one title
     ("Chapter 91:" + "Dengue Viral Infections");
  6. a page belongs to the last chapter opened on or before it.

A book whose typography yields no tier gets no map, and topic.py falls back to
the passage's own text. The map is cached in data/sections.json, keyed by file
size and modification time, so it is rebuilt only when a PDF changes.

Run `python -m app.sections` to (re)build and print a summary.
"""

from __future__ import annotations

import collections
import json
import logging
import re
import threading
from pathlib import Path

from . import config

log = logging.getLogger(__name__)

CACHE_FILE = config.DATA_DIR / "sections.json"
PDF_DIR = config.DATA_DIR / "raw_pdfs"
VERSION = 1

# A heading must stand this far above the body text.
_HEADING_DELTA_PT = 4.0
# A line on this many pages is a running header or footer.
_RUNNING_MIN_PAGES = 3
# A tier must open this many chapters to be the chapter level.
_MIN_CHAPTERS = 3
_CHAPTER_N = re.compile(r"chapter\s*\d+\b", re.I)

_lock = threading.Lock()
_maps: dict[str, dict[int, str]] | None = None


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())).strip()


def _tidy(text: str) -> str:
    t = re.sub(r"\s+", " ", text or "").strip(" :-–—")
    return t


def detect(path: Path) -> dict[int, str]:
    """page number (1-based, the index's page_number) -> chapter title."""
    import pymupdf  # noqa: PLC0415 - only needed when (re)building

    doc = pymupdf.open(str(path))
    sizes: collections.Counter = collections.Counter()
    pages: list[list[tuple[float, float, str]]] = []  # per page: (y, size, text)
    for page in doc:
        lines = []
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                size = max(s["size"] for s in spans)
                for s in spans:
                    sizes[round(s["size"])] += len(s["text"])
                lines.append((line["bbox"][1], size, text))
        pages.append(lines)
    if not sizes:
        return {}
    body = sizes.most_common(1)[0][0]

    # Running headers: the same normalised text on several pages.
    seen: collections.Counter = collections.Counter()
    for lines in pages:
        for t in {_norm(t) for _, s, t in lines if s >= body + _HEADING_DELTA_PT}:
            seen[t] += 1
    running = {t for t, n in seen.items() if n >= _RUNNING_MIN_PAGES}

    # Candidates per size tier (rounded to the point).
    tiers: dict[int, set[int]] = collections.defaultdict(set)
    for pno, lines in enumerate(pages, start=1):
        for _, size, text in lines:
            n = _norm(text)
            if size >= body + _HEADING_DELTA_PT and n and n not in running and re.search(r"[a-z]{3}", n):
                tiers[round(size)].add(pno)
    # A tier that prints "Chapter N" IS the chapter level, whatever sits above
    # it: the Paediatric Protocols and the Perinatal Care Manual both set their
    # section dividers ("Section 14 INFECTIOUS DISEASE", "SECTION A: MATERNAL
    # CARE") larger than their chapters, and a map of 22 sections cannot tell
    # nephrotic syndrome from dengue (both are not even in the same section,
    # but most chapter pairs are).
    numbered = {round(size) for lines in pages for _, size, text in lines
                if size >= body + _HEADING_DELTA_PT and _CHAPTER_N.match(text.strip())}
    numbered = {s for s in numbered if len(tiers.get(s, ())) >= _MIN_CHAPTERS}
    if numbered:
        chapter_tier = max(numbered, key=lambda s: len(tiers[s]))
    else:
        chapter_tier = next((s for s in sorted(tiers, reverse=True) if len(tiers[s]) >= _MIN_CHAPTERS), None)
    if chapter_tier is None:
        return {}

    opened: dict[int, str] = {}
    for pno, lines in enumerate(pages, start=1):
        parts = []
        tier_lines = [_tidy(text) for _, size, text in sorted(lines, key=lambda x: x[0])
                      if round(size) == chapter_tier and _norm(text) not in running and _norm(text)]
        if numbered:
            # Only a "Chapter N" line opens a chapter; a same-size heading
            # inside one ("Flow Chart for Maintenance Intravenous Fluid
            # Prescription") does not. The title is that line and at most the
            # two tier lines after it.
            start = next((i for i, t in enumerate(tier_lines) if _CHAPTER_N.match(t)), None)
            parts = tier_lines[start:start + 3] if start is not None else []
            # "Chapter 1:" + "Normal Values in Children" + "VITAL SIGNS": an
            # all-capitals line after a mixed-case title is the first heading
            # inside the chapter.
            if len(parts) == 3 and parts[2].isupper() and not parts[1].isupper():
                parts = parts[:2]
        else:
            parts = tier_lines
        if parts:
            # "Chapter 91:" + "Dengue Viral Infections" -> one title.
            title = re.sub(r"\s*:\s*", ": ", " ".join(parts)).strip()
            title = re.sub(r":\s*:", ":", title)
            opened[pno] = title[:160]
    out: dict[int, str] = {}
    current = ""
    for pno in range(1, len(pages) + 1):
        current = opened.get(pno, current)
        if current:
            out[pno] = current
    return out


def _signature(path: Path) -> str:
    st = path.stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def _is_compendium_file(name: str) -> bool:
    low = name.lower()
    return any(m in low for m in config.COMPENDIUM_MARKS)


def build(force: bool = False) -> dict[str, dict[int, str]]:
    """(Re)build the map for every compendium PDF present, reusing cached
    entries whose file has not changed."""
    cached: dict = {}
    if CACHE_FILE.exists() and not force:
        try:
            cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if cached.get("version") != VERSION:
                cached = {}
        except Exception:  # noqa: BLE001 - a corrupt cache is rebuilt
            cached = {}
    files = cached.get("files", {})
    out_files: dict[str, dict] = {}
    changed = False
    if PDF_DIR.exists():
        for path in config.visible_files(PDF_DIR, "*.pdf"):
            if not _is_compendium_file(path.name):
                continue
            sig = _signature(path)
            entry = files.get(path.name)
            if entry and entry.get("signature") == sig:
                out_files[path.name] = entry
                continue
            try:
                pages = detect(path)
            except Exception as exc:  # noqa: BLE001 - one bad PDF must not stop the rest
                log.warning("Section map skipped for %s (%s).", path.name, exc)
                pages = {}
            out_files[path.name] = {"signature": sig, "pages": {str(k): v for k, v in pages.items()}}
            changed = True
            log.info("Section map: %s -> %d chapters over %d pages.", path.name,
                     len(set(pages.values())), len(pages))
    if changed or set(out_files) != set(files):
        try:
            CACHE_FILE.write_text(json.dumps({"version": VERSION, "files": out_files}, ensure_ascii=False,
                                             indent=0), encoding="utf-8")
        except OSError as exc:
            log.warning("Section map not cached (%s).", exc)
    return {name: {int(k): v for k, v in e.get("pages", {}).items()} for name, e in out_files.items()}


def maps() -> dict[str, dict[int, str]]:
    global _maps
    if _maps is None:
        with _lock:
            if _maps is None:
                try:
                    _maps = build()
                except Exception as exc:  # noqa: BLE001 - the map is an aid, never a dependency
                    log.warning("Section maps unavailable (%s).", exc)
                    _maps = {}
    return _maps


def set_maps(value: dict[str, dict[int, str]] | None) -> None:
    """Tests: install a map without reading PDFs (None re-enables the cache)."""
    global _maps
    _maps = value


def section_for(meta: dict) -> str:
    """The chapter a passage was printed in, or "" when unknown. A web-only
    guideline (the NAG 2024) carries its chapter in the metadata already."""
    if not meta:
        return ""
    if meta.get("section"):
        return str(meta["section"])
    fname = str(meta.get("filename", ""))
    page = meta.get("page_number")
    if not fname or page in (None, ""):
        return ""
    try:
        return maps().get(fname, {}).get(int(page), "")
    except (TypeError, ValueError):
        return ""


if __name__ == "__main__":  # pragma: no cover - a maintenance command
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = build(force=True)
    for name, pages in result.items():
        chapters = list(dict.fromkeys(pages.values()))
        print(f"{name}: {len(chapters)} chapters / {len(pages)} pages")
        for c in chapters[:6]:
            print("   ", c)
