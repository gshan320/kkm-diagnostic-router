"""Stored embeddings of guideline sentences, so no report computes them twice.

distill.py ranks the sentences of every passage it is given: 150-200 sentences,
14 s of CPU per report on the Dell (2026-12-22). They come from the indexed
guidelines, which do not change between reports, so each vector is computed once
and kept in data/sentence_vectors.db (SQLite, full 32-bit precision).

A report fills in whatever is missing. To fill everything in advance:

    ../.venv/bin/python -m app.sentence_vectors          # resumable; Ctrl-C is safe

Only guideline sentences belong here. The search text built from a patient's
intake goes through the plain embedder and is never written (see distill.distill).
Rows hold a hash of the model name and sentence, not the sentence, so a new
embedding model or an edited guideline misses instead of matching an old vector.
"""
from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import config, distill

log = logging.getLogger(__name__)


def _key(text: str) -> bytes:
    return hashlib.blake2b(f"{config.EMBEDDING_MODEL}\0{text}".encode(), digest_size=16).digest()


class SentenceVectors:
    """Call it like the embedder it wraps: sentences in, one row per sentence out."""

    def __init__(self, path: Path, embed: Callable[[list[str]], Sequence]):
        self.path, self.embed = path, embed

    def _open(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        # A row is 4 KB: large pages hold several, small ones waste half the file.
        db.execute("PRAGMA page_size=32768")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS vectors (key BLOB PRIMARY KEY, vector BLOB NOT NULL)")
        return db

    def _read(self, keys: list[bytes]) -> dict[bytes, np.ndarray]:
        found: dict[bytes, np.ndarray] = {}
        with closing(self._open()) as db:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                marks = ",".join("?" * len(part))
                for k, v in db.execute(f"SELECT key, vector FROM vectors WHERE key IN ({marks})", part):
                    found[k] = np.frombuffer(v, dtype=np.float32)
        return found

    def _write(self, rows: dict[bytes, np.ndarray]) -> None:
        with closing(self._open()) as db, db:
            db.executemany("INSERT OR IGNORE INTO vectors VALUES (?, ?)",
                           [(k, v.tobytes()) for k, v in rows.items()])

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        """A damaged or locked store costs time, never a report."""
        by_key = {_key(t): t for t in texts}
        try:
            have = self._read(list(by_key))
        except sqlite3.Error as exc:
            log.warning("Sentence vectors not readable (%s); computing them.", exc)
            have = {}
        missing = [k for k in by_key if k not in have]
        if missing:
            fresh = np.asarray(self.embed([by_key[k] for k in missing]), dtype=np.float32)
            new = dict(zip(missing, fresh))
            have.update(new)
            try:
                self._write(new)
            except (sqlite3.Error, OSError) as exc:
                log.warning("Sentence vectors not saved (%s).", exc)
        return np.stack([have[_key(t)] for t in texts])

    def missing(self, texts: Sequence[str]) -> list[str]:
        by_key = {_key(t): t for t in texts}
        have = self._read(list(by_key))
        return [t for k, t in by_key.items() if k not in have]


def corpus_sentences() -> list[str]:
    """Every sentence a report could be asked to rank, once each."""
    from .ingest import get_collection  # noqa: PLC0415

    got = get_collection().get(include=["documents", "metadatas"])
    out: dict[str, None] = {}
    for doc, meta in zip(got["documents"], got["metadatas"]):
        if meta.get("doc_type") not in config.CLINICAL_DOC_TYPES or meta.get("status") != "active":
            continue
        if config.DROP_BIBLIOGRAPHY and distill.is_bibliography(doc):
            continue
        out.update(dict.fromkeys(distill.sentences(doc)[1]))
    return list(out)


def main() -> None:
    from .ingest import build_embedding_function  # noqa: PLC0415

    logging.basicConfig(level=logging.WARNING)
    os.nice(10)  # a report submitted meanwhile goes first
    fn = build_embedding_function()
    store = SentenceVectors(config.SENTENCE_VECTORS_DB, lambda t: fn(list(t)))
    every = corpus_sentences()
    todo = sorted(store.missing(every), key=len)  # like lengths together: less padding
    print(f"{len(every):,} guideline sentences, {len(todo):,} to compute.", flush=True)
    t0, step = time.perf_counter(), 256
    for i in range(0, len(todo), step):
        store(todo[i:i + step])
        done = min(i + step, len(todo))
        if done == len(todo) or (i // step) % 20 == 0:
            print(f"  {done:,} / {len(todo):,}  ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    print(f"Complete: {config.SENTENCE_VECTORS_DB}")


if __name__ == "__main__":
    main()
