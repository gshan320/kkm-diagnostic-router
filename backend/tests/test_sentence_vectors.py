"""Stored guideline-sentence embeddings (sentence_vectors.py), added 2026-12-22.

    store     a sentence is embedded once, across restarts; order, duplicates and
              full precision are kept; another model does not match old rows.
    failure   a damaged file, or one that cannot be written, still gives vectors.
    privacy   the search text made from a patient's intake never reaches the store.

No model and no corpus are loaded. Run from the backend directory:

    ../.venv/bin/python -m tests.test_sentence_vectors
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

from app import config, distill
from app.sentence_vectors import SentenceVectors, _key

fails = []


def check(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {detail}" if detail and not cond else ""))
    if not cond:
        fails.append(name)


asked: list[str] = []


def embed(texts):
    asked.extend(texts)
    rows = [np.random.default_rng(list(t.encode())).standard_normal(1024) for t in texts]
    return [(r / np.linalg.norm(r)).astype(np.float32) for r in rows]


with tempfile.TemporaryDirectory() as d:
    db = Path(d) / "new folder" / "v.db"
    print("store")
    texts = ["give aspirin 300 mg.", "check the ecg.", "give aspirin 300 mg."]
    first = SentenceVectors(db, embed)(texts)
    check("a repeated sentence is embedded once", asked == texts[:2], asked)
    check("one row per sentence, in the order asked", first.shape == (3, 1024) and (first[0] == first[2]).all())
    asked.clear()
    again = SentenceVectors(db, embed)(["check the ecg.", "a new sentence.", "give aspirin 300 mg."])
    check("after a restart only the new sentence is embedded", asked == ["a new sentence."], asked)
    check("stored vectors come back bit for bit", (again[0] == first[1]).all() and (again[2] == first[0]).all())
    check("missing() lists what is not stored",
          SentenceVectors(db, embed).missing(["check the ecg.", "unseen."]) == ["unseen."])
    many = [f"sentence number {i}." for i in range(1200)]
    check("more sentences than one query can hold", SentenceVectors(db, embed)(many).shape == (1200, 1024))
    before, real = _key("x"), config.EMBEDDING_MODEL
    config.EMBEDDING_MODEL = "another/model"
    check("another embedding model does not match old rows", _key("x") != before)
    config.EMBEDDING_MODEL = real

    print("failure")
    bad = Path(d) / "bad.db"
    bad.write_bytes(b"not a database" * 500)
    check("a damaged file still gives vectors", (SentenceVectors(bad, embed)(texts) == first).all())
    check("...and is left as it was", bad.read_bytes().startswith(b"not a database"))

    print("privacy")

    class Chunk:
        text = "[T - 2020 | page 1]\nGive saline fluid 1 L. Check CK and potassium. Cool the patient now."

    patient = "58 year old man with chest pain since breakfast"
    stored: list[str] = []

    class Spy(SentenceVectors):
        def __call__(self, texts):
            stored.extend(texts)
            return super().__call__(texts)

    asked.clear()
    kw = dict(per_chunk=2)
    with_store = distill.distill([Chunk()], [patient], embed, embed_sentences=Spy(db, embed), **kw)[0]
    without = distill.distill([Chunk()], [patient], embed, **kw)[0]
    check("the patient's search text is embedded but not given to the store", patient in asked and patient not in stored)
    check("...and has no row", SentenceVectors(db, embed).missing([patient]) == [patient])
    check("the same sentences are kept with and without the store",
          with_store.keep == without.keep and with_store.scores == without.scores)

print(f"\n{len(fails)} FAILED: {fails}" if fails else "\nAll checks passed.")
sys.exit(1 if fails else 0)
