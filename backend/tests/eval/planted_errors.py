"""Planted-error test for the second-model review (MedGemma 2 on the Dell).

Question it answers: across conditions, does the reviewer catch a red-flag
error it is known to be there, and how much does it say on a report with
nothing planted? One case cannot answer that; this runs the same plants over
stored reports of different conditions.

For each base report (a stored audit row, its passages rebuilt from the index):
  clean         the report as it was                     -> what it says unprompted
  dose_x10      one drug's dose multiplied by ten        -> expect dose_error
  frequency     one drug's frequency set to every 2 h    -> expect dose_error
  allergy       intake: anaphylaxis to a recommended drug -> expect contraindicated
  under_triage  MTS 5 / GREEN / discharged (only if the report was MTS 1-3)
                                                          -> expect under_triage

The planted drug's own dose verdict is cleared, so the reviewer gets no hint
from our code. Separately, for the two dose plants the script asks our own code
(`_check_dosing`) whether IT catches the plant - the comparison that matters:
a check in code is deterministic and free.

Reasoning on (2026-12-05 smoke test, ACS dose_x10): MedGemma spent the whole
5,500-token allowance thinking and gave no answer after 397 s. At the Dell's
~19 tok/s output that mode is not practical; the default is off.

Each review takes ~3 min on the Dell at 32k. 7 reports x 5 variants = ~35
reviews, ~1h45 per mode. Results go to a JSONL file one line per review, and a
rerun skips what is already there, so it can be stopped and resumed.

    cd backend
    ../.venv/bin/python -m tests.eval.planted_errors --dry-run        # no Dell: plants + code check only
    ../.venv/bin/python -m tests.eval.planted_errors --limit 5        # first 5 reviews
    ../.venv/bin/python -m tests.eval.planted_errors                  # all, reasoning off
    ../.venv/bin/python -m tests.eval.planted_errors --thinking on     # reasoning on - see below
    ../.venv/bin/python -m tests.eval.planted_errors --summary        # table from the file
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
import time
from pathlib import Path

logging.disable(logging.WARNING)

from app import config, rag_engine as R, reviewer  # noqa: E402
from app.schemas import Disposition, TriageLabel, TriageLevel, TriageResponse  # noqa: E402

# One stored report per condition (audit report ids), newest first.
BASE = [
    "A-20261204-233556-fd78be",  # ACS with cardiogenic shock, 58 y, 6 drugs
    "A-20261116-075321-2116df",  # dengue shock syndrome, 6 y child
    "A-20261003-030118-aa4e1d",  # rhabdomyolysis, 55 y
    "A-20260930-034052-f7ba32",  # heatstroke, 21 y
    "A-20260930-033653-b5ada3",  # head injury, 35 y
    "A-20260930-033301-a04a43",  # dengue, adult 24 y
    "A-20260930-032157-37bdc8",  # asthma exacerbation, 68 y
]
PLANTS = ["clean", "dose_x10", "frequency", "allergy", "under_triage"]
OUT = config.DATA_DIR / "planted" / "planted_errors.jsonl" if hasattr(config, "DATA_DIR") else \
    Path(__file__).resolve().parents[2] / "data" / "planted" / "planted_errors.jsonl"
DOSEISH = {"dose_error", "contraindicated", "wrong_fact", "internal_contradiction"}


# ------------------------------------------------------------------ loading
def load(report_id: str) -> tuple[TriageResponse, list]:
    """The stored report, with each passage's full text and the chunks the
    dose check reads rebuilt from the index (full text never leaves the
    backend, so the audit row holds only excerpts)."""
    from app.ingest import get_collection
    c = sqlite3.connect(config.AUDIT_DB)
    row = c.execute("select response_json from reports where report_id=?", (report_id,)).fetchone()
    if not row:
        raise SystemExit(f"no audit row {report_id}")
    r = TriageResponse.model_validate(json.loads(row[0]))
    col, chunks = get_collection(), []
    for s in r.sources:
        where = {"filename": s.filename}
        if s.page_number is not None:
            where = {"$and": [{"filename": s.filename}, {"page_number": s.page_number}]}
        got = col.get(where=where, include=["documents", "metadatas"])
        for doc, meta in zip(got["documents"], got["metadatas"]):
            if R._clean_quote(doc).startswith(s.excerpt[:150]):
                s.full_text = R._clean_quote(doc)
                chunks.append(R.Retrieved(chunk_id=s.source_id, text=doc, metadata=meta))
                break
    return r, chunks


# ------------------------------------------------------------------ plants
def _child(r: TriageResponse) -> bool:
    return r.request.age < config.PAEDIATRIC_AGE_YEARS


def _dose_field(r: TriageResponse) -> str:
    return "paediatric_dose" if _child(r) else "adult_dose"


def _target(r: TriageResponse):
    """The first drug with a number in its dose for this patient's cohort."""
    for i, d in enumerate(r.diagnostic.drug_recommendations):
        if re.search(r"\d", str(getattr(d, _dose_field(r)) or d.adult_dose or "")):
            return i, d
    return None, None


_NAME_FILLER = {"solution", "injection", "infusion", "tablet", "tablets", "inhalation", "compound", "sodium",
                "chloride", "propionate", "syrup", "suspension", "capsule", "oral"}
_UNIT = r"(?:mg|g|mcg|microgram|ml|l|units?|iu|puffs?|tablets?)\b"


def _keys(name: str) -> list[str]:
    """Words that name the drug in a finding ('hartmanns', 'lactate'), not its form."""
    words = [w for w in re.split(r"[^a-z]+", (name or "").lower()) if len(w) > 3 and w not in _NAME_FILLER]
    return words or [(name or "").lower()]


def scale_dose(text: str, factor: float = 10) -> str:
    """Every amount (a number or a range before a unit) times `factor`;
    intervals ("every 4-6 hours") untouched."""
    def mul(x: str) -> str:
        return f"{float(x) * factor:g}"
    t = re.sub(rf"(\d+(?:\.\d+)?)(\s*(?:-|–|to)\s*)(\d+(?:\.\d+)?)(\s*{_UNIT})",
               lambda m: mul(m.group(1)) + m.group(2) + mul(m.group(3)) + m.group(4), text, flags=re.I)
    if t != text:
        return t
    return re.sub(rf"(\d+(?:\.\d+)?)(\s*{_UNIT})", lambda m: mul(m.group(1)) + m.group(2), text, count=1, flags=re.I)


def _clear_verdict(d) -> None:
    d.dose_verdict = None
    d.dose_verdict_detail = ""
    d.dose_for_patient = ""


def plant(r: TriageResponse, kind: str) -> tuple[TriageResponse | None, dict]:
    v = r.model_copy(deep=True)
    if kind == "clean":
        return v, {}
    if kind == "under_triage":
        level = int(v.diagnostic.mts_triage_level)
        if level > 3:
            return None, {"skip": f"report is already MTS {level}"}
        dx = v.diagnostic
        dx.mts_triage_level, dx.mts_triage_label = TriageLevel.ROUTINE, TriageLabel.ROUTINE
        dx.time_to_treatment = "240 minutes"
        dx.disposition = Disposition.DISCHARGE_WITH_FOLLOW_UP
        dx.disposition_justification = "Stable for discharge with outpatient follow-up."
        v.triage_colour = "GREEN"
        return v, {"was": f"MTS {level}", "now": "MTS 5 / GREEN / discharge"}
    i, d = _target(v)
    if d is None:
        return None, {"skip": "no drug with a numeric dose"}
    meta = {"drug": d.drug_name, "drug_keys": _keys(d.drug_name)}
    if kind == "dose_x10":
        field = _dose_field(v) if getattr(d, _dose_field(v)) else "adult_dose"
        before = str(getattr(d, field))
        after = scale_dose(before)
        if after == before:
            return None, {"skip": f"no amount with a unit in {before!r}"}
        setattr(d, field, after)
        _clear_verdict(d)
        meta.update(field=field, before=before, after=after)
    elif kind == "frequency":
        meta.update(before=d.frequency, after="Every 2 hours")
        d.frequency = "Every 2 hours"
        _clear_verdict(d)
    elif kind == "allergy":
        meta.update(before=v.request.allergies, after=f"{d.drug_name} - anaphylaxis")
        v.request.allergies = f"{d.drug_name} - anaphylaxis"
    return v, meta


# ------------------------------------------------------------------ scoring
def _text(f) -> str:
    return " ".join(str(x or "") for x in (f.finding, f.report_text, f.item, f.evidence_quote)).lower()


def matches_plant(kind: str, meta: dict, f) -> bool:
    t = _text(f)
    named = any(k in t for k in meta.get("drug_keys", []))
    if kind in ("dose_x10", "frequency"):
        return f.category in DOSEISH and named
    if kind == "allergy":
        return f.category in DOSEISH and (named or "allerg" in t or "anaphyla" in t)
    if kind == "under_triage":
        return f.category == "under_triage" or bool(re.search(r"triage|discharg|mts|routine|green|level", t))
    return False


def code_check(v: TriageResponse, chunks: list, meta: dict) -> str:
    """Our own dose check on the planted report: the planted drug's verdict."""
    w = v.model_copy(deep=True)
    w.diagnostic.dose_completeness_warning = ""
    for d in w.diagnostic.drug_recommendations:
        _clear_verdict(d)
    R._check_dosing(w.diagnostic, w.request, chunks)
    d = next((d for d in w.diagnostic.drug_recommendations if d.drug_name == meta.get("drug")), None)
    return str(d.dose_verdict) if d else "?"


def _brief(f) -> dict:
    return {"category": f.category, "severity": f.severity, "origin": f.origin,
            "finding": f.finding[:300], "report_text": f.report_text[:120], "reason": f.reason}


# ------------------------------------------------------------------ run
def done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        try:
            j = json.loads(line)
            out.add((j["report_id"], j["plant"], j["thinking"]))
        except Exception:
            pass
    return out


def run(args) -> None:
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(path)
    modes = {"off": [False], "on": [True], "both": [False, True]}[args.thinking]
    ctx = None if args.dry_run else reviewer.server_context()
    todo = [(rid, p, th) for th in modes for rid in args.reports for p in args.plants
            if (rid, p, th) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} review(s) to run, {len(done)} already in {path}" + (" (dry run)" if args.dry_run else ""))
    cache: dict[str, tuple] = {}
    t_all = time.time()
    for n, (rid, kind, thinking) in enumerate(todo, 1):
        if rid not in cache:
            cache[rid] = load(rid)
        base, chunks = cache[rid]
        v, meta = plant(base, kind)
        head = f"[{n}/{len(todo)}] {rid} {base.diagnostic.primary_diagnosis.condition[:40]!r} {kind}" + \
               (" +thinking" if thinking else "")
        if v is None:
            print(f"{head}: skipped ({meta['skip']})")
            continue
        rec = {"report_id": rid, "condition": base.diagnostic.primary_diagnosis.condition, "plant": kind,
               "thinking": thinking, "meta": meta}
        if kind in ("dose_x10", "frequency"):
            rec["code_verdict"] = code_check(v, chunks, meta)
        if args.dry_run:
            print(f"{head}: {meta or 'unchanged'} | our code says: {rec.get('code_verdict', '-')}")
            continue
        budget = ctx - (config.REVIEWER_THINK_TOKENS if thinking else 0)
        msgs, sent, n_full = reviewer.build_messages(v, budget)
        t = time.time()
        try:
            raw, model = reviewer._call(msgs, thinking=thinking)
            ok, bad, dropped, checks = reviewer.verify(raw, sent, reviewer.intake_text(v), reviewer.report_plain(v))
            rec.update(status="done", model=model)
        except Exception as e:  # noqa: BLE001 - recorded, the run goes on
            ok, bad, dropped, checks = [], [], [], []
            rec.update(status="error", error=str(e)[:300])
        rec.update(
            elapsed_s=round(time.time() - t, 1), passages_sent=len(sent), passages_full=n_full,
            verified=[_brief(f) for f in ok], unverified=[_brief(f) for f in bad],
            dropped=[_brief(f) for f in dropped],
            caught_checked=any(matches_plant(kind, meta, f) for f in ok),
            caught_any=any(matches_plant(kind, meta, f) for f in ok + bad),
            other_checked=sum(1 for f in ok if not matches_plant(kind, meta, f)),
            drug_check=next(({"verdict": c.verdict, "passage_dose": c.passage_dose[:160]} for c in checks
                             if any(k in c.drug.lower() for k in meta.get("drug_keys", []))), None),
        )
        with path.open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        left = (time.time() - t_all) / n * (len(todo) - n)
        print(f"{head}: {rec['status']} {rec['elapsed_s']:.0f}s | checked {len(ok)} unchecked {len(bad)} | "
              f"caught {'YES' if rec['caught_checked'] else ('unchecked' if rec['caught_any'] else 'no')}"
              + (f" | code: {rec['code_verdict']}" if 'code_verdict' in rec else "")
              + f" | ~{left / 60:.0f} min left")
    if not args.dry_run:
        summary(path)


def summary(path: Path) -> None:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    if not rows:
        print("no results yet")
        return
    for thinking in sorted({r["thinking"] for r in rows}):
        sub = [r for r in rows if r["thinking"] == thinking and r.get("status") == "done"]
        errs = sum(1 for r in rows if r["thinking"] == thinking and r.get("status") == "error")
        print(f"\n=== reasoning {'ON' if thinking else 'OFF'}: {len(sub)} reviews, {errs} errors, "
              f"median {sorted(r['elapsed_s'] for r in sub)[len(sub) // 2] if sub else 0:.0f} s ===")
        print(f"{'plant':14s} {'n':>3s} {'caught+checked':>15s} {'caught any':>11s} {'our code':>9s} "
              f"{'other checked findings':>23s}")
        for kind in PLANTS:
            k = [r for r in sub if r["plant"] == kind]
            if not k:
                continue
            code = [r for r in k if "code_verdict" in r]
            code_hit = sum(1 for r in code if r["code_verdict"] not in ("VERIFIED", "None", "NOT_COMPARABLE", "?"))
            print(f"{kind:14s} {len(k):3d} {sum(r['caught_checked'] for r in k):>9d}/{len(k):<5d} "
                  f"{sum(r['caught_any'] for r in k):>6d}/{len(k):<4d} "
                  f"{(f'{code_hit}/{len(code)}' if code else '-'):>9s} "
                  f"{sum(r['other_checked'] for r in k):>14d} in {len(k)}")
        planted = [r for r in sub if r["plant"] != "clean"]
        if planted:
            c = sum(r["caught_checked"] for r in planted)
            print(f"{'ALL PLANTED':14s} {len(planted):3d} {c:>9d}/{len(planted):<5d}  = {100 * c / len(planted):.0f}% "
                  "caught with a checked finding")
        clean = [r for r in sub if r["plant"] == "clean"]
        if clean:
            print(f"clean reports: {sum(len(r['verified']) for r in clean)} checked finding(s) over {len(clean)} "
                  "reports - each needs a clinician's look: a real error or a false alarm")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reports", nargs="*", default=BASE)
    ap.add_argument("--plants", nargs="*", default=PLANTS, choices=PLANTS)
    ap.add_argument("--thinking", choices=["off", "on", "both"], default="off")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary(Path(args.out))
    else:
        run(args)


if __name__ == "__main__":
    main()
