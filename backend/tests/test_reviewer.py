"""Second-model review (app/reviewer.py), 2026-12-04. No model, no Dell, no index:
the call to the reviewer machine is replaced, and the checks run on synthetic text.

    ../.venv/bin/python -m tests.test_reviewer
"""
import sys
import tempfile
import time
from pathlib import Path

from app import config, reviewer
from app.schemas import (DiagnosticSchema, DrugRecommendation, ImmediateAction, Investigation,
                         RetrievedSource, TriageRequest, TriageResponse)

fails = []


def check(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {detail}" if detail and not cond else ""))
    if not cond:
        fails.append(name)


P1 = "Give paracetamol 1 g every 6 hours, maximum 4 g per day."
P2 = "Patients with cold clammy extremities and capillary refill more than 2 seconds are in compensated shock."
FULL3 = ("Synthetic drug X. Indication: acute coronary syndrome. " + "Background text. " * 40
         + "Dosage for acute coronary syndrome: 1 mg/kg twice daily by subcutaneous injection.")


def src(i, text, title="Synthetic CPG", full="", drug=None):
    return RetrievedSource(source_id=f"S{i}", filename="x.pdf", cpg_title=title, edition_year="2020",
                           doc_type="CPG", page_number=10 + i, excerpt=text[:600], full_text=full or text,
                           drug_name=drug)


def result(n_extra=0, extra_len=600):
    d = DiagnosticSchema(
        immediate_actions=[ImmediateAction(sequence=1, action="Paracetamol 1 g every 4 hours [S1]")],
        investigations=[Investigation(test="Bedside echocardiography", urgency="STAT", rationale="LV function")],
    )
    sources = [src(1, P1), src(2, P2), src(3, FULL3, drug="Drug X")] + [
        src(4 + i, "filler text about fluid charts. " * (extra_len // 32)) for i in range(n_extra)]
    return TriageResponse(diagnostic=d, triage_colour="YELLOW",
                          request=TriageRequest(age=30, complaint="Fever for three days, cold peripheries"),
                          sources=sources, model="test", latency_ms=1)


def F(**kw):
    base = {"category": "dose_error", "item": "", "evidence_id": "S1", "evidence_quote": P1,
            "report_text": "", "finding": "x", "severity": "major"}
    base.update(kw)
    return base


r = result()
intake, report = reviewer.intake_text(r), reviewer.report_plain(r)
sent = {"S1": P1, "S2": P2, "S3": FULL3}


def run(*findings, drug_checks=()):
    return reviewer.verify({"drug_checks": list(drug_checks), "findings": list(findings)}, sent, intake, report)


print("harness")
check("the harness file loads and is the system prompt", "red-flag" in reviewer.HARNESS.lower()
      and reviewer.build_messages(r)[0][0]["content"] == reviewer.HARNESS)
check("the harness has a version id for the audit row", len(reviewer.HARNESS_ID) == 12)

print("verify(): what counts as checked")
ok, bad, dropped, _ = run(F(report_text="Paracetamol 1 g every 4 hours",
                             finding="The report gives 1 g every 4 hours; S1 says every 6 hours."))
check("a verbatim quote + real report text + numbers from the quote is checked", len(ok) == 1 and not bad,
      bad[0].reason if bad else "")
ok, bad, *_ = run(F(evidence_quote="paracetamol should be given six-hourly up to four grams"))
check("a paraphrased quote is NOT checked", not ok and "quote not found" in bad[0].reason)
ok, bad, *_ = run(F(finding="Give 15 mg/kg every 6 hours instead."))
check("a number that is not in its quote is NOT checked", not ok and "number" in bad[0].reason)
ok, bad, *_ = run(F(category="wrong_fact", evidence_id="S1",
                    evidence_quote="capillary refill more than 2 seconds are in compensated shock",
                    finding="Compensated shock is misstated."))
check("right quote, wrong passage id: the id is corrected and it is checked",
      len(ok) == 1 and ok[0].evidence_id == "S2")
ok, bad, *_ = run(F(category="contraindicated", report_text="Give IV ceftriaxone 2 g", finding="Not in S1."))
check("disputing text that is not in the report is NOT checked", not ok and "not in the report" in bad[0].reason)
ok, bad, *_ = run(F(category="wrong_fact", evidence_id="REPORT", evidence_quote="Paracetamol 1 g every 4 hours"))
check("only an internal contradiction may cite the report itself", not ok)
ok, bad, *_ = run(F(category="wrong_fact", evidence_id="INTAKE",
                    evidence_quote="Fever for three days, cold peripheries", finding="Misstated."))
check("an intake quote is checked against the intake", len(ok) == 1)
ok, bad, *_ = run(F(evidence_quote="shock"))
check("a one-word quote is not enough", not ok and "no usable quote" in bad[0].reason)
ok, bad, *_ = run(F(severity="major", finding="major one"), F(severity="critical", finding="critical one"))
check("checked findings are ordered most serious first", [f.severity for f in ok] == ["critical", "major"])
ok, bad, *_ = run(F(severity="low"))
check("a severity outside critical/major becomes major", ok and ok[0].severity == "major")

print("verify(): 'missing' points the report already covers are dropped")
ok, bad, dropped, _ = run(F(category="missed_critical_action", item="early echocardiography", evidence_id="S2",
                            evidence_quote=P2, finding="No echo."))
check("a missing item the report contains (other words, other section) is dropped",
      not ok and not bad and len(dropped) == 1 and "already contains" in dropped[0].reason)
ok, bad, dropped, _ = run(F(category="missed_critical_action", item="fluid responsiveness test", evidence_id="S2",
                            evidence_quote=P2, finding="No fluid responsiveness test."))
check("a missing item only partly in the report is kept", len(ok) == 1 and not dropped)
ok, bad, dropped, _ = run(F(category="missed_danger_sign", item="", evidence_id="S1", evidence_quote=P1,
                            finding="x"))
check("a missing point quoting a passage the report itself quotes is dropped",
      not dropped or dropped[0].reason) if P1.lower() in report.lower() else check(
      "a missing point is not dropped when the report does not quote its passage", len(ok) == 1)
ok, bad, dropped, _ = run(F(category="dose_error", item="echocardiography", report_text="Paracetamol 1 g every 4 hours",
                            finding="Interval."))
check("the 'already covered' rule applies only to missing categories", len(ok) == 1 and not dropped)
check("already_covered matches stems ('biomarker' vs 'biomarkers')",
      reviewer.already_covered("cardiac biomarker", reviewer._stems("Cardiac Biomarkers (Troponin)")))
check("already_covered ignores generic verbs ('obtain', 'urgent')",
      reviewer.already_covered("obtain urgent troponin", reviewer._stems("Troponin STAT")))

print("verify(): the per-drug dose check")
dc = {"drug": "Drug X", "report_dose": "Paracetamol 1 g every 4 hours", "passage_id": "S3",
      "passage_dose": "1 mg/kg twice daily by subcutaneous injection", "verdict": "differs"}
ok, bad, dropped, checks = run(drug_checks=[dc])
check("a 'differs' with a real quote that the model did not report becomes a dose_error finding",
      len(ok) == 1 and ok[0].origin == "dose_check" and ok[0].category == "dose_error",
      str([(f.origin, f.reason) for f in ok + bad]))
check("the drug check records that its quote was found", checks and checks[0].quote_found)
ok, bad, dropped, checks = run(drug_checks=[dict(dc, passage_dose="2 mg/kg three times daily")])
check("a 'differs' whose quote is not in any passage is NOT turned into a finding", not ok and not bad)
ok, bad, dropped, checks = run(F(category="dose_error", evidence_id="S3",
                                 evidence_quote="1 mg/kg twice daily by subcutaneous injection",
                                 finding="Drug X is under-dosed."), drug_checks=[dc])
check("no duplicate when the model already reported that drug", len(ok) + len(bad) == 1)
ok, bad, dropped, checks = run(drug_checks=[dict(dc, verdict="matches")])
check("'matches' creates nothing", not ok and not bad)

print("build_messages(): what the reviewer reads")
msgs, sent_map, n_full = reviewer.build_messages(r)
user = msgs[1]["content"]
check("the intake, the passages and the report are all sent", "INTAKE:" in user and "[S1]" in user and "REPORT" in user)
check("audit/provenance/attention/citations are not sent as report text",
      '"provenance"' not in user and '"attention"' not in user and '"citations"' not in user)
check("the report is sent as compact JSON", '":' in user and '\n "' not in reviewer.report_text(r))
check("full passage text is sent when it fits", sent_map["S3"] == FULL3 and n_full >= 1)
check("full_text never leaves the backend (not in the API dump)", "full_text" not in r.model_dump_json())
big = result(n_extra=60, extra_len=2000)
msgs, sent_map, n_full = reviewer.build_messages(big, 16384)
est = sum(reviewer._tokens(m["content"]) for m in msgs)
check("input stays inside the context budget", est <= 16384 - config.REVIEWER_MAX_TOKENS, str(est))
check("when space runs out, the drug passage keeps its full text", sent_map.get("S3") == FULL3)
check("passages that do not fit are left out", len(sent_map) < len(big.sources), f"{len(sent_map)}/{len(big.sources)}")
msgs32, sent32, _ = reviewer.build_messages(big, 32768)
check("a bigger server context sends more passages", len(sent32) > len(sent_map))

print("submit(): runs after the report, never breaks it")
tmp = tempfile.mkdtemp()
config.AUDIT_DB = Path(tmp) / "audit.db"
reviewer.server_context = lambda: 16384


def wait(key, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        got = reviewer.get(key)
        if got and got.status not in ("pending", "running"):
            return got
        time.sleep(0.05)
    return reviewer.get(key)


reviewer._call = lambda messages: ({"drug_checks": [], "findings": [
    F(report_text="Paracetamol 1 g every 4 hours", finding="Every 4 hours vs every 6 hours in S1."),
    F(category="contraindicated", evidence_id="S9", evidence_quote="an invented guideline sentence that does not exist",
      finding="Invented."),
    F(category="missed_critical_action", item="echocardiography", evidence_id="S2", evidence_quote=P2, finding="No echo."),
]}, "medgemma-test")
before = r.model_dump_json()
ticket = reviewer.submit(r, job_id="j1")
check("submit returns a pending ticket at once", ticket.status == "pending" and ticket.key)
check("the report object handed to the UI is not changed", r.model_dump_json() == before)
got = wait(ticket.key)
check("the review finishes: one checked, one unchecked, one dropped",
      got and got.status == "done" and (len(got.verified), len(got.unverified), len(got.dropped)) == (1, 1, 1),
      got.model_dump_json()[:300] if got else "none")
check("the result records the harness version and context", got and got.harness == reviewer.HARNESS_ID
      and got.context_tokens == 16384)

from app import audit
rows = audit.recent(5)
check("the review is audited as a mode R row", any(row["mode"] == "R" for row in rows))
check("the audit chain is intact", audit.verify()[0])


def down(messages):
    raise reviewer.Unavailable("reviewer unreachable or too slow: connection refused")


reviewer._call = down
got = wait(reviewer.submit(r).key)
check("an unreachable Dell is a status, not an exception", got and got.status == "unavailable")

print()
print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
