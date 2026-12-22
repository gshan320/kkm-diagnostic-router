"""Aortic dissection: what is blocked, what is only flagged, and what must stay
silent. No model, no server.

    ../.venv/bin/python -m tests.test_aortic_dissection
"""
import sys

from app import contraindications as C
from app import rag_engine as R
from app.schemas import DiagnosticSchema, TriageRequest

fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"   [{detail}]" if not ok and detail else ""))
    if not ok:
        fails.append(name)


ACS = "Acute coronary syndrome, likely STEMI"
PLAN = [("Aspirin", "300 mg"), ("Heparin", "5000 units"), ("Tenecteplase", "40 mg"), ("Morphine", "2 mg")]


def report(primary=ACS, differentials=(), actions=(), drugs=PLAN, cautions=None, **intake):
    """The report after the contraindication check, with its intake."""
    intake = {"age": 58, "weight_kg": 78, "complaint": "central chest pain", "ecg_findings": ["st_elevation"], **intake}
    req = TriageRequest(**intake)
    d = DiagnosticSchema.model_validate({
        "primary_diagnosis": {"condition": primary, "reasoning": "", "confidence": "MODERATE"},
        "differential_diagnoses": [{"condition": c} for c in differentials],
        "immediate_actions": [{"sequence": i, "action": a} for i, a in enumerate(actions, 1)],
        "drug_recommendations": [{"drug_name": n, "adult_dose": dose, "cautions": (cautions or {}).get(n, "")}
                                 for n, dose in drugs]})
    R._check_contraindications(d, req)
    return d, req


def names(d) -> list[str]:
    return [x.drug_name for x in d.drug_recommendations]


def rows(d) -> list:
    return [c for c in d.contraindications if c.rule in C.DISSECTION_RULES]


print("\n1. How the record is read")
N, S, L = C.DISSECTION_NAMED, C.DISSECTION_SIGNS, C.DISSECTION_LISTED
for text, primary, considered, want in [
    ("chest pain", "Acute aortic dissection", "", N),
    ("chest pain", "Suspected type A dissection", "", N),
    ("chest pain", "Aortic dissection with inferior STEMI", "", N),
    ("Referred as ?aortic dissection", ACS, "", N),
    ("To rule out aortic dissection", ACS, "", N),
    ("Aortic dissection cannot be excluded", ACS, "", N),
    ("chest pain", "ACS, rule out aortic dissection", "", S),
    ("Sudden tearing chest pain radiating to the back", ACS, "", S),
    ("Radial pulses unequal", ACS, "", S),
    ("Blood pressure differs between the arms", ACS, "", S),
    ("BP right arm 180/95, left arm 140/80", ACS, "", S),
    ("CXR shows widened mediastinum", ACS, "", S),
    ("chest pain", ACS, "Aortic dissection", L),
    ("Father had an aortic dissection", ACS, "", L),
    ("Aortic dissection repaired in 2015", ACS, "", L),
    # silent
    ("chest pain", ACS, "Pulmonary embolism", ""),
    ("CT aorta: aortic dissection excluded", ACS, "Aortic dissection", ""),
    ("Tearing chest pain. Aortic dissection ruled out on CT", ACS, "Aortic dissection", ""),
    ("BP right arm 140/80, left arm 135/80", ACS, "", ""),
    ("Pain in both arms, different from the usual angina", ACS, "", ""),
    ("Both eyes tearing, mild back pain", "Conjunctivitis", "", ""),
    ("neck pain", "Carotid artery dissection", "", ""),
    ("neck pain", "Ischaemic stroke", "Vertebral artery dissection", ""),
    ("chest pain", "Spontaneous coronary artery dissection", "", ""),
]:
    got = C.dissection_evidence(text, primary, considered)
    check(f"{text!r} / {primary!r} / {considered!r} -> {want or 'silent'}",
          got.startswith(want) if want else got == "", got)

print("\n2. Diagnosed, or written in the intake: blood thinners and clot-busters are removed")
for label, kw in (("working diagnosis", dict(primary="Acute aortic dissection")),
                  ("written by the referrer", dict(history="Referred from clinic, ?aortic dissection"))):
    d, _ = report(**kw)
    check(f"{label}: only morphine is left", names(d) == ["Morphine"], str(names(d)))
    check(f"{label}: all three are listed as withheld", len(d.withheld_drugs) == 3)
    check(f"{label}: the fibrinolytic reason cites its KKM page",
          any("p171" in c.reason and c.rule == "fibrinolytic_in_aortic_dissection" for c in rows(d)))
d, _ = report(primary="Acute aortic dissection", actions=["Start anticoagulation", "Load with DAPT"])
check("an order by class name is removed too", d.immediate_actions == [])

print("\n3. Signs only, in a plan for a heart attack")
d, _ = report(complaint="Sudden tearing chest pain radiating to the back")
check("the fibrinolytic is removed", names(d) == ["Aspirin", "Heparin", "Morphine"], str(names(d)))
caution = [c for c in rows(d) if c.severity == "CAUTION"]
check("blood thinners stay, in ONE caution row", len(caution) == 1 and "aspirin" in caution[0].item.lower()
      and "heparin" in caution[0].item.lower(), str([c.item for c in caution]))

print("\n4. Only on the model's differential list")
d, _ = report(differentials=["Aortic dissection"])
check("nothing is removed", names(d) == [n for n, _ in PLAN], str(names(d)))
check("one caution row, not one per drug", len(rows(d)) == 1 and rows(d)[0].severity == "CAUTION", str(rows(d)))

print("\n5. Silent when it should be")
for label, kw in (("no dissection anywhere", {}),
                  ("denied in the history", dict(history="No tearing pain. No features of aortic dissection")),
                  ("carotid dissection, treated with aspirin", dict(primary="Carotid artery dissection"))):
    d, _ = report(**kw)
    check(label, not rows(d) and "Aspirin" in names(d), str(rows(d)))

print("\n6. Orders that are right are not removed")
AD = "Acute aortic dissection"
good = ["Hold aspirin and heparin until the aorta is imaged", "Do not give anticoagulants"]
d, _ = report(primary=AD, actions=good, drugs=[])
check("'hold' and 'do not give' stay", [a.action for a in d.immediate_actions] == good,
      str([a.action for a in d.immediate_actions]))
d, _ = report(primary=AD, actions=["Hold aspirin and start heparin"], drugs=[])
check("'hold X and start Y' is still caught for Y", d.immediate_actions == [])
d, _ = report(primary=AD, drugs=[("Morphine", "2 mg")], cautions={"Morphine": "May interact with clopidogrel"})
check("a drug whose caution names a blood thinner stays", names(d) == ["Morphine"])
d, _ = report(complaint="tearing chest pain", actions=["Arrange primary PCI, or fibrinolysis if delayed"], drugs=[])
check("PCI-or-fibrinolysis keeps its PCI and says no fibrinolytic",
      len(d.immediate_actions) == 1 and "Do NOT give a fibrinolytic" in d.immediate_actions[0].action,
      str(d.immediate_actions))

print("\n7. The server itself does not add what the rule removes")
d, req = report(primary=AD, differentials=["STEMI"], drugs=[])
added = [g.element for g in R._gaps(req, d)[1] if g.item is None]
check("diagnosed: no aspirin, second antiplatelet or reperfusion is asked for",
      not any(w in " ".join(added).lower() for w in ("aspirin", "antiplatelet", "reperfusion", "fibrinolysis")),
      str(added))
d, req = report(complaint="tearing chest pain", drugs=[])
added = " ".join(g.element for g in R._gaps(req, d)[1] if g.item is None)
check("signs only: no fibrinolysis fallback, aspirin still asked for",
      "Fibrinolysis, if" not in added and "Aspirin" in added, added)
d, req = report(drugs=[])
check("a plain STEMI still gets the fallback",
      any(g.element.startswith("Fibrinolysis, if") for g in R._gaps(req, d)[1]))
d, req = report(complaint="tearing chest pain", drugs=[("Heparin", "5000 units")])
R._apply_route_doses(d, req)
routes = [x.route for x in d.drug_recommendations[0].route_doses]
check("signs only: no 'With fibrinolysis' dose line", routes == ["During PCI"], str(routes))

print("\n8. Medicines already taken")
d, _ = report(primary=AD, drugs=[], current_medications="Warfarin 3 mg OD, metformin 500 mg BD")
check("warfarin at home is flagged for review", [c.item.lower() for c in rows(d)] == ["warfarin"],
      str(d.contraindications))
d, _ = report(differentials=["Aortic dissection"], drugs=[], current_medications="Aspirin 100 mg OD")
check("  not on a differential alone", not rows(d))
d, _ = report(drugs=[("Heparin", "5000 units")], current_medications="Warfarin 3 mg OD")
R._apply_route_doses(d, _)
R._check_contraindications(d, _)
check("heparin's 'With fibrinolysis' dose line is not read as a fibrinolytic order", names(d) == ["Heparin"],
      str([(c.rule, c.where) for c in d.contraindications]))

print("\n9. A STEMI diagnosis against the recorded ECG")
def ecg(**kw):
    req = TriageRequest(age=58, **{"complaint": "chest pain", **kw})
    d = DiagnosticSchema.model_validate({"primary_diagnosis": {
        "condition": "Inferior STEMI", "reasoning": "x", "confidence": "HIGH"}})
    R._check_finding_consistency(d, req)
    return d.consistency_warning, d.primary_diagnosis.confidence.value
check("ST depression only contradicts it", "ST depression only" in ecg(ecg_findings=["st_depression"])[0])
check("no ECG: no contradiction, but not HIGH confidence", ecg() == ("", "MODERATE"), str(ecg()))
check("ST elevation recorded: untouched", ecg(ecg_findings=["st_elevation"]) == ("", "HIGH"))
check("ST elevation typed in the history: untouched",
      ecg(history="ECG: ST elevation II, III, aVF") == ("", "HIGH"))

print("\n" + "=" * 70)
if fails:
    print(f"{len(fails)} FAILED: " + "; ".join(fails))
    sys.exit(1)
print("All checks passed.")
