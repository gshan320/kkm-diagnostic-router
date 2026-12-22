"""KKM's contraindications to fibrinolysis (ACS p171, Ischaemic Stroke p86) and
internal bleeding: what is blocked, what is flagged, what stays silent.
No model, no server.

    ../.venv/bin/python -m tests.test_bleeding_and_fibrinolysis
"""
import sys
from datetime import date

from app import config, contraindications as C, fibrinolysis as F, focus
from app import rag_engine as R
from app import schemas as S
from app.schemas import DiagnosticSchema, TriageRequest

fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"   [{detail}]" if not ok and detail else ""))
    if not ok:
        fails.append(name)


STEMI, STROKE = "Acute coronary syndrome, likely STEMI", "Acute ischaemic stroke"
PLAN = [("Aspirin", "300 mg"), ("Heparin", "5000 units"), ("Tenecteplase", "40 mg"), ("Morphine", "2 mg")]


def report(primary=STEMI, differentials=(), actions=(), drugs=PLAN, **intake):
    intake = {"age": 58, "weight_kg": 78, "complaint": "central chest pain", "ecg_findings": ["st_elevation"], **intake}
    req = TriageRequest(**intake)
    d = DiagnosticSchema.model_validate({
        "primary_diagnosis": {"condition": primary, "reasoning": "", "confidence": "MODERATE"},
        "differential_diagnoses": [{"condition": c} for c in differentials],
        "immediate_actions": [{"sequence": i, "action": a} for i, a in enumerate(actions, 1)],
        "drug_recommendations": [{"drug_name": n, "adult_dose": dose} for n, dose in drugs]})
    R._check_contraindications(d, req)
    return d, req


def names(d) -> list[str]:
    return [x.drug_name for x in d.drug_recommendations]


def rows(d, *rules) -> list:
    return [c for c in d.contraindications if c.rule in (rules or C.RECORDED_RULES | F.RULES)]


print("\n1. Each KKM quote is on its cited page")
if all((config.DATA_DIR / "raw_pdfs" / f).exists() for f in F._PDF.values()):
    check("all quotes found", F.verify() == [], str(F.verify()))
else:
    print("  skip (the guideline PDFs are not on this machine)")

print("\n2. How the record is read: heart attack (ACS p171)")
TODAY = date(2026, 12, 22)


def verdict(text: str, dx: str, **kw) -> str:
    f = F.findings(F.hits(focus.strip_negated(text), dx, today=TODAY, **kw), [("x", "tenecteplase")])
    return f[0].severity if f else ""


for want, texts in {
    "ABSOLUTE": ["Intracranial bleed 5 years ago", "ICB in 2015", "Haemorrhagic stroke 2020", "Ischaemic stroke 3 months ago",
                 "stroke 3/12 ago", "CVA September 2026", "DM diagnosed 10 years ago, stroke last month",
                 "Known cerebral arteriovenous malformation", "Brain tumour (meningioma)", "haemophilia A",
                 "Major surgery 2 weeks ago", "recent surgery", "POD 5 laparotomy", "3 weeks post CABG",
                 "surgery 12/12/2026", "Stroke in 2019 and hip replacement 2 weeks ago", "Fell with head injury",
                 "Head injury last week", "GI bleed 2 weeks ago", "melaena for 2 days"],
    # relative in KKM, or absolute with a date the intake does not settle
    "CAUTION": ["stroke 8 months ago", "stroke last year", "Old CVA", "Previous stroke, chest pain 2 hours ago",
                "Chest pain started 2 hours ago with previous stroke", "PSH: appendicectomy", "TIA 2 months ago",
                "uncontrolled hypertension", "infective endocarditis", "on apixaban", "CPR for 25 minutes",
                "haematuria", "active peptic ulcer", "delivered 3 days ago", "given streptokinase 4 months ago"],
    "": ["Appendicectomy 10 years ago", "CABG 2 months ago", "head injury 10 years ago", "TIA 2 years ago",
         "Father had a stroke", "Family history: diabetes, stroke", "No stroke, no ICH", "CT brain: ICH excluded",
         "pulmonary AVM", "Cataract surgery last week", "planned for surgery", "warfarin stopped, stopped apixaban",
         "CPR for 5 minutes", "well controlled hypertension"],
}.items():
    for t in texts:
        check(f"{t!r} -> {want or 'silent'}", verdict(t, STEMI) == want, verdict(t, STEMI))
check("BP 190/100 -> caution: lower it first", verdict("", STEMI, systolic=190, diastolic=100) == "CAUTION")
check("BP 180/110 -> silent (KKM says above)", verdict("", STEMI, systolic=180, diastolic=110) == "")
check("pregnant -> caution", verdict("", STEMI, pregnant=True) == "CAUTION")

print("\n3. The same history in an acute stroke is relative, as KKM prints (p86)")
for want, texts in {
    "CAUTION": ["Intracranial bleed 5 years ago", "Ischaemic stroke 2 months ago", "Old CVA", "MI 3 weeks ago",
                "Major surgery last week", "GI bleed 2 weeks ago", "seizure at onset", "on haemodialysis"],
    "": ["sudden right weakness, stroke 1 hour ago", "stroke 5 months ago", "3 weeks post CABG", "meningioma"],
}.items():
    for t in texts:
        check(f"{t!r} -> {want or 'silent'}", verdict(t, STROKE) == want, verdict(t, STROKE))
d, _ = report(primary=STROKE, complaint="sudden right-sided weakness 1 hour ago, stroke", ecg_findings=[],
              drugs=[("Alteplase", "0.9 mg/kg")])
check("alteplase for the acute stroke itself is left alone", names(d) == ["Alteplase"] and not rows(d), str(rows(d)))

print("\n4. In the report")
d, _ = report(history="Ischaemic stroke 3 months ago")
row = rows(d, F.ABSOLUTE_RULE)
check("tenecteplase is removed; aspirin and heparin stay", names(d) == ["Aspirin", "Heparin", "Morphine"], str(names(d)))
check("the row quotes KKM with its page", len(row) == 1 and "History of ischemic stroke within 6 months" in row[0].reason
      and "p171" in row[0].reason, str(row))
check("the row shows the intake's own words", row and row[0].trigger == "Ischaemic stroke 3 months ago", str(row))
d, _ = report(history="Old CVA. On apixaban")
check("undated or relative: kept, with one caution row",
      "Tenecteplase" in names(d) and len(rows(d)) == 1 and "Confirm the date" in rows(d)[0].reason, str(rows(d)))
d, _ = report(differentials=["Haemorrhagic stroke 2 weeks ago", "Brain tumour"], drugs=[("Tenecteplase", "40 mg")])
check("the model's differentials do not feed KKM's list", not rows(d, *F.RULES), str(rows(d)))
AVM = dict(history="Known cerebral AVM", drugs=[])
d, _ = report(actions=["Arrange primary PCI, or fibrinolysis if delayed"], **AVM)
check("PCI-or-fibrinolysis keeps its PCI", len(d.immediate_actions) == 1
      and "Do NOT give a fibrinolytic: Known cerebral AVM." in d.immediate_actions[0].action, str(d.immediate_actions))
d, _ = report(actions=["Tenecteplase 40 mg IV if PCI cannot be done within 120 minutes"], **AVM)
check("'tenecteplase if no PCI' is removed", d.immediate_actions == [], str(d.immediate_actions))
d, _ = report(actions=["Check the contraindications to fibrinolysis"], **AVM)
check("'check the contraindications' stays", len(d.immediate_actions) == 1)
d, _ = report(actions=["Arrange primary PCI, or fibrinolysis if delayed"], history="Known cerebral AVM. ?aortic dissection", drugs=[])
check("two reasons: one warning on the line", d.immediate_actions[0].action.count("Do NOT give") == 1,
      d.immediate_actions[0].action)

print("\n5. The fallback to PCI")


def asked(d, req) -> str:
    return " | ".join(g.element for g in R._gaps(req, d)[1] if g.item is None)


d, req = report(**AVM)
check("it is not added when KKM forbids it", "Fibrinolysis, if" not in asked(d, req), asked(d, req))
check("  and the report says why", any(c.where.startswith("not offered") and "AVM" in c.trigger for c in rows(d)), str(rows(d)))
R._check_contraindications(d, req)
check("  aspirin is still asked for", "Aspirin" in asked(d, req))
d, req = report(drugs=[])
check("a plain STEMI: fallback added, nothing flagged", "Fibrinolysis, if" in asked(d, req) and not rows(d), str(rows(d)))
d, req = report(history="Known cerebral AVM", drugs=[("Heparin", "5000 units")])
R._apply_route_doses(d, req)
check("no 'With fibrinolysis' dose line", [x.route for x in d.drug_recommendations[0].route_doses] == ["During PCI"])

print("\n6. Internal bleeding")
BOX = "suspected_internal_bleeding_ectopic_or_aaa"
for label, kw in (("the option in the form", dict(bleeding=BOX)), ("typed: ruptured AAA", dict(history="Ruptured AAA")),
                  ("typed: haemoperitoneum", dict(history="Haemoperitoneum on FAST scan")),
                  ("typed: retroperitoneal haematoma", dict(history="retroperitoneal haematoma")),
                  ("working diagnosis", dict(primary="Ruptured ectopic pregnancy", ecg_findings=[]))):
    d, req = report(**kw)
    check(f"{label}: only morphine is left", names(d) == ["Morphine"], str(names(d)))
d, req = report(bleeding=BOX, drugs=[])
check("the checklist does not ask for aspirin or a second antiplatelet",
      "spirin" not in asked(d, req) and "antiplatelet" not in asked(d, req), asked(d, req))
check("  it still asks for the PCI decision", "Reperfusion decision" in asked(d, req), asked(d, req))
d, _ = report(bleeding=BOX, drugs=[], current_medications="Warfarin 3 mg OD, metformin 500 mg BD")
check("warfarin at home is flagged", [c.item.lower() for c in d.contraindications if c.where.startswith("current med")] == ["warfarin"],
      str(d.contraindications))
for label, kw in (("a differential only", dict(differentials=["Ruptured AAA"])), ("a known AAA", dict(history="Known AAA 4 cm")),
                  ("years ago", dict(history="Ruptured ectopic pregnancy 6 years ago")),
                  ("denied", dict(history="No internal bleeding")), ("no bleeding chosen", dict(bleeding="minimal_or_no_active_bleeding"))):
    d, _ = report(**kw)
    check(f"{label}: aspirin stays, nothing flagged", "Aspirin" in names(d)
          and not rows(d, "antithrombotic_in_internal_bleeding"), str(rows(d)))
d, _ = report(bleeding="expanding_haematoma_or_bleeding_disorder")
one = rows(d, "antithrombotic_in_bleeding_disorder")
check("haematoma or bleeding disorder: fibrinolytic removed, blood thinners in one caution",
      names(d) == ["Aspirin", "Heparin", "Morphine"] and len(one) == 1 and one[0].severity == "CAUTION", str(rows(d)))

print("\n7. No other option in the form trips these rules by its wording")
quiet = []
MEANT_TO_FIRE = {S.Comorbidity.ANTICOAGULANT, S.Bleeding.SUSPECTED_INTERNAL, S.Bleeding.HAEMATOMA_OR_DISORDER,
            S.Bleeding.VOMIT_OR_COUGH_BLOOD}   # the options that should fire
for field, enum, many in (("comorbidities", S.Comorbidity, True), ("bleeding", S.Bleeding, False),
                          ("ecg_findings", S.EcgFinding, True), ("perfusion", S.Perfusion, False),
                          ("appearance", S.GeneralAppearance, False), ("breathing", S.Breathing, False)):
    for value in set(enum) - MEANT_TO_FIRE:
        d, _ = report(**{"ecg_findings": [], field: [value] if many else value})
        quiet += [f"{field}={value.value}: {c.trigger}" for c in rows(d)]
check("comorbidity, bleeding, ECG, perfusion, appearance and breathing options", quiet == [], str(quiet))

print("\n" + "=" * 70)
if fails:
    print(f"{len(fails)} FAILED: " + "; ".join(fails))
    sys.exit(1)
print("All checks passed.")
