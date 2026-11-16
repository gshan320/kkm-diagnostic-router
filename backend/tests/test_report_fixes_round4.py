"""Regression tests for round 4 of the dengue-shock report review (6-year-old,
report of 2026-11-16 01:43): an added item listed as "not addressed", two valid
red flags losing their citations, "hypotension" asserted at SBP 82, an
above-guideline dose with no corrected dose, clotting tests counted as ordered,
no reassessment after the bolus, ICU/HDU for compensated shock, and output
latency. No model; real condition cards only where a test says so (skipped
when absent).

    ../.venv/bin/python -m tests.test_report_fixes_round4
"""
import json
import sys

from app import cards, config, dosing, rag_engine as R
from app.cards import Item
from app.rag_engine import Retrieved
from app.schemas import (DiagnosticSchema, Disposition, DrugRecommendation, ImmediateAction, Investigation,
                         PrimaryDiagnosis, RedFlag, TriageRequest)

fails = []


def check(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {detail}" if detail and not cond else ""))
    if not cond:
        fails.append(name)


def dengue_child(**extra):
    base = dict(age=6, gender="female", weight_kg=20,
                vitals={"systolic_bp": 82, "diastolic_bp": 60, "heart_rate": 148, "respiratory_rate": 34,
                        "temperature": 37.2, "spo2": 96, "gcs": 14, "capillary_blood_glucose": 4.8},
                complaint="Day 5 of fever, now afebrile with abdominal pain, persistent vomiting, cold peripheries "
                          "and reduced urine output.",
                history="Sibling had dengue two weeks ago. No known allergies.",
                onset="day 5 of illness, fever settled yesterday", perfusion="crt_over_2_seconds",
                paediatric_signs=["pale_mucous_membranes_sole_or_palm"],
                fever_history="fever_reported_before_arrival", appearance="appears_unwell")
    vitals = extra.pop("vitals", None)
    base.update(extra)
    if vitals:
        base["vitals"] = {**base["vitals"], **vitals}
    return TriageRequest(**base)


def test_item(label, terms, element="investigation", quote="q", when=()):
    return Item(element, label, tuple(terms), tuple(when), (), True, "ed", "", quote, "c", "t", "CPG", 1, "", False)


req = dengue_child()
REAL_CARDS = config.DATA_DIR.joinpath("condition_cards.json").exists()

# ===========================================================================
print("1. an item added from source is never listed as not addressed")
# ===========================================================================
FRESH = ('if baseline hct level is low or " normal " in presence of shock, hemorrhage likely to have worsened '
         'shock, transfuse fresh wb or fresh prbcs early.')
d = DiagnosticSchema(immediate_actions=[
    ImmediateAction(sequence=1, action="Early fresh blood if HCT low in shock", origin="source",
                    source_quote=FRESH, source_where="PP p549")])
check("the plan row carries its guideline sentence", "fresh wb" in R._answer_text(d))
early = test_item("Early fresh blood if HCT low in shock", ["fresh wb", "prbcs", "transfuse"], "treatment", FRESH)
check("...so the card item it came from is addressed", cards.unmet(early, R._answer_text(d)) is None)
check("a quote printed in the plan is recognised, whitespace- and case-blind",
      R._in_plan(FRESH.upper().replace(" ", "  "), R._plan_quotes(d)))
check("...a different sentence is not", not R._in_plan("check hct level 2 - 4 hourly for first 6 hrs",
                                                       R._plan_quotes(d)))
if REAL_CARDS:
    d = DiagnosticSchema(primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue with Shock"),
                         immediate_actions=[ImmediateAction(sequence=1, action="Early fresh blood if HCT low in shock",
                                                            origin="source", source_quote=FRESH)])
    _, gaps = R._gaps(req, d, None)
    check("the dengue card's early-fresh-blood item is not a gap once added",
          not any("fresh blood" in g.element.lower() for g in gaps), [g.element for g in gaps])
else:
    print("  SKIP  condition cards absent")

# ===========================================================================
print("2. a red flag's citation is judged by concept, not spelling")
# ===========================================================================
P60 = ("6. Haemodynamic status CCTVR Skin Colour - cyanosis Capillary refill time - >2 seconds Extremities - "
       "Temperature (cold) Pulse Volume - weak Pulse Rate - abnormal")
P549 = ("severe dengue with hypotension : - should be managed more vigorously. - secure iv access as soon as "
        "possible ( within 5 minutes ) and obtain baseline hct.")
P33 = ("The recommended dose is 10 mg/kg/ dose, not more than 3 - 4 times in 24 hours in children. - daily fluid "
       "intake and urine output. Caregivers should be advised to record oral fluid intake and urine output.")
check("'Cold peripheries and CRT > 2s' stands on the CPG p60 checklist",
      R._red_flag_supported(RedFlag(flag="Cold peripheries and CRT > 2s",
                                    why_it_matters="Clinical evidence of poor tissue perfusion and shock."), P60))
check("'Hypotension in a child' stands on PP p549 ('severe dengue with hypotension')",
      R._red_flag_supported(RedFlag(flag="Hypotension in a child",
                                    why_it_matters="Indicates shock and potential organ failure."), P549))
check("'Renal impairment risk' still does not stand on the paracetamol page (round 3)",
      not R._red_flag_supported(RedFlag(flag="Renal impairment risk",
                                        why_it_matters="Reduced urine output suggests acute kidney injury."), P33))
check("'refill' alone is not capillary refill", not R._supported("CRT > 2 s", "Refill the syringe with saline."))
check("a concept counts as shared: 'capillary refill' meets CRT",
      "crt" in R._support("CRT prolonged", "Capillary refill time is more than 2 seconds.")[1])

# ===========================================================================
print("3. a finding asserted against the measurement")
# ===========================================================================
d = DiagnosticSchema(triage_rationale="The patient meets Level 2 criteria due to hypotension (SBP 82 mmHg).",
                     primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue with Shock",
                                                        reasoning="Signs of shock (hypotension, cold peripheries)."))
R._check_claimed_findings(d, req)
check("SBP 82 at 6 y is not hypotension (APLS 70 + 2 x 6 = 82)",
      "not below 82" in d.consistency_warning and "compensated shock" in d.consistency_warning,
      d.consistency_warning)
check("the correction sits beside the sentence that asserts it", "[System Guardrail:" in d.triage_rationale
      and "[System Guardrail:" in d.primary_diagnosis.reasoning)
check("one note per finding, naming both places", d.consistency_warning.count("not below 82") == 1)
d = DiagnosticSchema(triage_rationale="Shock due to hypotension (SBP 70 mmHg).")
R._check_claimed_findings(d, dengue_child(vitals={"systolic_bp": 70}))
check("...but SBP 70 is, and nothing is said", not d.consistency_warning)
for text in ("No hypotension; perfusion poor.", "At risk of hypotension if leakage continues.",
             "Haemodynamically stable; tachycardia absent.",
             "Admit. [For information: ICU is reserved for decompensated shock or hypotensive shock.]"):
    d = DiagnosticSchema(triage_rationale=text)
    R._check_claimed_findings(d, dengue_child(vitals={"heart_rate": 90}))
    check(f"not an assertion: {text[:45]!r}", not d.consistency_warning, d.consistency_warning)
d = DiagnosticSchema(triage_rationale="Hypoxia with tachypnoea.")
R._check_claimed_findings(d, req)
check("hypoxia asserted at SpO2 96% is named", "SpO2 96%" in d.consistency_warning, d.consistency_warning)

# ===========================================================================
print("4. a dose flagged as wrong says what the right one is")
# ===========================================================================
DENGUE = ("Acetaminophen (paracetamol) may be used for the treatment of fever and pain. The dose in dengue needs "
          "to be adjusted since there is theoretical risk of liver injury. The recommended dose is 10 mg/kg/ dose, "
          "not more than 3 - 4 times in 24 hours in children.")
check("10 mg/kg/dose at 20 kg, with the CPG's own ceiling",
      dosing.for_patient(DENGUE, 20, True, 6) == "200 mg per dose (10 mg/kg x 20 kg), not more than 3 - 4 times "
                                                 "in 24 hours", dosing.for_patient(DENGUE, 20, True, 6))
check("a per-day dose says per day", dosing.for_patient("30 mg/kg/day in 3 divided doses", 20, True, 6)
      .startswith("600 mg per day"), dosing.for_patient("30 mg/kg/day in 3 divided doses", 20, True, 6))
check("a range stays a range", dosing.for_patient("10 - 15 mg/kg per dose", 20, True, 6)
      .startswith("200 - 300 mg per dose"))
check("micrograms below 1 mg", dosing.for_patient("Adrenaline 10 mcg/kg IM", 20, True, 6).startswith("200 mcg"))
check("no weight, no arithmetic", dosing.for_patient(DENGUE, None, True, 6) == "")
check("no per-kg dose, nothing worked out", dosing.for_patient("500 mg every 6 hours", 20, True, 6) == "")
chunk = Retrieved(chunk_id="d33", text=DENGUE, metadata={"cpg_title": "Management of Dengue Fever in Children",
                                                          "doc_type": config.DOC_TYPE_CPG_FULL, "page_number": 33})
d = DiagnosticSchema(primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue with Shock"),
                     drug_recommendations=[DrugRecommendation(drug_name="Paracetamol",
                                                              paediatric_dose="240 - 480 mg per dose", route="Oral",
                                                              frequency="Every 4 - 6 hours when necessary")])
R._check_dosing(d, req, [chunk])
drug = d.drug_recommendations[0]
check("the report's paracetamol carries the dengue dose for 20 kg",
      drug.dose_for_patient.startswith("200 mg per dose") and "p33" in drug.dose_for_patient,
      (drug.dose_verdict, drug.dose_for_patient))
check("...and the alarm says it too", "For 20 kg the source's dose is 200 mg" in d.dose_completeness_warning)

# ===========================================================================
print("5. an item listing several tests needs each of them")
# ===========================================================================
coag = test_item("Renal, liver and coagulation profiles", ["coagulation", "renal profile", "liver function", "lft",
                                                           "buse"])
u = cards.unmet(coag, "Blood Urea, Serum Electrolytes (BUSE)/Creatinine \nLiver Function Test (LFT)")
check("BUSE + LFT leave the coagulation profile missing", u is not None and u.label == "Coagulation profiles"
      and u.terms == ("coagulation", "coagulation profiles"), u and (u.label, u.terms))
check("...narrowed, the same verbatim quote", u is not None and u.quote == coag.quote)
check("PT/APTT is a coagulation profile", cards.unmet(coag, "BUSE \nLFT \nPT/APTT") is None)
check("BUSE answers 'Urea and electrolytes'",
      cards.unmet(test_item("Urea and electrolytes", ["urea & electrolytes", "urea", "electrolytes"]), "BUSE") is None)
check("'or' and '/' do not split: the combo test is one test",
      cards.unmet(test_item("Dengue combo test (NS1/IgM/IgG)", ["ns1", "combo test", "igm"]), "Dengue combo test")
      is None)
check("a conditional piece is not required ('fT4 if abnormal')",
      cards.unmet(test_item("Serum TSH, fT4 if abnormal", ["tsh", "ft4"]), "TSH") is None)
check("CK-MB named beside troponin is required (ACS CPG p26)",
      (cards.unmet(test_item("Troponin and CK-MB at first assessment", ["troponin", "ck-mb"]), "Troponin") or
       test_item("", [])).label == "CK-MB at first assessment")
check("a head noun is borrowed only when it is a shared plural ('Renal profiles', never 'Pulse pressure')",
      [label for label, _ in cards.parts(coag)] == ["Renal profiles", "Liver profiles", "Coagulation profiles"]
      and not cards.parts(test_item("Temperature, pulse, blood pressure", ["temperature", "pulse",
                                                                             "blood pressure"], "monitoring")))

# ===========================================================================
print("6. a timed item needs its repetition in the plan")
# ===========================================================================
reassess = test_item("Reassess vitals, CRT, HCT, urine after bolus", ["reassess", "crt", "urine output",
                                                                     "vital signs"], "monitoring")
hct = test_item("HCT before and after each bolus", ["hct", "before and after fluid boluses"], "monitoring")
plan = ("Obtain reference haematocrit (HCT) and blood for cross match Concurrent with fluid resuscitation \n"
        "Insert urine catheter for objective measurement of urine output During resuscitation")
check("a baseline HCT does not answer 'HCT before and after each bolus'", cards.unmet(hct, plan) is not None)
check("a catheter does not answer 'Reassess ... after bolus'", cards.unmet(reassess, plan) is not None)
added = plan + "\nReassess vitals, CRT, HCT, urine after bolus reassess the patient's condition ( vital signs, crt, hct)"
check("one reassessment row answers both", cards.unmet(hct, added) is None and cards.unmet(reassess, added) is None)
check("the repeat must be in the same row as the test", cards.unmet(
    test_item("Serial troponin", ["troponin"]), "Troponin \nRepeat ECG in 15 minutes") is not None)
check("'after self-harm' is context, not timing",
      not cards.timed(test_item("Assess suicide intent after self-harm", ["suicide intent"])))
d = DiagnosticSchema(immediate_actions=[ImmediateAction(sequence=1, action="Reassess vitals, CRT, HCT, urine after bolus"),
                                        ImmediateAction(sequence=2, action="Give a fluid bolus")])
R._check_dose_completeness(d, req)
check("a bolus named as the time to reassess is not a fluid order without ml/kg",
      "action 1" not in d.dose_completeness_warning and "action 2" in d.dose_completeness_warning,
      d.dose_completeness_warning)

# ===========================================================================
print("7. ICU/HDU for a state the source does not reserve it for (real cards; skipped when absent)")
# ===========================================================================
if REAL_CARDS:
    def icu(r, dispo="ADMIT_ICU_HDU"):
        d = DiagnosticSchema(primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue with Shock"),
                             disposition=Disposition(dispo), disposition_justification="Close monitoring.")
        R._icu_criterion_note(d, r)
        return d
    d = icu(req)
    check("compensated shock in ICU/HDU: the criterion is quoted, the destination kept",
          "decompensated shock" in d.disposition_justification and "kept" in d.disposition_justification
          and d.disposition.value == "ADMIT_ICU_HDU", d.disposition_justification)
    check("hypotensive shock meets it: no note",
          "[For information" not in icu(dengue_child(vitals={"systolic_bp": 70})).disposition_justification)
    check("a ward admission: no note", "[For information" not in icu(req, "ADMIT_WARD").disposition_justification)
else:
    print("  SKIP  condition cards absent")

# ===========================================================================
print("8. the answer is begun as one line of compact JSON")
# ===========================================================================
check("JSON_PREFILL is on by default", config.JSON_PREFILL)
check("the prefill and a continuation parse as one object",
      json.loads(R._extract_json(R._JSON_PREFILL + '2, "triage_rationale": "x"}'))["mts_triage_level"] == 2)
check("the prefill ends the prompt on one line", "\n" not in R._JSON_PREFILL)

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    sys.exit(1)
print("All checks passed.")
