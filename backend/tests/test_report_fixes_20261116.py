"""Regression tests for the six fixes from the 2026-11-15 dengue-shock report
review (6-year-old, Qwen3.5-9B): a nephrotic-syndrome albumin bolus given as the
first action, MTS 2 where page 16 prints "Shock" at Level 1, a BP row saying "no
criterion" beside a Level 2 triage, paracetamol "verified" above the dengue
dose, "no red flags / no admission criteria found" beside a CPG that has both,
and no NSAID / intramuscular caution. No model; the index and the PDFs only
where a test says so (it is skipped when they are absent).

    ../.venv/bin/python -m tests.test_report_fixes_20261116
"""
import sys

from app import cards, config, dosing, mts_complaints as M, rag_engine as R, sections, topic
from app.rag_engine import Retrieved
from app.schemas import (DiagnosticSchema, DifferentialDiagnosis, DrugRecommendation, ImmediateAction,
                         PrimaryDiagnosis, RedFlag, TriageRequest)

fails = []


def check(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {detail}" if detail and not cond else ""))
    if not cond:
        fails.append(name)


PP_FILE = "Paediatric Protocols for Malaysian Hospitals (5th Edition) 2025.pdf"
PP_TITLE = "Paediatric Protocols for Malaysian Hospitals"


def pp(page, text="", chunk="c"):
    return Retrieved(chunk_id=f"{chunk}{page}", text=text,
                     metadata={"filename": PP_FILE, "cpg_title": PP_TITLE, "doc_type": config.DOC_TYPE_PAEDS,
                               "page_number": page})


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
    base.update(extra)
    return TriageRequest(**base)


# A section map that needs no PDF: the two chapters of the 2026-11-15 report.
sections.set_maps({PP_FILE: {375: "Chapter 65 Nephrotic Syndrome", 547: "Chapter 91 Dengue Viral Infections",
                             80: "Chapter 9 Paediatric Fluid and Electrolyte Guidelines",
                             186: "Chapter 31 Asthma"}})

print("1. the chapter a passage sits in decides whether it may treat this patient")
play = topic.play(["Day 5 of fever, abdominal pain, persistent vomiting", "Dengue Shock Syndrome",
                   "renal impairment", "shock haemodynamically unstable"])
check("nephrotic chapter is OFF for dengue shock", topic.judge(pp(375).metadata, "", play).status == topic.OFF)
check("dengue chapter is ON", topic.judge(pp(547).metadata, "", play).status == topic.ON)
check("a chapter naming no condition is NEUTRAL (fluids)", topic.judge(pp(80).metadata, "", play).status == topic.NEUTRAL)
check("asthma chapter ON for an asthmatic child",
      topic.judge(pp(186).metadata, "", topic.play(["wheeze, known asthmatic", "Acute asthma"])).status == topic.ON)
cpg = {"cpg_title": "Management of Dengue Fever in Children", "doc_type": config.DOC_TYPE_CPG_FULL, "page_number": 30}
check("a single-topic CPG is never judged here", topic.judge(cpg, "nephrotic syndrome", play).status == topic.NEUTRAL)
unmapped = {"filename": "MOH Antidotes Quick Guide (Adult Dose) (1st Edition) 2022.pdf",
            "cpg_title": "MOH Antidotes Quick Guide", "doc_type": config.DOC_TYPE_CPG_FULL, "page_number": 9}
check("unmapped compendium page opening on a poisoning is OFF for dengue",
      topic.judge(unmapped, "Organophosphate poisoning. Atropine 1-2 mg IV ...", play).status == topic.OFF)
check("...but ON when the patient is poisoned",
      topic.judge(unmapped, "Organophosphate poisoning. Atropine 1-2 mg IV ...",
                  topic.play(["ingested organophosphate", "organophosphate poisoning"])).status == topic.ON)

sections.set_maps({PP_FILE: {375: "Chapter 65 Nephrotic Syndrome", 547: "Chapter 91 Dengue Viral Infections",
                             80: "Chapter 9 Paediatric Fluid and Electrolyte Guidelines", 186: "Chapter 31 Asthma",
                             460: "Chapter 87 Paediatric HIV", 134: "Chapter 19 Neonatal Sepsis",
                             455: "Chapter 80 Approach to Severely Malnourished Children",
                             60: "Chapter 10 Acute Gastroenteritis",
                             640: "Chapter 104 Vomiting in the Neonate and Child"}})
check("'paediatric' (who the patient is) does not put 'Paediatric HIV' in play",
      topic.judge(pp(460).metadata, "", topic.play(["Dengue shock", "paediatric child"])).status == topic.OFF)
check("a neonatal chapter is not read for a 6-year-old", not topic.chapter_population_ok(pp(134).metadata, 6))
check("...but 'Vomiting in the Neonate and Child' is", topic.chapter_population_ok(pp(640).metadata, 6))
check("malnutrition is recognised in a chapter title: OFF for dengue",
      topic.judge(pp(455).metadata, "", play).status == topic.OFF)
check("...and ON for severe acute malnutrition",
      topic.judge(pp(455).metadata, "", topic.play(["Severe acute malnutrition"])).status == topic.ON)

print("2. an action resting on another condition's chapter")
req = dengue_child()
chunks = [pp(547, "Commence NS/RL at 10 - 20 ml/kg over 1 hr. Monitor urine output and blood pressure hourly."),
          pp(375, "Patient in shock should receive boluses 5% albumin (20 ml/kg over 20-30 minutes) without "
                  "diuretic. Urine output and blood pressure should be closely monitored.")]
R.set_support_idf([c.text for c in chunks])
d = DiagnosticSchema(
    primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue (Dengue Shock Syndrome)"),
    differential_diagnoses=[DifferentialDiagnosis(condition="Septic Shock", discriminating_feature="x")],
    immediate_actions=[ImmediateAction(sequence=1, action="Fluid bolus 5% albumin 20 ml/kg over 20-30 minutes "
                                                          "without diuretic", source_id="S2"),
                       ImmediateAction(sequence=2, action="Monitor urine output and blood pressure closely",
                                       source_id="S2")],
    red_flags=[RedFlag(flag="Hypovolaemia", why_it_matters="shock", source_id="S2")])
off = R._check_source_topic(d, req, chunks)
acts = [a.action for a in d.immediate_actions]
check("off-topic set is the nephrotic page", set(off) == {"S2"}, off)
check("the albumin bolus (a regimen) is removed", not any("albumin" in a for a in acts), acts)
check("the monitoring action survives", any("Monitor urine output" in a for a in acts), acts)
check("...re-cited to the dengue chapter", d.immediate_actions[0].source_id == "[S1]", d.immediate_actions[0].source_id)
check("red flag loses the nephrotic citation", d.red_flags[0].source_id == "", d.red_flags[0].source_id)
check("named as CROSS-CONDITION SOURCE", "CROSS-CONDITION SOURCE" in d.consistency_warning)
check("topical() drops the nephrotic page", len(R._topical(chunks, off)) == 1)
age_chunks = [pp(547, "Commence NS/RL at 10 - 20 ml/kg over 1 hr."),
              pp(60, "Plan C: Ringer's lactate 100 ml/kg; give 30 ml/kg in 1 hour then 70 ml/kg in 5 hours.")]
d2 = DiagnosticSchema(
    primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue (Dengue Shock Syndrome)"),
    differential_diagnoses=[DifferentialDiagnosis(condition="Acute Gastroenteritis with Dehydration",
                                                  discriminating_feature="x")],
    immediate_actions=[ImmediateAction(sequence=1, action="Ringer's lactate 30 ml/kg in 1 hour", source_id="S2")],
    red_flags=[RedFlag(flag="Severe dehydration from gastroenteritis", why_it_matters="x", source_id="S2")])
R._check_source_topic(d2, req, age_chunks)
check("a differential's chapter does not supply the regimen", not d2.immediate_actions, d2.immediate_actions)
check("...but may support a red flag", d2.red_flags[0].source_id == "S2", d2.red_flags[0].source_id)

print("3. the MTS complaints list")
CELLS = [
    ("criteria:\n- Fever onset 3 - 6 days\n- Lethargy / Near-\nfainting\n- Respiratory Distress\n- Shock",
     {"cohort": "PAEDIATRIC", "row_label": "DENGUE, SUSPECTED", "mts_level": 1, "page_number": 16}),
    ("criteria:\n- Fever onset 3 - 6 days\n- Abdominal pain\n- Persistent vomiting\n- Inter-facility transfers",
     {"cohort": "PAEDIATRIC", "row_label": "DENGUE, SUSPECTED", "mts_level": 2, "page_number": 16}),
    ("criteria:\n- No Warning Signs\n- Underlying\nchronic diseases\n- Referred cases\n- Infants < 1 year",
     {"cohort": "PAEDIATRIC", "row_label": "DENGUE, SUSPECTED", "mts_level": 3, "page_number": 16}),
    ("criteria:\n- Fresh blood PR\n- Altered consciousness",
     {"cohort": "PAEDIATRIC", "row_label": "DIARRHOEA VOMITING", "mts_level": 1, "page_number": 16}),
    ("criteria:\n- Persisting vomiting\n- Unable to tolerate orally",
     {"cohort": "PAEDIATRIC", "row_label": "DIARRHOEA VOMITING", "mts_level": 3, "page_number": 16}),
    ("criteria:\n- Airway reflexes lost\n- Acute Stroke < 3 H",
     {"cohort": "ADULT", "row_label": "LETHARGY WEAKNESS", "mts_level": 2, "page_number": 10}),
    ("criteria:\n- Acute Stroke > 3 H\n- Immunocompromised",
     {"cohort": "ADULT", "row_label": "LETHARGY WEAKNESS", "mts_level": 3, "page_number": 10}),
]
M.load(CELLS)
check("bullets re-joined across a wrapped line", M.parse_bullets(CELLS[2][0])[1] == "Underlying chronic diseases")
lvl, why = R._mts_floor(req, "Severe Dengue (Dengue Shock Syndrome)")
check("dengue shock child: Level 1 on p16 \"Shock\"", lvl == 1 and any('"Shock"' in r for r in why), (lvl, why))
lvl_pre, _ = R._mts_floor(req)
check("before the diagnosis, the complaint names no dengue: no dengue row", lvl_pre == 2, lvl_pre)
check("the sibling's dengue does not select the row",
      not M.rows_for("PAEDIATRIC", R._family_free("Sibling had dengue two weeks ago.")))
found = R._complaint_findings(req, "Severe Dengue (Dengue Shock Syndrome)")
check("\"No known allergies\" is not an underlying chronic disease",
      not any("Underlying" in f.verbatim for f in found), [f.verbatim for f in found])
check("context bullet (Fever onset 3 - 6 days, in L1 and L2) never fires alone",
      not any("Fever onset" in f.verbatim for f in found))
calm = dengue_child(complaint="Day 4 of fever. No vomiting, no abdominal pain.", perfusion=None,
                    vitals={"systolic_bp": 100, "diastolic_bp": 65, "heart_rate": 110, "respiratory_rate": 22,
                            "temperature": 38.4, "spo2": 98, "gcs": 15}, paediatric_signs=[])
calm_f = R._complaint_findings(calm, "Dengue fever")
check("negated vomiting and abdominal pain do not fire", not calm_f, [f.verbatim for f in calm_f])
gcs14 = M.Ctx(age=6, vitals=type("V", (), {"gcs": 14})(), text="")
check("GCS 14 is not 'altered consciousness' (signed-off reading: Level 3)",
      M.meets("Altered consciousness", gcs14) == "")
stroke = TriageRequest(age=66, vitals={"systolic_bp": 182, "diastolic_bp": 98, "heart_rate": 84, "gcs": 14},
                       complaint="Sudden weakness of the right arm and leg with slurred speech, noticed 1 hour ago.",
                       onset="1 hour ago")
sl, sw = R._mts_floor(stroke)
check("stroke 1 h: p10 'Acute Stroke < 3 H' (L2), not the > 3 H cell", sl == 2 and any("< 3 H" in r for r in sw),
      (sl, sw))
check("'Face / Tongue oedema' alternatives are made whole",
      M.alternatives("Face / Tongue oedema") == ["Face oedema", "Tongue oedema"])
check("shock read from CRT + cold peripheries + HR for age",
      bool(M.shock_evidence(6, req.vitals, req.observations(), req.complaint)))
check("patient state names the grade: compensated shock", "compensated shock" in R._patient_state(req))
M._cells = None

print("4. the vital-sign table and the triage agree")
rows = {r.parameter: r for r in R._vitals_rows(req)}
check("child BP 82/60 reads p14 Level 2", rows["Blood pressure"].mts_level_triggered == "2",
      rows["Blood pressure"].interpretation)
from app import mts_table  # noqa: E402
emitted = {r.parameter for r in mts_table.ADULT_RULES} | set(mts_table._PAED_RANGES)
vital = {"BP", "SBP", "HR", "RR", "SpO2", "Temp", "GCS", "Glucose", "Pain"}
row_keys = {k for k, _ in R._VITAL_ROWS}
check("every vital parameter the MTS module emits has a row",
      all(R._row_key(p) in row_keys for p in emitted & vital), sorted(p for p in emitted & vital
                                                                      if R._row_key(p) not in row_keys))

print("5. doses: age band, the condition's guideline, frequency, route")
SYRUP = ("CHILD: up to 1 year: 60 - 120 mg. 1 - 5 years: 120 - 240 mg. 6 - 12 years: 240 - 480 mg per dose. "
         "Repeat every 4 - 6 hours when necessary. Maximum of 4 doses in 24 hours")
check("240-480 mg verifies at 6 years", dosing.check("240 - 480 mg", [("F", SYRUP)], 20, True, 6).status
      == dosing.VERIFIED)
check("...but not at 2 years (its band is 120-240)",
      dosing.check("240 - 480 mg", [("F", SYRUP)], 12, True, 2).status != dosing.VERIFIED)
SUPP = ("ADULT & CHILDREN more than 12 years old: 500mg - 1g every 4-6 hours CHILD 6 - 12 years : 250 - 500 mg; "
        "1 - 5 years : 125 - 250 mg")
check("'ADULT & CHILDREN' heading serves an adult", dosing.check("1 g", [("F", SUPP)], 70, False, 30).status
      == dosing.VERIFIED)
DENGUE = ("Acetaminophen (paracetamol) may be used for the treatment of fever and pain. The dose in dengue needs "
          "to be adjusted since there is theoretical risk of liver injury. The recommended dose is 10 mg/kg/dose, "
          "not more than 3 - 4 times in 24 hours in children.")
check("240-480 mg is above the dengue 10 mg/kg at 20 kg", bool(dosing.above("240 - 480 mg", DENGUE, 20, True, 6)))
check("200 mg is not", dosing.above("200 mg", DENGUE, 20, True, 6) == "")
check("'every 4 - 6 hours' allows 4-6 a day", dosing.per_day("Every 4 - 6 hours when necessary") == (4.0, 6.0))
check("cap: 'not more than 3 - 4 times in 24 hours' = 4", dosing.cap(DENGUE) == 4.0)
check("BD / OD / q6h", (dosing.per_day("BD"), dosing.per_day("OD"), dosing.per_day("q6h"))
      == ((2.0, 2.0), (1.0, 1.0), (4.0, 4.0)))
chunk = Retrieved(chunk_id="d33", text=DENGUE, metadata={"cpg_title": "Management of Dengue Fever in Children",
                                                          "doc_type": config.DOC_TYPE_CPG_FULL, "page_number": 33})
q, ref = R._cpg_dose_sentence("Paracetamol", [chunk], "", True)
check("the CPG dose two sentences after the drug's name is found", "10 mg/kg/dose" in q and "p33" in ref, q)
drug = DrugRecommendation(drug_name="Paracetamol", paediatric_dose="240 - 480 mg per dose", route="Oral",
                          frequency="Every 4 - 6 hours when necessary")
fq = R._frequency_check(drug, [("CPG", DENGUE)], "", DENGUE, True, 6)
check("frequency above the CPG ceiling is an alarm", fq is not None and fq[0] == dosing.EXCEEDS_MAXIMUM, fq)
enox = DrugRecommendation(drug_name="Enoxaparin", adult_dose="1 mg/kg", frequency="OD")
fq2 = R._frequency_check(enox, [("CPG", "Enoxaparin 1 mg/kg s.c. every 12 hours.")], "",
                         "Enoxaparin 1 mg/kg s.c. every 12 hours.", False, 60)
check("OD against an every-12-hours regimen differs (the ACS review)",
      fq2 is not None and fq2[0] == dosing.DIFFERS_FROM_SOURCE, fq2)
d = DiagnosticSchema(primary_diagnosis=PrimaryDiagnosis(condition="Dengue"),
                     drug_recommendations=[DrugRecommendation(drug_name="Paracetamol", route="Oral")])
R._check_route_suitability(d, req)
check("oral drug flagged for a vomiting, shocked child", "ORAL ROUTE MAY NOT SUIT" in d.dose_completeness_warning)

print("6. cautions are counted by subject")
broad = R._caution_subjects_text("Do not prescribe aspirin, ibuprofen or other non-steroidal anti-inflammatory "
                                 "agents (NSAIDs) or intramuscular injections")
narrow = R._caution_subjects_text("Avoid NSAIDs")
check("the broad NSAID + IM sentence covers 'Avoid NSAIDs'", narrow <= broad and "intramuscular injection" in broad)
check("'non-steroidal' is not a steroid caution", "steroid" not in narrow)

print("7. condition cards (real data; skipped when absent)")
if cards.load():
    card = cards.lookup("Severe Dengue (Dengue Shock Syndrome)", 6)
    line = cards.lineage(card, 6, False, diagnosis="Severe Dengue (Dengue Shock Syndrome)") if card else []
    names = [c.name for c in line]
    check("a narrow 'dengue shock' card reaches Dengue Fever", any(n.lower() == "dengue fever" for n in names), names)
    check("so red flags and admission criteria are no longer 'silent'",
          not {"red_flag", "admission"} & set(cards.silent_elements(line)), cards.silent_elements(line))
    adult_items = [i for c in line for i in c.items if "Adults" in i.title]
    check("an adult-CPG item does not apply to a child",
          adult_items and not any(cards.applies(i, "", 6) for i in adult_items))
    st = R._patient_state(req)
    cau = cards.cautions(line, st, 6)
    check("the NSAID / intramuscular caution applies", any("intramuscular" in i.quote.lower() for i in cau))
    d = DiagnosticSchema(primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue (Dengue Shock Syndrome)"),
                         drug_recommendations=[DrugRecommendation(drug_name="Ibuprofen", route="Oral")])
    R._check_plan_against_cautions(d, req)
    check("ibuprofen for dengue is quoted against", "ADVISES AGAINST" in d.avoid_warning, d.avoid_warning[:120])
    comp = cards.Item("complication", "Plasma leakage leading to shock", ("vascular permeability", "shock"), (), (),
                      False, "any", "", "q", "c", "t", "", None, "", False)
    check("generic 'shock' alone does not match the differential 'Septic Shock'",
          not cards.present_specific(comp, "Septic Shock"))
else:
    print("  SKIP  condition_cards.json absent")

print("7b. re-test fixes (00:54 report)")
d = DiagnosticSchema(primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue with Shock"),
                     differential_diagnoses=[DifferentialDiagnosis(condition="Septic Shock", discriminating_feature="x")])
R._check_finding_consistency(d, req)
check("'Septic Shock' stays beside dengue shock (a different cause)",
      [x.condition for x in d.differential_diagnoses] == ["Septic Shock"])
d = DiagnosticSchema(primary_diagnosis=PrimaryDiagnosis(condition="Inferior STEMI"),
                     differential_diagnoses=[DifferentialDiagnosis(condition="Cardiogenic shock", discriminating_feature="x")])
R._check_finding_consistency(d, req)
check("...but 'Cardiogenic shock' beside a STEMI is the same process and goes", not d.differential_diagnoses)
d = DiagnosticSchema(primary_diagnosis=PrimaryDiagnosis(condition="Dengue"),
                     drug_recommendations=[DrugRecommendation(drug_name="Paracetamol", route="Oral or Rectal")])
R._check_route_suitability(d, req)
check("'Oral or Rectal' still warns, and points to the rectal route",
      "ORAL ROUTE MAY NOT SUIT" in d.dose_completeness_warning and "rectal route" in d.drug_recommendations[0].cautions)
check("a complication 'following ... transfusion' needs a transfusion",
      cards.precondition_unmet("hypocalcaemia is common following large amount of blood transfusion", "shock")
      and not cards.precondition_unmet("hypocalcaemia is common following large amount of blood transfusion",
                                       "transfuse fresh whole blood"))
check("an instruction is not a complication",
      cards.instruction_only("Frequent glucose monitoring should be carried out and euglycemia maintained")
      and not cards.instruction_only("compensated metabolic acidosis is an early sign of hypovolaemia and shock."))
if cards.load():
    line = R._cards_for(DiagnosticSchema(primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue with Shock")),
                        req)
    items = cards.checklist(line, R._patient_state(req), 6, False, limit=40)
    labels = " | ".join(i.label for i in items).lower()
    check("re-extracted card: oxygen, IV/IO access, cross-match, 10-20 ml/kg for compensated shock",
          all(k in labels for k in ("oxygen", "iv/io access", "cross-match", "10-20 ml/kg")), labels[:300])
    check("...and not the hypotensive 20 ml/kg bolus for a compensated child", "15-30 min" not in labels)
    st = R._patient_state(req)
    fluid = [i for c in line for i in c.items if i.label.startswith("NS/Hartmann's/RL 10-20")]
    avoid = [i for c in line for i in c.of("avoid") if cards.applies(i, st, 6)]
    check("a saline CAUTION does not veto the crystalloid bolus",
          fluid and cards.contradicted(fluid[0], avoid) is None)
    combo = cards.checklist(line, st, 6, False)
    check("the combo test survives the checklist cut", any("combo" in i.label.lower() for i in combo),
          [i.label for i in combo])

print("7c. round 3 (01:16 report)")
from app.schemas import Disposition, disposition_from_text  # noqa: E402
from app.cards import Item  # noqa: E402


def item(terms, quote="q", element="treatment", label="x"):
    return Item(element, label, tuple(terms), (), (), True, "ed", "", quote, "c", "t", "", None, "", False)


check("'rl' meets \"Ringer's Lactate\"", cards.present(item(["rl"]), "Commence Normal Saline/Ringer's Lactate"))
check("'gxm' meets 'blood for cross match'", cards.present(item(["gxm"]), "Obtain HCT and blood for cross match"))
check("'lactate' does not meet Ringer's Lactate (a product, not the test)",
      not cards.present(item(["lactate"]), "Commence Ringer's Lactate at 10 - 20 ml/kg"))
check("...but does meet 'serum lactate'", cards.present(item(["lactate"]), "Send serum lactate"))
check("same 10-20 ml/kg regimen is in the plan",
      R._regimen_in_plan("rl at 10 - 20 ml / kg over 1 hr", [R._quantities("Ringer's Lactate at 10 - 20 ml/kg")]))
check("...a different regimen is not", not R._regimen_in_plan(
    "20 ml/kg as a bolus over 15 - 30 minutes", [R._quantities("Ringer's Lactate at 10 - 20 ml/kg")]))
d = DiagnosticSchema(immediate_actions=[
    ImmediateAction(sequence=1, action="Commence Normal Saline/Ringer's Lactate at 10 - 20 ml/kg over an hour"),
    ImmediateAction(sequence=2, action="NS/RL 10-20 ml/kg over 1h, urine catheter", origin="source",
                    source_quote="rl at 10 - 20 ml / kg over 1 hr", source_where="PP p549")])
R._dedupe_plan(d)
check("the same fluid regimen twice becomes one action", len(d.immediate_actions) == 1
      and d.immediate_actions[0].source_where == "PP p549", [a.action for a in d.immediate_actions])
d = DiagnosticSchema(immediate_actions=[
    ImmediateAction(sequence=1, action="Secure IV/IO access within 5 minutes"),
    ImmediateAction(sequence=2, action="Commence Normal Saline at 10 - 20 ml/kg over an hour"),
    ImmediateAction(sequence=3, action="Obtain reference haematocrit (HCT) and blood for cross match"),
    ImmediateAction(sequence=4, action="Early fresh blood if HCT low in shock", origin="source"),
    ImmediateAction(sequence=5, action="High-flow mask oxygen", origin="source")])
R._order_actions(d)
order = [a.action.split()[0] for a in d.immediate_actions]
check("oxygen first, reference HCT before the bolus, the conditional transfusion left in place",
      order == ["High-flow", "Secure", "Obtain", "Commence", "Early"], order)
d = DiagnosticSchema(immediate_actions=[ImmediateAction(sequence=1, action="Start IV ceftriaxone 2 g"),
                                        ImmediateAction(sequence=2, action="Take blood cultures")])
R._order_actions(d)
check("blood cultures before the first antibiotic", d.immediate_actions[0].action == "Take blood cultures")
d = DiagnosticSchema(immediate_actions=[ImmediateAction(sequence=1, action="Start CPR and defibrillate"),
                                        ImmediateAction(sequence=2, action="Give high flow oxygen", origin="source")])
R._order_actions(d)
check("oxygen never goes ahead of CPR / defibrillation", d.immediate_actions[0].action.startswith("Start CPR"))
d = DiagnosticSchema(differential_diagnoses=[DifferentialDiagnosis(
    condition="Septic Shock", discriminating_feature="Less likely given afebrile status")],
    primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue with Shock"))
R._check_finding_consistency(d, req)
check("'afebrile' beside a measured 37.2 C is not a contradiction", "afebrile" not in d.consistency_warning,
      d.consistency_warning)
hot = dengue_child(vitals={"systolic_bp": 82, "diastolic_bp": 60, "heart_rate": 148, "temperature": 38.9})
d = DiagnosticSchema(differential_diagnoses=[DifferentialDiagnosis(
    condition="Septic Shock", discriminating_feature="Less likely given afebrile status")],
    primary_diagnosis=PrimaryDiagnosis(condition="Severe Dengue with Shock"))
R._check_finding_consistency(d, hot)
check("...but is at 38.9 C", "afebrile" in d.consistency_warning)
for raw, want in [("ADMIT_HDU", Disposition.ADMIT_ICU_HDU), ("PICU", Disposition.ADMIT_ICU_HDU),
                  ("Resuscitation bay then ICU", Disposition.RESUSCITATION_BAY)]:
    check(f"disposition {raw!r}", DiagnosticSchema.model_validate(
        {"mts_triage_level": 1, "disposition": raw}).disposition is want)
check("'fluid resuscitation' is not the resuscitation bay",
      disposition_from_text("requires immediate fluid resuscitation and monitoring in a High Dependency Unit or PICU")
      is Disposition.ADMIT_ICU_HDU)
d = DiagnosticSchema(disposition_justification="close monitoring in a High Dependency Unit or PICU",
                     referral_required=True)
R._fill_referral(d)
check("referral destination taken from the justification", "PICU" in d.referral_to, d.referral_to)
check("two saline cautions are one subject",
      R._caution_subjects_text("use of large amount of ns also can give rise to hyperchloremic acidosis")
      <= R._caution_subjects_text("large volumes of 0. 9 % sodium chloride solution may cause hyperchloraemic"))
check("sodium bicarbonate is not saline",
      "normal saline" not in R._caution_subjects_text("sodium bicarbonate for metabolic acidosis"))
flag = RedFlag(flag="Renal impairment risk", why_it_matters="Reduced urine output suggests acute kidney injury")
check("a red flag cannot stand on its explanation alone",
      not R._red_flag_supported(flag, "Caregivers should be advised to record oral fluid intake and urine output. "
                                      "Reduced urine output may be seen."))
d = DiagnosticSchema(mts_triage_level=1)
R._flag_provisional_triage(d, req)
check("Level 1 child with all vitals: not 'provisional - no ECG'", not d.triage_provisional_note,
      d.triage_provisional_note)
from app import formulary  # noqa: E402
check("route 'Oral/Syrup' is oral; 'Oral or Rectal' names no single route",
      formulary.route_key("Oral/Syrup") == "oral" and formulary.route_key("Oral or Rectal") == "")
check("a quote is clipped at a word, not mid-word", R._clip("The recommended dose is 10 mg/kg/ dose, not more", 30)
      == "The recommended dose is 10...")

print("8. section maps from the PDF itself (skipped when absent)")
sections.set_maps(None)
if (sections.PDF_DIR / PP_FILE).exists():
    real = sections.maps().get(PP_FILE, {})
    check("p375 is the nephrotic-syndrome chapter", "Nephrotic" in real.get(375, ""), real.get(375))
    check("p547 is the dengue chapter", "Dengue" in real.get(547, ""), real.get(547))
    check("a same-size heading inside a chapter does not open one (p80)", real.get(80, "").startswith("Chapter 9"),
          real.get(80))
else:
    print("  SKIP  Paediatric Protocols PDF absent")

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    sys.exit(1)
print("All checks passed.")
