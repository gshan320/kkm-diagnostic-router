"""Generic dose-check fixes, 2026-12-04 (the ACS enoxaparin report). Each fix is
a rule for every drug, tested here on synthetic and real FUKKM text.

    ../.venv/bin/python -m tests.test_dose_generic
"""
import sys

from app import dosing, formulary, indications

fails = []


def check(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {detail}" if detail and not cond else ""))
    if not cond:
        fails.append(name)


print("PDF split decimals")
check("'0. 75 - 1. 0mg / kg' parses as 0.75 - 1.0 mg/kg",
      [(q.low, q.high, q.per_kg) for q in dosing.parse("0. 75 - 1. 0mg / kg twice daily")] == [(0.75, 1.0, True)])
check("a numbered list ('step 1. Give') is left alone", dosing.mend_decimals("step 1. Give 2 tablets") ==
      "step 1. Give 2 tablets")
check("'2. 5mg' mends", dosing.mend_decimals("The first dose is 2. 5mg i.v.") == "The first dose is 2.5mg i.v.")

print("population of a dose sentence")
ELDER = "a reduced dose of enoxaparin of 0. 75 - 1. 0mg / kg twice daily should be used in patients aged ≥75 years."
check("an aged >=75 sentence does not apply at 58", dosing.population_mismatch(ELDER, 58) != "")
check("it applies at 80", dosing.population_mismatch(ELDER, 80) == "")
check("'65 years and above' does not apply at 40",
      dosing.population_mismatch("In patients 65 years and above, give 5 mg daily.", 40) != "")
check("'elderly' does not apply at 30", dosing.population_mismatch("Elderly: 2.5 mg daily.", 30) != "")
check("a renal-impairment dose needs renal impairment in the intake",
      dosing.population_mismatch("If CrCl < 30 ml/min give 1 mg/kg once daily.", 58, "chest pain") != ""
      and dosing.population_mismatch("If CrCl < 30 ml/min give 1 mg/kg once daily.", 58, "known CKD stage 4") == "")
check("a pregnancy dose needs a pregnant patient",
      dosing.population_mismatch("In pregnancy give 40 mg daily.", 30, pregnant=False) != ""
      and dosing.population_mismatch("In pregnancy give 40 mg daily.", 30, pregnant=True) == "")
check("'non-pregnant' is not a pregnancy qualifier",
      dosing.population_mismatch("In non-pregnant adults give 40 mg daily.", 30) == "")
check("a plain adult sentence applies", dosing.population_mismatch("Give aspirin 300 mg stat.", 58) == "")

print("FUKKM dose line for the working diagnosis's indication")
IND = "i. Prophylaxis of VTE in medical patients ii. Treatment of DVT and PE. iii. Acute coronary syndrome: NSTEMI."
DOS = ("i. Medical patients: 40mg once daily ii. 1.5mg/kg once daily or 1mg/kg twice daily "
       "iii. 1 mg/kg every 12 hours KATEGORI PRESKRIBER A/KK: 50-90 kg: 40mg OD")
acs = indications.concepts("Acute coronary syndrome")
seg, lab = dosing.segment_for_indication(IND, DOS, lambda t: bool(indications.mentions(acs, t, symmetric=True)))
check("the ACS line is picked, the tail after KATEGORI is cut", seg == "1 mg/kg every 12 hours" and lab == "iii", seg)
seg, _ = dosing.segment_for_indication(IND, DOS, lambda t: False)
check("no matching indication: no segment (old behaviour)", seg == "")
seg, lab = dosing.segment_for_indication("i) Epilepsy ii) Myoclonus", "i) & ii) ADULT: 1.5mg/day",
                                         lambda t: "Myoclonus" in t)
check("'i) & ii)' lines serve both indications", seg == "ADULT: 1.5mg/day" and lab == "ii", f"{seg!r} {lab!r}")
seg, _ = dosing.segment_for_indication("i) DVT ii) Myocardial infarction",
                                       "i) 5000 units IV bolus ii) As i), for unstable angina",
                                       lambda t: "infarction" in t)
check("'As i), for ...' borrows line i's dose", seg.startswith("5000 units IV bolus"), seg)
check("a restarted numbering is not aligned",
      dosing.segment_for_indication("i. A ii. B i. C", "i. 1 mg ii. 2 mg", lambda t: True) == ("", ""))
check("'i.v.' is not a list marker", dosing._numbered("give i.v. morphine 2 mg") is None)
E = formulary._load()
aligned = sum(1 for e in E if dosing._numbered(e.indication) and dosing._numbered(e.dosage))
check("hundreds of real FUKKM entries can be aligned", aligned >= 250, str(aligned))
enox = next(e for e in E if e.fukkm_no == "566")
seg, lab = dosing.segment_for_indication(enox.indication, enox.dosage,
                                         lambda t: bool(indications.mentions(
                                             indications.concepts("STEMI with cardiogenic shock"), t, symmetric=True)))
check("real FUKKM 566 for a STEMI gives '1 mg/kg every 12 hours'", seg == "1 mg/kg every 12 hours", seg)

print("dose below the condition's dose")
check("40 mg is below 1 mg/kg at 78 kg", dosing.below("40 mg", "1 mg/kg every 12 hours", 78, False) != "")
check("80 mg is not below 1 mg/kg at 78 kg", dosing.below("80 mg", "1 mg/kg every 12 hours", 78, False) == "")
check("a maintenance dose beside a loading dose is not 'below'",
      dosing.below("75 mg", "loading dose 300 mg, then 75 mg daily", 70, False) == "")
check("a rate is not compared with a single dose",
      dosing.below("5-10 mcg/min", "GTN 0.3-0.6mg tablet every 5 minutes", 70, False) == "")
check("a titrated source is not compared", dosing.below("2 mg", "titrate to response, 5 mg", 70, False) == "")
check("a missing weight cannot make a per-kg dose comparable",
      dosing.below("40 mg", "1 mg/kg every 12 hours", None, False) == "")

print()
print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
