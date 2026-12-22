"""Doses that depend on the TREATMENT ROUTE, not only on drug and diagnosis.

Why this exists
---------------
2026-12-22, 58-year-old shocked STEMI: the report gave heparin "5000 units, then
15-25 units/kg/hr" and enoxaparin "78 mg SC every 12 hours", both DOSE VERIFIED.
Each figure is in FUKKM. Neither is the ACS guideline's dose for either way of
reopening the artery: that depends on whether the patient goes for PCI, gets a
fibrinolytic, or has neither. One drug and one diagnosis do not have one dose
here, so the report shows a row per route and the clinician picks the route.

What a row is
-------------
Data, not prose: numbers, a verbatim quote, and its page. `fragments` are the
exact strings the numbers were read from, and

    python -m app.regimens

re-reads every page and fails if one is missing (after a corpus update, or an
edit here). Arithmetic for the patient's weight is the only thing computed.
Nothing in this file may come from outside the cited page; where the page itself
looks wrong, `note` says so and the number is not corrected silently.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

from . import config

ACS = "Management of Acute Coronary Syndromes"
NSTE = "Management of Non ST Elevation Myocardial Infarction (NSTE ACS)"
_PDF = {
    ACS: "CPG Management of Acute Coronary Syndromes (1st Edition) 2026.pdf",
    NSTE: "CPG Management of Non-ST Elevation Myocardial Infarction (NSTE-ACS) (3rd Edition) 2021.pdf",
}

PCI = "During PCI"
LYSIS = "With fibrinolysis"
MEDICAL = "NSTE-ACS without immediate PCI"


@dataclass(frozen=True)
class Part:
    """One amount: per-kg (worked out for the weight, then capped) or fixed."""
    lead: str                   # "IV bolus"
    low: float
    high: float
    unit: str                   # "units" / "mg"
    per_kg: bool = True
    cap: float | None = None
    tail: str = ""              # "every 12 hours", "per hour for 24-48 hours"


@dataclass(frozen=True)
class Row:
    drugs: tuple[str, ...]
    route: str
    parts: tuple[Part, ...]
    quote: str
    title: str
    page: int                   # PDF page, as everywhere else in the report
    fragments: tuple[str, ...]
    note: str = ""
    min_age: float = 0
    max_age: float = 200        # exclusive
    renal: bool | None = None   # True: CrCl < 30 only; False: not for CrCl < 30


_HEP = ("heparin", "ufh")
_ENOX = ("enoxaparin",)
_FONDA = ("fondaparinux",)

ROWS: tuple[Row, ...] = (
    # ------------------------------------------------ unfractionated heparin
    Row(_HEP, PCI, (Part("IV bolus", 70, 100, "units"),),
        "Unfractionated Heparin (UFH): IV bolus 70-100U/kg; IV infusion titrated to achieve an aPTT of 60-80s (table)",
        ACS, 172, ("70-100U/kg", "aPTT of 60-80s"),
        note="Default anticoagulant during PCI (same guideline, p109)."),
    Row(_HEP, LYSIS, (Part("IV bolus", 60, 60, "units", cap=4000),
                      Part("then IV infusion", 12, 12, "units", cap=1000, tail="per hour for 24-48 hours")),
        "i.v. 60U/kg bolus (maximum of 4000 U) followed by an i.v. infusion of 12U/kg with a maximum of 1000 U/h "
        "for 24 - 48h.", ACS, 98,
        ("60U/kg bolus (maximum of 4000 U)", "12U/kg with a maximum of 1000 U/h for 24 - 48h"),
        note="Target aPTT 1.5 to 2.0 x control."),
    Row(_HEP, MEDICAL, (Part("IV bolus", 60, 60, "units", cap=4000),
                        Part("then IV infusion", 12, 12, "units", cap=1000, tail="per hour")),
        "UFH: IV bolus 60 IU/kg (max 4000 IU), then 12IU/kg/hour (max 1000 IU/hour), maintain aPTT 1.5 - 2.0x "
        "normal (table)", NSTE, 103, ("60 IU/kg", "12IU/kg/hour", "4000", "1000", "1.5 - 2.0x")),
    # ------------------------------------------------------------- enoxaparin
    Row(_ENOX, PCI, (Part("IV bolus", 0.5, 0.75, "mg"),),
        "For patients who have not received prior anticoagulant therapy, 0.5-0.75mg/kg i.v. bolus.", ACS, 109,
        ("For patients who have not received prior anticoagulant therapy", "0.5-0.75mg/kg i.v. bolus"),
        note="Only if no anticoagulant has been given yet. After an earlier SC dose the guideline's top-up differs: "
             "none if the last dose was under 8 hours ago; otherwise it prints \"an i.v. dose of 0.3mg\", which has "
             "no per-kg unit - confirm that figure with cardiology before using it."),
    Row(_ENOX, LYSIS, (Part("IV bolus", 30, 30, "mg", per_kg=False),
                       Part("then after 15 minutes SC", 1, 1, "mg", tail="every 12 hours")),
        "Age < 75 year - 30mg i.v. bolus, followed in 15min by 1mg/kg s.c. bid", ACS, 98,
        ("Age < 75 year - 30mg i.v. bolus, followed in 15min by 1mg/kg s.c. bid",), max_age=75, renal=False),
    Row(_ENOX, LYSIS, (Part("no IV bolus; SC", 0.75, 0.75, "mg", tail="every 12 hours"),),
        "Age \u2265 75 year - no bolus, 0.75mg/kg s.c. bid", ACS, 98,
        ("Age \u2265 75 year - no bolus, 0.75mg/kg s.c. bid",), min_age=75, renal=False),
    Row(_ENOX, LYSIS, (Part("SC", 1, 1, "mg", tail="ONCE daily"),),
        "CrCl < 30mL/min- 1mg/kg s.c. daily", ACS, 98, ("CrCl < 30mL/min- 1mg/kg s.c. daily",), renal=True),
    Row(_ENOX, MEDICAL, (Part("SC", 1, 1, "mg", tail="every 12 hours"),),
        "Enoxaparin 1 mg/kg b.i.d. subcutaneously for a minimum of 2 days (table)", ACS, 172,
        ("1 mg/kg b.i.d.", "a minimum of"), renal=False),
    Row(_ENOX, MEDICAL, (Part("SC", 1, 1, "mg", tail="ONCE daily"),),
        "Enoxaparin, Stage 4 & 5: 1mg/kg OD (table)", ACS, 172, ("1mg/kg OD",), renal=True),
    # ----------------------------------------------------------- fondaparinux
    Row(_FONDA, PCI, (),
        "Fondaparinux, when used alone pre-PCI, was associated with an increase in catheter-related thrombus and "
        "coronary angiographic complications.", ACS, 109,
        ("was associated with an increase in catheter-related thrombus",),
        note="Not on its own for PCI: the guideline requires full-dose heparin during the procedure."),
    Row(_FONDA, LYSIS, (Part("first dose IV", 2.5, 2.5, "mg", per_kg=False),
                        Part("then SC after 24 hours", 2.5, 2.5, "mg", per_kg=False, tail="once daily")),
        "The first dose is 2.5mg i.v. followed 24 hours later by the s.c. dose.", ACS, 98,
        ("The first dose is 2.5mg i.v. followed 24 hours later by the s.c. dose",),
        note="Not recommended if CrCl is below 20 ml/min (p172)."),
    Row(_FONDA, MEDICAL, (Part("SC", 2.5, 2.5, "mg", per_kg=False, tail="once daily"),),
        "Fondaparinux 2.5 mg/d subcutaneously (table)", ACS, 172, ("2.5 mg/d",),
        note="Not recommended if CrCl is below 20 ml/min (p172)."),
)

# Table 26, ACS CPG p99: tenecteplase by weight, (below this weight, mg).
_TNK = ((60, 30), (70, 35), (80, 40), (90, 45), (10_000, 50))
_TNK_FRAGMENTS = ("30mg (6000 U)", "35mg (7000 U)", "40mg (8000 U)", "45mg (9000 U)", "50mg (10 000 U)",
                  "1.5 mega units in", "reduce to half dose")


def applies(diagnosis: str) -> bool:
    """These rows are for a working diagnosis of acute coronary syndrome."""
    return bool(re.search(r"\bN?STEMI\b|\bNSTE[- ]?ACS\b|acute coronary|myocardial infarct|unstable angina|"
                          r"\bACS\b|\bacute MI\b", diagnosis or "", re.I))


def _num(x: float) -> str:
    return f"{round(x):,}" if x >= 100 else f"{round(x, 1):g}"


def _part_text(p: Part, weight: float | None) -> str:
    rng = f"{p.low:g}" if p.low == p.high else f"{p.low:g}-{p.high:g}"
    if not p.per_kg:
        body = f"{rng} {p.unit}"
    else:
        rule = f"{rng} {p.unit}/kg" + (f", maximum {p.cap:,.0f}" if p.cap else "")
        if weight:
            lo, hi = p.low * weight, p.high * weight
            if p.cap:
                lo, hi = min(lo, p.cap), min(hi, p.cap)
            amount = _num(lo) if lo == hi else f"{_num(lo)}-{_num(hi)}"
            body = f"{amount} {p.unit} ({rule} x {weight:g} kg)"
        else:
            body = f"{rule} (weight not recorded)"
    return " ".join(x for x in (p.lead, body, p.tail) if x)


def rows_for(drug_name: str, diagnosis: str, routes: tuple[str, ...], age: float, egfr: float | None
             ) -> list[Row]:
    """The rows for this drug and patient. With renal function unknown, the
    reduced-dose row is listed too: the reader needs both."""
    if not applies(diagnosis):
        return []
    low = (drug_name or "").lower()
    # "Low molecular weight heparin (enoxaparin)" is not unfractionated heparin.
    if re.search(r"enoxaparin|fondaparinux|low[- ]molecular|\blmwh\b", low):
        low = " ".join(d for d in ("enoxaparin", "fondaparinux") if d in low)
    out = []
    for r in ROWS:
        if r.route not in routes or not any(re.search(rf"(?<![a-z]){d}(?![a-z])", low) for d in r.drugs):
            continue
        if not r.min_age <= age < r.max_age:
            continue
        if egfr is not None and r.renal is not None and r.renal != (egfr < 30):
            continue
        out.append(r)
    return out


def dose_text(row: Row, weight: float | None) -> str:
    return "; ".join(_part_text(p, weight) for p in row.parts) or "do not use on its own"


def route_label(row: Row) -> str:
    extra = ("CrCl below 30 ml/min" if row.renal else
             "age 75 or over" if row.min_age >= 75 else "")
    return f"{row.route} ({extra})" if extra else row.route


def fibrinolytic(weight: float | None, age: float) -> str:
    """The fibrinolytic doses the ACS CPG prints (Table 26, p99)."""
    if weight:
        mg = next(dose for below, dose in _TNK if weight < below)
        tnk = f"tenecteplase {mg} mg single IV bolus (for {weight:g} kg)"
    else:
        tnk = "tenecteplase by weight, single IV bolus"
    if age >= 75:
        tnk += ", reduced to HALF dose at 75 or over"
    return (f"{tnk}, or streptokinase 1.5 million units IV over 1 hour [{ACS} p99]. "
            "Check the contraindications first [p171], including suspected aortic dissection")


def verify() -> list[str]:
    """Every fragment that is no longer on its cited page. Empty = all present."""
    import pymupdf  # noqa: PLC0415

    def flat(t: str) -> str:
        t = re.sub(r"[\ue000-\uf8ff]", " ", t)
        return re.sub(r"\s+", "", t).lower()

    docs = {t: pymupdf.open(config.DATA_DIR / "raw_pdfs" / f) for t, f in _PDF.items()}
    want = [(r.title, r.page, f) for r in ROWS for f in r.fragments] + [(ACS, 99, f) for f in _TNK_FRAGMENTS]
    return [f"{t} p{p}: {f!r}" for t, p, f in want if flat(f) not in flat(docs[t][p - 1].get_text())]


if __name__ == "__main__":
    missing = verify()
    print("\n".join(["NOT ON THE CITED PAGE:"] + missing) if missing else
          f"{len(ROWS)} rows: every figure is on its cited page.")
    sys.exit(bool(missing))
