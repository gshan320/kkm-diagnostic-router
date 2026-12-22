"""Dose parsing and cross-checking against authoritative sources.

The void this closes
--------------------
Prescriber category is now looked up, not reasoned. The DOSE was still the
model's own text: `_check_dose_completeness` caught a *missing* weight-based
dose but never checked that "300mg chewable" matched anything.

The target is not "the model always picks the right dose" - that is a clinical
judgement involving indication, renal function and interactions, and no parser
delivers it. The target is the property that CAN be guaranteed:

    no dose appears on the report without a named source, or an explicit mark
    saying it could not be verified.

Three verdicts, and NOT_COMPARABLE is a real answer
---------------------------------------------------
VERIFIED        the stated dose falls inside a range quoted from FUKKM or the CPG
OUT_OF_RANGE    it matches NEITHER source and no source range contains it
NOT_COMPARABLE  the source says "titrate to effect", or units differ, or nothing
                numeric could be parsed

Silently upgrading NOT_COMPARABLE to VERIFIED would be the whole failure mode
this module exists to prevent.

Why it checks every formulation and the CPG
-------------------------------------------
Measured: "aspirin 300mg" reads OUT OF RANGE against FUKKM's *150mg Dispersible*
entry - but FUKKM also stocks a *300mg Soluble Tablet*, and 300mg is the correct
ACS loading dose in the CPG. A check that consulted one formulation would have
flagged a correct dose, which is the fastest way to teach a clinician to ignore
dose warnings entirely.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Canonical unit per measurement kind; anything not in the same kind is not
# comparable (mg against ml is a category error, not a discrepancy).
_MASS = {"mcg": 0.001, "microgram": 0.001, "micrograms": 0.001, "ug": 0.001,
         "mg": 1.0, "milligram": 1.0, "milligrams": 1.0,
         "g": 1000.0, "gram": 1000.0, "grams": 1000.0}
_VOLUME = {"ml": 1.0, "millilitre": 1.0, "milliliter": 1.0, "l": 1000.0, "litre": 1000.0}
_UNITS = {"unit": 1.0, "units": 1.0, "iu": 1.0, "u": 1.0}

_ALL_UNITS = "|".join(sorted(set(_MASS) | set(_VOLUME) | set(_UNITS), key=len, reverse=True))
_NUM = r"\d+(?:[.,]\d+)?"
_SEP = r"\s*(?:-|–|—|to|and)\s*"

_PER_KG = re.compile(
    rf"({_NUM})(?:{_SEP}({_NUM}))?\s*({_ALL_UNITS})\s*(?:/|per)\s*kg\b", re.IGNORECASE)
_RANGE = re.compile(rf"({_NUM}){_SEP}({_NUM})\s*({_ALL_UNITS})\b", re.IGNORECASE)
_SINGLE = re.compile(rf"({_NUM})\s*({_ALL_UNITS})\b", re.IGNORECASE)
# A stated ceiling ("maximum of 4 g daily", "not to exceed 15 mg").
_MAX = re.compile(
    rf"(?:max(?:imum)?|not\s+(?:to\s+)?exceed|no\s+dose\s+should\s+exceed|up\s+to)\D{{0,20}}"
    rf"({_NUM})\s*({_ALL_UNITS})\b", re.IGNORECASE)
# Statements that make a numeric comparison meaningless.
_TITRATED = re.compile(
    r"titrat|according to (?:the )?(?:need|response|weight)|individualis|individualiz|"
    r"as (?:required|needed|directed)|adjust(?:ed)? according|to effect|clinical response",
    re.IGNORECASE)


def _kind(unit: str) -> str | None:
    u = unit.lower()
    if u in _MASS:
        return "mass"
    if u in _VOLUME:
        return "volume"
    if u in _UNITS:
        return "units"
    return None


def _canon(value: float, unit: str) -> float:
    u = unit.lower()
    return value * (_MASS.get(u) or _VOLUME.get(u) or _UNITS.get(u) or 1.0)


@dataclass(frozen=True)
class Quantity:
    low: float          # canonical units (mg / ml / units)
    high: float
    kind: str
    per_kg: bool = False
    is_max: bool = False
    text: str = ""

    def absolute(self, weight_kg: float | None) -> "Quantity | None":
        """A per-kg quantity becomes comparable once a weight is known."""
        if not self.per_kg:
            return self
        if not weight_kg:
            return None
        return Quantity(self.low * weight_kg, self.high * weight_kg, self.kind,
                        False, self.is_max, self.text)

    def contains(self, value: float) -> bool:
        # 2% tolerance absorbs rounding ("0.5mg" vs "500mcg"), not clinical drift.
        margin = max(self.high * 0.02, 1e-9)
        return (self.low - margin) <= value <= (self.high + margin)


def _num(raw: str) -> float:
    return float(raw.replace(",", "."))


# PDF extraction splits decimals: the ACS CPG p143 reads "0. 75 - 1. 0mg / kg",
# which parsed as "0mg/kg" and printed "the source's dose is 0 mcg" on
# 2026-12-04. A digit, a full stop, a space and a digit that runs into a unit,
# a range or a "/kg" is one number.
_SPLIT_DECIMAL = re.compile(
    rf"(?<=\d)\.\s+(?=\d+(?:\s*(?:-|–|to)\s*\d+(?:\.\s*\d+)?)?\s*(?:{_ALL_UNITS}|/\s*kg)\b"
    rf"|\d+\s*(?:-|–|to)\s*\d)", re.IGNORECASE)


def mend_decimals(text: str) -> str:
    """"0. 75 - 1. 0mg / kg" -> "0.75 - 1.0mg / kg"."""
    return _SPLIT_DECIMAL.sub(".", text or "")


def parse(text: str) -> list[Quantity]:
    """Every dose quantity in a piece of text, canonicalised."""
    if not text:
        return []
    text = mend_decimals(text)
    out: list[Quantity] = []
    consumed: list[tuple[int, int]] = []

    def overlaps(m) -> bool:
        return any(not (m.end() <= s or m.start() >= e) for s, e in consumed)

    maxima = {(m.start(), m.end()) for m in _MAX.finditer(text)}

    for m in _PER_KG.finditer(text):
        k = _kind(m.group(3))
        if not k:
            continue
        lo = _num(m.group(1))
        hi = _num(m.group(2)) if m.group(2) else lo
        out.append(Quantity(_canon(lo, m.group(3)), _canon(hi, m.group(3)), k,
                            per_kg=True, text=m.group(0)))
        consumed.append((m.start(), m.end()))

    for m in _RANGE.finditer(text):
        if overlaps(m):
            continue
        k = _kind(m.group(3))
        if not k:
            continue
        out.append(Quantity(_canon(_num(m.group(1)), m.group(3)),
                            _canon(_num(m.group(2)), m.group(3)), k, text=m.group(0)))
        consumed.append((m.start(), m.end()))

    for m in _SINGLE.finditer(text):
        if overlaps(m):
            continue
        k = _kind(m.group(2))
        if not k:
            continue
        v = _canon(_num(m.group(1)), m.group(2))
        is_max = any(s <= m.start() < e for s, e in maxima)
        out.append(Quantity(v, v, k, is_max=is_max, text=m.group(0)))
        consumed.append((m.start(), m.end()))
    return out


def is_titrated(text: str) -> bool:
    return bool(_TITRATED.search(text or ""))


VERIFIED = "VERIFIED"
EXCEEDS_MAXIMUM = "EXCEEDS_MAXIMUM"
DIFFERS_FROM_SOURCE = "DIFFERS_FROM_SOURCE"
NOT_COMPARABLE = "NOT_COMPARABLE"
OUT_OF_RANGE = DIFFERS_FROM_SOURCE  # retained name for older callers

# Cohort markers. A single FUKKM dosage field routinely carries BOTH an adult
# and a child regimen ("ADULT: 5 to 20 mg ... CHILD: 0.1 - 0.2 mg/kg"). Matching
# a paediatric prescription against the adult sentence VERIFIED morphine 20 mg
# for a 20 kg child - five times the paediatric maximum. Cohort segmentation is
# therefore a safety requirement, not a refinement.
_ADULT_MARK = re.compile(r"\b(adults?)\b\s*:?", re.IGNORECASE)
_CHILD_MARK = re.compile(
    r"\b(child(?:ren)?|paediatric|pediatric|infants?|neonates?|newborns?)\b\s*:?",
    re.IGNORECASE)
_BOTH_MARK = re.compile(r"\badults?\s*(?:&|and)\s*child(?:ren)?\b\s*:?", re.IGNORECASE)


def segment_for_cohort(text: str, paediatric: bool) -> tuple[str, bool]:
    """Return the part of a dosage field that applies to this cohort.

    The second value says whether a cohort-specific section was actually found;
    when a paediatric patient has only an adult regimen available, the caller
    must NOT treat a match as verification."""
    if not text:
        return "", False
    # "ADULT & CHILDREN more than 12 years old: 500mg - 1g" is ONE heading
    # for both cohorts (FUKKM paracetamol suppositories); read as a child
    # heading it left every adult without an applicable dose. The age ladder
    # (segment_for_age) then decides which children it covers.
    both = [(m.start(), m.end()) for m in _BOTH_MARK.finditer(text)]

    def in_both(pos: int) -> bool:
        return any(s <= pos < e for s, e in both)

    marks = sorted(
        [(s, "both") for s, _ in both]
        + [(m.start(), "child") for m in _CHILD_MARK.finditer(text) if not in_both(m.start())]
        + [(m.start(), "adult") for m in _ADULT_MARK.finditer(text) if not in_both(m.start())]
    )
    # A cohort word only starts a section if that section actually states a
    # dose. "Use in children under 16 years old is not recommended" is a
    # caution, and treating it as a paediatric section left an adult
    # prescription with no applicable dose text at all.
    sections: list[tuple[int, int, str]] = []
    for i, (pos, kind) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        if parse(text[pos:end]):
            sections.append((pos, end, kind))
    if not sections:
        return text, False

    # Text before the first real cohort section is general dosing and applies
    # to everyone ("150mg to be taken daily. Use in children ... ").
    prefix = text[: sections[0][0]]
    want = "child" if paediatric else "adult"
    picked = [text[a:b] for a, b, kind in sections if kind in (want, "both")]
    body = " ".join([prefix] + picked).strip()
    if picked or parse(prefix):
        return body, bool(picked)
    # Only the other cohort is described, and no general dose precedes it.
    return "", True


# ----------------------------------------------------------------- age bands
# A children's dose field is usually a ladder of age bands: FUKKM 1207
# paracetamol syrup reads "CHILD: up to 1 year: 60 - 120 mg. 1 - 5 years: 120 -
# 240 mg. 6 - 12 years: 240 - 480 mg per dose". Until 2026-11-15 the whole
# CHILD section was one pool, so 240 - 480 mg "verified" for a 2-year-old.
def _age_unit(name: str) -> str:
    return rf"(?P<{name}>months?|mths?|years?|yrs?|y\b)"


_BAND = re.compile(
    rf"(?P<range>(?P<a>\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(?P<b>\d+(?:\.\d+)?)\s*{_age_unit('ru')})"
    rf"|(?P<upto>(?:up to|under|below|less than|<)\s*(?P<u>\d+(?:\.\d+)?)\s*{_age_unit('uu')})"
    rf"|(?P<over>(?:more than|over|above|older than|>)\s*(?P<o>\d+(?:\.\d+)?)\s*{_age_unit('ou')})",
    re.IGNORECASE)


def _years(value: float, unit: str) -> float:
    return value / 12.0 if unit.lower().startswith("m") else value


def age_bands(text: str) -> list[tuple[float, float, int, int]]:
    """(from years, to years, start, end) for every age band that opens a dose
    - a band counts only when the text after it, up to the next band, states a
    dose. Integer year bands are read inclusively ("1 - 5 years" covers a child
    of 5 years 11 months)."""
    found = []
    for m in _BAND.finditer(text or ""):
        if m.group("range"):
            unit = m.group("ru")
            lo, hi = _years(float(m.group("a")), unit), _years(float(m.group("b")), unit)
            hi = hi + (1.0 if unit.lower().startswith("y") else 1.0 / 12.0)
        elif m.group("upto"):
            unit = m.group("uu")
            lo, hi = 0.0, _years(float(m.group("u")), unit)
        else:
            unit = m.group("ou")
            lo, hi = _years(float(m.group("o")), unit), 200.0
        found.append((lo, hi, m.start(), m.end()))
    out = []
    for i, (lo, hi, s, e) in enumerate(found):
        stop = found[i + 1][2] if i + 1 < len(found) else len(text)
        if parse(text[e:stop]):
            out.append((lo, hi, s, stop))
    return out


def segment_for_age(text: str, age: float | None) -> tuple[str, bool]:
    """The part of a dose text for a patient of this age. Second value: an age
    ladder was found (so an empty first value means "no band fits")."""
    if age is None or not text:
        return text, False
    bands = age_bands(text)
    if len(bands) < 2:
        return text, False
    prefix = text[: bands[0][2]]
    fit = [text[s:e] for lo, hi, s, e in bands if lo <= age < hi]
    if fit:
        return " ".join([prefix] + fit).strip(), True
    return "", True


# ----------------------------------------------------------------- frequency
_PER_DAY_WORDS = [
    (re.compile(r"\b(?:q\.?i\.?d|q\.?d\.?s|four times (?:a|per|daily|in)|6[- ]?hourly)\b", re.I), 4.0),
    (re.compile(r"\b(?:t\.?d\.?s|t\.?i\.?d|thrice|three times (?:a|per|daily|in)|8[- ]?hourly)\b", re.I), 3.0),
    (re.compile(r"\b(?:b\.?d|b\.?i\.?d|twice (?:a |per )?daily|twice a day|two times (?:a|per)|12[- ]?hourly)\b",
                re.I), 2.0),
    (re.compile(r"\b(?:o\.?d|once (?:a |per )?daily|once a day|q\.?d|daily|nocte|o\.?n\.?|24[- ]?hourly)\b", re.I), 1.0),
]
_EVERY_RANGE = re.compile(r"every\s*(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)\b", re.I)
_EVERY = re.compile(r"every\s*(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)\b|(\d+(?:\.\d+)?)\s*[- ]?hourly\b|"
                    r"\bq\s*(\d+(?:\.\d+)?)\s*h\b", re.I)
_TIMES = re.compile(r"(\d+)\s*(?:(?:-|–|to)\s*(\d+)\s*)?(?:times|doses)\s*(?:a|per|in|/|daily)\s*"
                    r"(?:day|24\s*h(?:ours?|rs?)?|daily)?", re.I)
_CAP = re.compile(r"(?:not more than|no more than|maximum(?: of)?|max\.?|up to|not exceeding)\s*"
                  r"(\d+)\s*(?:(?:-|–|to)\s*(\d+)\s*)?(?:times|doses)", re.I)


def per_day(text: str) -> tuple[float, float] | None:
    """(fewest, most) administrations in 24 hours a frequency allows, or None.
    "every 4 - 6 hours" -> (4, 6); "BD" -> (2, 2); "3 - 4 times a day" -> (3, 4)."""
    t = text or ""
    m = _EVERY_RANGE.search(t)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        return 24.0 / max(a, b), 24.0 / min(a, b)
    m = _EVERY.search(t)
    if m:
        n = float(m.group(1) or m.group(2) or m.group(3))
        if n > 0:
            return 24.0 / n, 24.0 / n
    for m in _TIMES.finditer(t):
        if _CAP.search(t[max(0, m.start() - 25):m.end()]):
            continue  # a ceiling, read by cap()
        a = float(m.group(1))
        b = float(m.group(2)) if m.group(2) else a
        return a, b
    for rx, n in _PER_DAY_WORDS:
        if rx.search(t):
            return n, n
    return None


def cap(text: str) -> float | None:
    """The most administrations in 24 hours a source allows ("Maximum of 4
    doses in 24 hours", "NOT MORE than 3-4 times in 24 hours" -> 4)."""
    caps = []
    for m in _CAP.finditer(text or ""):
        caps.append(float(m.group(2) or m.group(1)))
    return min(caps) if caps else None


EXCEEDS_GUIDELINE = "EXCEEDS_GUIDELINE_DOSE"


def above(model_dose: str, source_text: str, weight_kg: float | None, paediatric: bool,
          age: float | None = None, margin: float = 0.10) -> str:
    """A description of how the stated dose goes ABOVE what the source text
    gives, or "" - comparable quantities only, after cohort and age-band
    segmentation. Used for a guideline's condition-specific dose, which
    outranks the formulary's general range for this condition."""
    text, specific = segment_for_cohort(mend_decimals(source_text), paediatric)
    if specific and not text.strip():
        return ""
    if paediatric:
        text, laddered = segment_for_age(text, age)
        if laddered and not text:
            return ""
    src = [q for q in parse(text) if not q.is_max]
    stated = [q for q in parse(model_dose) if not q.is_max]
    for want in stated:
        w = want.absolute(weight_kg)
        if w is None:
            continue
        highs = [h.high for h in (q.absolute(weight_kg) for q in src) if h is not None and h.kind == w.kind]
        if not highs:
            continue
        ceiling = max(highs)
        if w.high > ceiling * (1 + margin):
            per_kg = (f" ({w.high / weight_kg:.0f} {_unit_word(w.kind)}/kg)" if weight_kg else "")
            return (f"{want.text}{per_kg} is above the {ceiling:g} {_unit_word(w.kind)}"
                    + (f" this source gives for {weight_kg:g} kg" if weight_kg and any(q.per_kg for q in src) else
                       " this source gives"))
    return ""


BELOW_CONDITION_DOSE = "BELOW_CONDITION_DOSE"
# FUKKM supports the stated dose and the guideline does not, or the reverse.
SOURCES_DISAGREE = "SOURCES_DISAGREE"
# The guideline gives one dose per treatment route (regimens.py).
ROUTE_DEPENDENT = "ROUTE_DEPENDENT"
_RATE = re.compile(r"/\s*(?:min|minute|h|hr|hour)s?\b|per\s*(?:min|minute|hour)\b|infusion", re.IGNORECASE)


def below(model_dose: str, source_text: str, weight_kg: float | None, paediatric: bool,
          age: float | None = None, margin: float = 0.20) -> str:
    """How the stated dose falls BELOW every dose the source gives, or "".

    Only for a source that is specific to this patient's condition: the
    guideline's own sentence, or the FUKKM dose line numbered for the working
    diagnosis's indication. Enoxaparin 40 mg once daily (the prophylaxis dose)
    for an ACS whose line is "1 mg/kg every 12 hours" was printed as ABOVE its
    source on 2026-12-04. Conservative: the stated amount must be under the
    SMALLEST comparable amount in the text (a loading dose beside a maintenance
    dose never makes the maintenance dose look low)."""
    text, specific = segment_for_cohort(mend_decimals(source_text), paediatric)
    if specific and not text.strip():
        return ""
    if paediatric:
        text, laddered = segment_for_age(text, age)
        if laddered and not text:
            return ""
    if is_titrated(text):
        return ""
    # A rate ("5 - 10 mcg/min" GTN infusion) and a single dose (a 0.3 - 0.6 mg
    # sublingual tablet) are different regimens, not a low and a high dose.
    if bool(_RATE.search(model_dose or "")) != bool(_RATE.search(text)):
        return ""
    src = [q for q in parse(text) if not q.is_max]
    stated = [q for q in parse(model_dose) if not q.is_max]
    for want in stated:
        w = want.absolute(weight_kg)
        if w is None:
            continue
        lows = [h.low for h in (q.absolute(weight_kg) for q in src) if h is not None and h.kind == w.kind]
        if not lows:
            continue
        floor = min(lows)
        if floor > 0 and w.high < floor * (1 - margin):
            return (f"{want.text} is below the {_amount(floor, floor, w.kind)} this source gives"
                    + (f" for {weight_kg:g} kg" if weight_kg and any(q.per_kg for q in src) else ""))
    return ""


_RATE_AFTER = re.compile(r"\s*(?:/|per)\s*(?:min|minute|h|hr|hour)s?\b", re.IGNORECASE)
_RATE_BEFORE = re.compile(r"\binfusion(?:\s+of|\s+at)?\W*$|\binfusion\b[^.;]{0,30}\bmax(?:imum)?(?:\s+of)?\W*$",
                          re.IGNORECASE)


def _placed(text: str) -> list[tuple[Quantity, bool, bool]]:
    """(quantity, is a rate, is a per-day total) for every quantity."""
    out, used = [], []
    for q in parse(text):
        # The same figure can be printed twice ("5000 units ... 5000 units/h"):
        # each quantity takes the first place no other has taken.
        at = text.find(q.text)
        while at >= 0 and any(at < e and at + len(q.text) > s for s, e in used):
            at = text.find(q.text, at + 1)
        if at >= 0:
            used.append((at, at + len(q.text)))
        after = text[at + len(q.text): at + len(q.text) + 16] if at >= 0 else ""
        before = text[max(0, at - 60):at] if at >= 0 else ""
        out.append((q, bool(_RATE_AFTER.match(after) or _RATE_BEFORE.search(before)),
                    bool(_PER_DAY_AFTER.match(after))))
    return out


def outside(stated: str, source_text: str, weight_kg: float | None, paediatric: bool,
            age: float | None = None, margin: float = 0.10) -> str:
    """The first stated amount or infusion rate that this source covers and does
    NOT support, or "". Amounts are compared with amounts and rates with rates,
    after the source's own maximum.

    2026-12-22: heparin "5000 units, then 15-25 units/kg/hr" was VERIFIED from
    FUKKM while the ACS guideline gives 60 U/kg (maximum 4000 U), then 12 U/kg/h
    (maximum 1000 U/h). Reading only the amount, and only FUKKM, missed both."""
    text, specific = segment_for_cohort(mend_decimals(source_text), paediatric)
    if specific and not text.strip():
        return ""
    if paediatric:
        text, laddered = segment_for_age(text, age)
        if laddered and not text:
            return ""
    source = [(q.absolute(weight_kg), rate) for q, rate, daily in _placed(text) if not daily]
    source = [(q, rate) for q, rate in source if q is not None]
    for want, rate, daily in _placed(mend_decimals(stated)):
        w = want.absolute(weight_kg)
        if w is None or daily or want.is_max:
            continue
        same = [q for q, r in source if q.kind == w.kind and r == rate]
        ceiling = min((q.high for q in same if q.is_max), default=None)
        ranges = [(q.low, q.high) if ceiling is None else (min(q.low, ceiling), min(q.high, ceiling))
                  for q in same if not q.is_max]
        if not ranges:
            continue
        # Overlap is agreement: FUKKM's 15-25 units/kg/h for a venous thrombosis
        # and a guideline's "starting at 20" are one regimen. Past a printed
        # maximum is not, whatever the lower end does.
        overlap = any(w.low <= hi * (1 + margin) and lo * (1 - margin) <= w.high for lo, hi in ranges)
        if not overlap or (ceiling is not None and w.high > ceiling * (1 + margin)):
            gives = " or ".join(dict.fromkeys(_amount(lo, hi, w.kind) for lo, hi in ranges))
            per = " per hour or minute as written" if rate else ""
            return (f"{want.text}" + (f" ({_amount(w.low, w.high, w.kind)} for {weight_kg:g} kg)"
                                      if want.per_kg and weight_kg else "")
                    + f" against {gives}{per}")
    return ""


def over_stated_maximum(stated: str, source_text: str, weight_kg: float | None) -> str:
    """The stated maximum in `source_text` that the TOP of the stated range
    passes, or "". `check` alarms only when the whole range is above it:
    rosuvastatin 20-40 mg passed beside FUKKM's "Patient of Asian origin ... the
    maximum dose should be 20 mg daily" (2026-12-22)."""
    text = mend_decimals(source_text)
    tops = [(m, _canon(_num(m.group(1)), m.group(2)), _kind(m.group(2))) for m in _MAX.finditer(text)
            if not _RATE_AFTER.match(text[m.end():])]
    for want, rate, _ in _placed(mend_decimals(stated)):
        w = want.absolute(weight_kg)
        if w is None or rate or want.is_max:
            continue
        for m, ceiling, kind in tops:
            if kind == w.kind and w.high > ceiling * 1.02:
                # The clause it is printed in: a formulary line runs on for
                # hundreds of characters before its ceiling.
                begin = max(text.rfind(sep, 0, m.start()) for sep in (". ", "; ", ": ")) + 1
                if begin < m.start() - 260:
                    begin = text.find(" ", m.start() - 260)
                end = text.find(". ", m.end())
                return text[begin:min(end if end > 0 else len(text), m.end() + 60)].strip()
    return ""


# ------------------------------------------------- population of a dose text
# A dose sentence written for a sub-population is not this patient's dose
# unless the intake puts the patient in it. The ACS CPG p143 sentence "a
# reduced dose of enoxaparin of 0.75 - 1.0mg/kg twice daily should be used in
# patients aged >=75 years" was applied to a 58-year-old on 2026-12-04.
_AGE_FLOOR = re.compile(
    r"(?:aged?|patients?|those|adults?|individuals?)\s*(?:of\s*)?(?:≥|>=|>|over|above|more than|older than)\s*"
    r"(\d{2,3})\s*(?:years?|yrs?|y)?\b"
    r"|(?:≥|>=)\s*(\d{2,3})\s*(?:years?|yrs?)\b"
    r"|(\d{2,3})\s*(?:years?|yrs?)\s*(?:old\s*)?(?:and|or)\s*(?:above|over|older)\b",
    re.IGNORECASE)
_ELDERLY = re.compile(r"\b(?:elderly|older (?:adults|patients|people))\b", re.IGNORECASE)
_RENAL = re.compile(
    r"renal (?:impairment|insufficiency|failure|dysfunction)|kidney (?:impairment|disease|failure)|"
    r"\bcr\s*cl\b|creatinine clearance|\begfr\b|dialysis|\bckd\b", re.IGNORECASE)
_HEPATIC = re.compile(r"hepatic (?:impairment|insufficiency|failure)|liver (?:impairment|failure|disease)|cirrho",
                      re.IGNORECASE)
_PREGNANT = re.compile(r"(?<!non-)(?<!non )\bpregnan(?:t|cy)\b|\bantenatal\b|\bpostnatal\b|\bpostpartum\b",
                       re.IGNORECASE)


def population_mismatch(text: str, age: float | None, patient_text: str = "",
                        pregnant: bool = False) -> str:
    """Why a dose text is written for a population this patient is not in,
    or "". Renal, hepatic and pregnancy qualifiers count as a mismatch unless
    the intake mentions them: an unrecorded condition is not assumed."""
    t = text or ""
    if age is not None:
        for m in _AGE_FLOOR.finditer(t):
            floor = float(next(g for g in m.groups() if g))
            if age < floor:
                return f"written for patients aged {floor:g} years and over"
        if _ELDERLY.search(t) and age < 65:
            return "written for elderly patients"
    p = patient_text or ""
    if _RENAL.search(t) and not _RENAL.search(p) and not re.search(r"\baki\b|renal|kidney", p, re.I):
        return "written for renal impairment, which the intake does not record"
    if _HEPATIC.search(t) and not _HEPATIC.search(p):
        return "written for hepatic impairment, which the intake does not record"
    if _PREGNANT.search(t) and not pregnant:
        return "written for pregnancy, and the patient is not recorded as pregnant"
    return ""


# ------------------------------------------- FUKKM dose line per indication
# 321 of 1,686 FUKKM entries number their indications and their dose lines
# alike: enoxaparin 566 lists "i. Prophylaxis ... ii. Treatment of VTE ...
# iii. Acute coronary syndrome" and doses "i. ... 40mg once daily ii. 1.5mg/kg
# once daily or 1mg/kg twice daily iii. 1 mg/kg every 12 hours". Read as one
# pool, 40 mg once daily (the prophylaxis line) "matched" an ACS.
_ROMAN = r"(?:viii|vii|vi|iv|v|iii|ii|i|ix|x)"
_MARKER = re.compile(rf"(?:(?<=\s)|(?<=^)|(?<=\())\(?({_ROMAN})[.)](?![a-z]\.)(?=\s|[A-Z&,]|$)")
_GROUP_JOIN = re.compile(r"^\s*(?:&|and|,)\s*$", re.IGNORECASE)
_TAIL = re.compile(r"KATEGORI PRESKRIBER", re.IGNORECASE)
_AS_REF = re.compile(rf"^\s*(?:as|see)\s+\(?({_ROMAN})[.)]", re.IGNORECASE)


def _numbered(text: str) -> list[tuple[frozenset[str], str]] | None:
    """[(labels, text)] for a numbered list; labels joined by '&' share one
    text ("i) & ii) ADULT: ..."). None when the numbering restarts or skips,
    which means the list cannot be aligned safely."""
    t = text or ""
    found = [m for m in _MARKER.finditer(t)
             if not re.search(r"\b(?:as|see)\s*\(?$", t[max(0, m.start() - 5):m.start()], re.IGNORECASE)]
    if len(found) < 2:
        return None
    out: list[tuple[frozenset[str], str]] = []
    group: list[str] = []
    for i, m in enumerate(found):
        group.append(m.group(1).lower())
        end = found[i + 1].start() if i + 1 < len(found) else len(t)
        body = t[m.end():end]
        if i + 1 < len(found) and _GROUP_JOIN.match(body):
            continue
        tail = _TAIL.search(body)
        out.append((frozenset(group), (body[:tail.start()] if tail else body).strip()))
        group = []
    order = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"]
    labels = [lab for g, _ in out for lab in sorted(g, key=order.index)]
    if len(labels) != len(set(labels)) or labels != order[:len(labels)]:
        return None
    return out


def segment_for_indication(indication: str, dosage: str, matches) -> tuple[str, str]:
    """(dose text, label) for the numbered indication `matches(text)` accepts,
    or ("", "") when the entry is not numbered alike or nothing matches. An
    "As i), for unstable angina" line borrows line i's dose."""
    ind, dos = _numbered(indication), _numbered(dosage)
    if not ind or not dos:
        return "", ""
    hit = {lab for labels, body in ind if matches(body) for lab in labels}
    if not hit:
        return "", ""
    by_label = {lab: body for labels, body in dos for lab in labels}
    parts, used = [], []
    for labels, body in dos:
        if not labels & hit:
            continue
        ref = _AS_REF.match(body)
        if ref and ref.group(1).lower() in by_label:
            body = by_label[ref.group(1).lower()] + " " + body
        parts.append(body)
        used += sorted(labels & hit, key=["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"].index)
    if not parts:
        return "", ""
    return " ".join(parts).strip(), " & ".join(dict.fromkeys(used))


def _unit_word(kind: str) -> str:
    return {"mass": "mg", "volume": "ml", "units": "units"}.get(kind, "")


# The frequency ceiling as the source words it, for display.
_CAP_TEXT = re.compile(
    r"(?:not more than|no more than|maximum(?: of)?|max\.?|up to|not exceeding)\s*\d+\s*(?:(?:-|–|to)\s*\d+\s*)?"
    r"(?:times|doses)(?:\s*(?:a|per|in|/)\s*(?:day|24\s*h(?:ours?|rs?)?))?", re.I)
_PER_DOSE_AFTER = re.compile(r"\s*/\s*dose\b|\s*per\s*dose\b", re.I)
_PER_MINUTE_AFTER = re.compile(r"\s*(?:/|per)\s*min(?:ute)?s?\b", re.I)
_PER_HOUR_AFTER = re.compile(r"\s*(?:/|per)\s*(?:h|hr|hour)s?\b", re.I)
_PER_DAY_AFTER = re.compile(r"\s*/\s*day\b|\s*per\s*day\b|\s*daily\b|\s*/\s*24\s*h|\s*in\s*24\s*h|\s*a\s*day\b", re.I)


def _amount(low: float, high: float, kind: str) -> str:
    """"200 mg", "100 - 200 mg", "150 mcg" - one unit for both ends."""
    scale, unit = (1000.0, "mcg") if kind == "mass" and high < 1 else (1.0, _unit_word(kind))
    a, b = round(low * scale, 2), round(high * scale, 2)
    return f"{b:g} {unit}" if abs(a - b) < 1e-9 else f"{a:g} - {b:g} {unit}"


def for_patient(source_text: str, weight_kg: float | None, paediatric: bool, age: float | None = None,
                kind: str | None = None) -> str:
    """The source's per-kg dose worked out for this weight, with the source's
    own frequency ceiling: "200 mg per dose (10 mg/kg x 20 kg), not more than
    3 - 4 times in 24 hours". Arithmetic on the quoted text only - "" when the
    source gives no per-kg dose for this cohort, or no weight was recorded.
    2026-11-16: the report flagged 240 - 480 mg paracetamol as above the dengue
    CPG's 10 mg/kg/dose but never said what the right amount was."""
    if not weight_kg or not source_text:
        return ""
    text, specific = segment_for_cohort(mend_decimals(source_text), paediatric)
    if specific and not text.strip():
        return ""
    if paediatric:
        text, laddered = segment_for_age(text, age)
        if laddered and not text:
            return ""
    per = [q for q in parse(text) if q.per_kg and not q.is_max and (kind is None or q.kind == kind)]
    if not per:
        return ""
    q = per[0]
    at = text.find(q.text)
    # A maximum printed right after the per-kg dose applies to it: 60 U/kg at
    # 78 kg is 4680 units, but "(maximum of 4000 U)" makes it 4000.
    low, high, capped = q.low * weight_kg, q.high * weight_kg, ""
    top = next((m for m in parse(text) if m.is_max and m.kind == q.kind
                and 0 <= text.find(m.text, at + len(q.text)) - at - len(q.text) <= 40), None) if at >= 0 else None
    if top is not None and high > top.high:
        low, high, capped = min(low, top.high), top.high, f", maximum {top.text}"
    amount = _amount(low, high, q.kind)
    after = text[at + len(q.text): at + len(q.text) + 16] if at >= 0 else ""
    basis = (" per dose" if _PER_DOSE_AFTER.match(after) else " per day" if _PER_DAY_AFTER.match(after)
             else " per minute" if _PER_MINUTE_AFTER.match(after)
             else " per hour" if _PER_HOUR_AFTER.match(after) else "")
    out = f"{amount}{basis} ({q.text} x {weight_kg:g} kg{capped})"
    ceiling = _CAP_TEXT.search(text)
    if ceiling:
        out += f", {ceiling.group(0).strip()}"
    return out


@dataclass(frozen=True)
class Verdict:
    status: str
    detail: str
    matched_source: str = ""


def check(
    model_dose: str,
    sources: list[tuple[str, str]],
    weight_kg: float | None = None,
    paediatric: bool = False,
    age: float | None = None,
) -> Verdict:
    """Compare a stated dose against every authoritative source text.

    `sources` are (label, text) pairs - a FUKKM dosage field, a CPG sentence.
    A dose is VERIFIED if ANY source contains it: FUKKM carries general dosing
    while the CPG carries indication-specific loading doses, and the correct
    answer may appear in only one of them.
    """
    stated = [q for q in parse(model_dose) if not q.is_max]
    if not stated:
        return Verdict(NOT_COMPARABLE, "No numeric dose stated.")
    if not sources:
        return Verdict(NOT_COMPARABLE, "No authoritative dose text available to compare against.")

    exceeded: list[str] = []
    comparable = False
    cohort_blocked: list[str] = []

    for label, raw in sources:
        text, cohort_specific = segment_for_cohort(mend_decimals(raw), paediatric)
        if cohort_specific and not text.strip():
            cohort_blocked.append(label)
            continue
        if paediatric:
            text, laddered = segment_for_age(text, age)
            if laddered and not text:
                cohort_blocked.append(f"{label} (no age band for {age:g} years)")
                continue
        src = parse(text)
        if not src:
            continue
        for want in stated:
            w = want.absolute(weight_kg)
            if w is None:
                continue
            for have in src:
                h = have.absolute(weight_kg)
                if h is None or h.kind != w.kind:
                    continue
                comparable = True
                if h.is_max:
                    if w.low > h.high:
                        exceeded.append(f"{want.text} exceeds the stated maximum {have.text} ({label})")
                    continue
                # A per-kg source range is the authority for a child; an adult
                # absolute range must never validate a paediatric prescription.
                if paediatric and not have.per_kg and any(q.per_kg for q in src):
                    continue
                if h.contains(w.low) and h.contains(w.high):
                    return Verdict(VERIFIED, f"{want.text} matches {have.text}", label)

    if exceeded:
        # The only verdict that should alarm: an explicit ceiling was breached.
        return Verdict(EXCEEDS_MAXIMUM, "; ".join(exceeded))
    if cohort_blocked and not comparable:
        return Verdict(
            NOT_COMPARABLE,
            "The source states a dose for a different age group only "
            f"({', '.join(cohort_blocked)}); it cannot verify this patient's dose.",
        )
    if not comparable:
        return Verdict(NOT_COMPARABLE, "Source dose text is not numerically comparable.")
    if all(is_titrated(t) for _, t in sources):
        return Verdict(NOT_COMPARABLE, "Source specifies an individualised or titrated dose.")
    quoted = "; ".join(f"{lab}: {txt[:110]}" for lab, txt in sources[:2])
    return Verdict(
        DIFFERS_FROM_SOURCE,
        f"Stated {', '.join(q.text for q in stated)} is not within the dose quoted by "
        f"the sources — {quoted}. The formulary states general dosing; an "
        "indication-specific loading dose may legitimately differ. Verify in the CPG.",
    )
