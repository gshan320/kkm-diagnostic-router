"""MTS 2022 COMPLAINTS LIST, as triage discriminators.

Why this exists
---------------
MTS 2022 p7 says the final level "takes into consideration all of the selected
parameters ie. Primary Triage, Vital Signs, Complaints List and Initial Tests".
mts_table.py implements three of those four cell by cell. The fourth - the
complaints lists, adult pp8-11 and paediatric pp15-18, 41 presentations x 4-5
levels - reached the model as retrieved text and the floor never read it.

Measured 2026-11-15: a 6-year-old on day 5 of dengue, afebrile, abdominal
pain, persistent vomiting, cold peripheries, CRT > 2 s, HR 148, reduced urine
output. Page 16's "DENGUE, SUSPECTED" row prints "Shock" in its LEVEL 1
column. The report said Level 2 - while naming the diagnosis "Dengue Shock
Syndrome".

What this module does
---------------------
1. Loads every complaints-list cell from the index (ingest.py extracted them
   by x-coordinate, one chunk per cell, 231 cells - see the memory note on
   MTS table coordinates). Nothing is transcribed by hand here, so the cells
   cannot drift from the PDF.
2. Selects the rows that fit the presentation: the complaint as recorded
   (negations removed) and, after the model has answered, the working
   diagnosis. Row names are matched through ROW_PATTERNS - vocabulary, not
   clinical rules.
3. Reads each printed bullet as a discriminator:
     - a bullet with a structured meaning (Shock, Respiratory Distress,
       Lethargy, Pain Score > 7, SpO2 < 95%, SBP < HR, Elderly > 65,
       Immunocompromised ...) is tested against the vitals and the Primary
       Triage observations;
     - any other bullet must be found, every content word of it, in one clause
       of the intake ("Abdominal pain", "Persistent vomiting");
     - a bullet printed in two or more levels of the same row ("Fever onset
       3 - 6 days" at L1 and L2) is the row's CONTEXT, not a discriminator;
     - reassurance bullets ("No Warning Signs", "Mild symptoms",
       "Tolerating orally") and numeric bullets with no structured reading are
       never matched - they cannot escalate.
4. Returns mts_table.Finding objects, so the floor, the reason line and the
   audit read them exactly like every other cell.

It can only RAISE a level: the floor takes the most acute finding, and a row
that does not apply contributes nothing.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field

from . import config, mts_table

log = logging.getLogger(__name__)

CAPTIONS = ("COMPLAINTS LIST (ADULT)", "COMPLAINTS LIST (PAEDIATRICS)")
ADULT, PAEDIATRIC = "ADULT", "PAEDIATRIC"

# Row name (normalised: upper case, single spaces, "ANAPHYLAX IS" repaired)
# -> what in a complaint or a diagnosis names that presentation.
ROW_PATTERNS: dict[str, str] = {
    "ABDOMINAL PAIN": r"abdom\w* pain|abdo pain|stomach ?ache|epigastri\w* pain|tummy pain|abdominal tender\w*|"
                      r"\bappendicitis\b|\bintussusception\b",
    "ALLERGY / ANAPHYLAXIS": r"allerg\w*|anaphyla\w*|urticari\w*|angio-?oedema|angioedema|\bhives\b|"
                             r"\b(?:bee|wasp|hornet) sting",
    "ALTERED MENTAL STATE": r"altered (?:mental|conscious)\w*|confus\w*|reduced consciousness|unresponsive|"
                            r"disorient\w*|delirium|obtunded|encephalopath\w*",
    "BURNS SCALDS": r"\bburns?\b|\bscald\w*",
    "CHEST / ABDO TRAUMA": r"(?:chest|abdom\w*|abdo|torso|rib|thorac\w*)\s+(?:trauma|injur\w*|stab\w*|wound)|"
                           r"stab wound|penetrating (?:chest|abdom\w*)|blunt (?:chest|abdom\w*)",
    "CHEST PAIN": r"chest pain|chest tight\w*|retrosternal|chest discomfort|\bangina\b|"
                  r"acute coronary|myocardial infarct\w*|\bstemi\b|\bnstemi\b",
    "CRYING INFANT": r"\bcrying\b|inconsolabl\w*|excessive cry\w*",
    "DEHYDRATION": r"dehydrat\w*|poor oral intake|reduced oral intake|not drinking",
    "DENGUE, SUSPECTED": r"\bdengue\b",
    "DIARRHOEA VOMITING": r"diarrh\w*|vomit\w*|gastroenteritis|loose stools?",
    "DIZZINESS / GIDDINESS / VERTIGO": r"dizz\w*|giddi\w*|\bgiddy\b|vertigo|light-?headed\w*",
    "EAR / ENT": r"\bear\b|otalgia|otitis|epistaxis|nose ?bleed\w*|sore throat|tonsil\w*|\bent\b",
    "ENVIRONMENTAL": r"heat ?stroke|heat exhaustion|heat[- ]related|drown\w*|electric\w* (?:shock|injur\w*)|"
                     r"lightning|hazmat|chemical fumes",
    "EYE / VISION": r"\beyes?\b|vision|visual loss|red eye|ocular",
    "FALL": r"\bfall\b|\bfell\b|\bfallen\b",
    "FEVER": r"\bfever\w*|febrile|pyrexi\w*",
    "FOLLOWUP / RETURN VISIT": r"follow-?up|return visit|re-?attend\w*|came back|second visit",
    "GAIT ABNORMAL / NOT MOVING LIMBS": r"\blimp\w*|not moving (?:the |her |his )?(?:limb|arm|leg)s?|"
                                        r"refus\w* to (?:walk|bear weight)|abnormal gait",
    "GENITOURINARY": r"ha?ematuria|urinary retention|dysuria|scrot\w*|testic\w*|penile|renal colic",
    "GYNAECOLOGY": r"vaginal bleed\w*|\bpv bleed\w*|menorrhagia|pelvic pain|gyna?ecolog\w*",
    "HEADACHE": r"headache\w*|cephalgia|migraine",
    "LETHARGY": r"letharg\w*|weakness|listless|floppy|lack of energy",
    "LETHARGY WEAKNESS": r"letharg\w*|weakness|listless|floppy|lack of energy",
    "LIMB / JOINT PAIN / SWELLING": r"(?:limb|leg|arm|joint|knee|ankle|calf|foot|hand|hip)s? (?:pain|swell\w*)|"
                                    r"swollen (?:leg|limb|joint|knee|ankle|calf)",
    "LIMB PAIN / SWELLING": r"(?:limb|leg|arm|joint|knee|ankle|calf|foot|hand|hip)s? (?:pain|swell\w*)|"
                            r"swollen (?:leg|limb|joint|knee|ankle|calf)",
    "LOW BACK PAIN": r"back ?pain|backache|lumbar pain",
    "PALPITATIONS": r"palpitat\w*|racing heart|heart racing",
    "PREGNANCY RELATED (EARLY < 20 WEEKS)": r"\bpregnan\w*",
    "PREGNANCY RELATED (LATE > 20 WEEKS TO 6 WEEKS POST PARTUM)": r"\bpregnan\w*|post-?partum|postnatal|"
                                                                 r"\bin labou?r\b|antenatal",
    "PSYCHIATRIC": r"psychiat\w*|psychos\w*|psychotic|suicid\w*|self-?harm|hallucinat\w*|agitat\w*|aggressi\w*",
    "REFERRALS": r"\breferr(?:al|ed)\b|transferred from",
    "RESPIRATORY": r"\bcough\w*|wheez\w*|stridor|respiratory|asthma\w*|bronchiolitis|pneumonia|croup",
    "SCROTAL PAIN / PENILE TRAUMA": r"scrot\w*|testic\w*|penile",
    "SEIZURES": r"seizure\w*|convuls\w*|\bfitting\b|\bfits?\b|epilep\w*",
    "SOB": r"short(?:ness)? of breath|breathless\w*|dyspn\w*|\bsob\b|difficulty (?:in )?breathing",
    "SYNCOPE": r"syncop\w*|\bfaint\w*|collapse\w*|black-?out|passed out",
    "TRAUMA, HEAD NECK": r"head (?:injur\w*|trauma)|hit (?:his|her|the) head|neck (?:injur\w*|trauma)|"
                         r"scalp (?:wound|lacerat\w*)",
    "TRAUMA, LIMB": r"(?:limb|arm|leg|wrist|ankle|hand|finger|foot|forearm|femur)s? (?:injur\w*|trauma|fractur\w*|"
                    r"deform\w*)|\bfractur\w*|dislocat\w*",
    "WOUNDS / SKIN": r"\bwounds?\b|lacerat\w*|\babscess\w*|cellulitis|skin (?:lesion|infection)|\brash\w*",
}
_PREGNANCY_EARLY = "PREGNANCY RELATED (EARLY < 20 WEEKS)"
_PREGNANCY_LATE = "PREGNANCY RELATED (LATE > 20 WEEKS TO 6 WEEKS POST PARTUM)"


@dataclass(frozen=True)
class Cell:
    cohort: str
    row: str
    level: int
    page: int
    bullets: tuple[str, ...]


@dataclass
class Ctx:
    """What a bullet may be tested against. Built by rag_engine; plain values
    only, so this module stays importable without the schema."""
    age: float
    vitals: object
    obs: mts_table.Observations = mts_table.NO_OBSERVATIONS
    text: str = ""          # intake, negations removed, other people's history removed
    pregnant: bool = False
    gestation_weeks: float | None = None
    onset_days: float | None = None
    onset_hours: float | None = None
    comorbid_text: str = ""

    @property
    def paediatric(self) -> bool:
        return self.age < config.PAEDIATRIC_AGE_YEARS


# ------------------------------------------------------------------ the cells
_cells: tuple[Cell, ...] | None = None
_lock = threading.Lock()


def _row_name(raw: str) -> str:
    name = re.sub(r"\s+", " ", (raw or "").upper()).strip()
    return name.replace("ANAPHYLAX IS", "ANAPHYLAXIS")


def parse_bullets(document: str) -> tuple[str, ...]:
    """The bullets of one cell chunk ("- Shock", wrapped lines re-joined)."""
    body = document.split("criteria:", 1)[-1]
    out: list[str] = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("- "):
            out.append(line[2:].strip())
        elif line == "-":
            continue
        elif out:
            out[-1] = f"{out[-1]} {line}".strip()
    return tuple(b for b in (re.sub(r"\s+", " ", x).strip(" -") for x in out) if b)


def load(rows: list[tuple[str, dict]] | None = None) -> tuple[Cell, ...]:
    """Every complaints-list cell. `rows` ((document, metadata) pairs) lets a
    test supply cells without the index."""
    global _cells
    if rows is not None:
        _cells = tuple(_cell(d, m) for d, m in rows)
        return _cells
    if _cells is None:
        with _lock:
            if _cells is None:
                try:
                    from .ingest import get_collection  # noqa: PLC0415 - heavy, only when needed
                    got = get_collection().get(where={"table_caption": {"$in": list(CAPTIONS)}},
                                               include=["documents", "metadatas"])
                    _cells = tuple(_cell(d, m or {}) for d, m in zip(got["documents"], got["metadatas"]))
                    log.info("MTS complaints list: %d cells loaded.", len(_cells))
                except Exception as exc:  # noqa: BLE001 - the floor must work without it
                    log.warning("MTS complaints list unavailable (%s).", exc)
                    _cells = ()
    return _cells


def _cell(document: str, meta: dict) -> Cell:
    return Cell(cohort=str(meta.get("cohort", "")).upper(), row=_row_name(meta.get("row_label", "")),
                level=int(meta.get("mts_level", 5)), page=int(meta.get("page_number", 0) or 0),
                bullets=parse_bullets(document or ""))


# ------------------------------------------------------------- row selection
def rows_for(cohort: str, presentation: str, ctx: Ctx | None = None) -> list[str]:
    """The complaints-list rows this presentation names."""
    text = presentation or ""
    out = []
    for row, rx in ROW_PATTERNS.items():
        if re.search(rx, text, re.I):
            out.append(row)
    if ctx is not None and ctx.pregnant and _PREGNANCY_EARLY not in out:
        out += [_PREGNANCY_EARLY, _PREGNANCY_LATE]
    if ctx is not None and ctx.gestation_weeks is not None:
        # The gestation decides between the two pregnancy rows when it is known.
        drop = _PREGNANCY_LATE if ctx.gestation_weeks < 20 else _PREGNANCY_EARLY
        out = [r for r in out if r != drop]
    return list(dict.fromkeys(out))


# ------------------------------------------------------- patient-state tests
HYPOPERFUSION_RE = re.compile(
    r"cold (?:and )?(?:clammy|peripher\w*|extremit\w*|limbs?|hands? and feet)|clammy|mottl\w*|"
    r"weak (?:peripheral )?pulses?|thready|pulseless|"
    r"(?:crt|capillary refill(?: time)?)\s*(?:of\s*|is\s*|was\s*)?(?:over|>|more than|prolonged|delayed|[3-9]\s*s)|"
    r"prolonged (?:crt|capillary refill)|reduced urine output|poor urine output|low urine output|"
    r"not passing (?:much )?urine|oliguri\w*|anuri\w*", re.I)
SHOCK_WORDS_RE = re.compile(r"\bin shock\b|\bshocked\b|\bdecompensated shock\b|\bcompensated shock\b", re.I)
_POOR_PERFUSION = {mts_table.PERFUSION_CRT_OVER_2, mts_table.PERFUSION_WEAK_PULSES,
                   mts_table.PERFUSION_COLD_OR_CYANOSED, mts_table.PERFUSION_ABSENT_RADIAL}


def hypotension_threshold(age_years: float) -> float:
    """Systolic BP below which a patient of this age is hypotensive (APLS)."""
    if age_years < 1 / 12:
        return 60.0
    if age_years < 1:
        return 70.0
    if age_years <= 10:
        return 70.0 + 2.0 * age_years
    return 90.0


def _tachycardic(age: float, hr: float | None) -> bool:
    if hr is None:
        return False
    if age >= config.PAEDIATRIC_AGE_YEARS:
        return hr > 100
    band = mts_table._paed_band("HR", age)
    upper = max(hi for lo, hi in mts_table._PAED_RANGES["HR"][band][4] if hi is not None)
    return hr > upper


def shock_evidence(age: float, vitals, obs: mts_table.Observations, text: str) -> str:
    """Why this patient is in shock, in words - or "" when nothing shows it.

    Shock is a state of poor perfusion, not a blood pressure: a child holds
    the pressure until late (MTS p13 puts CRT > 2 s at Level 2 on its own).
    Read as: hypotension for age with a perfusion or rate sign; or poor
    perfusion with tachycardia for age, a narrow pulse pressure, hypotension
    or reduced urine output; or the intake saying so."""
    v = vitals
    sbp, dbp, hr = getattr(v, "systolic_bp", None), getattr(v, "diastolic_bp", None), getattr(v, "heart_rate", None)
    signs = []
    if obs.perfusion in _POOR_PERFUSION:
        signs.append(obs.perfusion.replace("_", " "))
    m = HYPOPERFUSION_RE.search(text or "")
    if m:
        signs.append(m.group(0))
    hypotensive = sbp is not None and sbp < hypotension_threshold(age)
    tachy = _tachycardic(age, hr)
    narrow = sbp is not None and dbp is not None and (sbp - dbp) <= 20
    oliguria = bool(re.search(r"urine output|oliguri|anuri|not passing", " ".join(signs), re.I))
    bits = []
    if hypotensive:
        bits.append(f"SBP {sbp:g} below {hypotension_threshold(age):g} for age")
    if tachy:
        bits.append(f"HR {hr:g} tachycardic for age")
    if narrow:
        bits.append(f"pulse pressure {sbp - dbp:g}")
    if hypotensive and (signs or tachy):
        return "; ".join(bits + signs)
    if signs and (tachy or narrow or hypotensive or oliguria or len(signs) >= 2):
        return "; ".join(signs + bits)
    w = SHOCK_WORDS_RE.search(text or "")
    if w:
        return f"\"{w.group(0)}\" recorded"
    return ""


def _resp_distress(ctx: Ctx) -> str:
    o, v = ctx.obs, ctx.vitals
    if o.breathing in (mts_table.BREATHING_NEEDS_OXYGEN, mts_table.BREATHING_SHORT_PHRASES,
                       mts_table.BREATHING_ABNORMAL_SOUNDS, mts_table.BREATHING_EXCESSIVE_WORK,
                       mts_table.BREATHING_ONE_WORD, mts_table.BREATHING_ASSISTED):
        return o.breathing.replace("_", " ")
    signs = o.paediatric_signs & {mts_table.PAED_STRIDOR_GRUNTING, mts_table.PAED_SNIFFING_TRIPOD,
                                  mts_table.PAED_HEAD_BOBBING, mts_table.PAED_RETRACTIONS, mts_table.PAED_FLARING}
    if signs:
        return ", ".join(sorted(s.replace("_", " ") for s in signs))
    spo2 = getattr(v, "spo2", None)
    if spo2 is not None and spo2 < 92:
        return f"SpO2 {spo2:g}%"
    rr = getattr(v, "respiratory_rate", None)
    if rr is not None and ctx.paediatric:
        band = mts_table._paed_band("RR", ctx.age)
        if any(mts_table._paed_match(rr, lo, hi) for lvl in (1, 2)
               for lo, hi in mts_table._PAED_RANGES["RR"][band][lvl] if lo is not None):
            return f"RR {rr:g} for age"
    m = re.search(r"respiratory distress|laboured breathing|labored breathing|recession|retraction\w*|grunting|"
                  r"nasal flaring|increased work of breathing", ctx.text, re.I)
    return m.group(0) if m else ""


# A GCS read as "lethargy" or "altered mental state" in a complaints-list
# cell. The signed-off reading of page 4 (mts_table, 2026-09-09) puts GCS 14
# at Level 3; a complaints-list cell must not read the same 14 as Level 1. At
# 13 and below the vital-sign table itself is at Level 2, so the two agree.
_GCS_ALTERED_MAX = 13


def _lethargy(ctx: Ctx) -> str:
    o, gcs = ctx.obs, getattr(ctx.vitals, "gcs", None)
    if o.appearance in (mts_table.APPEARANCE_SEPTIC_ILL, mts_table.APPEARANCE_NOT_RESPONDING):
        return o.appearance.replace("_", " ")
    if gcs is not None and gcs <= _GCS_ALTERED_MAX:
        return f"GCS {gcs}"
    m = re.search(r"letharg\w*|drows\w*|listless|floppy|hard to rouse|difficult to rouse|toxic", ctx.text, re.I)
    return m.group(0) if m else ""


def _altered(ctx: Ctx) -> str:
    gcs = getattr(ctx.vitals, "gcs", None)
    if gcs is not None and gcs <= _GCS_ALTERED_MAX:
        return f"GCS {gcs}"
    if ctx.obs.appearance == mts_table.APPEARANCE_NOT_RESPONDING:
        return "not responding to call"
    m = re.search(r"confus\w*|altered (?:mental|conscious)\w*|disorient\w*|unresponsive|obtunded", ctx.text, re.I)
    return m.group(0) if m else ""


def _febrile(ctx: Ctx) -> str:
    t = getattr(ctx.vitals, "temperature", None)
    if t is not None:
        # A measured temperature outranks a reported one: "now afebrile" after
        # five days of fever is not febrile.
        return f"temperature {t:g} C" if t >= 38.0 else ""
    if ctx.obs.fever_history == mts_table.FEVER_REPORTED:
        return "fever reported"
    m = re.search(r"\bfever\w*|febrile|pyrexi\w*", ctx.text, re.I)
    return m.group(0) if m else ""


# A named chronic condition. Deliberately NOT "known <anything>": "No known
# allergies" read as an underlying chronic disease on 2026-11-16.
_CHRONIC_DISEASE = re.compile(
    r"known case of \w+(?: \w+)?|underlying (?:medical |chronic )?(?:illness|disease|condition)\w*|"
    r"chronic (?:kidney|liver|heart|lung|renal) \w+|\bckd\b|\bcld\b|\bccf\b|heart failure|congenital heart|"
    r"thalass\w*|diabet\w*|asthma\w*|epilep\w*|leuka?emi\w*|lymphoma|nephrotic|cerebral palsy|sickle|"
    r"haemophili\w*|hemophili\w*|\bhiv\b|on dialysis|transplant\w*|malignan\w*|cancer", re.I)


def _num(pattern: str, bullet: str) -> float | None:
    m = re.search(pattern, bullet, re.I)
    return float(m.group(1)) if m else None


def _pain_between(ctx: Ctx, lo: float, hi: float) -> str:
    p = getattr(ctx.vitals, "pain_score", None)
    return f"pain score {p}/10" if p is not None and lo <= p <= hi else ""


def _structured(bullet: str, ctx: Ctx) -> tuple[bool, str]:
    """(understood, evidence). understood=False means "no structured reading
    - try the words"; understood=True with "" evidence means "read, not met"."""
    b = bullet.lower()
    v = ctx.vitals
    sbp, dbp, hr = getattr(v, "systolic_bp", None), getattr(v, "diastolic_bp", None), getattr(v, "heart_rate", None)
    if re.fullmatch(r"shock", b.strip()) or "signs of shock" in b:
        ev = shock_evidence(ctx.age, v, ctx.obs, ctx.text)
        if ev and "altered mental" in b:
            alt = _altered(ctx)
            return True, f"{ev}; {alt}" if alt else ""
        return True, ev
    if "respiratory distress" in b or "work of breathing" in b:
        return True, _resp_distress(ctx)
    if re.search(r"letharg|toxic", b):
        return True, _lethargy(ctx)
    if re.search(r"near-?\s?fainting|nearfainting", b):
        m = re.search(r"near-?faint\w*|faint\w*|syncop\w*|collapse\w*|presyncop\w*", ctx.text, re.I)
        return True, m.group(0) if m else ""
    if re.search(r"altered (?:mental|conscious)|^confused$|unresponsive", b):
        return True, _altered(ctx)
    m = re.search(r"pain score\s*(\d+)\s*-\s*(\d+)|pain \((\d+)\s*-\s*(\d+)\)", b)
    if m:
        lo, hi = (float(x) for x in (m.group(1) or m.group(3), m.group(2) or m.group(4)))
        return True, _pain_between(ctx, lo, hi)
    n = _num(r"pain(?: score)?\s*>\s*(\d+)", b)
    if n is not None:
        return True, _pain_between(ctx, n + 0.5, 10)
    n = _num(r"spo2\s*<\s*(\d+)", b)
    if n is not None:
        s = getattr(v, "spo2", None)
        return True, f"SpO2 {s:g}%" if s is not None and s < n else ""
    if re.search(r"spo2\s*>", b):
        return True, ""
    n = _num(r"temp\w*\s*>\s*(\d+)", b)
    if n is not None:
        t = getattr(v, "temperature", None)
        return True, f"temperature {t:g} C" if t is not None and t > n else ""
    if "sbp < hr" in b:
        return True, f"SBP {sbp:g} < HR {hr:g}" if sbp is not None and hr is not None and sbp < hr else ""
    if re.search(r"sbp\s*-\s*dbp\s*<\s*30", b):
        return True, (f"pulse pressure {sbp - dbp:g}" if sbp is not None and dbp is not None and sbp - dbp < 30
                      else "")
    if re.search(r"bp\s*>\s*140\s*/\s*90", b):
        return True, (f"BP {sbp:g}/{dbp:g}" if sbp is not None and (sbp > 140 or (dbp is not None and dbp > 90))
                      else "")
    if "glucose" in b:
        g = getattr(v, "capillary_blood_glucose", None)
        limit = 2.5
        if "paeds" in b or "neonates" in b:
            limit = 2.6 if ctx.age < 28 / 365 else 4.0
        return True, f"glucose {g:g} mmol/L" if g is not None and g < limit else ""
    if re.search(r"elderly", b):
        return True, f"age {ctx.age:g}" if ctx.age > 65 else ""
    if re.search(r"infants? < 1 year", b):
        return True, f"age {ctx.age:g}" if ctx.age < 1 else ""
    if re.search(r"infant < 3 months", b):
        return True, f"age {ctx.age:g}" if ctx.age < 0.25 else ""
    if "immunocompromi" in b:
        return True, ("immunocompromised" if mts_table.COMORBID_IMMUNOCOMPROMISED in ctx.obs.comorbidities
                      or re.search(r"immunocompromi|immunosuppress|chemotherap|\bhiv\b", ctx.comorbid_text, re.I)
                      else "")
    if "anticoagulant" in b:
        return True, ("on an anticoagulant" if mts_table.COMORBID_ANTICOAGULANT in ctx.obs.comorbidities
                      or re.search(r"warfarin|anticoagul|apixaban|rivaroxaban|dabigatran|enoxaparin",
                                   ctx.comorbid_text, re.I) else "")
    if re.search(r"ccf / ckd / cld", b):
        hit = ctx.obs.comorbidities & {mts_table.COMORBID_CKD, mts_table.COMORBID_LIVER_DISEASE}
        m = re.search(r"heart failure|\bccf\b|\bckd\b|kidney disease|dialysis|liver disease|cirrho", ctx.comorbid_text,
                      re.I)
        return True, (", ".join(sorted(hit)) or (m.group(0) if m else ""))
    if re.search(r"underlying chronic|any co-?morbid", b):
        if ctx.obs.comorbidities:
            return True, ", ".join(sorted(c.replace("_", " ") for c in ctx.obs.comorbidities))
        m = _CHRONIC_DISEASE.search(ctx.comorbid_text)
        return True, m.group(0) if m else ""
    if re.fullmatch(r"(?:possibly )?pregnan\w*", b.strip()) or b.strip() == "pregnancy":
        return True, "pregnant" if ctx.pregnant else ""
    if re.fullmatch(r"febrile|associated fever|headache / fever", b.strip()) or b.strip() == "temp > 38":
        if "headache" in b:
            m = re.search(r"headache", ctx.text, re.I)
            if m:
                return True, "headache"
        return True, _febrile(ctx)
    if re.search(r"fever > 5 days", b):
        return True, (f"fever {ctx.onset_days:g} days" if ctx.onset_days is not None and ctx.onset_days > 5 else "")
    if re.search(r"fever onset 3 - 6 days", b):
        return True, (f"day {ctx.onset_days:g} of illness" if ctx.onset_days is not None
                      and 3 <= ctx.onset_days <= 6 else "")
    if re.search(r"crt > 2 sec\w*, pulse not felt", b):
        ok = (ctx.obs.perfusion == mts_table.PERFUSION_ABSENT_RADIAL
              or re.search(r"pulse not felt|pulseless|absent pulse", ctx.text, re.I))
        return True, "pulse not felt" if ok else ""
    if re.fullmatch(r"crt > 2 secs?", b.strip()):
        ok = ctx.obs.perfusion in _POOR_PERFUSION or re.search(
            r"(?:crt|capillary refill)[^.]{0,20}(?:over|>|more than|prolonged)", ctx.text, re.I)
        return True, "capillary refill over 2 seconds" if ok else ""
    if re.fullmatch(r"cold peripheries", b.strip()):
        ok = ctx.obs.perfusion == mts_table.PERFUSION_COLD_OR_CYANOSED or re.search(
            r"cold (?:peripher\w*|extremit\w*|limbs?|hands)", ctx.text, re.I)
        return True, "cold peripheries" if ok else ""
    if re.fullmatch(r"cyanotic", b.strip()):
        ok = mts_table.PAED_MOTTLING_CYANOSIS in ctx.obs.paediatric_signs or re.search(
            r"cyanos\w*|cyanotic|blue lips", ctx.text, re.I)
        return True, "cyanosis" if ok else ""
    if re.fullmatch(r"stridor", b.strip()):
        ok = (mts_table.PAED_STRIDOR_GRUNTING in ctx.obs.paediatric_signs
              or ctx.obs.breathing == mts_table.BREATHING_ABNORMAL_SOUNDS or re.search(r"stridor", ctx.text, re.I))
        return True, "stridor" if ok else ""
    if re.search(r"severe with dry mucous membranes and tachycardia", b):
        dry = re.search(r"dry mucous|dry mouth|dry lips|sunken eyes", ctx.text, re.I)
        return True, (f"{dry.group(0)}; HR {hr:g}" if dry and _tachycardic(ctx.age, hr) else "")
    if re.search(r"qsofa / sirs", b):
        if ctx.paediatric:
            return True, ""
        rr, t, gcs = getattr(v, "respiratory_rate", None), getattr(v, "temperature", None), getattr(v, "gcs", None)
        qsofa = sum([rr is not None and rr >= 22, sbp is not None and sbp <= 100, gcs is not None and gcs < 15])
        sirs = sum([t is not None and (t > 38 or t < 36), hr is not None and hr > 90, rr is not None and rr > 20])
        return True, (f"qSOFA {qsofa}" if qsofa >= 2 else f"SIRS {sirs}" if sirs >= 2 else "")
    if re.search(r"inter-?facility transfer|referred cases|^referral", b):
        m = re.search(r"\breferr(?:al|ed)\b|transferred from|inter-?facility", ctx.text, re.I)
        return True, m.group(0) if m else ""
    m = re.search(r"acute stroke\s*([<>])\s*(\d+)\s*h", b)
    if m:
        stroke = _NEURO_DEFICIT.search(ctx.text) or re.search(r"\bstroke\b|\bcva\b", ctx.text, re.I)
        h = ctx.onset_hours
        if not stroke or h is None:
            return True, ""
        within = h < float(m.group(2))
        return True, (f"{stroke.group(0)}, onset {h:g} h" if (within if m.group(1) == "<" else not within) else "")
    if re.search(r"neuro\w*\s+deficit", b):
        m = _NEURO_DEFICIT.search(ctx.text)
        if "> 12" in b:
            return True, (f"{m.group(0)}, {ctx.onset_hours:g} h" if m and ctx.onset_hours and ctx.onset_hours > 12
                          else "")
        return True, m.group(0) if m else ""
    if re.search(r"hct\s*>|fbc", b):
        return True, ""  # no haematocrit field at triage
    return False, ""


# A focal neurological deficit, as an intake describes one.
_NEURO_DEFICIT = re.compile(
    r"\b(?:weakness|numbness|paralysis|paresis) (?:of|in) (?:the )?(?:right|left|one|his|her)\b[^.,;]{0,25}|"
    r"\b(?:right|left|one)[- ]sided (?:weakness|numbness|paralysis)|hemipar\w*|hemipleg\w*|slurred speech|"
    r"dysarthri\w*|aphasi\w*|facial (?:droop|asymmetry|weakness)|\bdroop\w*|unable to (?:move|lift) (?:the )?"
    r"(?:right|left)\b|neuro\w* deficit\w*|\bataxi\w*", re.I)


# Bullets that describe a LESS acute patient, or nothing in particular - never
# a reason to escalate.
_REASSURANCE = re.compile(
    r"^(?:no |not |non-|mild|comfortable|none$|all other|improved|full recovery|mobiliz|mobilis|tolerat|able to|"
    r"stable$|single episode|small qty|symptoms only|fully conscious|pulses felt|moving fingers|active$|"
    r"taking orally|intermittent|afebrile|warm peripheries|feeding normally|currently calm|obeying commands|"
    r"chronic or repeated|chronic symptoms|unlikely|low-risk|persisting mild|ecg normal|cause unlikely|"
    r"pain reduced|reduced chest pain|recurring|any return|mild or recovered|localized|sunburns only|"
    r"pain main symptom|medication review|epilepsy history|history of syncope|behavio|previous history|"
    r"wound complications|surgical complications|new (?:onset )?symptoms|associated other symptoms|"
    r"rr normal|persisting symptoms|likely trauma|high risk mechanisms|low risk mechanism|psychiatric history|"
    r"drug use history|known gyn|diagnosed pregnancy)", re.I)
_STOP = frozenset("""with without associated possible possibly likely only type main symptom symptoms signs
sign features feature other presentations history known onset high risk mechanism mechanisms involving more
than height child severe moderate significant major minor including from into that this""".split())


def _content_terms(text: str) -> list[str]:
    return [w[:5] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOP]


def _clauses(text: str) -> list[str]:
    return [c for c in re.split(r"[.;,\n]|\band\b|\bwith\b", (text or "").lower()) if c.strip()]


def alternatives(bullet: str) -> list[str]:
    """A bullet's "/" or "or" alternatives, each made whole: "Face / Tongue
    oedema" -> "Face oedema", "Tongue oedema"; "Bleeding PR or PO" ->
    "Bleeding PR", "Bleeding PO"; "Lethargy / Nearfainting" stays two."""
    alts = [a.strip() for a in re.split(r"\s+/\s+|\s+or\s+", bullet) if a.strip()]
    if len(alts) < 2:
        return alts
    first_terms = re.findall(r"[A-Za-z]{4,}", alts[0])
    last_words = alts[-1].split()
    out = []
    for a in alts:
        if not re.search(r"[A-Za-z]{4,}", a) and first_terms:
            a = f"{first_terms[0]} {a}"  # "PO" -> "Bleeding PO"
        elif len(a.split()) == 1 and len(last_words) >= 2 and a != alts[-1]:
            a = f"{a} {' '.join(last_words[1:])}"  # "Face" -> "Face oedema"
        out.append(a)
    return out


def _words_match(text: str, ctx: Ctx) -> str:
    """Every content word of `text` (one alternative) in one clause of the
    intake, plus any 2-3 letter abbreviation it carries ("PR")."""
    terms = _content_terms(text)
    if not terms:
        return ""
    abbrs = re.findall(r"\b[A-Z]{2,3}\b", text)
    for c in _clauses(ctx.text):
        stems = {w[:5] for w in re.findall(r"[a-z]{4,}", c)}
        if all(t in stems for t in terms) and all(re.search(rf"\b{a}\b", c, re.I) for a in abbrs):
            return c.strip()[:80]
    return ""


def meets(bullet: str, ctx: Ctx) -> str:
    """Evidence that this patient meets one printed bullet, or ""."""
    understood, ev = _structured(bullet, ctx)
    if ev:
        return ev
    alts = alternatives(bullet)
    if len(alts) > 1:
        for a in alts:
            u, e = _structured(a, ctx)
            if e:
                return e
            if not u and not re.search(r"\d|[<>%]", a):
                w = _words_match(a, ctx)
                if w:
                    return w
        return ""
    if understood or re.search(r"\d|[<>%]", bullet):
        return ""  # read and not met, or a number with no structured reading
    return _words_match(bullet, ctx)


def _norm_bullet(b: str) -> str:
    # Comparators kept: "Acute Stroke < 3 H" (L2) and "Acute Stroke > 3 H" (L3)
    # are different cells, not one bullet printed twice.
    return re.sub(r"[^a-z0-9<>]+", " ", b.lower()).strip()


def evaluate(ctx: Ctx, presentation: str) -> list[mts_table.Finding]:
    """Every complaints-list cell this patient meets, most acute first."""
    if not config.MTS_COMPLAINT_ROWS:
        return []
    cells = load()
    if not cells:
        return []
    cohort = PAEDIATRIC if ctx.paediatric else ADULT
    rows = set(rows_for(cohort, presentation, ctx))
    if not rows:
        return []
    top = 3 if ctx.paediatric else 4  # a child floors at 4, an adult at 5
    findings: list[mts_table.Finding] = []
    by_row: dict[str, list[Cell]] = {}
    for c in cells:
        if c.cohort == cohort and c.row in rows:
            by_row.setdefault(c.row, []).append(c)
    for row, row_cells in by_row.items():
        counts: dict[str, int] = {}
        for c in row_cells:
            for b in set(_norm_bullet(x) for x in c.bullets):
                counts[b] = counts.get(b, 0) + 1
        context = {b for b, n in counts.items() if n >= 2}
        for c in sorted(row_cells, key=lambda x: x.level):
            if c.level > top:
                continue
            for b in c.bullets:
                nb = _norm_bullet(b)
                if not nb or nb in context or _REASSURANCE.match(b.strip()):
                    continue
                ev = meets(b, ctx)
                if ev:
                    findings.append(mts_table.Finding(
                        level=c.level, parameter=f"Complaint: {row.title()}", verbatim=b, page=c.page,
                        observed=f"{row.title()} - {ev}"))
                    break  # one bullet is enough for this cell
    return sorted(findings, key=lambda f: f.level)


_WORD_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "half an": 0.5}


def onset_hours(*texts: str) -> float | None:
    """'1 hour ago', '45 minutes ago', 'two hours', 'for 3 days' -> hours."""
    for t in texts:
        m = re.search(r"\b(\d+(?:\.\d+)?|a|an|one|two|three|four|five|six|half an)\s*"
                      r"(minutes?|mins?|hours?|hrs?|h\b|days?)", t or "", re.I)
        if m:
            raw = m.group(1).lower()
            n = _WORD_NUM.get(raw, None) if not raw[0].isdigit() else float(raw)
            if n is None:
                continue
            unit = m.group(2).lower()
            return n / 60.0 if unit.startswith("m") else n * 24.0 if unit.startswith("d") else float(n)
    return None


def onset_days(*texts: str) -> float | None:
    """'day 5 of illness', '5 days of fever', 'fever for 3 days' -> days."""
    for t in texts:
        m = re.search(r"\bday\s*(\d+(?:\.\d+)?)\b", t or "", re.I) or re.search(
            r"\b(\d+(?:\.\d+)?)\s*(?:-\s*\d+\s*)?days?\b", t or "", re.I)
        if m:
            return float(m.group(1))
    return None
