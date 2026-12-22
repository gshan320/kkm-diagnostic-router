"""KKM's contraindications to fibrinolytic therapy, checked against the intake.

Why this exists
---------------
2026-12-22: with tenecteplase in the plan, a past intracranial bleed, a stroke
three months ago, a cerebral AVM, a brain tumour and major surgery two weeks ago
all passed. The report only said "check the contraindications first [p171]".

What a row is
-------------
Data, as in regimens.py: KKM's own words, their page, and the time window those
words state. `python -m app.fibrinolysis` re-reads the pages and fails if a quote
is no longer there. Two lists, because KKM prints two and they disagree: a stroke
two months ago is absolute when the clot is in a coronary artery (ACS p171) and
relative when the fibrinolytic is for an acute stroke (Ischaemic Stroke p86).

Dates decide. An event inside the window counts, one outside it does not, and one
with no readable date is a caution that asks for the date: never a guess.

Only the intake and the working diagnosis are read, never the differentials.
Not here: suspected aortic dissection (contraindications.py), and the blood
pressure, glucose and blood-test limits for stroke thrombolysis (Stroke p85).
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from datetime import date

from . import config
from .contraindications import ORAL_ANTICOAGULANTS, THROMBOLYTICS, Finding

ACS = "Management of Acute Coronary Syndromes"
STROKE = "Management of Ischaemic Stroke"
_PDF = {
    ACS: "CPG Management of Acute Coronary Syndromes (1st Edition) 2026.pdf",
    STROKE: "CPG Management of Ischaemic Stroke (3rd Edition) 2020 v20230403.pdf",
}
_PAGE = {ACS: 171, STROKE: 86}

ABSOLUTE_RULE = "fibrinolytic_absolute_contraindication"
RELATIVE_RULE = "fibrinolytic_relative_contraindication"
RULES = frozenset({ABSOLUTE_RULE, RELATIVE_RULE})

_BLEED = r"(?:bleed\w*|ha?emorrh\w*|ha?ematoma\w*)"
_EVENTS: dict[str, str] = {
    "brain bleed": rf"\b(?:intra-?\s?cranial|intra-?\s?cerebral|cerebral|cerebellar|brain|sub-?\s?arachnoid|sub-?\s?dural|"
                   rf"extra-?\s?dural|epidural|intra-?\s?ventricular|pontine|thalamic|basal ganglia)\s+{_BLEED}|"
                   rf"\bha?emorrhagic (?:stroke|CVA)|\bbleed\w*\s+(?:in|into|on)\s+(?:the\s+)?brain|"
                   r"\b(?:ICH|ICB|SAH|SDH|EDH)\b",
    "stroke": r"(?<!emorrhagic )(?<!heat )\bstroke\b(?!\s+(?:volume|risk|prevention|unit|ward|clinic))|"
              r"(?<!emorrhagic )\bCVA\b(?!\s+tender)|\b(?:cerebral|cerebellar|lacunar|brain ?stem|MCA|PCA|ACA)\s+infarct\w*",
    "tia": r"\bTIA\b|transient isch?a?emic attack|mini-?stroke",
    "vascular lesion": r"(?<!pulmonary )(?<!colonic )(?<!spinal )(?<!uterine )(?:\bAVM\b|arterio-?venous malformation)|"
                       r"\b(?:cerebral|intra-?cranial|brain|berry)\s+aneurysm|\bcavernoma",
    "brain tumour": r"\b(?:brain|intra-?cranial|cerebral|cerebellar)\s+(?:tumou?r|neoplasm|cancer|metasta\w+|mets)|"
                    r"\b(?:glio\w+|meningioma|astrocytoma|medulloblastoma|pituitary (?:adenoma|tumou?r)|acoustic neuroma)\b",
    "bleeding diathesis": r"\bha?emophili\w*|\bvon willebrand|\bbleeding (?:disorder|diathesis|tendency)|\bcoagulopath\w*",
    "surgery": r"\b(?:surgery|operation|operated|laparotomy|laparoscop\w+|craniotomy|thoracotomy|CABG|"
               r"(?:hip|knee|valve) replacement|arthroplasty|\w{4,}ectomy|transplant\w*|caesarean|c-section|LSCS|ORIF|"
               r"post-?\s?op\w*|POD)\b",
    "head injury": r"\bhead (?:injury|trauma)|\bTBI\b|traumatic brain injury|\bskull fracture|"
                   r"\b(?:major|multiple|poly)-?\s?(?:trauma|injur\w+)",
    "GI bleed": rf"\b(?:GI|gastro-?\s?intestinal|variceal|(?:per )?rectal|PR)\s+{_BLEED}|\b[UL]GIB\b|\bmela?ena|"
                r"\bha?ematemesis|\bha?ematochezia|\bbleeding (?:peptic |gastric |duodenal )?ulcer|vomit\w* blood",
    "urinary bleed": rf"\bha?ematuria|\burinary (?:tract )?{_BLEED}",
    "uncontrolled hypertension": r"\b(?:uncontrolled|poorly controlled)\s+(?:hypertension|HTN|HPT|blood pressure|BP)|"
                                 r"\b(?:hypertension|HTN|HPT)\b[^.;,]{0,15}\b(?:uncontrolled|poorly controlled)",
    "endocarditis": r"\bendocarditis",
    "anticoagulant": "|".join(ORAL_ANTICOAGULANTS) + r"|\bon (?:oral )?anticoag\w*",
    "CPR": r"\b(?:prolonged|traumatic)\s+(?:CPR|resuscitation)|\bCPR\b[^.;]{0,20}?\b(?:1[1-9]|[2-9]\d)\s*min\w*|"
           r"\b(?:1[1-9]|[2-9]\d)\s*min\w*\s+(?:of\s+)?CPR",
    "vascular puncture": r"\b(?:subclavian|jugular|non-?compressible)\b[^.;,]{0,25}\b(?:puncture|line|cannula\w*|catheter\w*)",
    "peptic ulcer": r"\bactive (?:peptic|gastric|duodenal) ulcer|\bactive PUD\b",
    "postpartum": r"\bpost-?\s?partum|\bpost-?natal|\bdelivered\b|\bgave birth",
    "streptokinase": r"\bstreptokinase",
    # Not in a list: contraindications.py blocks blood thinners on it as well.
    "internal bleed": rf"\binternal {_BLEED}|\bintra-?\s?abdominal {_BLEED}|\bretro-?\s?peritoneal {_BLEED}|"
                      r"\bha?emo(?:peritoneum|thorax|pericardium)|\bfree fluid\b[^.;,]{0,20}\bFAST\b|"
                      r"\b(?:ruptured|leaking)\b[^.;,]{0,25}\b(?:AAA|aneurysm|ectopic|spleen|liver|aorta)\b|"
                      r"\b(?:AAA|aneurysm|ectopic(?: pregnancy)?|spleen|liver)\b[^.;,]{0,15}\b(?:ruptur\w*|leak\w*)|"
                      r"\bsplenic (?:rupture|laceration)|\bexpanding ha?ematoma",
    "heart attack": r"\bmyocardial infarct\w*|\bheart attack|\b(?:N?STEMI|AMI|MI)\b",
    "seizure": r"\bseizure|\bconvuls\w*|\bfitting\b|\bfitted\b",
    "disability": r"\bm-?RS\s*(?:score\s*)?(?:of\s*|[=:>≥]+\s*)?[45]\b|\bbed-?bound|\bbed-?ridden",
    "dialysis": r"\bha?emodialysis|\bperitoneal dialysis|\b(?<!or )on (?:HD|PD|CAPD|dialysis)\b|\bCAPD\b",
}


@dataclass(frozen=True)
class Row:
    quote: str                    # KKM's words, exactly
    source: str
    absolute: bool
    event: str                    # key into _EVENTS, or "" for a recorded field
    within: float | None = None   # days: counts only this recently
    beyond: float | None = None   # days: counts only longer ago than this


_A, _S = ACS, STROKE
ROWS: tuple[Row, ...] = (
    Row("History of intracranial bleeding at any time", _A, True, "brain bleed"),
    Row("History of ischemic stroke within 6 months", _A, True, "stroke", within=183),
    Row("Known structural cerebral vascular lesion (e.g. arteriovenous malformation)", _A, True, "vascular lesion"),
    Row("Known intracranial neoplasm", _A, True, "brain tumour"),
    Row("Active bleeding or bleeding diathesis (excluding menses)", _A, True, "bleeding diathesis"),
    Row("Recent major surgery trauma/head injury within the preceding month", _A, True, "surgery", within=31),
    Row("Recent major surgery trauma/head injury within the preceding month", _A, True, "head injury", within=31),
    Row("Gastrointestinal bleeding within the past month", _A, True, "GI bleed", within=31),
    Row("Severe refractory hypertension on presentation (SBP > 180/110mmHg)", _A, False, ""),
    Row("Ischemic stroke more than 6 months", _A, False, "stroke", beyond=183),
    Row("Transient ischemic attack within 6 months", _A, False, "tia", within=183),
    Row("History of chronic, severe uncontrolled hypertension", _A, False, "uncontrolled hypertension"),
    Row("Infective endocarditis", _A, False, "endocarditis"),
    Row("Current use of anticoagulant in therapeutic doses [International Normalised Ratio (INR) > 2] or direct "
        "oral anticoagulant (DOAC)", _A, False, "anticoagulant"),
    Row("Traumatic or prolonged Cardio Pulmonary Resuscitation (CPR) > 10 minutes", _A, False, "CPR"),
    Row("Recent internal bleeding (e.g. gastrointestinal or urinary tract hemorrhage) within 4 weeks", _A, False,
        "urinary bleed", within=28),
    Row("Non-compressible vascular puncture", _A, False, "vascular puncture"),
    Row("Active peptic ulcer", _A, False, "peptic ulcer"),
    Row("Pregnancy or within 1 week postpartum", _A, False, "postpartum", within=7),
    Row("Prior exposure (> 5 days and within 12 months of first usage) to streptokinase (if planning to use the "
        "same agent)", _A, False, "streptokinase", within=366),

    Row("Serious head injury in the previous 3 months", _S, False, "head injury", within=92),
    Row("Recent stroke within 3 months", _S, False, "stroke", within=92),
    Row("Recent myocardial infarction within 8 weeks", _S, False, "heart attack", within=56),
    Row("Gastrointestinal or urinary bleeding within the preceding 21 days", _S, False, "GI bleed", within=21),
    Row("Gastrointestinal or urinary bleeding within the preceding 21 days", _S, False, "urinary bleed", within=21),
    Row("Major surgery within the preceding 14 days", _S, False, "surgery", within=14),
    Row("Arterial puncture at non-compressible site within the last 7 days", _S, False, "vascular puncture", within=7),
    Row("Prior intracranial haemorrhage of irremediable cause", _S, False, "brain bleed"),
    Row("Seizure at the onset of stroke", _S, False, "seizure"),
    Row("Premorbid mRS ≥4", _S, False, "disability"),
    Row("Peritoneal dialysis or haemodialysis", _S, False, "dialysis"),
    Row("Pregnancy (up to 10 days of postpartum)", _S, False, "postpartum", within=10),
)
_HIGH_BP = ROWS[8].quote
_PREGNANCY = {ACS: "Pregnancy or within 1 week postpartum", STROKE: "Pregnancy (up to 10 days of postpartum)"}

_COMPILED = {k: re.compile(v, re.I) for k, v in _EVENTS.items()}
_LYTIC = re.compile("|".join(THROMBOLYTICS), re.I)


# --------------------------------------------------------------- reading dates
_WORDS = {w: float(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())} | {"a": 1.0, "an": 1.0}
_VAGUE = {"couple of": (2, 3), "a couple of": (2, 3), "few": (2, 7), "a few": (2, 7), "several": (3, 11)}
_UNIT = {"h": 1 / 24, "d": 1.0, "w": 7.0, "m": 30.44, "y": 365.25}
_NUM = r"(?:\d+(?:\.\d+)?|a couple of|couple of|a few|few|several|" + "|".join(_WORDS) + r")"
_UNITS = r"(?:hours?|hrs?|days?|weeks?|wks?|months?|mths?|mos?|years?|yrs?)"
_MONTH = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTHS = r"(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*"
_WHEN = re.compile(
    rf"(?P<bound>more than|over|>|less than|under|within(?: the)?(?: last| past)?|<)?\s*(?<![\d/])"
    rf"(?P<n>{_NUM})(?:\s*(?:-|to)\s*(?P<n2>\d+))?\s*-?\s*(?P<u>{_UNITS})\s*(?:ago\b|back\b|prior\b|earlier\b|previously\b|"
    rf"(?=post\b|post-|after\b|status post\b|s/p\b))|"
    r"(?<![\d/])(?P<sn>\d{1,2})/(?P<sd>7|52|12)\s*(?:ago|back)\b|"                      # 3/12 ago = 3 months
    r"\b(?:POD|post-?\s?op(?:erative)?\s+day|day)\s*#?(?P<pod>\d{1,3})\b(?=[^.;,]{0,12}(?:post|$|[.;,\s]))|"
    r"\b(?P<last>last|yesterday|today|this morning|this week)\b\s*(?P<lu>night|week|month|year)?|"
    r"\b(?P<dd>\d{1,2})[/.](?P<mm>\d{1,2})[/.](?P<yy>(?:20|19)\d\d)\b|"
    rf"\b(?P<mon>{_MONTHS})\s+(?P<my>(?:19|20)\d\d)\b|"
    r"(?<![\d/.])(?P<y>(?:19|20)\d\d)\b(?!\s*(?:h\b|hrs?\b|hours?\b|ml|mg|units?))", re.I)


def _age(m: re.Match, today: date) -> tuple[float, float] | None:
    """How long ago, in days, as (least, most)."""
    g = m.groupdict()
    far = float("inf")
    if g["n"]:
        word, unit = g["n"].lower(), _UNIT[g["u"][0].lower()]
        lo, hi = _VAGUE.get(word) or ((_WORDS[word],) * 2 if word in _WORDS else (float(word),) * 2)
        hi = float(g["n2"]) if g["n2"] else hi
        bound = (g["bound"] or "").lower()
        if bound in ("more than", "over", ">"):
            return lo * unit + 0.01, far
        return (0.0 if bound else lo * unit), hi * unit
    if g["sn"]:
        n = float(g["sn"]) * {"7": 1.0, "52": 7.0, "12": 30.44}[g["sd"]]
        return n, n
    if g["pod"]:
        return float(g["pod"]), float(g["pod"])
    if g["last"]:
        word, unit = g["last"].lower(), (g["lu"] or "").lower()
        if word != "last":
            return 0.0, 7.0 if "week" in word else 1.0
        if not unit:
            return None
        year = (today - date(today.year, 1, 1)).days
        return {"night": (0.0, 1.0), "week": (1.0, 14.0), "month": (float(today.day), today.day + 31.0),
                "year": (year + 1.0, year + 366.0)}[unit]
    try:
        if g["yy"]:
            n = float((today - date(int(g["yy"]), int(g["mm"]), int(g["dd"]))).days)
            return (n, n) if n >= 0 else None
        year = int(g["my"] or g["y"])
        month = _MONTH.index(g["mon"][:3].lower()) + 1 if g["mon"] else 0
        start = date(year, month or 1, 1)
        end = date(year + 1, 1, 1) if not month or month == 12 else date(year, month + 1, 1)
    except ValueError:
        return None
    if start > today:
        return None
    return float(max((today - end).days + 1, 0)), float((today - start).days)


_FAMILY = re.compile(r"\b(?:family (?:history|hx)|FHx?)\b[^.;\n]*$|"
                     r"\b(?:father|mother|brother|sister|sibling|parent|uncle|aunt|grand\w+)s?\b(?!\s*,)[^.;,\n]{0,40}$", re.I)
_PAST = re.compile(r"\b(?:previous|prior|old|past|history of|hx of|h/o|known|k/c/o|s/p|status post|childhood)\b[^.;,]{0,30}$",
                   re.I)
_RECENT = re.compile(r"\b(?:recent|recently|just|fresh)\b[^.;,]{0,25}$", re.I)
_EXCLUDED = re.compile(r"\b(?:excluded|ruled out|unlikely)\b", re.I)
_STILL_OPEN = re.compile(r"\b(?:cannot|can't|could not|to|until|before|must|should|needs?|pending)\s+(?:\w+\s+){0,3}"
                         r"(?:excluded|ruled out)\b", re.I)
_STOPPED = re.compile(r"\b(?:stopped|discontinued|no longer|off|allerg\w*(?: to)?)\b[^.;,]{0,20}$", re.I)
_STOPPED_AFTER = re.compile(r"\s*(?:was |has been |already )?(?:stopped|discontinued|ceased)\b", re.I)
_PLANNED = re.compile(r"\b(?:planned|awaiting|scheduled|listed|due|for|needs?|refer\w*|declined|refused)\s+(?:\w+\s+){0,2}$", re.I)
_MINOR = re.compile(r"\b(?:cataract|dental|tooth|teeth|minor|skin|eye|LASIK|vasectomy)\b", re.I)
# Words between an event and a time that give the time to something else:
# "old stroke, chest pain 2 hours ago".
_NEW_SUBJECT = re.compile(r"[,]|\b(?:pain|present\w*|symptom\w*|started|onset|chest|breath\w*|complain\w*|came|now|with|"
                          r"previous|history|old|known|on|weakness|admitted)\b", re.I)
# True of the patient now unless a date or "previous" says otherwise.
_CURRENT = frozenset({"GI bleed", "head injury", "urinary bleed"})
_LASTING = frozenset(r.event for r in ROWS if r.event) - {r.event for r in ROWS if r.within or r.beyond}


def _when(sentence: str, start: int, end: int, today: date) -> tuple[float, float] | None:
    best = None
    for m in _WHEN.finditer(sentence):
        age = _age(m, today)
        if age is None:
            continue
        if m.start() >= end:
            between, gap = sentence[end:m.start()], m.start() - end
            between = re.sub(r"^\s*[,(]\s*", "", between)          # "stroke, 3 months ago"
        elif m.end() <= start:
            between, gap = sentence[m.end():start], start - m.end()
        else:
            between, gap = "", 0                                    # "POD 5" is both
        if gap > 45 or _NEW_SUBJECT.search(between):
            continue
        if best is None or gap < best[0]:
            best = (gap, age)
    return best[1] if best else None


@dataclass(frozen=True)
class Hit:
    row: Row
    words: str          # the patient's record, as typed
    dated: bool         # False: KKM's window cannot be checked


def _mentions(event: str, text: str, today: date) -> list[tuple[str, tuple[float, float] | None, bool, bool]]:
    """(words, age, counts as now or recent, said to be past) for each time
    `text` records the event."""
    out = []
    for sentence in re.split(r"[;\n]+|\.(?!\d)", text):
        if _EXCLUDED.search(sentence) and not _STILL_OPEN.search(sentence):
            continue
        for m in _COMPILED[event].finditer(sentence):
            before = sentence[:m.start()]
            if _FAMILY.search(before):
                continue
            age = _when(sentence, m.start(), m.end(), today)
            if event == "anticoagulant" and (_STOPPED.search(before) or _STOPPED_AFTER.match(sentence[m.end():])):
                continue
            if event == "surgery" and (_MINOR.search(sentence[max(0, m.start() - 25):m.end() + 15])
                                       or (age is None and _PLANNED.search(before))):
                continue
            past = bool(_PAST.search(before))
            if past and age and age[1] < 2:
                age = None
            recent = bool(_RECENT.search(before)) or bool(re.match(r"post-?\s?op", m.group(0), re.I))
            words = re.sub(r"\s+", " ", sentence).strip(" ,-")
            out.append((words if len(words) <= 90 else m.group(0), age,
                        recent or (event in _CURRENT and not past), past or recent))
    return out


def present_now(event: str, text: str, today: date | None = None) -> str:
    """The words that record `event` as going on now (within a week, or with
    no date and not called previous), or ""."""
    return next((words for words, age, _, past in _mentions(event, text, today or date.today())
                 if (age[1] <= 7 if age else event in _LASTING or not past)), "")


def for_stroke(diagnosis: str) -> bool:
    """The fibrinolytic would be for an acute ischaemic stroke."""
    d = diagnosis or ""
    return bool(_COMPILED["stroke"].search(d)) and not re.search(
        r"\bN?STEMI\b|coronary|myocardial|pulmonary embol", d, re.I) and not _COMPILED["brain bleed"].search(d)


def hits(intake: str, diagnosis: str, systolic: float | None = None, diastolic: float | None = None,
         pregnant: bool = False, today: date | None = None) -> list[Hit]:
    """Every KKM contraindication this record meets, or may meet. `intake` has
    its negated clauses removed already."""
    today = today or date.today()
    stroke = for_stroke(diagnosis)
    source = STROKE if stroke else ACS
    text = intake if stroke else f"{intake} \n{diagnosis}"
    out: list[Hit] = []
    for row in ROWS:
        if row.source != source or not row.event:
            continue
        found: Hit | None = None
        for words, age, current, past in _mentions(row.event, text, today):
            # The stroke being treated is not a "recent stroke".
            if stroke and row.event == "stroke" and (not past if age is None else age[1] < 2):
                continue
            if row.event in _LASTING or (row.within is None and row.beyond is None):
                hit = Hit(row, words, True)
            elif age is None:
                if row.beyond is not None:
                    continue                    # the `within` row asks for the date
                hit = Hit(row, words, current)
            elif row.beyond is not None:
                if age[0] <= row.beyond:
                    continue
                hit = Hit(row, words, True)
            elif age[0] > row.within:
                continue
            else:
                hit = Hit(row, words, age[1] <= row.within)
            if found is None or (hit.dated and not found.dated):
                found = hit
        if found:
            out.append(found)
    if source == ACS and ((systolic or 0) > 180 or (diastolic or 0) > 110):
        out.append(Hit(next(r for r in ROWS if r.quote == _HIGH_BP),
                       f"BP {systolic or 0:g}/{diastolic or 0:g} mmHg", True))
    if pregnant and all(h.row.event != "postpartum" for h in out):
        out.append(Hit(next(r for r in ROWS if r.quote == _PREGNANCY[source]), "pregnant", True))
    return out


def names(text: str) -> bool:
    """`text` names a fibrinolytic."""
    return bool(_LYTIC.search(text or ""))


def _cite(rows: list[Hit]) -> str:
    quotes = list(dict.fromkeys(f'"{h.row.quote}"' for h in rows))
    return f"{'; '.join(quotes)} [{rows[0].row.source} p{_PAGE[rows[0].row.source]}]"


def findings(found: list[Hit], items: list[tuple[str, str]]) -> list[Finding]:
    """One finding per item that names a fibrinolytic. ABSOLUTE only when the
    record settles it; otherwise one caution listing everything to weigh."""
    sure = [h for h in found if h.row.absolute and h.dated]
    unsure = [h for h in found if h.row.absolute and not h.dated]
    relative = [h for h in found if not h.row.absolute]
    if sure:
        rule, severity, used = ABSOLUTE_RULE, "ABSOLUTE", sure
        reason = f"KKM lists as an absolute contraindication to fibrinolysis: {_cite(sure)}."
    elif unsure or relative:
        rule, severity, used = RELATIVE_RULE, "CAUTION", unsure + relative
        parts = []
        if unsure:
            parts.append(f"Confirm the date before giving a fibrinolytic: it is not clear from the intake, and KKM "
                         f"lists as absolute: {_cite(unsure)}.")
        if relative:
            parts.append(f"KKM lists as a relative contraindication to fibrinolysis: {_cite(relative)}.")
        if any(h.row.quote == _HIGH_BP for h in relative):
            parts.append("\"The BP should be reduced before the institution of fibrinolytic therapy.\"")
        reason = " ".join(parts)
    else:
        return []
    trigger = "; ".join(dict.fromkeys(h.words for h in used))
    return [Finding(rule, severity, where, m.group(0).strip(), trigger, reason)
            for where, text in items if (m := _LYTIC.search(text or ""))]


def verify() -> list[str]:
    """Every quote that is no longer on its cited page. Empty = all present."""
    import pymupdf  # noqa: PLC0415

    def flat(t: str) -> str:
        return re.sub(r"[\s\ue000-\uf8ff]+", "", t).lower()

    pages = {s: flat(pymupdf.open(config.DATA_DIR / "raw_pdfs" / f)[_PAGE[s] - 1].get_text()) for s, f in _PDF.items()}
    return [f"{r.source} p{_PAGE[r.source]}: {r.quote!r}" for r in ROWS if flat(r.quote) not in pages[r.source]]


if __name__ == "__main__":
    missing = verify()
    print("\n".join(["NOT ON THE CITED PAGE:"] + missing) if missing else
          f"{len(ROWS)} rows: every quote is on its cited page.")
    sys.exit(bool(missing))
