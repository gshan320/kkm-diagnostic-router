"""Is a passage about THIS patient's condition, or about another one?

Why this exists
---------------
The report of 2026-11-15 (6-year-old, dengue shock) gave "5% albumin 20 ml/kg
over 20-30 minutes without diuretic" as its first action, cited to the
Paediatric Protocols p375 - the nephrotic-syndrome chapter. Nothing asked
whether the PAGE was about the patient's condition: the topic gate judged the
book (general-purpose, so always kept), the citation check judged the words
(albumin, bolus, ml/kg were all on the page), and the quantity check judged the
numbers (also on the page).

Three verdicts for a passage, given the conditions in play for this patient:

  ON        its chapter (or, without a chapter map, its opening lines) names a
            condition in play - the diagnosis, a differential, a working
            hypothesis, something in the intake, or the patient's state.
  NEUTRAL   it names no condition at all ("Paediatric Fluid and Electrolyte
            Guidelines", "Hypotension in Children", "Normal Values") - general
            guidance that serves any patient - or it is a single-topic
            document, whose title the topic gate already judged.
  OFF       it names conditions, and none of them is in play. Nephrotic
            syndrome, for a child with dengue shock.

Only a compendium's passages are judged (config.COMPENDIUM_MARKS, the
Paediatric Protocols' doc type, the web-only NAG chapters): a single-topic CPG
is about its title, and its pages on that condition's complications are the
right pages to read. Conditions are recognised with the vocabulary the rest of
the system already uses - indications' synonym table and the condition cards'
names and aliases - so an unknown chapter title is NEUTRAL, never OFF: the
check can only remove what it positively recognises as another condition.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from . import config, indications, sections

ON = "ON"
NEUTRAL = "NEUTRAL"
OFF = "OFF"

# How much of an unmapped passage counts as its "heading": a compendium page
# names its condition at the top.
_HEAD_CHARS = 300

# A patient STATE that a chapter may be named for, and the condition names that
# state brings into play. Vocabulary, not clinical rules: "a shocked patient is
# a reason to read the chapter on shock".
_STATE_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"\bshock|haemodynamically unstable|hypotensi", ("shock", "hypotension", "circulatory failure")),
    (r"hypoxi|hypoxaem|respiratory distress|respiratory failure", ("respiratory distress", "respiratory failure")),
    (r"hypoglyc", ("hypoglycemia",)),
    (r"hyperglyc", ("hyperglycemia",)),
    (r"reduced consciousness|altered consciousness|unconscious|coma", ("altered consciousness",)),
    (r"fever|pyrexia|febrile", ("fever",)),
    (r"seizure|convuls|fitting|\bfits?\b", ("seizure", "seizures", "convulsions")),
    # Dehydration only when it is named: vomiting alone put the gastroenteritis
    # chapter's rehydration plan in play for a child in dengue shock.
    (r"dehydrat", ("dehydration",)),
    (r"severe pain|\bpain\b", ("pain",)),
    (r"pregnan", ("pregnancy",)),
)


@dataclass(frozen=True)
class Verdict:
    status: str
    reason: str = ""
    section: str = ""


def is_compendium(meta: dict) -> bool:
    if not meta:
        return False
    if meta.get("doc_type") == config.DOC_TYPE_PAEDS:
        return True
    if meta.get("url") and meta.get("section"):
        return True
    hay = f"{meta.get('cpg_title', '')} {meta.get('filename', '')}".lower()
    return any(m in hay for m in config.COMPENDIUM_MARKS)


def conditions(text: str) -> set[str]:
    """The condition names `text` contains, in the shared vocabulary."""
    return indications.expansions(text or "", parents=True)


# Disease words the shared vocabulary may not hold, recognised by form: the
# pathology suffixes, and a short list of conditions whose chapters carry
# their own fluid or drug regimens. Used on CHAPTER TITLES only, never on
# passage text. 2026-11-16: "Approach to Severely Malnourished Children"
# (a slow-rehydration regimen) stayed NEUTRAL beside a child in dengue shock
# because no card is named for malnutrition.
_DISEASE_WORD = re.compile(
    r"\b[a-z]+(?:itis|osis|aemia|emia|oma|omas|pathy|iasis|plasia|trophy)\b|"
    r"\bmalnourish\w*|\bmalnutrition|\bhypotension|\bhypertension|\bburns?\b|\bdrowning|\bpoison\w*|"
    r"\benvenom\w*|\bfractures?\b|\btrauma\w*|\boncolog\w*|\bcancer\w*|\bleuka?emi\w*|\binfections?\b|"
    r"\bhaemangioma\w*|\bhernias?\b|\bscrotum\b|\bvomiting\b|\bjaundice\b|\bseizures?\b|\bthrombosis\b",
    re.I)
_NOT_DISEASE = frozenset({"diagnosis", "prognosis", "dialysis", "analysis", "stoma", "coma"})


@lru_cache(maxsize=1024)
def chapter_conditions(title: str) -> frozenset[str]:
    """The conditions a chapter title names: the shared vocabulary, then the
    disease-word fallback."""
    named = conditions(title)
    words = {_DISEASE_ALIAS.get(w.lower()[:9], w.lower())
             for w in _DISEASE_WORD.findall(title or "")} - _NOT_DISEASE
    return frozenset(named | words)


# One name per condition on both sides of the word match.
_DISEASE_ALIAS = {"malnouris": "malnutrition"}


class InPlay(set):
    """The concept set, plus the specific words the texts themselves used -
    word-level matching reads only those, never a synonym expansion's words
    ("bacterial infection" from "septic" must not put a bronchiectasis chapter
    in play)."""
    words: frozenset[str] = frozenset()


def _specific_words(text: str) -> set[str]:
    return {_stem(w) for w in indications._words(text)
            if len(w) >= 5 and w not in indications._GENERIC and w not in indications._STOP}


def play(texts: Iterable[str]) -> "InPlay":
    """Every condition concept in play for this patient: each text's own
    concepts, their synonyms and card names (with the broader condition), and
    the condition families of any patient state named."""
    out = InPlay()
    words: set[str] = set()
    for t in texts:
        if not (t or "").strip():
            continue
        out |= indications.concepts(t, expand=True)
        out |= conditions(t)
        words |= _specific_words(t)
        low = t.lower()
        for rx, names in _STATE_FAMILIES:
            if re.search(rx, low):
                out |= set(names)
                words |= {_stem(n) for name in names for n in name.split() if len(n) >= 5}
    # Who the patient is is not a condition: "paediatric" (from the patient
    # state) matched every "Paediatric HIV / COVID-19 / Arrhythmias" chapter.
    for w in list(out):
        if not (set(w.split()) - _WHO_WORDS):
            out.discard(w)
    out.discard("")
    out.words = frozenset(words - {_stem(w) for w in _WHO_WORDS})
    return out


_WHO_WORDS = frozenset("""paediatric pediatric paediatrics child children childhood adult adults adolescent
adolescents infant infants newborn newborns patient patients young people elderly male female boy girl
woman women man men""".split())


def _stem(word: str) -> str:
    return word[:6]


def _in_play(named: set[str], text: str, in_play: set[str]) -> bool:
    if named & in_play:
        return True
    if indications.mentions(in_play, text, symmetric=True) is not None:
        return True
    # Word level, specific words only, and only words the patient's texts
    # used: "dehydration" in play meets the chapter named "dehydration
    # gastroenteritis"; "hypotension" (a shocked child's state) meets
    # "Hypotension in Children".
    play_words = getattr(in_play, "words", frozenset())
    named_words = {_stem(w) for c in named for w in c.split()
                   if len(w) >= 5 and w not in indications._GENERIC and w not in indications._STOP}
    return bool(play_words & named_words)


def judge(meta: dict, text: str, in_play: set[str]) -> Verdict:
    """ON / NEUTRAL / OFF for one passage (see the module docstring)."""
    if not config.SOURCE_TOPIC_CHECK or not is_compendium(meta):
        return Verdict(NEUTRAL)
    section = sections.section_for(meta)
    if section:
        named = chapter_conditions(section)
        if not named:
            return Verdict(NEUTRAL, section=section)
        if _in_play(named, section, in_play):
            return Verdict(ON, section=section)
        return Verdict(OFF, f"its chapter, '{section}', is about {_list(named)}", section)
    head = re.sub(r"\s+", " ", text or "")[:_HEAD_CHARS]
    named = conditions(head)
    if not named:
        return Verdict(NEUTRAL)
    # Without a chapter map the whole passage gets a say: a page that opens on
    # another condition but goes on to name this patient's is not foreign.
    if _in_play(named, head, in_play) or indications.mentions(in_play, text or "", symmetric=False):
        return Verdict(ON)
    return Verdict(OFF, f"it opens on {_list(named)}")


_NEONATAL_CHAPTER = re.compile(r"\bneonat\w*|\bnewborns?\b|\bpreterm\b|\bnicu\b|\bof the newborn\b", re.I)


def chapter_population_ok(meta: dict, age: float) -> bool:
    """A compendium chapter written for newborns is not read for an older
    child: the population filter judges the BOOK (paediatric), and kept
    "Chapter 19 Neonatal Sepsis" for a 6-year-old (2026-11-16)."""
    if not is_compendium(meta):
        return True
    sec = sections.section_for(meta)
    # "Vomiting in the Neonate and Child" serves both.
    return not (sec and _NEONATAL_CHAPTER.search(sec) and age >= 1.0
                and not re.search(r"\bchild|\bchildren\b|\bpaediatric|\binfants? and", sec, re.I))


def where(meta: dict) -> str:
    """'<title> p<page>' plus the chapter, for a note a clinician reads."""
    title = meta.get("cpg_title", "?")
    page = meta.get("page_number")
    base = f"{title} p{page}" if page not in (None, "") else str(title)
    sec = sections.section_for(meta)
    return f"{base} ({sec})" if sec and not meta.get("url") else base


def _list(names: set[str]) -> str:
    shown = sorted(names, key=lambda n: (-len(n), n))[:3]
    return ", ".join(shown)
