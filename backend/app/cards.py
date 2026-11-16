"""Condition cards at run time: what the corpus says about THIS diagnosis.

Why this exists
---------------
The completeness checklist, the complication anchor, the source cautions and
the quoted disposition floor were each a hand-written table covering between
one and 21 conditions. A diagnosis outside those tables got none of them. The
cards (built by cards_build.py, every quote verified against the index) carry
the same kinds of knowledge for every condition the corpus gives management
for, so each of those checks now has an answer for any diagnosis the corpus
covers - and, for one it does not, a statement that KKM is silent.

The hand-written tables stay where they exist: each was tuned against a real
failure and is tested against its own page. A card is used where no hand rule
matches, and for the kinds of knowledge the hand rules never had.

Nothing here writes clinical text. Every item returned is a verbatim sentence
with its document and page; the caller decides what to do with it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache

from . import config, indications, population

CARDS_FILE = config.DATA_DIR / "condition_cards.json"

# Element order for display, and which elements an ED report is judged on.
ELEMENTS = ("definition", "red_flag", "complication", "investigation", "treatment",
            "avoid", "admission", "referral", "discharge", "monitoring")
CHECKLIST_ELEMENTS = ("investigation", "treatment", "monitoring")
ED_SETTINGS = ("ed", "any")
ELEMENT_LABEL = {
    "definition": "diagnostic criteria", "red_flag": "red flags", "complication": "complications",
    "investigation": "investigations", "treatment": "treatment", "avoid": "what to avoid",
    "admission": "admission criteria", "referral": "referral criteria",
    "discharge": "discharge criteria", "monitoring": "monitoring",
}


@dataclass(frozen=True)
class Item:
    element: str
    label: str
    terms: tuple[str, ...]
    when: tuple[str, ...]
    unless: tuple[str, ...]
    core: bool
    setting: str
    population: str
    quote: str
    chunk_id: str
    title: str
    doc_type: str
    page: int | None
    url: str
    external: bool

    @property
    def where(self) -> str:
        if self.page:
            return f"{self.title} p{self.page}"
        return self.title


@dataclass(frozen=True)
class Card:
    id: str
    name: str
    aliases: tuple[str, ...]
    parents: tuple[str, ...]
    population: str
    acuity: str
    documents: tuple[str, ...]
    items: tuple[Item, ...]

    def of(self, element: str) -> list[Item]:
        return [i for i in self.items if i.element == element]


@lru_cache(maxsize=1)
def load() -> tuple[Card, ...]:
    if not CARDS_FILE.exists():
        return ()
    rows = json.loads(CARDS_FILE.read_text(encoding="utf-8"))
    out = []
    for r in rows:
        items = tuple(Item(
            element=i["element"], label=i["label"], terms=tuple(i.get("terms") or ()),
            when=tuple(i.get("when") or ()), unless=tuple(i.get("unless") or ()),
            core=bool(i.get("core")), setting=i.get("setting") or "any",
            population=i.get("population") or "", quote=i["quote"], chunk_id=i["chunk_id"],
            title=i.get("title", ""), doc_type=i.get("doc_type", ""), page=i.get("page"),
            url=i.get("url", ""), external=bool(i.get("external")),
        ) for i in r.get("items") or [])
        out.append(Card(id=r["id"], name=r["name"], aliases=tuple(r.get("aliases") or ()),
                        parents=tuple(r.get("parents") or ()), population=r.get("population") or "all",
                        acuity=r.get("acuity") or "urgent", documents=tuple(r.get("documents") or ()),
                        items=items))
    return tuple(out)


# ------------------------------------------------------------ vocabulary
def _key(text: str) -> str:
    """The matching form of a condition name: indications' word normalisation
    (stop words and punctuation removed, haem/hem unified)."""
    return " ".join(indications._words(text))


@lru_cache(maxsize=1)
def _names() -> dict[str, list[int]]:
    """Normalised name or alias -> indexes of the cards it names."""
    table: dict[str, list[int]] = {}
    for i, c in enumerate(load()):
        for n in (c.name,) + c.aliases:
            k = _key(n)
            # A one-word key must be specific: "shock" or "pain" alone would
            # tie a card to every sentence that mentions them.
            if not k or (" " not in k and (len(k) < 3 or k in indications._GENERIC)):
                continue
            table.setdefault(k, [])
            if i not in table[k]:
                table[k].append(i)
    return table


@lru_cache(maxsize=1)
def _max_words() -> int:
    return max((k.count(" ") + 1 for k in _names()), default=1)


def _phrases(text: str) -> list[tuple[str, int]]:
    """(name, card index) for every card name or alias in `text`, as whole
    word sequences."""
    words = indications._words(text)
    names, n = _names(), _max_words()
    hits = []
    for size in range(min(n, len(words)), 0, -1):
        for start in range(len(words) - size + 1):
            k = " ".join(words[start:start + size])
            for idx in names.get(k, ()):
                hits.append((k, idx))
    return hits


def synonyms(text: str, parents: bool = False) -> set[str]:
    """Card names reached from `text` through the card vocabulary: the name
    of every card whose name or alias appears in it - and, with `parents`,
    each such card's broader condition. Used by indications.mentions to
    expand a PASSAGE the way the diagnosis is expanded, so a sentence about
    "STEMI" can support a drug for "acute coronary syndrome"."""
    cards = load()
    if not cards:
        return set()
    out = set()
    for _, idx in _phrases(text):
        c = cards[idx]
        out.add(_key(c.name))
        if parents:
            out |= {_key(p) for p in c.parents}
    return {o for o in out if o}


# ---------------------------------------------------------------- lookup
def _population_fits(card_pop: str, age: float | None, pregnant: bool) -> bool:
    if age is None:
        return True
    if card_pop == "paediatric":
        return age < 18
    if card_pop == "adult":
        return age >= 12
    if card_pop == "obstetric":
        return pregnant
    return True


def lookup(diagnosis: str, age: float | None = None, pregnant: bool = False) -> Card | None:
    """The card that names this diagnosis. An exact name or alias beats a
    contained one; a longer contained phrase beats a shorter; a card whose
    population fits the patient beats one that does not (which is never
    returned)."""
    cards = load()
    if not cards or not (diagnosis or "").strip():
        return None
    whole = _key(diagnosis)
    best: tuple[tuple, int] | None = None
    for k, idx in _phrases(diagnosis):
        c = cards[idx]
        if not _population_fits(c.population, age, pregnant):
            continue
        score = (k == whole, k.count(" ") + 1, len(k), len(c.items))
        if best is None or score > best[0]:
            best = (score, idx)
    if best is None:
        best = _contained(whole, age, pregnant)
    return cards[best[1]] if best else None


def _contained(whole: str, age: float | None, pregnant: bool) -> tuple | None:
    """The other direction: the diagnosis is a shorter form of a card's name.
    "Rhabdomyolysis" found no card on 2026-10-01 because the card is named
    "Exertional rhabdomyolysis" - so its admission criterion never fired and the
    report said KKM gives no management. The closest name wins (fewest extra
    words), then the fuller card. A generic one-word diagnosis never matches."""
    words = set(whole.split())
    if not words or (len(words) == 1 and (len(whole) < 5 or whole in indications._GENERIC)):
        return None
    cards = load()
    best = None
    for k, idxs in _names().items():
        kw = set(k.split())
        if not words <= kw:
            continue
        for idx in idxs:
            if not _population_fits(cards[idx].population, age, pregnant):
                continue
            score = (-(len(kw) - len(words)), len(cards[idx].items))
            if best is None or score > best[0]:
                best = (score, idx)
    return best


LINEAGE_MAX = 4


def lineage(card: Card, age: float | None = None, pregnant: bool = False,
            diagnosis: str = "") -> list[Card]:
    """The card and its broader conditions, most specific first: a STEMI
    card's items and then the ACS card's.

    Three ways a broader card is reached, because the extractor wrote `parents`
    for few cards (2026-11-15: 439 of 518 cards had no red flags of their own):

      - its declared parents;
      - IMPLIED parents - a card whose name is a shorter phrase inside this
        card's name: "dengue shock" belongs under "dengue" (the Dengue Fever
        card), "exertional rhabdomyolysis" under "rhabdomyolysis". The
        "Severe Dengue (Dengue Shock Syndrome)" report matched the five-item
        "dengue shock" card and so never saw the Dengue Fever card's warning
        signs, admission criteria or its NSAID and intramuscular-injection
        cautions - and told the reader KKM had none;
      - every other card the DIAGNOSIS ITSELF names ("Severe Dengue" is an
        alias of Dengue Fever)."""
    out = [card]
    ids = {card.id}

    def add(c: Card | None) -> None:
        if c is not None and c.id not in ids and _population_fits(c.population, age, pregnant):
            out.append(c)
            ids.add(c.id)

    for p in card.parents:
        add(lookup(p, age, pregnant))
    cards = load()
    implied: list[tuple[tuple, int]] = []
    for n in (card.name,) + card.aliases:
        words = _key(n).split()
        for size in range(len(words) - 1, 0, -1):
            for start in range(len(words) - size + 1):
                for idx in _names().get(" ".join(words[start:start + size]), ()):
                    implied.append(((size, len(cards[idx].items)), idx))
    for _, idx in sorted(implied, key=lambda x: x[0], reverse=True):
        add(cards[idx])
    if diagnosis:
        for k, idx in sorted(_phrases(diagnosis), key=lambda h: (-(h[0].count(" ") + 1), -len(cards[h[1]].items))):
            add(cards[idx])
    return out[:LINEAGE_MAX]


# ------------------------------------------------------------ patient state
def _stem(word: str) -> str:
    return word[:7] if len(word) >= 7 else word


def _state_words(state: str) -> set[str]:
    return {_stem(w) for w in indications._norm(state).split() if len(w) > 1}


def state_hit(phrases: tuple[str, ...], state: str) -> str | None:
    """The first phrase whose every word occurs in the patient state (stemmed:
    "hypotension" meets "hypotensive"), else None."""
    words = _state_words(state)
    for p in phrases:
        ws = [w for w in indications._norm(p).split() if len(w) > 1]
        if ws and all(_stem(w) in words for w in ws):
            return p
    return None


# G4 (2026-09-30): the shocked-STEMI report quoted a pharmaco-invasive
# sentence that "refers to STABLE patients". A sentence limited to stable,
# low-risk or mild cases never speaks for a patient in one of these states -
# whatever `unless` the extractor wrote.
_STABLE_ONLY = re.compile(
    r"\b(?:haemodynamically |hemodynamically |clinically )?stable patients?\b|\bin (?:haemodynamically )?stable\b|"
    r"\bpatients? who (?:are|is) (?:haemodynamically |hemodynamically )?stable\b|\blow[- ]risk patients?\b|"
    r"\bmild (?:cases?|disease|episodes?)\b|\buncomplicated\b", re.I)
UNSTABLE = ("shock", "hypotension", "unconscious", "reduced consciousness", "hypoxia")


def contradicts_state(sentence: str, state: str) -> bool:
    return bool(_STABLE_ONLY.search(sentence or "")) and state_hit(UNSTABLE, state) is not None


def applies(item: Item, state: str, age: float | None = None, pregnant: bool = False) -> bool:
    """The item's `when` is met (or empty) and no `unless` state is present."""
    if item.population and not _population_fits(item.population, age, pregnant):
        return False
    # The DOCUMENT's population too: a card that pools a condition's adult and
    # children's guidelines (Dengue Fever: the adult CPG, the children's CPG,
    # the Paediatric Protocols) handed a 6-year-old "adequate oral fluid intake
    # of two to three litres daily" from the adult CPG (2026-11-16). Same rule
    # as the context's population filter (population.allowed).
    if age is not None and item.title and not population.allowed({"cpg_title": item.title}, age):
        return False
    if contradicts_state(item.quote, state):
        return False
    if item.when and not state_hit(item.when, state):
        return False
    if item.unless and state_hit(item.unless, state):
        return False
    return True


# Clinical abbreviations and their spelled-out forms: one group, one thing.
# 2026-11-16: the card term "rl" did not meet the plan's "Ringer's Lactate",
# so the fluid regimen the model had already ordered was added a second time.
_TERM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("ns", "normal saline", "sodium chloride 0 9", "0 9 sodium chloride", "saline"),
    ("rl", "ringer", "ringers", "ringer s lactate", "ringers lactate", "lactated ringer", "hartmann"),
    ("gxm", "cross match", "cross matched", "crossmatch", "group and match", "group and cross match"),
    ("fbc", "full blood count", "complete blood count", "cbc"),
    ("lft", "liver function", "liver function test", "liver function tests"),
    ("rp", "renal profile", "buse", "bue", "urea and electrolytes", "serum electrolytes", "renal function"),
    ("abg", "vbg", "blood gas", "arterial blood gas", "venous blood gas"),
    ("ecg", "electrocardiogram", "cardiac monitor", "cardiac monitoring"),
    ("spo2", "pulse oximetry", "pulse oximeter", "oxygen saturation"),
    ("hct", "haematocrit", "hematocrit", "packed cell volume", "pcv"),
    ("cbg", "capillary blood glucose", "blood glucose", "dextrostix", "blood sugar"),
    ("ns1", "ns1 antigen", "dengue combo", "combo test", "dengue rapid combo"),
    ("io", "intraosseous"),
    ("ivf", "iv fluid", "intravenous fluid"),
    ("bladder catheter", "urinary catheter", "urine catheter", "indwelling catheter", "foley"),
    ("o2", "oxygen"),
    ("cxr", "chest x ray", "chest xray", "chest radiograph", "chest film"),
    ("tft", "tfts", "thyroid function", "thyroid function test", "thyroid function tests"),
    ("coagulation profile", "coagulation", "coagulation screen", "clotting screen", "clotting profile", "coag",
     "aptt", "pt aptt", "pt inr", "inr"),
)
_GROUP_OF: dict[str, tuple[str, ...]] = {}
for _g in _TERM_GROUPS:
    for _t in _g:
        _GROUP_OF.setdefault(" ".join(indications._norm(_t).split()), _g)


def _variants(term: str) -> list[str]:
    tn = " ".join(indications._norm(term).split())
    group = _GROUP_OF.get(tn)
    out = [tn]
    if group:
        out += [" ".join(indications._norm(g).split()) for g in group if g != term]
    return list(dict.fromkeys(o for o in out if len(o) >= 2))


_ANALYTES = frozenset({"lactate", "serum lactate"})
_PRODUCT_NAMES = re.compile(r"\bringer s lactate\b|\bringers lactate\b|\blactated ringer\w*|\bsodium lactate\b|"
                            r"\bcompound sodium lactate\b")


def present(item: Item, answer: str) -> bool:
    """The report already addresses this item: one of its terms - or the
    term's abbreviation or spelled-out form - occurs in the answer as a whole
    word (a trailing suffix allowed - "hyperkalaemi" meets "hyperkalaemia")."""
    # indications._norm on both sides: one spelling (haem/hem, oedema/edema),
    # punctuation gone.
    hay = " " + " ".join(indications._norm(answer).split()) + " "
    # A product named for an analyte is not the test: "Ringer's Lactate" made
    # "Blood gas and lactate" look ordered (2026-11-16). Masked for the
    # analyte only - the RL item itself must still find "Ringer's Lactate".
    masked = _PRODUCT_NAMES.sub(" ", hay)
    for t in item.terms:
        for tn in _variants(t):
            # A short term is an abbreviation and must stand alone: "ck" is
            # not "ckd", "af" is not "after".
            tail = r"(?![a-z0-9])" if len(tn) <= 3 else ""
            if re.search(rf"(?<![a-z0-9]){re.escape(tn)}{tail}", masked if tn in _ANALYTES else hay):
                return True
    return False


def present_specific(item: Item, answer: str) -> bool:
    """`present`, counting only terms specific enough to identify a condition:
    a one-word generic term ("shock", "failure", "bleeding") does not. On
    2026-11-16 the dengue complication "Plasma leakage leading to shock"
    (terms: vascular permeability, shock) matched the differential "Septic
    Shock" and moved it out of the differentials as a dengue complication."""
    terms = tuple(t for t in item.terms
                  if " " in t.strip() or (t.lower() not in indications._GENERIC and len(t) >= 3))
    return bool(terms) and present(replace_terms(item, terms), answer)


def replace_terms(item: Item, terms: tuple[str, ...]) -> Item:
    from dataclasses import replace  # noqa: PLC0415
    return replace(item, terms=terms)


# ------------------------------------------------- addressed, not just named
# `present` asks whether ANY term of an item occurs in the answer. Two kinds of
# item need more (dengue shock, 6 y, 2026-11-16 01:43):
#   - an item that lists several tests: "Renal, liver and coagulation
#     profiles" counted as ordered because LFT and BUSE were - no clotting
#     tests were ordered;
#   - an item that is about WHEN: "Reassess vitals, CRT, HCT, urine after
#     bolus", "HCT before and after each bolus" counted as done because a
#     baseline HCT was ordered once - the plan never repeated it.
_TIMED_LABEL = re.compile(
    r"\bafter\s+(?:each|every|the first|first|a|\d|bolus|fluid|resuscitation|treatment|dose|infusion|start|"
    r"transfusion|alteplase|thrombolysis|load|binder|antivenom|balloon)|\brepeat\w*|\bre-?assess\w*|\bre-?check\w*|"
    r"\bserial\w*|\bhourly\b|\bevery\s+\d|\bq\d+h\b|\bdaily\b|\bbefore and after\b|\btrend\w*|\bcontinuous\w*|"
    r"\bfrequent\w*", re.I)
# A plan row that says the measurement is repeated or kept up.
_TIMED_ROW = re.compile(
    r"\bafter\b|\brepeat\w*|\bre-?assess\w*|\bre-?check\w*|\bserial\w*|\bhourly\b|\bevery\b|\bq\d+h\b|"
    r"\b\d+\s*(?:-|–|to)\s*\d+\s*(?:hourly|h|hrs?|hours?)\b|\bcontinuous\w*|\buntil\b|"
    r"\bpost[- ]?(?:bolus|fluid|resuscitation)\b|\bfollowing\b|\bagain\b|\btrend\w*|\bfrequent\w*|"
    r"\bregular\w*|\bmonitor\w*|\bdaily\b|\bclosely\b|\bchart\w*", re.I)
_PART_SPLIT = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*", re.I)
_PART_ELEMENTS = ("investigation", "monitoring")
# A piece that qualifies the one before it rather than naming another test:
# "measure cTn, preferably hs-cTn", "FBC, e.g. with differential".
_QUALIFIER = re.compile(r"^(?:preferably|ideally|especially|or|e\.?g\.?|such as|including|if|when|unless|i\.?e\.?)\b",
                        re.I)
_CONDITIONAL_PIECE = re.compile(r"\b(?:if|when|unless|suspected|where indicated|as indicated)\b", re.I)
# Where a piece's test name ends: "CK-MB at first assessment" -> "CK-MB".
_PIECE_TAIL = re.compile(r"\s+(?:at|in|on|for|to|before|after|during|with|without|if|when|unless|within|as|"
                         r"from|of the)\b.*$", re.I)
# A head noun several pieces share: "renal, liver and coagulation PROFILES".
_SHARED_HEAD = frozenset({"profiles", "tests", "levels", "studies", "functions", "panels", "markers", "assays",
                          "screens", "serologies"})
# One ordered panel answers each analyte it reports: BUSE gives the urea and
# the electrolytes, a coagulation profile the PT and APTT.
_PANELS: tuple[tuple[tuple[str, ...], frozenset[str]], ...] = (
    (("buse", "bue", "rp", "renal profile", "renal function", "urea and electrolytes", "u e", "u&e"),
     frozenset("urea creatinine electrolytes electrolyte sodium potassium chloride bicarbonate renal kidney".split())),
    (("fbc", "full blood count", "complete blood count", "cbc"),
     frozenset("haemoglobin hemoglobin hb platelet platelets wbc white haematocrit hematocrit hct "
               "differential".split())),
    (("lft", "lfts", "liver function"),
     frozenset("alt ast alp ggt bilirubin albumin liver transaminases".split())),
    (("coagulation profile", "coagulation screen", "coag", "clotting screen", "clotting profile"),
     frozenset("pt aptt inr ptt fibrinogen coagulation clotting".split())),
    (("abg", "vbg", "blood gas"), frozenset("ph lactate bicarbonate base excess pco2 po2 gas".split())),
    (("tft", "tfts", "thyroid function"), frozenset("tsh ft4 t4 ft3 t3 thyroid".split())),
)


_PANEL_FILLER = frozenset("blood serum plasma level levels test tests profile profiles count function "
                          "functions baseline urgent stat".split())


def timed(item: Item) -> bool:
    """A monitoring or test item whose label is about timing or repetition."""
    return item.element in _PART_ELEMENTS and bool(_TIMED_LABEL.search(item.label))


def _timed_present(item: Item, answer: str) -> bool:
    """One row of the plan names the item AND says it is repeated or kept up.
    Rows are the answer's lines (the engine writes one per action / test)."""
    return any(present(item, row) and _TIMED_ROW.search(row) for row in (answer or "").split("\n"))


def parts(item: Item) -> list[tuple[str, tuple[str, ...]]]:
    """(label, terms) for each test an investigation item LISTS - "Renal,
    liver and coagulation profiles" -> renal / liver / coagulation - or []
    for an item about one thing. "or" and "/" never split: they name
    alternatives or one combined test ("Dengue combo test (NS1/IgM/IgG)"). A
    term belongs to the piece holding its first word; an abbreviation joins
    its spelled-out form's piece (lft -> liver function). Each part also
    answers to its own test name from the label ("CK-MB" in "CK-MB at first
    assessment"). Monitoring lists are not split: "vital signs" in a plan
    covers heart rate and BP without naming them."""
    if item.element != "investigation" or timed(item):
        return []
    pieces = [p.strip() for p in _PART_SPLIT.split(re.sub(r"\([^)]*\)", " ", item.label)) if p.strip()]
    # A conditional piece ("fT4 if abnormal") is not required up front.
    pieces = [p for p in pieces if not _QUALIFIER.match(p) and not _CONDITIONAL_PIECE.search(p)]
    if len(pieces) < 2:
        return []
    words = [set(indications._norm(_PIECE_TAIL.sub("", p)).split()) for p in pieces]
    owner: dict[str, int] = {}
    for t in item.terms:
        first = (indications._norm(t).split() or [""])[0]
        for k, ws in enumerate(words):
            if first and first in ws:
                owner[t] = k
                break
    for t in item.terms:
        if t in owner:
            continue
        kin = {" ".join(indications._norm(v).split()) for v in _variants(t)}
        for other, k in list(owner.items()):
            if " ".join(indications._norm(other).split()) in kin:
                owner[t] = k
                break
    groups: dict[int, list[str]] = {}
    for t, k in owner.items():
        groups.setdefault(k, []).append(t)
    if len(groups) < 2:
        return []
    # A one-word piece ("Renal") borrows a SHARED plural head noun from the
    # last piece ("coagulation profiles") so a missing part reads as a test;
    # an abbreviation ("ECG") never does.
    last = pieces[-1].split()
    head = last[-1] if len(last) > 1 and last[-1].lower() in _SHARED_HEAD else ""
    out = []
    for k in sorted(groups):
        p = pieces[k]
        label = f"{p} {head}" if head and len(p.split()) == 1 and not p.isupper() else p
        name = _PIECE_TAIL.sub("", p).strip()
        terms = tuple(groups[k]) + ((name.lower(),) if len(name) >= 3 and name.lower() not in groups[k] else ())
        out.append((label[:1].upper() + label[1:], terms))
    return out


def _panel_covers(terms: tuple[str, ...], answer: str) -> bool:
    """An ordered panel reports every one of these analytes."""
    words = {w for t in terms for w in indications._norm(t).split()} - _PANEL_FILLER
    for names, analytes in _PANELS:
        if words and words <= analytes and present(Item("x", "", names, (), (), False, "any", "", "", "", "", "",
                                                        None, "", False), answer):
            return True
    return False


def unmet(item: Item, answer: str) -> Item | None:
    """None when the answer addresses `item`; otherwise the item - or, for an
    item listing several tests, a copy narrowed to the tests still missing
    (same verbatim quote, label naming only those tests)."""
    if not present(item, answer):
        # A panel the plan orders can answer an item that names its analytes
        # ("Urea and electrolytes" beside BUSE, "PT and APTT" beside a
        # coagulation profile).
        listed = parts(item)
        if (listed and all(present(replace_terms(item, t), answer) or _panel_covers(t, answer) for _, t in listed)) \
                or (not listed and not timed(item) and _panel_covers(item.terms, answer)):
            return None
        return item
    if timed(item):
        return None if _timed_present(item, answer) else item
    missing = [(label, terms) for label, terms in parts(item)
               if not present(replace_terms(item, terms), answer) and not _panel_covers(terms, answer)]
    if not missing:
        return None
    from dataclasses import replace  # noqa: PLC0415
    names = [label for label, _ in missing]
    label = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1].lower()
    return replace(item, label=label, terms=tuple(t for _, ts in missing for t in ts))


# ----------------------------------------------------------------- queries
def _dedupe(items: list[Item]) -> list[Item]:
    seen, out = set(), []
    for i in items:
        key = (i.element, frozenset(i.terms))
        if key in seen:
            continue
        seen.add(key)
        out.append(i)
    return out


def _rank(i: Item) -> tuple:
    # KKM before non-KKM, a condition-specific sentence before a general one.
    return (i.external, not i.core, len(i.quote))


# Run of 2026-10-01 (shocked STEMI, HR 124): the ACS card's bradycardia and VF
# algorithm lines - pacing, magnesium, defibrillation, glucagon "if ...
# overdose" - were listed as missing because the extractor marked them core
# with no `when`. A quote that states its own condition is conditional; a
# quote whose surrounding text names a patient state the patient does not
# have belongs to that state.
_CONDITIONAL = re.compile(
    r"\bif\b|\bwhen\b|\bin (?:patients|those|cases|adults|children) (?:with|who)\b|\bunstable\b|"
    r"\boverdose\b|\bpoisoning\b|\bunless\b", re.I)
# A subgroup named by its abbreviation: "In CKD patients presenting with STEMI".
_SUBGROUP = re.compile(r"\b[Ii]n [A-Z]{2,5}s? patients\b|\bpatients with [A-Z]{2,5}s?\b")
STATE_CUES = (
    "bradycardia", "av block", "heart block", "asystole", "cardiac arrest", "pulseless",
    "ventricular fibrillation", "vf", "ventricular tachycardia", "vt", "torsades", "svt",
    "atrial fibrillation", "broad complex", "wide complex", "narrow complex", "overdose", "poisoning",
    "seizure", "hypoglycaemia", "hyperkalaemia", "pregnan", "anaphylaxis",
)


def foreign_states(text: str, state: str) -> list[str]:
    """The patient-state cues in `text` that this patient's state lacks."""
    low = " " + re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()) + " "
    st = " " + re.sub(r"[^a-z0-9 ]+", " ", (state or "").lower()) + " "
    return [c for c in STATE_CUES if f" {c}" in low and f" {c}" not in st]


_INSTRUCTION = re.compile(
    r"\b(?:give|giving|administer\w*|start|initiate|commence|consider|perform|repeat|monitor\w*|use|check|"
    r"send|obtain|refer|admit|treat|insert|apply|should|must|recommended|undergo|titrate|secure|establish|stabili[sz]e|resuscitate|transfuse|prepare|measured?|(?:re-?)?assess\w*|"
    r"is the \w+ of choice|first[- ]line)\b", re.I)
_DOSE = re.compile(r"\d\s*(?:mg|mcg|ug|µg|g\b|ml|units?|iu|mmol)", re.I)


PROHIBITIVE = re.compile(
    r"\bavoid\w*|\bdo not\b|\bdon't\b|\bnever\b|\bmust not\b|\bshould not\b|contraindicat\w*|\bnot recommended\b|"
    r"\bnot indicated\b", re.I)


def contradicted(item: Item, avoid: list[Item]) -> Item | None:
    """An applicable KKM "avoid" item that names what `item` would give -
    "Initiate dopamine infusion" beside "Dopamine should be avoided ... in
    cardiogenic shock" (2026-10-01). The avoid sentence wins."""
    if item.element == "avoid":
        return None
    for a in avoid:
        # Only a sentence that FORBIDS vetoes a treatment. "use of large amount
        # of ns also can give rise to hyperchloremic acidosis" is a caution to
        # read; it removed the dengue crystalloid bolus from the checklist
        # (2026-11-16).
        if not PROHIBITIVE.search(a.quote):
            continue
        if any(t for t in a.terms if len(t) >= 4 and (t in item.terms or present(
                Item("x", "", (t,), (), (), False, "any", "", "", "", "", "", None, "", False),
                f"{item.label} {item.quote}"))):
            return a
    return None


def checklist(cards: list[Card], state: str, age: float | None, pregnant: bool = False,
              limit: int = 20, context=None) -> list[Item]:
    """The core first-hours items (investigation, treatment, monitoring) that
    apply to this patient. `context(item)` returns the text around the item's
    quote in its chunk, for the state-cue test."""
    def unconditional(i: Item) -> bool:
        if not i.when and (_CONDITIONAL.search(f"{i.label} {i.quote}") or _SUBGROUP.search(i.quote)):
            return False
        around = context(i) if context else ""
        return not foreign_states(f"{i.label} {i.quote} {around}", state)

    def instructs(i: Item) -> bool:
        # A heading ("TIMI RISK SCORE FOR UA/NSTEMI") is not an instruction; a
        # list of tests may be one.
        return i.element == "investigation" or bool(_INSTRUCTION.search(i.quote) or _DOSE.search(i.quote))

    avoid = [i for c in cards for i in c.of("avoid") if applies(i, state, age, pregnant)]
    items = [i for c in cards for i in c.items
             if i.element in CHECKLIST_ELEMENTS and i.core and i.setting in ED_SETTINGS
             and applies(i, state, age, pregnant) and unconditional(i) and instructs(i)
             and contradicted(i, avoid) is None]
    items.sort(key=_checklist_rank)
    return _dedupe(items)[:limit]


_ELEMENT_ORDER = {"treatment": 0, "investigation": 1, "monitoring": 2}


def _checklist_rank(i: Item) -> tuple:
    """KKM first, core first, unconditional before "if HCT is low ..." lines,
    then treatment, test, monitoring - the order a first-hour plan is written
    in. Until 2026-11-16 the shortest quotes came first, and the 12-item cut
    dropped the dengue combo test for a lower-value monitoring line."""
    return (i.external, not i.core, bool(_CONDITIONAL.search(i.quote)), _ELEMENT_ORDER.get(i.element, 3),
            len(i.quote))


def gaps(cards: list[Card], answer: str, state: str, age: float | None, pregnant: bool = False,
         limit: int = 10, context=None) -> list[Item]:
    """The checklist items the answer does not address (`unmet`): a listed
    test still missing comes back narrowed to that test."""
    out = []
    for i in checklist(cards, state, age, pregnant, context=context):
        u = unmet(i, answer)
        if u is not None:
            out.append(u)
    return out[:limit]


_ICU = re.compile(r"\b(?:ICU|intensive care|HDU|high[- ]dependency|critical care|CCU|coronary care)\b", re.I)
_ADMIT_WORD = re.compile(r"\badmi(?:t|ts|tted|ssion)\b|\bhospitali[sz]", re.I)


def admission(cards: list[Card], state: str, age: float | None, pregnant: bool = False
              ) -> tuple[Item, str, str] | None:
    """(item, target disposition, what met it) for the strongest admission
    criterion this patient meets. A conditional criterion needs its `when` in
    the patient state; an unconditional one must be marked core by the
    extractor AND say "admit" in its own words."""
    best = None
    for c in cards:
        for i in c.of("admission"):
            if not _ADMIT_WORD.search(i.quote) and not _ICU.search(i.quote):
                continue
            if i.population and not _population_fits(i.population, age, pregnant):
                continue
            if age is not None and i.title and not population.allowed({"cpg_title": i.title}, age):
                continue
            if i.unless and state_hit(i.unless, state):
                continue
            if i.when:
                hit = state_hit(i.when, state)
                if not hit:
                    continue
            elif i.core and _ADMIT_WORD.search(i.quote):
                hit = f"the diagnosis itself ({c.name})"
            else:
                continue
            target = "ADMIT_ICU_HDU" if _ICU.search(i.quote) else "ADMIT_WARD"
            key = (target == "ADMIT_ICU_HDU", not i.external, bool(i.when))
            if best is None or key > best[0]:
                best = (key, (i, target, hit))
    return best[1] if best else None


def complications(cards: list[Card], state: str, age: float | None, pregnant: bool = False,
                  plan: str = "") -> list[Item]:
    # "Contraindications to fibrinolytic therapy" was filed as a complication by
    # the extractor (2026-10-01): a contraindication list is not a danger sign.
    items = [i for c in cards for i in c.of("complication") if applies(i, state, age, pregnant)
             and not re.search(r"contraindicat", f"{i.label} {i.quote}", re.I)
             and not instruction_only(i.quote) and not precondition_unmet(i.quote, f"{state} {plan}")]
    items.sort(key=_rank)
    return _dedupe(items)


# 2026-11-16 (dengue shock, 6 y): the red flags gained "hypocalcaemia is common
# following large amount of blood transfusion" (no transfusion given) and
# "Frequent glucose monitoring should be carried out ..." (an instruction).
_PRECONDITION = re.compile(
    r"\b(?:following|after|post[- ]?)\s+(?:an?\s+|the\s+)?(?:(?:large|massive|excessive)\s+)?"
    r"(?:(?:amounts?|volumes?|quantities)\s+of\s+)?([a-z]+(?:\s+[a-z]+)?)", re.I)
_INSTRUCTION_ONLY = re.compile(
    r"\b(?:should|must|need to) be (?:carried out|monitored|done|checked|maintained|measured|performed|"
    r"given|started|corrected)\b|\bmonitoring should\b", re.I)
_DANGER = re.compile(r"\b(?:may (?:lead|cause|result|develop|occur|indicate)|can (?:lead|cause|result)|"
                     r"leads? to|results? in|is (?:common|associated)|complicat\w*|risk of|life[- ]threatening|"
                     r"early sign|is a sign)\b", re.I)


def instruction_only(quote: str) -> bool:
    """A sentence that tells the reader what to DO and names no danger."""
    return bool(_INSTRUCTION_ONLY.search(quote or "")) and not _DANGER.search(quote or "")


def precondition_unmet(quote: str, context: str) -> bool:
    """The complication follows an event ("following ... blood transfusion")
    that neither the patient's state nor the plan contains."""
    m = _PRECONDITION.search(quote or "")
    if not m:
        return False
    words = [w for w in re.findall(r"[a-z]{4,}", m.group(1).lower())]
    ctx = (context or "").lower()
    return bool(words) and not any(w[:6] in ctx for w in words)


def cautions(cards: list[Card], state: str, age: float | None, pregnant: bool = False) -> list[Item]:
    # First-hours cautions only: "a maintenance aspirin dose of 300-325 mg
    # daily ..." is outpatient advice (2026-10-01).
    items = [i for c in cards for i in c.of("avoid") if applies(i, state, age, pregnant)
             and i.setting in ED_SETTINGS and not foreign_states(f"{i.label} {i.quote}", state)]
    # A "do not give X" sentence filed under treatment by the extractor is
    # still a caution: the Dengue Fever card holds "Do not take medicine like
    # non-steroidal anti-inflammatory drugs" and "Steroids should be avoided"
    # as treatment items (2026-11-15).
    items += [i for c in cards for i in c.of("treatment")
              if _PROHIBITS.search(i.quote) and applies(i, state, age, pregnant)
              and i.setting in ED_SETTINGS and not foreign_states(f"{i.label} {i.quote}", state)]
    items.sort(key=lambda i: (not is_medicine_caution(i),) + _rank(i))
    return _dedupe(items)


_PROHIBITS = re.compile(
    r"\b(?:do not|don't|never|must not|should not)\b[^.]{0,40}\b(?:give|take|prescribe|use|administer|insert)\b|"
    r"\bshould be avoided\b|\bmust be avoided\b|\bis contraindicated\b|\bnot recommended\b|\bavoid(?:ed|ance)? (?:of )?"
    r"(?:non-?steroidal|nsaid|aspirin|ibuprofen|intramuscular|im injection|steroid)", re.I)
# What makes a caution about something a clinician GIVES or DOES to the patient
# - a medicine, a route, a fluid, a blood product, a procedure - rather than
# how to monitor or interpret.
_MEDICINE_CAUTION = re.compile(
    r"nsaid|non-?steroidal|anti-?inflammatory|aspirin|acetylsalicylic|ibuprofen|mefenamic|diclofenac|"
    r"intramuscular|\bim\b injection|injection|steroid|antibiotic|heparin|anticoagul|starch|colloid|"
    r"glucose-containing|saline|fluid|transfus|platelet|plasma|catheter|cannulation|intubation|"
    r"nasogastric|drain|tap|invasive procedure|sedat|opioid|morphine|bicarbonate", re.I)


def is_medicine_caution(item: Item) -> bool:
    return bool(_MEDICINE_CAUTION.search(f"{item.label} {item.quote}"))


# A dose sentence has a PURPOSE. On 2026-10-01 a 1 mg/kg treatment dose of
# enoxaparin was called "the general range" beside "enoxaparin 40mg OD ...
# until the patient is ambulant" - a prophylaxis dose.
_PURPOSE = (
    ("prophylaxis", re.compile(r"prophyla\w*|prevent\w* of (?:dvt|vte|thrombo)|until (?:the patient is )?ambulant", re.I)),
    ("maintenance", re.compile(r"\bmaintenance\b|long[- ]term|daily thereafter", re.I)),
)
_TREATMENT_CUE = re.compile(r"\bloading\b|\bstat\b|\bbolus\b|\binitial\w*|\btreatment of\b|\bacute\b", re.I)


def purpose_mismatch(sentence: str, stated: str) -> bool:
    """The sentence states a dose for a purpose (prophylaxis, maintenance)
    the recommendation does not mention - and names no treatment dose."""
    if _TREATMENT_CUE.search(sentence or ""):
        return False
    return any(rx.search(sentence or "") and not rx.search(stated or "") for _, rx in _PURPOSE)


def has_dose(cards: list[Card], drug_terms: set[str], stated: str = "", age: float | None = None) -> Item | None:
    """A treatment item that names this drug and carries a dose for the same
    purpose as the recommendation - from a document written for this
    patient's age group when the age is known."""
    for c in cards:
        for i in c.of("treatment"):
            if age is not None and i.title and not population.allowed({"cpg_title": i.title}, age):
                continue
            if (any(t in drug_terms for t in i.terms) and _DOSE.search(i.quote)
                    and not purpose_mismatch(i.quote, stated)):
                return i
    return None


# ---------------------------------------------------------------- coverage
_REQUIRED = {
    "emergency": ("red_flag", "investigation", "treatment", "admission", "monitoring"),
    "urgent": ("red_flag", "investigation", "treatment", "admission"),
    "routine": ("investigation", "treatment", "referral"),
    "chronic": ("treatment", "referral"),
}


def silent_elements(cards: list[Card]) -> list[str]:
    """Elements this condition needs an answer for that no KKM sentence gives:
    the report states them as gaps instead of letting the model fill them."""
    if not cards:
        return []
    need = _REQUIRED.get(cards[0].acuity, _REQUIRED["urgent"])
    have = {i.element for c in cards for i in c.items if not i.external}
    return [el for el in need if el not in have]
