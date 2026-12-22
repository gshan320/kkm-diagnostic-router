"""Drug-condition and drug-drug contraindication checks.

Why this exists
---------------
On a shocked inferior STEMI with V4R elevation and sildenafil taken 12 hours
earlier, the model recommended sublingual GTN. Both contraindications - the
PDE5 inhibitor and the RV infarct - were stated in the intake AND present in
the retrieved guideline text. Retrieval worked; nothing read it.

The recommendation also arrived as an *immediate action*, not a drug entry, so
any check that only inspects `drug_recommendations` would have missed it. This
module scans actions, investigations and drugs alike.

Design
------
Rules are readable, auditable statements with a written clinical reason, in the
same spirit as red_flags.py and _enforce_mts_level: clinical safety is enforced
in code, not requested in a prompt. Prompts were measured not to hold.

Nothing is ever deleted from the model's output. A finding annotates it, so a
clinician sees both the recommendation and the objection and decides. Silently
removing a recommendation would hide a model failure rather than expose it.

Severity
--------
ABSOLUTE - giving this drug to this patient is expected to cause harm.
CAUTION  - defensible in some circumstances, but must be a deliberate decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    name: str
    drugs: tuple[str, ...]      # matched against the recommendation text
    when: tuple[str, ...]       # matched against the clinical context; ANY hit fires
    severity: str               # "ABSOLUTE" | "CAUTION"
    reason: str
    unless: tuple[str, ...] = ()  # context that legitimately permits it
    # Also tested against the medicines the patient ALREADY takes: an acute
    # state (low BP, shock, bleeding, AKI) that makes the next dose harmful.
    review_home: bool = False
    # Reported as one row naming every drug it touches, not a row per drug.
    one_row: bool = False


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    where: str        # "action 2" / "drug: Aspirin"
    item: str
    trigger: str      # the phrase in the intake that fired it
    reason: str


# ---------------------------------------------------------------------------
# Drug-class vocabularies. Generic names as used in the FUKKM and the CPGs,
# plus the abbreviations clinicians actually write.
# ---------------------------------------------------------------------------
NITRATES = (r"\bGTN\b", r"glyceryl\s+trinitrate", r"nitroglycerin", r"isosorbide",
            r"\bnitrate", r"\bISDN\b", r"\bISMN\b")
BETA_BLOCKERS = (r"\bmetoprolol", r"\bbisoprolol", r"\batenolol", r"\bcarvedilol",
                 r"\bpropranolol", r"\blabetalol", r"\bnebivolol", r"\bsotalol",
                 r"beta[- ]?blocker", r"\bB[- ]?blocker\b")
ANTIPLATELETS = (r"\baspirin", r"acetylsalicylic", r"\bclopidogrel", r"\bticagrelor",
                 r"\bprasugrel", r"\bdipyridamole")
ANTICOAGULANTS = (r"\bwarfarin", r"\bheparin", r"\benoxaparin", r"\bdabigatran",
                  r"\brivaroxaban", r"\bapixaban", r"\bedoxaban", r"\bfondaparinux",
                  r"\bDOAC\b", r"\bNOAC\b", r"\bLMWH\b")
# The oral subset. Parenteral anticoagulation (heparin, enoxaparin,
# fondaparinux) is standard ACS care alongside dual antiplatelets; only an
# ORAL anticoagulant makes "triple therapy". Found 2026-09-30: the triple-
# therapy caution fired on heparin in a shocked STEMI.
ORAL_ANTICOAGULANTS = (r"\bwarfarin", r"\bdabigatran", r"\brivaroxaban", r"\bapixaban", r"\bedoxaban",
                       r"\bDOAC\b", r"\bNOAC\b", r"oral anticoagula")
THROMBOLYTICS = (r"\balteplase", r"\bstreptokinase", r"\btenecteplase", r"\breteplase",
                 r"thrombolys\w+", r"fibrinolys\w+", r"fibrinolytic")
NSAIDS = (r"\bibuprofen", r"\bdiclofenac", r"mefenamic", r"\bnaproxen", r"\bketorolac",
          r"\bindomethacin", r"\bcelecoxib", r"\bNSAID", r"non[- ]steroidal anti[- ]?inflammat")
ACE_ARB = (r"\benalapril", r"\bcaptopril", r"\blisinopril", r"\bperindopril", r"\bramipril",
           r"\blosartan", r"\bvalsartan", r"\btelmisartan", r"\birbesartan",
           r"\bACE[- ]?inhibitor", r"\bARB\b")
STATINS = (r"\bsimvastatin", r"\batorvastatin", r"\brosuvastatin", r"\blovastatin", r"\bstatin\b")
TETRACYCLINES = (r"\bdoxycycline", r"\btetracycline", r"\bminocycline")
QUINOLONES = (r"\bciprofloxacin", r"\blevofloxacin", r"\bmoxifloxacin", r"\bofloxacin")
SEDATIVES = (r"\bmorphine", r"\bmidazolam", r"\bdiazepam", r"\bfentanyl", r"\bpethidine",
             r"\blorazepam", r"\bpropofol", r"\bopioid", r"\bsedati")
RATE_LIMITING_CCB = (r"\bverapamil", r"\bdiltiazem")
VASODILATING_CCB = (r"\bamlodipine", r"\bnifedipine", r"\bfelodipine", r"\blercanidipine", r"\bnicardipine")
OTHER_ANTIHYPERTENSIVES = (r"\bhydralazine", r"\bprazosin", r"\bterazosin", r"\bdoxazosin", r"\bmethyldopa",
                           r"\bminoxidil", r"thiazide", r"\bindapamide", r"\bsacubitril")
# A bare "eGFR" fired on every recorded value, "eGFR 90" included. An eGFR of
# 30-59 is stated to the rules as "renal impairment" (schemas.modifier_lines).
_LOW_EGFR = r"\beGFR\s*(?:of|is|:|=|<)?\s*[1-5]?\d(?:\.\d+)?(?![\d.])"

# --------------------------------------------------------- aortic dissection
# How sure the record is decides how hard the rule acts, so `dissection_evidence`
# states it in one of these phrases and the rules match the phrase. The words
# "aortic dissection" alone would not do: a model lists it as a differential of
# most chest pain, and blocking aspirin on that would harm real infarcts.
DISSECTION_NAMED = "aortic dissection is suspected or diagnosed"
DISSECTION_SIGNS = "signs of aortic dissection recorded"
DISSECTION_LISTED = "aortic dissection not yet excluded"

_AORTIC = re.compile(r"\baort\w*[^.;,]{0,25}\bdissect\w*|\bdissect\w*[^.;,]{0,25}\baort\w*|"
                     r"\bacute aortic syndrome\b|\bstanford (?:type )?[ab]\b", re.I)
_DISSECTION = re.compile(r"\bdissect(?:ion|ing)\b", re.I)
# KKM treats a carotid or vertebral dissection WITH antiplatelets (Ischaemic
# Stroke CPG p111), and "dissecting forceps" are an instrument.
_OTHER_DISSECTION = re.compile(r"carotid|vertebral|cervical|cerebral|intracranial|coronary|arter(?:y|ial)|"
                               r"forceps|blunt|lymph|surgical", re.I)
_EXCLUDED = re.compile(r"\b(?:excluded|ruled out|unlikely)\b", re.I)
_STILL_OPEN = re.compile(r"\b(?:cannot|can't|could not|to|until|before|must|should|needs?|pending)\s+(?:\w+\s+){0,3}"
                         r"(?:excluded|ruled out)\b", re.I)
_IN_THE_PAST = re.compile(r"\b(?:previous|prior|old|past|history of|repaired|family history|father|mother|brother|"
                          r"sister|sibling|parent)\b[^.;,]{0,40}$", re.I)
_REPAIRED = re.compile(r"^[^.;,]{0,15}\brepair", re.I)
# In a DIAGNOSIS: "ACS, rule out aortic dissection" is a suspicion beside another diagnosis.
_HEDGED = re.compile(r"\b(?:rule out|exclude|excluding|r/o|vs\.?|versus|or|differential|consider)\b[^.;]{0,30}$|"
                     r"^[^.;]{0,20}\b(?:to be excluded|not excluded)\b", re.I)

_TRUNK = re.compile(r"\bchest\b|\bback\b|scapul|stern|abdom|epigastr", re.I)
_TEARING = re.compile(r"\b(?:tearing|ripping|shearing)\b", re.I)
_DIFFER = r"\b(?:unequal|asymmetric\w*|differ\w*|discrepan\w*)\b"
_PULSES = r"\b(?:pulses|radials|(?:radial|femoral|brachial|carotid) pulse)\b"
_UNEQUAL = re.compile(rf"pulse deficit|radio-?(?:radial|femoral) delay|"
                      rf"{_DIFFER}[^.;,]{{0,30}}{_PULSES}|{_PULSES}[^.;,]{{0,30}}{_DIFFER}", re.I)
# "Pain in both arms, different from his usual angina" is not a pressure difference.
_ARMS_DIFFER = re.compile(rf"{_DIFFER}[^.;]{{0,40}}\barms\b|\barms\b[^.;]{{0,40}}{_DIFFER}", re.I)
_PRESSURE = re.compile(r"\bS?BP\b|pressure|systolic", re.I)
_EYE = re.compile(r"\beyes?\b|lacrimat", re.I)
_MEDIASTINUM = re.compile(r"\bwiden\w*\s+(?:\w+\s+)?mediastin\w*|\bmediastin\w*[^.;,]{0,15}\bwiden\w*", re.I)
_ARM_BP = re.compile(r"\b(right|left|R|L)\s+arm\b\D{0,15}(\d{2,3})\s*/\s*\d{2,3}|"
                     r"(\d{2,3})\s*/\s*\d{2,3}\s*(?:mmHg)?\s*\(?(?:on |in )?(?:the )?(right|left|R|L)\s+arm\b", re.I)


def _aortic_mentions(text: str) -> list[tuple[int, int]]:
    """Where `text` names an AORTIC dissection. A bare "dissection" counts
    unless the words around it name another artery or an instrument."""
    out = [m.span() for m in _AORTIC.finditer(text)]
    for m in _DISSECTION.finditer(text):
        if any(s <= m.start() < e for s, e in out):
            continue
        if not _OTHER_DISSECTION.search(text[max(0, m.start() - 30):m.end() + 20]):
            out.append(m.span())
    return out


def _dissection_signs(sentences: list[str], text: str) -> str:
    """The recorded finding that points to a dissection, or ""."""
    for s in sentences:
        if _TEARING.search(s) and _TRUNK.search(s) and not _EYE.search(s):
            return "tearing chest or back pain"
        if _UNEQUAL.search(s) or (_ARMS_DIFFER.search(s) and _PRESSURE.search(s)):
            return "unequal pulses or arm blood pressures"
        if _MEDIASTINUM.search(s):
            return "widened mediastinum"
    arms: dict[str, float] = {}
    for m in _ARM_BP.finditer(text):
        arms[(m.group(1) or m.group(4))[0].lower()] = float(m.group(2) or m.group(3))
    if len(arms) == 2 and abs(arms["r"] - arms["l"]) > 20:
        return "systolic pressures more than 20 mmHg apart between the arms"
    return ""


def dissection_evidence(intake: str, primary: str, considered: str) -> str:
    """One of the three phrases above, or "". `intake` is what was recorded,
    with its negated clauses already removed; `primary` the working diagnosis;
    `considered` the model's differentials and red flags.

    An intake that says the dissection was excluded settles it, unless the
    report itself diagnoses one. The intake outranks the model: tearing pain in
    a plan for a heart attack is the case this exists for."""
    spans = [] if _EXCLUDED.search(primary) and not _STILL_OPEN.search(primary) else _aortic_mentions(primary)
    if any(not _HEDGED.search(primary[:s]) and not _HEDGED.search(primary[e:]) for s, e in spans):
        return DISSECTION_NAMED
    sentences = re.split(r"[.;\n]+", intake)
    past = excluded = False
    for sent in sentences:
        for s, e in _aortic_mentions(sent):
            if _EXCLUDED.search(sent) and not _STILL_OPEN.search(sent):
                excluded = True
            elif _IN_THE_PAST.search(sent[:s]) or _REPAIRED.search(sent[e:]):
                past = True
            else:
                return DISSECTION_NAMED
    if excluded:
        return ""
    signs = "named beside the working diagnosis" if spans else _dissection_signs(sentences, intake)
    if signs:
        return f"{DISSECTION_SIGNS} ({signs})"
    return DISSECTION_LISTED if past or _aortic_mentions(considered) else ""


# ---------------------------------------------------------- internal bleeding
# 2026-12-22: with "suspected internal bleeding" chosen in the intake, aspirin
# passed. The active-bleeding rule looks for "active bleeding" or "haemorrhage",
# and the option's wording has neither. rag_engine._bleeding states what was
# RECORDED in these phrases; a ruptured aneurysm the model merely lists as a
# differential must not take aspirin from an infarct.
INTERNAL_BLEEDING = "internal bleeding suspected or recorded"
BLEEDING_DISORDER = "expanding haematoma or bleeding disorder recorded"

# Class words as well as names: "start anticoagulation".
_BLOOD_THINNERS = ANTIPLATELETS + ANTICOAGULANTS + (r"\banticoagula\w*", r"\bantiplatelet", r"\bDAPT\b", r"\bP2Y12\b")


RULES: tuple[Rule, ...] = (
    # ---------------------------------------------------------- cardiovascular
    Rule("nitrate_with_pde5_inhibitor", NITRATES,
         (r"\bsildenafil", r"\btadalafil", r"\bvardenafil", r"phosphodiesterase", r"\bPDE5\b",
          r"\bviagra", r"\bcialis"),
         "ABSOLUTE",
         "Nitrate given after a PDE5 inhibitor causes profound, refractory hypotension. "
         "The interaction persists 24h for sildenafil/vardenafil and up to 48h for tadalafil."),
    Rule("nitrate_in_rv_infarction", NITRATES,
         (r"right ventricular infarct", r"\bRV infarct", r"\bV4R\b", r"right[- ]sided lead"),
         "ABSOLUTE",
         "The right ventricle is preload-dependent in RV infarction. Nitrate-induced "
         "venodilatation drops preload and can precipitate irreversible hypotension."),
    Rule("nitrate_in_hypotension", NITRATES,
         (r"\bhypotension\b", r"\bcardiogenic shock", r"\bshocked\b", r"systolic below"),
         "ABSOLUTE",
         "Nitrates lower blood pressure further in an already hypotensive patient.", review_home=True),
    Rule("antihypertensive_in_hypotension",
         ACE_ARB + VASODILATING_CCB + RATE_LIMITING_CCB + OTHER_ANTIHYPERTENSIVES,
         (r"\bhypotension\b", r"\bcardiogenic shock", r"\bshocked\b", r"systolic below"),
         "ABSOLUTE",
         "Blood-pressure-lowering medicine in an already hypotensive patient deepens the "
         "hypotension.", review_home=True),
    Rule("opioid_in_hypotension", (r"\bmorphine", r"\bpethidine"),
         (r"\bhypotension\b", r"\bcardiogenic shock", r"\bshocked\b", r"systolic below"),
         "CAUTION",
         "Morphine and pethidine release histamine and lower blood pressure further. The ACS "
         "guideline (p125) withholds morphine at a systolic of 90 mmHg or below, and p95 "
         "lists titrated fentanyl when hypotension is a concern."),
    Rule("beta_blocker_in_shock_or_bradycardia", BETA_BLOCKERS,
         (r"cardiogenic shock", r"\bhypotension\b", r"\bbradycardia\b", r"\bAV block",
          r"acute heart failure", r"pulmonary o?edema", r"decompensated"),
         "ABSOLUTE",
         "Beta-blockade worsens cardiogenic shock, bradycardia and acute decompensated "
         "heart failure by further reducing rate and contractility.", review_home=True),
    Rule("beta_blocker_in_obstructive_airway_disease", BETA_BLOCKERS,
         (r"\basthma\b", r"bronchospasm", r"\bwheez", r"\bCOPD\b", r"chronic obstructive"),
         "CAUTION",
         "Non-selective beta-blockade can precipitate bronchospasm. If a beta-blocker is "
         "genuinely indicated, a cardioselective agent must be chosen deliberately."),
    Rule("rate_limiting_ccb_with_beta_blocker", RATE_LIMITING_CCB,
         (r"beta[- ]?blocker", r"\bmetoprolol", r"\bbisoprolol", r"\batenolol",
          r"\bbradycardia\b", r"\bAV block", r"heart failure"),
         "ABSOLUTE",
         "Verapamil or diltiazem combined with a beta-blocker, or given in bradycardia or "
         "heart failure, risks severe bradycardia, AV block and asystole."),

    # ------------------------------------------------------------- bleeding risk
    Rule("antithrombotic_in_active_bleeding", ANTIPLATELETS + ANTICOAGULANTS + THROMBOLYTICS,
         (r"active bleeding", r"\bhaemorrhag", r"\bhemorrhag", r"\bmelaena", r"\bmelena",
          r"haematemesis", r"\bGI bleed", r"gastrointestinal bleed", r"variceal"),
         "ABSOLUTE",
         "Antiplatelet, anticoagulant and thrombolytic therapy all worsen active bleeding.",
         review_home=True),
    Rule("thrombolysis_when_haemorrhage_possible", THROMBOLYTICS,
         (r"intracerebral haemorrhage", r"\bICH\b", r"haemorrhagic stroke", r"subarachnoid",
          r"head injury", r"head trauma", r"recent surgery", r"\bwarfarin", r"\bINR\b"),
         "ABSOLUTE",
         "Thrombolysis into an intracranial or surgical bleed is catastrophic. Haemorrhagic "
         "stroke must be excluded by imaging before any fibrinolytic is given."),
    Rule("antithrombotic_in_internal_bleeding", _BLOOD_THINNERS + THROMBOLYTICS,
         (INTERNAL_BLEEDING + r" \([^)]*\)",),
         "ABSOLUTE",
         "These medicines make bleeding worse. Hold them until bleeding is excluded or controlled and a senior "
         "decides. KKM prints active bleeding as an absolute contraindication for fibrinolysis (ACS p171); for "
         "blood thinners this is general medical practice.", review_home=True),
    # The option covers two states, one of them not bleeding: a caution.
    Rule("antithrombotic_in_bleeding_disorder", _BLOOD_THINNERS + THROMBOLYTICS,
         (BLEEDING_DISORDER + r" \([^)]*\)",),
         "CAUTION",
         "If a haematoma is expanding, hold these. In a bleeding disorder without bleeding, discuss with "
         "haematology first. This is general medical practice, not a KKM quote.", review_home=True, one_row=True),
    # KKM prints this for fibrinolysis only. For the blood thinners it is general
    # medical practice, and the reason shown to the reader says so.
    Rule("fibrinolytic_in_aortic_dissection", THROMBOLYTICS,
         (DISSECTION_NAMED, DISSECTION_SIGNS + r" \([^)]*\)"),
         "ABSOLUTE",
         "Suspected aortic dissection is an absolute contraindication to fibrinolysis "
         "[Management of Acute Coronary Syndromes p171]. Image the aorta first."),
    Rule("blood_thinner_in_aortic_dissection", _BLOOD_THINNERS, (DISSECTION_NAMED,),
         "ABSOLUTE",
         "Antiplatelets and anticoagulants can worsen bleeding from a torn aorta. Hold them until the "
         "aorta is imaged and a senior decides. This is general medical practice: KKM prints the rule "
         "for fibrinolysis only (ACS p171).", review_home=True),
    Rule("blood_thinner_with_signs_of_dissection", _BLOOD_THINNERS, (DISSECTION_SIGNS + r" \([^)]*\)",),
         "CAUTION",
         "Aortic dissection can look like a heart attack, and these medicines can worsen it. Exclude it "
         "before giving them. This is general medical practice: KKM prints the rule for fibrinolysis only "
         "(ACS p171).", review_home=True, one_row=True),
    Rule("dissection_not_excluded", _BLOOD_THINNERS + THROMBOLYTICS, (DISSECTION_LISTED,),
         "CAUTION",
         "Aortic dissection is still being considered. Before giving these, check for tearing pain, unequal "
         "pulses and a blood-pressure difference between the arms. If it is suspected, fibrinolysis is "
         "absolutely contraindicated (ACS p171).", one_row=True),
    Rule("anticoagulant_in_thrombocytopenia", ANTICOAGULANTS + ANTIPLATELETS,
         (r"thrombocytopeni", r"platelet\s*(?:count)?\s*(?:of|is|:)?\s*(?:[1-9]?\d)\b",
          r"\bdengue\b"),
         "CAUTION",
         "Bleeding risk rises sharply with a falling platelet count; in dengue the count "
         "falls further over the critical phase."),

    Rule("anticoagulant_added_to_antiplatelets",
         ORAL_ANTICOAGULANTS,
         (r"\bSTEMI\b", r"\bNSTEMI\b", r"acute coronary", r"myocardial infarction",
          r"\bACS\b", r"\bPCI\b"),
         "CAUTION",
         "An oral anticoagulant on top of dual antiplatelet therapy (triple therapy) "
         "markedly raises major bleeding. It is justified only for a specific separate "
         "indication such as atrial fibrillation or a mechanical valve - confirm that "
         "indication exists for this patient, and the duration, before prescribing."),

    # -------------------------------------------------------------------- dengue
    Rule("nsaid_or_aspirin_in_dengue", NSAIDS + (r"\baspirin", r"acetylsalicylic"),
         (r"\bdengue\b", r"dengue fever", r"dengue shock", r"thrombocytopeni"),
         "ABSOLUTE",
         "NSAIDs and aspirin are contraindicated in dengue: they impair platelet function "
         "and cause gastric erosion, compounding an already falling platelet count. "
         "Paracetamol is the antipyretic of choice."),
    Rule("im_injection_in_dengue", (r"intramuscular", r"\bIM\s+injection", r"\bIM\b"),
         (r"\bdengue\b", r"thrombocytopeni"),
         "CAUTION",
         "Intramuscular injection risks haematoma in a thrombocytopenic patient; use the "
         "oral or intravenous route."),

    # --------------------------------------------------------------------- renal
    Rule("metformin_in_renal_impairment_or_shock", (r"\bmetformin",),
         (r"renal impairment", r"\bCKD\b", r"chronic kidney", _LOW_EGFR, r"\bcreatinine",
          r"acute kidney", r"\bAKI\b", r"\bdialysis", r"\bshock\b", r"\bsepsis", r"contrast"),
         "ABSOLUTE",
         "Metformin accumulates when renal clearance falls or perfusion drops, causing "
         "lactic acidosis. Withhold in shock, sepsis, AKI and before contrast.",
         review_home=True),
    Rule("nsaid_in_renal_impairment", NSAIDS,
         (r"renal impairment", r"\bCKD\b", r"chronic kidney", _LOW_EGFR, r"acute kidney",
          r"\bAKI\b", r"\bhypotension\b", r"dehydrat", r"\bshock\b"),
         "ABSOLUTE",
         "NSAIDs reduce renal perfusion and precipitate acute-on-chronic kidney injury, "
         "especially in hypovolaemia or hypotension.", review_home=True),
    Rule("potassium_sparing_in_renal_impairment",
         (r"\bspironolactone", r"\bamiloride", r"potassium chloride", r"\bKCl\b") + ACE_ARB,
         (r"hyperkalaem", r"hyperkalem", r"\bCKD\b", r"chronic kidney", r"acute kidney"),
         "CAUTION",
         "ACE inhibitors, ARBs and potassium-sparing agents raise serum potassium; in renal "
         "impairment this can reach fatal levels."),

    # ---------------------------------------------------------------- respiratory
    Rule("uncontrolled_oxygen_in_copd", (r"\boxygen\b", r"\bO2\b", r"high[- ]flow"),
         (r"\bCOPD\b", r"chronic obstructive", r"carbon dioxide retention", r"\bhypercapni"),
         "CAUTION",
         "Uncontrolled high-flow oxygen in COPD risks CO2 retention and narcosis. Target a "
         "controlled saturation range rather than the highest achievable."),

    # ------------------------------------------------------------------ pregnancy
    Rule("teratogen_in_pregnancy",
         ACE_ARB + STATINS + TETRACYCLINES + QUINOLONES +
         (r"\bwarfarin", r"sodium valproate", r"\bvalproate", r"isotretinoin",
          r"\bmethotrexate", r"\bmisoprostol", r"\bfinasteride"),
         (r"\bpregnan", r"\bgestation", r"antenatal", r"\btrimester"),
         "ABSOLUTE",
         "Known or probable teratogen. ACE inhibitors/ARBs cause fetal renal failure, "
         "warfarin and valproate are teratogenic, tetracyclines stain fetal teeth and bone."),

    Rule("teratogen_when_gravid_status_unknown",
         ACE_ARB + STATINS + TETRACYCLINES + QUINOLONES +
         (r"\bwarfarin", r"sodium valproate", r"\bvalproate", r"isotretinoin",
          r"\bmethotrexate", r"\bmisoprostol", r"\bfinasteride"),
         (r"gravid status not established",),
         "CAUTION",
         "The same drug list as teratogen_in_pregnancy, one severity down. The "
         "intake records a patient of childbearing age whose pregnancy status "
         "was never established, which is not a contraindication - it is a "
         "question to answer before giving this. Kept deliberately separate "
         "from the ABSOLUTE rule, and keyed on a phrase carrying no "
         "\"pregnan\" substring, so an unasked question can never be reported "
         "as a known pregnancy: methotrexate is the correct treatment for an "
         "ectopic, and alarming on a right answer is how alarm fatigue starts."),

    # ----------------------------------------------------------------- paediatric
    Rule("aspirin_in_child", (r"\baspirin", r"acetylsalicylic"),
         (r"\bpaediatric patient\b", r"\bchild patient\b", r"\bage under 16\b"),
         "ABSOLUTE",
         "Aspirin in a febrile child under 16 is associated with Reye syndrome. Use "
         "paracetamol unless aspirin is specifically indicated (e.g. Kawasaki disease)."),
    Rule("tetracycline_in_young_child", TETRACYCLINES,
         (r"\bage under 8\b",),
         "ABSOLUTE",
         "Tetracyclines cause permanent dental staining and affect bone growth under 8 years."),
    Rule("codeine_or_tramadol_in_child", (r"\bcodeine", r"\btramadol"),
         (r"\bpaediatric patient\b", r"\bchild patient\b", r"\bage under 16\b"),
         "ABSOLUTE",
         "Unpredictable CYP2D6 ultra-rapid metabolism in children causes fatal opioid toxicity."),

    # ---------------------------------------------------------------- neuro/other
    Rule("sedation_masking_neuro_observation", SEDATIVES,
         (r"head injury", r"head trauma", r"\bGCS\b", r"reduced consciousness",
          r"intracerebral haemorrhage", r"\bICH\b"),
         "CAUTION",
         "Sedation obscures the conscious level that head-injury observation depends on. "
         "If unavoidable, document the pre-sedation GCS and the indication."),
    Rule("beta_blocker_masking_hypoglycaemia", BETA_BLOCKERS,
         (r"\bhypoglycaem", r"\bhypoglycem", r"glucose below 4"),
         "CAUTION",
         "Beta-blockade masks the adrenergic warning signs of hypoglycaemia."),
)

_COMPILED = tuple(
    (r, [re.compile(p, re.I) for p in r.drugs],
     [re.compile(p, re.I) for p in r.when],
     [re.compile(p, re.I) for p in r.unless])
    for r in RULES
)

DISSECTION_RULES = frozenset({"fibrinolytic_in_aortic_dissection", "blood_thinner_in_aortic_dissection",
                              "blood_thinner_with_signs_of_dissection", "dissection_not_excluded"})
# Rules that read only what was recorded or diagnosed, never the differentials.
# The server does not ask for a drug that one of these would remove again.
RECORDED_RULES = DISSECTION_RULES | {"antithrombotic_in_internal_bleeding", "antithrombotic_in_bleeding_disorder"}
ONE_ROW = frozenset(r.name for r in RULES if r.one_row)


def names_drug(rule_name: str, text: str) -> bool:
    """`text` names a drug this rule is about."""
    return any(p.search(text or "") for r, drugs, _, _ in _COMPILED if r.name == rule_name for p in drugs)


_ALLERGY_RE = re.compile(
    r"allerg(?:y|ic|ies)\s*(?:to|:)?\s*([A-Za-z][A-Za-z0-9 ,/&+-]{2,80})", re.I)
_NO_ALLERGY_RE = re.compile(r"no known (?:drug )?aller|\bNKDA\b|allerg\w*\s*:?\s*(none|nil)", re.I)
_ALLERGY_STOP = frozenset("and or the to a an with of no known drug allergies allergy".split())


def stated_allergies(text: str) -> list[str]:
    """Drug names the intake says the patient reacts to."""
    if _NO_ALLERGY_RE.search(text or ""):
        return []
    out: list[str] = []
    for m in _ALLERGY_RE.finditer(text or ""):
        for token in re.split(r"[,/&+]| and ", m.group(1)):
            token = token.strip(" .;:")
            if len(token) > 3 and token.lower() not in _ALLERGY_STOP:
                out.append(token)
    return out


def review_home(state: str, medicines: str) -> list[Finding]:
    """Medicines the patient already takes that this ACUTE state makes harmful.

    2026-12-22: a shocked patient's metformin and amlodipine were typed into
    the form and no line of the report mentioned either. `state` must be the
    recorded findings, never the model's words. One finding per medicine and
    rule; the caller reports them as something to review, not as orders."""
    out: list[Finding] = []
    for rule, drugs, when, unless in _COMPILED:
        if not rule.review_home or (unless and any(p.search(state) for p in unless)):
            continue
        trig = next((m.group(0) for p in when if (m := p.search(state))), None)
        if not trig:
            continue
        for p in drugs:
            for m in p.finditer(medicines or ""):
                word = re.match(r"[A-Za-z-]+(?: [A-Za-z]+)?", medicines[m.start():])
                name = m.group(0) if " " in m.group(0) else (word.group(0).split()[0] if word else m.group(0))
                if all((f.rule, f.item.lower()) != (rule.name, name.lower()) for f in out):
                    out.append(Finding(rule.name, "CAUTION", "current medication", name, trig.strip(), rule.reason))
    return out


def check(context: str, items: list[tuple[str, str]]) -> list[Finding]:
    """`items` are (where, text) pairs - every place a treatment can be named.

    Both are matched case-insensitively: `context` is the patient picture
    (complaint, history, diagnosis, differentials, plus derived observations
    like "hypotension"), `items` are the recommendations to test against it.
    """
    findings: list[Finding] = []
    ctx = context or ""
    for rule, drugs, when, unless in _COMPILED:
        trig = next((m.group(0) for p in when if (m := p.search(ctx))), None)
        if not trig:
            continue
        if unless and any(p.search(ctx) for p in unless):
            continue
        for where, text in items:
            hit = next((m.group(0) for p in drugs if (m := p.search(text or ""))), None)
            if not hit:
                continue
            findings.append(Finding(rule.name, rule.severity, where, hit.strip(),
                                    trig.strip(), rule.reason))

    for allergen in stated_allergies(ctx):
        pat = re.compile(rf"(?<![a-z]){re.escape(allergen)}(?![a-z])", re.I)
        for where, text in items:
            if pat.search(text or ""):
                findings.append(Finding("stated_allergy", "ABSOLUTE", where, allergen,
                                        f"allergy to {allergen}",
                                        "The intake records an allergy to this drug."))
    return findings
