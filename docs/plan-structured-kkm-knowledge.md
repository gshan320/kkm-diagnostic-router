# Plan: structured KKM knowledge, extracted once by the local Qwen

Written 2026-12-05. Status: **approved by the user; not started.** The extraction begins only on the user's command,
in a new session.

**Extended 2026-12-22:** the [harness](#harness-2026-12-22-reverse-the-roles) this table feeds, and the
[known gaps](#known-gaps-2026-12-22). Start there in a new session.

## Why

Fixing one tested case at a time does not scale to all conditions. The 23:39 ACS review showed it: our dose check
said a prevention dose was *above* the guideline, MedGemma 2 caught a quarter of the major errors, and each fix
covered one drug. The knowledge the checks need is finite: 1,686 FUKKM entries (1,396 distinct indication + dosage
texts) and a known set of CPGs. Extract it **once**, as structured data that code checks, and every condition is
covered by the same rules.

The principle the app already uses for triage applies to doses and contraindications: **the model picks, code
fills and checks the numbers.** The MTS level is computed from the MTS 2022 table, so the model cannot under-triage.
Doses and "avoid if" rules should work the same way.

## Ground rules

- **Extraction engine: the local Qwen only** (`config.LOCAL_MLX_MODEL`, Qwen3.5-9B-6bit on the Mac, mlx-lm). No
  cloud model, no agents.
- **Nothing the model writes is trusted.** Every extracted value carries a verbatim source span, and code rejects any
  span not found word for word in the source, and any number not found in its span (the `cards_build.verify` rule).
  Rejected or doubtful items go to `needs_review`, never into the table.
- **Code first, model second.** Everything code can already parse (amounts, ranges, per-kg, frequencies, age bands,
  numbered indication lines: `dosing.py`) is parsed by code. The model labels only what code cannot: which indication
  a line is for, loading vs maintenance, the population a line is for.
- **Small inputs.** A 9B model is accurate on one dose line, not on a 2,500-character entry. Entries are pre-split in
  code (numbered lines via `dosing._numbered`, cohort sections, age bands) before the model sees them.
- **Resumable, foreground, run by the user.** Like `app/cards_local.py`: one JSONL line per unit of work, a rerun
  skips what is done, and `--limit`, `--only`, `--budget` let it run in slices. **The app's backend must be stopped**
  while it runs: the Mac's 16 GB holds one copy of the model.
- **Measured across a set, never on one case** (memory: feedback-single-case-loop). Every stage has a gate.

## Stage 0 — Gold set and gate (before any long run)

1. Pick 40 FUKKM entries, chosen to cover the hard kinds: simple adult tablet; numbered indications (enoxaparin 566,
   heparin 738); paediatric age ladders (paracetamol 1207); weight bands (enoxaparin A/KK); per-kg; infusions and
   rates; inhalers (puffs); IV fluids (volumes/rates); "maximum per day"; titrated or "as directed".
2. Hand-label the expected regimens. The labels are written in a session and **checked by the user or a clinician**.
   This is the only non-Qwen work, and it is measurement, not extraction.
3. Run the extractor on the 40. Score each numeric field (amount, unit, per-kg, frequency, maximum, population).
4. **Gate:** among items that pass the verifier, at least 95% of numeric fields are correct, and no wrong value passes
   the verifier unflagged on a critical field (amount, unit, per-kg, frequency). Below the gate: change the
   pre-splitting or the prompt, then rerun the **whole** 40, never a single entry.

## Stage 1 — FUKKM regimen table (the biggest win)

New module `backend/app/kb_extract.py` (modelled on `cards_local.py`), output `backend/data/kb/`.

**One record per regimen:**

| Field | Example (enoxaparin 566, ACS) |
|---|---|
| `fukkm_no`, `drug` | 566, Enoxaparin Sodium |
| `indication_label`, `indication_text` (verbatim) | iii, "Acute coronary syndrome: a. Treatment of unstable angina and NSTEMI…" |
| `population` | age_min/age_max, weight_min/weight_max, renal, hepatic, pregnancy, other (each null if not stated) |
| `route` | SC |
| `dose_role` | treatment / prophylaxis / loading / maintenance / single / rescue |
| `amount_low`, `amount_high`, `unit`, `per_kg` | 1, 1, mg, true |
| `basis` | per dose / per day / per hour (rate) |
| `times_per_day` or `interval_hours` | 2 / 12 |
| `max_per_dose`, `max_per_day` | null |
| `duration` | null |
| `source_span` (verbatim) | "1 mg/kg every 12 hours" |
| `status` | verified / needs_review, with the reason |

**Steps:**
1. **Deduplicate:** 1,686 entries collapse to 1,396 distinct (indication, dosage) texts. Extract each text once and
   copy the result to every formulation that shares it.
2. **Code pass:** split each entry into lines (numbered indications, cohort, age band, weight band). A line with one
   amount, one frequency and no population or role words is filled by code alone (no model call).
3. **Qwen pass:** every other line goes to the model with the line, the entry's indication list and a strict JSON
   schema. Temperature 0, `enable_thinking=False`, the system prompt prompt-cached.
4. **Verifier (code):** the span is verbatim in the source; every number is in the span; the per-kg flag, unit and
   frequency agree with `dosing.parse` and `dosing.per_day` on the span; the indication label exists in the entry.
   Any failure goes to `needs_review`.
5. **Report:** counts by status, and a 100-entry random sample printed for a clinician or pharmacist to check.

**Size and time (estimate, to be measured on the gold set):** Qwen writes ~14 tok/s on the Mac (23:39 report: 1,307
tokens in 91 s). A line costs ~150–300 output tokens, so ~10–20 s. With the code pass taking the simple lines,
roughly 4–8 hours in total, run in slices with `--budget`.

**Commands (to be built):**
```
cd backend
../.venv/bin/python -m app.kb_extract --gold                 # Stage 0: the 40 gold entries + score
../.venv/bin/python -m app.kb_extract --limit 50             # a slice
../.venv/bin/python -m app.kb_extract --budget 7200          # two hours, then stop; rerun resumes
../.venv/bin/python -m app.kb_extract --report               # counts + the 100-entry sample
```

## Stage 2 — Use the table in the dose check

1. `_check_dosing` looks the drug up in the table: (FUKKM match, then the regimen whose indication matches the working
   diagnosis via `indications.mentions`, then the population that fits age, weight, pregnancy and renal status).
2. It compares the amount (per-kg times weight), the frequency or interval, the maximum per day and the route. The
   verdicts stay the same: VERIFIED / EXCEEDS_MAXIMUM / EXCEEDS_GUIDELINE_DOSE / BELOW_CONDITION_DOSE /
   DIFFERS_FROM_SOURCE / NOT_COMPARABLE.
3. When no table regimen fits, the current text path (`dosing.check` and the 2026-12-05 fixes) still runs.
4. `dose_for_patient` is filled from the table, so the report shows the computed dose beside the model's.

**Gate:** replay all stored reports (`replay_all`: old vs new verdicts; every change is either a correction or
explained), the planted-error test (`tests/eval/planted_errors.py --dry-run`: our code must catch dose_x10 and
frequency on all 7 conditions; today 5/7 and 4/7), and every backend test module passing.

## Stage 3 — "Avoid / withhold / only if" rules from the CPGs

1. **Candidates by code:** sentences in CPG chunks matching avoid, contraindicated, do not, should not, withhold,
   only if, if SBP, if eGFR, caution, reduce the dose.
2. **Qwen** turns each into
   `{drug_or_class, action: avoid|withhold|reduce|only_if, predicate: [{field, op, value}], quote}`. The fields are
   restricted to what the intake records: SBP, HR, SpO2, GCS, age, weight, pregnancy, allergies, current medications,
   comorbidities, eGFR when present. Example: "Sublingual GTN… if SBP ≥ 90mmHg" becomes
   `{GTN, only_if, [sbp >= 90]}`.
3. **Verifier:** the quote is verbatim, the numbers are in the quote, and the field is in the allowed list.
4. **The engine** evaluates each predicate against the intake and adds a quoted warning. This catches the 23:39 class
   of error: IV morphine pushed while SBP was 86, where the CPG says to consider fentanyl if hypotension is a concern.

**Gate:** add a contraindication plant to the planted-error test (a drug given while the intake meets an "avoid if"
predicate), then replay and test as in Stage 2.

## Stage 4 — Condition cards for every CPG (mostly built)

`app/cards_local.py` and `app/cards_build.py` already extract and verify condition cards with the local model: 74 of
76 packets done, coverage in `data/cards/coverage.json`. Remaining work:
1. Run `cards_local` on the 2 missing packets.
2. Refresh `coverage.json` and list conditions with no card or silent elements (`cards.silent_elements`).
3. Re-extract the weak cards the gap map shows.
4. Make sure the time-critical items (analgesia choice, MAP target, fluid responsiveness, cath-lab activation) are
   card items for the high-acuity conditions.

## Stage 5 — Measure

1. **Planted-error test:** `tests/eval/planted_errors.py`; `--dry-run` for our code alone, a full run for MedGemma.
2. **Stored-report replay:** promote the scratch replay to `tests/eval/replay_dose.py`.
3. **Eval set:** about 20 cases across conditions, with expected answers signed by a clinician. A change ships only
   if no case regresses.
4. **MedGemma reviewer:** stays off by default (`REVIEWER_ENABLED=0`). Reconsider only if the planted-error run shows
   it catches errors that Stages 1–3 miss. Reasoning mode is not viable on the Dell (2026-12-05: 5,500 tokens, no
   answer, 397 s).

## Order and stop points

| Step | What | Who runs it | Stop and report when |
|---|---|---|---|
| 1 | Build `kb_extract.py` + the 40-entry gold set | Claude (code), user/clinician (labels) | gold set written, awaiting label check |
| 2 | Stage 0 gold run + score | User (foreground) | score known: gate passed or not |
| 3 | Stage 1 full extraction in slices | User (foreground, `--budget`) | each slice; at the end, the 100-sample for clinician check |
| 4 | Stage 2 integration + gates | Claude | replay + planted dry-run + tests |
| 5 | Stage 3 rules | Claude (code), user (Qwen run) | same gates |
| 6 | Stage 4 card gaps | User (Qwen run) | coverage refreshed |
| 7 | Stage 5 eval set | Clinician signs cases | — |

## Where things are (2026-12-05)

- Branch `qwen3.5-9b-trial`.
- The 2026-12-05 generic dose fixes are in `backend/app/dosing.py` (`mend_decimals`, `population_mismatch`,
  `segment_for_indication`, `below`) and `rag_engine._check_dosing`, with tests in `tests/test_dose_generic.py`.
- The planted-error test is `backend/tests/eval/planted_errors.py`; results go to `backend/data/planted/`.
- The MedGemma 2 reviewer (Dell) is built and experimental; see `docs/workstation-setup-mac-dell.md` and `comms.md`.

## Harness (2026-12-22): reverse the roles

The user reviewed this on 2026-12-22 and agreed with it. Not started.

**The problem.** The model writes the report and code searches its prose for mistakes. Every miss that day was that
search misreading a sentence: "U/kg" was not read as a unit, so FUKKM alone verified a heparin dose; "minimal or no
active bleeding" raised the active-bleeding rule against aspirin; a protamine table was taken for a heparin dose.
Patient combinations are infinite. KKM's facts are not: 1,686 FUKKM entries, and 517 condition cards that already hold
7,925 quoted items (1,228 treatment items carry a dose, and 306 cards have at least one).

**The design.** The model picks, code writes and checks.

1. **Fact store.** Every dose, "avoid" rule, action and criterion is one record: its conditions, verbatim quote,
   document and page. This is Stages 1, 3 and 4 above, with three fields added:
   - `treatment_route` (PCI / fibrinolysis / neither). One drug and one diagnosis do not have one dose.
   - `duration`. The report said "long-term" for a P2Y12 inhibitor the ACS guideline gives for up to a year, and
     nothing checked it.
   - `precedence`. The guideline for the condition outranks FUKKM's general line, and a conflict is shown.
2. **The model only chooses.** It turns the intake into typed facts ("asthma: no"), proposes diagnoses, and picks
   record ids from the list it is given. It never writes a dose. Output is constrained to those ids.
3. **Code writes the clinical content:** the arithmetic from the record, and the quote with its page.
4. **Blocked by default.** A drug, number or instruction with no record behind it is removed, and the report says
   "KKM is silent on this". Reports get shorter.
5. **Other sources** (WHO, for example) only where KKM is silent, in a separate labelled section, never overriding
   KKM, and only after each source's reuse terms are checked.
6. **Checked across combinations.** With typed facts and records, rules such as "no dose without a record" and "no
   medicine the patient's state forbids" can be run over thousands of condition and patient-state combinations
   without the model.

**What it cannot promise:** the right diagnosis, a correct guideline (ACS p109 prints an enoxaparin top-up of "0.3mg"
with no per-kg unit), or an extraction free of errors. A clinician still decides.

**First step:** Stage 0, the 40-entry gold set. It spans many drugs, not one condition.

**Open question, ask first:** which doctor or pharmacist checks the 40 labels? Every later check rests on them.

`backend/app/regimens.py` (2026-12-22) is a hand-made sample of such records: 12 rows for ACS anticoagulants, each
figure checked against its page by `python -m app.regimens`. It is a stopgap for the table to replace.

## Known gaps (2026-12-22)

- [ ] **No report has been generated since the 2026-12-22 fixes.** All 23 backend test modules and the front-end type
      check pass, but the whole path with the model running has not been tried.
- [ ] **Negated history still triggers rules.** "No history of asthma" raises the asthma caution for beta-blockers:
      `_clinical_context` passes complaint and history to `contraindications.py` as typed. Stripping negated clauses
      could hide a real trigger, so it waits for typed facts (design point 2).
- [x] **Aortic dissection** (fixed 2026-12-22, `tests/test_aortic_dissection.py`). Diagnosed or written in the intake:
      fibrinolytics and blood thinners are removed. Signs only: fibrinolytics removed, blood thinners flagged. Only a
      differential: one caution. KKM prints the rule for fibrinolysis only (ACS p171); the rest is general practice.
- [x] **ACS p171 list** (fixed 2026-12-22, `app/fibrinolysis.py`, `tests/test_bleeding_and_fibrinolysis.py`). KKM's
      absolute and relative contraindications are rows with verbatim quotes and time windows; `python -m app.fibrinolysis`
      checks them against the pages. An acute stroke uses the Ischaemic Stroke p86 list instead. No readable date: a
      caution that asks for it.
- [x] **"Suspected internal bleeding"** (fixed 2026-12-22, same test). Chosen, typed or diagnosed: fibrinolytics and
      blood thinners are removed. "Expanding haematoma or bleeding disorder": blood thinners get one caution. KKM prints
      this for fibrinolysis only; the rest is general practice.
- [ ] **Two older rules are stricter than KKM and ignore dates.** A GI bleed years ago removes aspirin as "active
      bleeding". Warfarin, any INR or a head injury at any time blocks a fibrinolytic, where p171 makes anticoagulants
      relative and counts a head injury for one month. Loosening them needs a doctor's decision.
- [ ] **Stroke thrombolysis limits on Ischaemic Stroke p85 are not enforced**: BP above 185/110, glucose below 2.7,
      recent LMWH or heparin, DOAC within 48 hours, INR, platelets.
- [ ] **NSAIDs pass in active bleeding.** Ketorolac raised no rule with any bleeding option chosen.
- [ ] **Duration is never checked** (design point 1).
- [ ] **Posterior and right-sided ECG leads** (V7-V9, V3R/V4R; ACS CPG p25, p61, p85) are not prompted for.
- [ ] **Doses by route cover ACS only.** The fibrinolysis and noradrenaline additions are ACS only too.
- [ ] **Low-blood-pressure cautions need a condition card.** A diagnosis without one gets none.
