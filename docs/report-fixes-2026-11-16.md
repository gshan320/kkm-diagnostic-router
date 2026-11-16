# Report fixes, 2026-11-16 (from the "Child, day 5 dengue" review)

The 2026-11-15 report (Qwen3.5-9B, 6-year-old in dengue shock) had six faults.
Each is now fixed **for every input the system takes**, not for dengue alone.
Branch `qwen3.5-9b-trial`.

| # | Fault in the report | Generic cause | Fix |
|---|---|---|---|
| 1 | First action "5% albumin 20 ml/kg ... without diuretic", from Paediatric Protocols p375 (nephrotic syndrome) | A multi-topic book was judged by its title, never by the chapter a page sits in | `sections.py` maps every page of the compendia (Paediatric Protocols 119 chapters, Perinatal Care Manual 15, MSIC ICU 14) to its chapter from the PDF typography. `topic.py` labels each passage ON / NEUTRAL / OFF against the conditions in play. OFF chapters are kept out of the prompt, an action with a dose taken from one is **removed**, other citations are moved or stripped, and quantity and dose checks never read them. The prompt shows each passage's chapter. Neonatal chapters are not read for older children. |
| 2 | MTS 2, while MTS 2022 p16 prints "Shock" at Level 1 for suspected dengue | The complaints lists (p8-11 adult, p15-18 paediatric, 41 rows) were never part of the triage floor | `mts_complaints.py` reads all 231 complaints-list cells from the index and applies them as discriminators: structured readings (shock, respiratory distress, lethargy, pain, SpO2, SBP < HR, stroke < 3 h, neuro deficit, age, comorbidity ...), word matching for the rest, negation and other-person history removed. It can only raise a level. One shock definition for the whole engine (CRT/cold/oliguria plus tachycardia for age, or hypotension for age). |
| 3 | BP row "Meets no MTS criterion" beside a Level 2 triage | Paediatric findings are named `SBP`, the table looked up `BP` | Parameter names normalised. A test asserts every vital parameter has a row. |
| 4 | Paracetamol 240-480 mg "DOSE VERIFIED" against the adult tablet line | The child's age band was never selected, the condition's guideline dose never outranked FUKKM's general range, frequency was never read, and the display used the route-picked adult tablet | Age-band selection inside dose texts. A combined "ADULT & CHILDREN" heading is handled. A new verdict **ABOVE GUIDELINE DOSE** applies when the CPG's dose for this condition is exceeded (per kg). Frequency is checked against the source's ceiling ("max 4 doses in 24 h") and its regimen (OD vs every 12 h, the ACS enoxaparin case). The age-appropriate formulation is shown. An oral drug is flagged for persistent vomiting, shock or GCS ≤ 8. |
| 5 | "No red flags / no admission criteria found" beside a CPG that has both | The narrow "dengue shock" card had no link to the Dengue Fever card (439 of 518 cards had no red flags of their own) | Card lineage now includes implied parents (shorter names inside the card's name) and every card the diagnosis names. Card items are filtered by their document's age group (no adult-CPG items for a child). Before printing "none found", the condition's documents are searched and any hit is quoted. Patient state names the shock grade (compensated or decompensated), so grade-conditioned items apply. |
| 6 | No "avoid NSAIDs / IM injections" caution | No card was reached (see 5). Hand-profile cautions also replaced card cautions | Card cautions are always added, medicines and procedures first, broadest sentence first, de-duplicated by subject. Prohibitive "do not" treatment items count as cautions. The plan is cross-checked: a drug, route or action a KKM sentence forbids (including NSAID class membership and IM route) raises **A KKM SOURCE ADVISES AGAINST**. |

Also: a hand checklist element with no quote of its own borrows the card item it names. This is what put "NS/RL 10-20 ml/kg over 1 hr" (Paediatric Protocols p549) back into the dengue plan once the albumin bolus was removed. Removal of off-topic regimens now happens **before** gap filling.

## Verified (no model run)
- 16 unit test modules pass, including `tests/test_report_fixes_20261116.py` (59 checks).
- The deterministic triage floor across all 45 eval-case intakes: 40/43 scored cases within the expected level (was 38). Fixed: `dengue-warning-signs-24m` (3→2), `stroke-acute-66m` (3→2), and `dengue-child-8y` now reaches the expected 1. No new over-triage. The 3 remaining misses are ESI/KTAS vignettes not built on MTS cells.
- Replay of the 2026-11-15 report's own model answer through the new checks: Level 1 on p16 "Shock", resuscitation bay, albumin removed as cross-condition, NS/RL 10-20 ml/kg added from the dengue chapter, paracetamol **ABOVE GUIDELINE DOSE** plus a frequency and oral-route warning, the NSAID/IM caution shown, Septic Shock kept as a differential, no false "none found".

## What to test in the site
1. **Child, day 5 dengue** preset: expect MTS 1, a crystalloid regimen (not albumin), cautions incl. NSAID/IM, BP row Level 2.
2. **Adult chest pain, shocked** preset: expect nothing lost versus before (no compendium chapters dropped for this case in a dry run).
3. Any paediatric case whose condition has a Paediatric Protocols chapter (asthma, febrile seizure, DKA, gastroenteritis, snakebite, poisoning): the "How the sources were chosen" block lists a **Chapter gate** line; check that the dropped chapters are really about other conditions.
4. Watch the safety block for the new lines: CROSS-CONDITION SOURCE, ABOVE GUIDELINE DOSE, ORAL ROUTE MAY NOT SUIT, A KKM SOURCE ADVISES AGAINST.

## Switches (backend/.env)
`SOURCE_TOPIC_CHECK=0`, `MTS_COMPLAINT_ROWS=0`, `CARD_CAUTIONS_MAX=4`.
Rebuild the chapter map after replacing a PDF: `python -m app.sections`.

## Known limits
- A chapter title the vocabulary does not recognise is NEUTRAL (kept). The check removes only what it positively recognises as another condition.
- The dengue QR algorithm steps (high-flow oxygen, IV/IO within 5 min, cross-match) are not in the condition cards. That's an extraction gap, not code; a card re-extraction would add them.

## Round 2 (after the 00:54 re-test)
- **Septic Shock kept**: a differential that names a different CAUSE of the patient's state (septic vs dengue
  shock) is a real alternative. Cardiogenic shock beside a STEMI is still removed (same process).
- **"Oral or Rectal"** still raises the oral-route warning, and points to the rectal route listed.
- **Added complications** must state a danger (not an instruction) and must not depend on an event the patient
  has not had ("following large amount of blood transfusion").
- **Gap filling** spends its 3 slots on treatments first, then tests, then monitoring (high-flow O2 was being
  crowded out by short investigation quotes). Tests done at triage (CBG, ECG) count as addressed.
- **Instruction verbs** now include secure / establish / stabilise / resuscitate / transfuse / prepare.
- **Card re-extraction**: `data/cards/raw/management-of-dengue-fever-in-children.json` was re-extracted by Claude
  (53 items, all 53 verified verbatim; it replaces the Qwen3-8B extraction, which is backed up in
  `data/cards/raw_qwen3-8b/` along with the previous condition_cards.json). It covers the compensated-shock
  algorithm (high-flow O2, IV/IO within 5 min, reference HCT and cross-match, NS/Hartmann's/RL 10-20 ml/kg over 1 h),
  reassessment and urgent HCT, the hypotensive 20 ml/kg bolus, monitoring (hourly urine output via catheter,
  continuous ECG/pulse oximetry, HCT before and after boluses), investigations (combo test, glucose,
  renal/liver/coagulation, blood gas/lactate), warning and shock signs, admission/PICU criteria, and the avoid
  list. The narrow "dengue shock" card is gone; Dengue Fever now has 183 verified items. Rebuilt with
  `python -m app.cards_build --verify`.
- **Restart the backend** so it loads the new condition_cards.json.

## Round 3 (after the 01:16 re-test)
| # | Problem | Generic fix |
|---|---|---|
| 1 | Fluid bolus and catheter ordered twice | `cards.present` knows clinical abbreviations both ways (NS, RL, GXM, FBC, LFT, ABG, ECG, SpO2, HCT, CBG, NS1, IO, catheter). The gap pass re-checks each gap against the plan *as it grows* and skips a weight-based regimen the plan already orders. `_dedupe_plan` merges two orders of the same fluid regimen. |
| 2 | False "afebrile vs fever" alarm | Findings a vital sign measures (fever, hypoxia, tachycardia for age) are judged by the measurement, not the history. A child's "no tachycardia" at HR 148 is now caught too. |
| 3 | Disposition unusable; referral destination empty | The disposition parser maps unit names (HDU, PICU, ICU, resus bay, ward) to the most intensive one named; nonsense is still rejected. An unusable value is recovered from the model's own justification ("fluid resuscitation" is not the resus bay). The raw dropped value is logged. A required referral with no destination takes the units the justification names. |
| 4 | HCT taken after the bolus | `_order_actions`: a baseline sample (HCT, cross-match; blood cultures) moves before the intervention it baselines (fluid/transfusion; antibiotics). An unconditional source-added oxygen/airway step goes first, never ahead of CPR/defibrillation/intubation. Conditional steps are never moved. |
| 5 | Two saline cautions | Saline / sodium chloride / hyperchloraemia is one caution subject. |
| 6 | Combo test and blood gas not added | Separate caps: 3 actions and 3 tests (`QUOTED_GAP_TESTS_MAX`). The checklist ranks unconditional, then treatment, then test, then monitoring (not shortest quote), and its limit is 20 (gaps 10). "Ringer's Lactate" no longer counts as a lactate test. |
| 7 | Red flag cited to an unrelated page | A red flag's citation must contain one of the flag's own terms, not only words from its explanation. |

Ad-hoc fixes found along the way:
- A saline **caution** was vetoing the crystalloid bolus from the checklist. Only a sentence that forbids ("avoid", "do not", "not recommended", "contraindicated", "not indicated") can veto a treatment now.
- Gap filling puts unconditional items before conditional ones ("Early fresh blood if HCT low" no longer takes the ECG-monitoring slot).
- "PROVISIONAL - no ECG" is not shown for a child (MTS p7 is the adult page), nor at Level 1 (it cannot rise).
- The prescriber category resolves for a free-text route ("Oral/Syrup" -> oral -> C+). "Oral or Rectal" still says it varies.
- Dose notes: no redundant "general range" note under ABOVE GUIDELINE DOSE, quotes cut at a word boundary, no double full stops.

## Round 4 (done 2026-11-16, from the 01:43 re-test, about 8.8/10)
All generic; tests in `backend/tests/test_report_fixes_round4.py` (50 checks). A replay of the 01:43 answer
through the new checks gives the CPG p16 algorithm in order (O2, IV/IO, HCT + GXM, NS 10-20 ml/kg, catheter,
reassess after bolus, ECG/SpO2, early fresh blood if HCT low), coagulation profiles ordered, no completeness
gap, no citation gap.

1. **Added item listed as not addressed.** `_answer_text` now carries the guideline sentence of every
   source-added row (one row per line), and `_gaps` / `_check_completeness` drop any item whose sentence is
   already printed in the plan (`_plan_quotes`, `_in_plan`).
2. **Red flags losing valid citations.** Citation support matches by concept as well as spelling
   (`_SUPPORT_CONCEPTS`: CRT = capillary refill, peripheries = extremities, hypotension = low BP, HCT =
   haematocrit, and so on), as whole phrases, so "refill" alone never counts. Population words (child, adult,
   infant...) are no longer content terms. The round-3 "own term" rule uses the same concept matching. The
   renal-impairment flag on the paracetamol page is still stripped.
3. **Asserted findings checked against vitals.** `_check_claimed_findings` covers hypotension (APLS by age),
   hypoxia (SpO2 < 94), tachycardia and bradycardia (MTS ranges for age). It skips negated, at-risk and
   conditional wording, and anything in a system note. It writes one NOT AS MEASURED note per finding, plus a
   guardrail beside the sentence; for shock with a held BP the note says "compensated shock". Advisory only.
4. **Corrected dose shown.** `dosing.for_patient` works the source's per-kg dose out for the weight, with the
   source's own frequency ceiling ("200 mg per dose (10 mg/kg x 20 kg), not more than 3 - 4 times in 24
   hours [CPG p33]"). It goes in the new field `dose_for_patient` (card and report: "Source dose for this
   patient") and in the alarm. It is set only when the verdict is not VERIFIED.
5. **Multi-test items.** `cards.unmet` replaces "any term present" in the checklist:
   - An investigation listing tests ("renal, liver and coagulation profiles") needs each one; the missing part
     comes back as a narrowed item with the same quote ("Coagulation profiles").
   - Panels answer their analytes (BUSE, FBC, LFT, coag profile, blood gas, TFT).
   - "or", "/" and conditional pieces never split.
6. **Timed items.** An investigation or monitoring item whose label is about repetition (repeat, reassess,
   serial, hourly, "after bolus", before and after, continuous...) needs one plan row that names it AND says it
   is repeated. The gap pass adds the broadest item first, so one "Reassess vitals, CRT, HCT, urine after
   bolus" row answers the repeat-HCT and urine-output items too. Order is now treatment, monitoring, test.
   `QUOTED_GAP_MAX` is 4 (tests stay at 3). "Reassess" counts as an instruction. A bolus named only as the
   time to reassess is no longer a dose-incomplete fluid order.
7. **ICU/HDU note.** `_icu_criterion_note`: when ICU/HDU is chosen and the card's ICU criteria (with a `when`)
   are not met, the note quotes the criterion and the passage's own lead-in ("Close monitoring and frequent
   reassessment ... managed by senior staff in hospitals with paediatricians"). The destination is never
   lowered.
8. **Latency.** The creep was all writing (1,044 -> 1,178 tokens at a steady ~14.6 tok/s). Re-encoding the
   01:43 answer gives ~1,200 tokens indented against ~950 compact. The prompt now asks for compact JSON, and
   the answer is begun for the model as `{"mts_triage_level": ` (`JSON_PREFILL=1`; set 0 to turn it off).
   This is UNMEASURED until the next site run: check "wrote N" in the report footer (expect roughly 900-1,000).

Watch in the re-test:
- "wrote N" and total latency;
- the plan order;
- no "Not addressed" beside an added row;
- no CITATION GAP on the CRT and hypotension flags;
- NOT AS MEASURED on "hypotension";
- "Source dose for this patient" under paracetamol;
- the ICU/HDU note.

If the JSON ever fails to parse after the prefill, set `JSON_PREFILL=0`.

## Open, not fixed (from the 07:53 re-test after round 4)
Report `KKM-triage_MTS1_6y_dengue-shock-syndrome-severe-dengue_20261116-0753.html`, audit seq 39, 100.3 s.
Each cause below was confirmed against the code; none of these is patched.

1. **The urinary catheter dropped out of the plan.** The card item "Bladder catheter for urine output" counted
   as done because the model wrote "Monitor urine output hourly": the item's purpose words ("for urine
   output") satisfied it. Sources: PP p549 "insert urine catheter for objective measurement of urine output",
   CPG p40 "A continuous bladder catheter is essential".
   Fix idea: for a label "X for Y", require a term from X (`cards.unmet`). The catheter then needs an
   action slot, so raise `QUOTED_GAP_MAX` to 5, or the conditional early-transfusion line loses its slot.
2. **A quoted row cites the wrong page.** Action 7 "HCT before and after each bolus" quotes CPG p40 but is
   cited [S7] = p38. `_align_citations` re-points rows with origin=="source" (`_check_citation_support`
   exempts them). It moved this one because `_support_terms` treats "bolus" and "boluses" as different
   terms (no plural folding).
   Fix: skip origin=="source" rows in `_align_citations`, and fold simple plurals in `_support_terms`.
3. **A red flag that restates the diagnosis was kept.** "Signs of Dengue Shock Syndrome" survived for two
   reasons: "signs" counts as a concept in `indications.concepts`, and `restates()` in `_card_complications`
   uses `cards.present`, so the generic term "shock" matched the complication "Plasma leakage leading to
   shock".
   Fix: strip "signs of / features of / symptoms of" before comparing, and use `cards.present_specific`
   (as round 3 did for differentials).
4. **The BP/CRT re-check after the bolus is not explicit.** "Monitor urine output hourly" satisfied the timed
   item "Reassess vitals, CRT, HCT, urine after bolus" (it has a term and a repeat cue in one row).
   Fix idea: a timed item listing several signs needs at least two of them, or its lead verb ("reassess").
5. **Model variance, not a code fault:**
   - no warning-sign or CRT red flags this run;
   - blood culture was dropped while the septic-shock differential says "sepsis must be ruled out" (the CPG asks
     for cultures only in refractory shock, p17);
   - the model still writes "meets Level 2" and paracetamol 240 - 480 mg. Both are corrected in the report.

Beyond this case: every round so far was measured on one preset. Before more single-case fixes, run the eval
set (`python -m tests.eval.run`) across all cases, and get a clinician to review a sample of reports blind.
That shows whether the gains generalise.
