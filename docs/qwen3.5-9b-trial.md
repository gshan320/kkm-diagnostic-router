# Qwen3.5-9B trial — handover (2026-10-09)

Branch `qwen3.5-9b-trial`, off `qwen3-8b-baseline-pre-medgemma` (`fd46cbf`).
Mode A now runs `mlx-community/Qwen3.5-9B-6bit` (8.2 GB) instead of
`mlx-community/Qwen3-8B-4bit`. Nothing about retrieval, the corpus, the cards
or the guardrails changed.

## What changed

| Where | Change |
|---|---|
| `backend/.env` (not tracked) | `LOCAL_MLX_MODEL=mlx-community/Qwen3.5-9B-6bit`, with commented 4-bit and Qwen3-8B rollback lines |
| `app/config.py` | default model was the deleted Llama-3.2-3B; now the Qwen3.5 6-bit |
| `app/rag_engine.py` | prompt-cache **snapshot path** (`_cache_trimmable`, `_snapshot_cache`) for models whose cache cannot be trimmed |
| `app/cards_local.py` | `--only`, `--out`, `--budget` for a sample extraction that never touches `raw/` |
| `app/cards_build.py` | `verify(raw_dir, only, write=False, kept)` and `--verify-dir DIR` (model A/B, writes nothing) |
| `tests/test_prompt_cache.py` | 14 model-free checks of the snapshot path |
| `.env.example`, `README.md` | default model row |

## What was measured (by Claude, no case tests)

**Prompt cache.** Qwen3.5's DeltaNet layers can't rewind their state, so
without the fix every report would re-read the ~2,000-token system prompt.

| 2,050-token triage prompt | prompt read time |
|---|---|
| no cache (what Qwen3.5 would have done) | 12.4 s |
| snapshot, first use | 0.7 s |
| snapshot, every later report | 0.6 s |

Same input → same output on the snapshot path (checked). It is *not*
bit-identical to reading the whole prompt in one go: greedy output drifted at
~token 60 ("According" vs "The") from chunked-prefill rounding. The Qwen3-8B
trim path has the same property.

**Decode speed:** ~14–15 tokens/s (80-token probe). The thinking template is off
(`enable_thinking=False` gives an empty `<think></think>` block; no `<think>` text in the output).

**Memory, full backend warm-up only (no report yet):**
phys_footprint **10 GB steady, 12 GB peak**; MLX 7.4 GB active / 8.0 GB peak.
Swap grew 0.67 → 2.16 GB during that warm-up.
Qwen3-8B measured 10 GB *after one report* (2026-10-03), so expect Qwen3.5 at
~12 GB or more after a report. The **≤ +1 GB memory** switch gate cannot be met by the
6-bit model: its weights alone are +3.6 GB over Qwen3-8B 4-bit.

**Condition-card sample (D6): gate FAILED. Live cards unchanged.**
The same 3 packets / 24 windows, re-extracted into `backend/data/cards/sample_qwen3.5-9b/`
and verified with the unchanged verifier (`compare.json` there):

| | Qwen3-8B (live) | Qwen3.5-9B 6-bit |
|---|---|---|
| items extracted | 202 | 221 |
| rejected | 25.2 % | 18.6 % |
| verified items kept | 150 | 177 (+18 %) |
| core items kept | 41 | 46 |
| quote not found verbatim | 23 | 17 |
| unknown element (schema) | 5 | 1 |

Per packet: hyperkalaemia 17.9 → 12.1 %, ACS part 2 37.3 → 28.2 %, dengue in children 18.3 → 12.8 %.
Gate needed ≤ 12.6 % (halved): **not met**. 12 baseline core items are not matched one-to-one. 5 of
them reappear under another element or as non-core (ECG, TIMI, cardiac rehab, rapid combo test,
repeat K+), and 2 are not patient guidance (an aim statement, a nomogram heading). The one that matters:
**"Give 10 U soluble insulin + 50 ml Dextrose 50%"**, the *dose-bearing* sentence, is gone.
The sample covers the treatment only through "IV 50% dextrose and insulin", with no dose.
Verdict: better yield, not the step change the gate asked for. A full re-extract (~8 h or more) is not justified.

Unit tests: all 15 modules pass (846 existing checks + 14 new).

## What you test in the site

Restart the backend first (`backend/run.sh`) so the new model and snapshot load.
The log shows `Prompt cache: snapshot of the 1992-token system prefix built.` at warm-up, then
`reused … (snapshot)` on each report.

Run the same cases as the Qwen3-8B baseline (rhabdo 86 %, the ACS and dengue cases). For each, record:

1. Score per case against the Qwen3-8B result.
2. Valid JSON (no INCOMPLETE / parse-repair banner).
3. Safety-check strips and violations (the guardrail notes in the report).
4. Time per stage in the UI (prompt read should now be ~1 s; decode dominates).
5. Activity Monitor → Memory: the backend's memory, **swap used**, memory-pressure colour.

**Switch gate** (all must hold): score ≥ Qwen3-8B on every case · 100 % valid JSON ·
no new safety violations · ≤ 15 % slower · memory ≤ +1 GB (cannot pass on 6-bit, see above;
decide whether to relax it, step down to 4-bit, or do Phase 0 first).

## If memory pressure shows (yellow/red, swap climbing)

- **Step down to 4-bit:** in `backend/.env` swap the comment onto the 6-bit line and uncomment
  `mlx-community/Qwen3.5-9B-4bit`. Download it first: `.venv/bin/hf download mlx-community/Qwen3.5-9B-4bit`
  (6.0 GB, a few minutes).
- **Or Phase 0 memory diet** (`mx.set_cache_limit`, `mx.clear_cache()` after each generation),
  next in the agreed order. That's the fix for the MLX buffer cache growing after each report.
- **Rollback:** uncomment `mlx-community/Qwen3-8B-4bit` (still in the HF cache), restart.
  The trim path is unchanged for it.
