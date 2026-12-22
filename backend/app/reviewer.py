"""Second-model review of a finished Mode A report. EXPERIMENTAL (2026-12-04).

MedGemma 2 E4B runs on a separate machine (the Dell, llama-server over
Tailscale; see docs/workstation-setup-mac-dell.md). After the report has been
returned to the clinician, this module sends that machine the intake, the
report as shown, and the KKM passages it was built from, under the harness in
reviewer_harness.md: check for RED-FLAG errors only (dose, contraindication,
under-triage, missed danger sign or time-critical action, wrong fact,
internal contradiction), never to critique or improve the report.

What keeps it from misinforming (rules agreed 2026-12-04):
  * It can never change the report. Its output is a separate box.
  * Every finding must quote, word for word, a supplied passage or the intake
    (or the report, for an internal contradiction only). CODE checks the quote,
    the disputed report text, and that every quantity in the finding is in one
    of them. A finding that fails is kept but marked unverified.
  * A "missing" finding whose named item the report already contains is
    DROPPED by code (kept in `dropped` for audit), so the box does not fill up
    with things the report already says (the ACS run, 2026-12-04: 3 of 8).
  * The harness makes the model fill a per-drug dose comparison BEFORE any
    finding. A "differs" whose passage quote verifies and that the model did not
    turn into a finding is turned into one by code (origin "dose_check").
  * Output is forced to a JSON schema by llama-server's grammar.
  * Nothing here can block or fail a report: an unreachable Dell is a status.

One review at a time (the Dell runs --parallel 1), first come first served.
Results live in memory for the UI to poll, and each is appended to the audit
store as a mode "R" row linked to its report.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import audit, config
from .schemas import DrugCheck, ReviewFinding, ReviewResult, ReviewTicket, TriageResponse

log = logging.getLogger("reviewer")

CATEGORIES = (
    "dose_error",
    "contraindicated",
    "under_triage",
    "missed_danger_sign",
    "missed_critical_action",
    "wrong_fact",
    "internal_contradiction",
)
MISSING_CATEGORIES = {"missed_danger_sign", "missed_critical_action"}
SEVERITY_ORDER = {"critical": 0, "major": 1}
MAX_FINDINGS = 6
MAX_DRUG_CHECKS = 12
MIN_QUOTE_CHARS = 15

HARNESS_PATH = Path(__file__).with_name("reviewer_harness.md")
HARNESS = HARNESS_PATH.read_text(encoding="utf-8")
HARNESS_ID = hashlib.sha256(HARNESS.encode("utf-8")).hexdigest()[:12]

SCHEMA = {
    "type": "object",
    # Order matters: llama.cpp's grammar emits properties in this order, so the
    # model does the per-drug dose work (harness step 1) before any finding, and
    # inside a finding commits to its evidence before it argues.
    "properties": {
        "drug_checks": {
            "type": "array",
            "maxItems": MAX_DRUG_CHECKS,
            "items": {
                "type": "object",
                "properties": {
                    "drug": {"type": "string", "maxLength": 80},
                    "report_dose": {"type": "string", "maxLength": 200},
                    "passage_id": {"type": "string", "maxLength": 12},
                    "passage_dose": {"type": "string", "maxLength": 300},
                    "verdict": {"type": "string", "enum": ["matches", "differs", "no_dose_in_passages"]},
                },
                "required": ["drug", "report_dose", "passage_id", "passage_dose", "verdict"],
            },
        },
        "findings": {
            "type": "array",
            "maxItems": MAX_FINDINGS,
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "item": {"type": "string", "maxLength": 60},
                    "evidence_id": {"type": "string", "maxLength": 12},
                    "evidence_quote": {"type": "string", "maxLength": 500},
                    "report_text": {"type": "string", "maxLength": 400},
                    "finding": {"type": "string", "maxLength": 500},
                    "severity": {"type": "string", "enum": ["critical", "major"]},
                },
                "required": ["category", "item", "evidence_id", "evidence_quote", "report_text",
                             "finding", "severity"],
            },
        },
    },
    "required": ["drug_checks", "findings"],
}

# Response fields that are not clinical content, or that are sent separately.
_REPORT_DROP = {"attention", "provenance", "request", "sources", "disclaimer", "review",
                "corpus_warnings", "retrieval_notes", "latency_ms", "model"}
# Inside the diagnostic: the citation list repeats what each passage header
# already says (document, page) and cost ~700 tokens on an ACS report.
_DIAGNOSTIC_DROP = {"citations"}
_COMPACT = {"ensure_ascii": False, "separators": (",", ":")}


# ------------------------------------------------------------------ text helpers
def norm(text: str) -> str:
    """Comparison form of a quote (same rules as cards_build.norm): NFKC, one
    space, lowercase, typographic quotes and dashes unified. Never shown."""
    t = unicodedata.normalize("NFKC", text or "")
    t = re.sub(r"[-]", " ", t)
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"[‐-―−]", "-", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def _strip_quote(text: str) -> str:
    return (text or "").strip().strip("\"'“”‘’").strip()


def _prune(value):
    """Drop empty strings, None, empty lists and dicts, recursively."""
    if isinstance(value, dict):
        out = {k: _prune(v) for k, v in value.items()}
        return {k: v for k, v in out.items() if v not in ("", None, [], {})}
    if isinstance(value, list):
        out = [_prune(v) for v in value]
        return [v for v in out if v not in ("", None, [], {})]
    return value


def _tokens(text: str) -> int:
    """Conservative estimate. Measured on the Dell's tokenizer 2026-12-04:
    prose 4.2 chars/token, report JSON 3.1, KKM passages and intake 2.8."""
    return int(len(text) / 2.7) + 1


def _quantities(text: str) -> set:
    from .rag_engine import _quantities as q   # lazy: keeps this module light to import
    return q(text or "")


# Generic verbs and fillers that say nothing about WHAT is missing.
_ITEM_STOP = {
    "the", "and", "for", "with", "of", "to", "in", "on", "at", "or", "a", "an", "as", "by", "its", "their",
    "give", "start", "initiate", "perform", "administer", "consider", "obtain", "ensure", "check", "do",
    "early", "urgent", "urgently", "immediate", "immediately", "prompt", "appropriate", "adequate",
    "patient", "patients", "recommended", "required", "should", "must", "need", "needs", "proper",
}


def _stem(word: str) -> str:
    return word[:5] if len(word) >= 5 else word


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", norm(text))}


def already_covered(item: str, report_stems: set[str]) -> bool:
    """True when every content word of the named missing item (first five
    letters, so 'biomarker' meets 'biomarkers') occurs somewhere in the report.
    Deliberately all-words: 'fluid responsiveness' is NOT covered by a report
    that mentions fluids but never responsiveness."""
    words = [w for w in re.findall(r"[a-z0-9]+", norm(item)) if w not in _ITEM_STOP and len(w) >= 3]
    return bool(words) and all(_stem(w) in report_stems for w in words)


# ------------------------------------------------------------------ input
def intake_text(result: TriageResponse) -> str:
    req = result.request
    data = _prune(req.model_dump(mode="json"))
    display = req.modifiers_text() if hasattr(req, "modifiers_text") else ""
    text = json.dumps(data, **_COMPACT)
    return text + (f"\nRecorded findings, as worded on screen: {display}" if display else "")


def _report_data(result: TriageResponse) -> dict:
    data = _prune(result.model_dump(mode="json"))
    data = {k: v for k, v in data.items() if k not in _REPORT_DROP}
    if isinstance(data.get("diagnostic"), dict):
        data["diagnostic"] = {k: v for k, v in data["diagnostic"].items() if k not in _DIAGNOSTIC_DROP}
    return data


def report_text(result: TriageResponse) -> str:
    """What the reviewer reads: compact JSON (indentation cost ~1,700 tokens of
    the Dell's 16k context on an ACS report, crowding out passages)."""
    return json.dumps(_report_data(result), **_COMPACT)


def _leaves(value) -> list[str]:
    if isinstance(value, dict):
        return [x for v in value.values() for x in _leaves(v)]
    if isinstance(value, list):
        return [x for v in value for x in _leaves(v)]
    return [str(value)]


def report_plain(result: TriageResponse) -> str:
    """The report's words without JSON escaping, one value per line: what code
    checks a quoted report_text against (a quote with a double quote or a line
    break in it would never match the escaped JSON)."""
    return "\n".join(_leaves(_report_data(result)))


def _cited_ids(report: str) -> set[str]:
    return set(re.findall(r"\bS\d+\b", report))


def _drug_source_ids(result: TriageResponse) -> set[str]:
    """Passages behind the report's drugs: dose errors are the first thing the
    harness checks, so these get their full text before anything else."""
    recs = result.diagnostic.drug_recommendations
    names = [norm(getattr(d, "drug_name", "") or "") for d in recs]
    ids = set()
    for d in recs:
        ids |= _cited_ids(json.dumps(d.model_dump(mode="json")))
    for s in result.sources:
        if s.drug_name and any(n and n.split()[0] in norm(s.drug_name) for n in names):
            ids.add(s.source_id)
    return ids


def build_messages(result: TriageResponse, context_tokens: int | None = None
                   ) -> tuple[list[dict], dict[str, str], int]:
    """(messages, {id: passage text sent}, how many were sent in full).

    Order of preference: passages behind a recommended drug, then other cited
    passages, then the rest. Each gets its FULL text if it fits, else its
    600-character excerpt, else it is left out."""
    ctx = context_tokens or config.REVIEWER_CONTEXT_TOKENS
    intake = intake_text(result)
    report = report_text(result)
    cited, drugs = _cited_ids(report), _drug_source_ids(result)

    def rank(s):
        n = int(re.sub(r"\D", "", s.source_id) or 0)
        return (0 if s.source_id in drugs else 1 if s.source_id in cited else 2, n)

    budget = (ctx - config.REVIEWER_MAX_TOKENS - 400
              - _tokens(HARNESS) - _tokens(intake) - _tokens(report))
    blocks, sent, full = [], {}, 0
    for s in sorted(result.sources, key=rank):
        page = f", p.{s.page_number}" if s.page_number else ""
        head = f"[{s.source_id}] {s.cpg_title} ({s.doc_type}, {s.edition_year}{page})"
        options = [(s.full_text, True)] if s.full_text and len(s.full_text) > len(s.excerpt) else []
        options.append((s.excerpt, False))
        for text, is_full in options:
            block = f"{head}{'' if is_full else ' [excerpt]'}\n{text}"
            if _tokens(block) <= budget:
                budget -= _tokens(block)
                blocks.append((rank(s)[1], block))
                sent[s.source_id] = text
                full += is_full
                break
    blocks.sort(key=lambda b: b[0])                    # back to S-number order for reading
    user = ("INTAKE:\n" + intake + "\n\nKKM PASSAGES:\n" + "\n\n".join(b for _, b in blocks)
            + "\n\nREPORT (as shown to the clinician; empty fields removed):\n" + report)
    messages = [{"role": "system", "content": HARNESS}, {"role": "user", "content": user}]
    return messages, sent, full


# ------------------------------------------------------------------ checking
def _where(evidence_id: str, n_sources: dict[str, str], n_intake: str, n_report: str) -> str | None:
    return {"INTAKE": n_intake, "REPORT": n_report}.get(evidence_id, n_sources.get(evidence_id))


def _check_quote(f: ReviewFinding, n_sources, n_intake, n_report) -> list[str]:
    reasons = []
    q = norm(f.evidence_quote)
    if len(q) < MIN_QUOTE_CHARS:
        return ["no usable quote"]
    where = _where(f.evidence_id, n_sources, n_intake, n_report)
    if where is None or q not in where:
        moved = next((sid for sid, text in n_sources.items() if q in text), None)
        if moved:
            f.evidence_id = moved          # right quote, wrong label: fix the label
        else:
            reasons.append(f"quote not found in {f.evidence_id or 'any source'}")
    if f.evidence_id == "REPORT" and f.category != "internal_contradiction":
        reasons.append("only internal contradictions may quote the report as evidence")
    return reasons


def verify(raw: dict, sent: dict[str, str], intake: str, report: str
           ) -> tuple[list[ReviewFinding], list[ReviewFinding], list[ReviewFinding], list[DrugCheck]]:
    """(checked, unchecked, dropped, drug_checks). Pure function."""
    n_sources = {sid: norm(text) for sid, text in sent.items()}
    n_intake, n_report = norm(intake), norm(report)
    report_stems = _stems(report)

    checks = []
    for c in (raw.get("drug_checks") or [])[:MAX_DRUG_CHECKS]:
        if not isinstance(c, dict):
            continue
        dc = DrugCheck(drug=str(c.get("drug", "")).strip(), report_dose=_strip_quote(str(c.get("report_dose", ""))),
                       passage_id=str(c.get("passage_id", "")).strip().strip("[]").upper(),
                       passage_dose=_strip_quote(str(c.get("passage_dose", ""))),
                       verdict=str(c.get("verdict", "")))
        pq = norm(dc.passage_dose)
        dc.quote_found = len(pq) >= 4 and any(pq in t for t in n_sources.values())
        checks.append(dc)

    items = [i for i in (raw.get("findings") or []) if isinstance(i, dict)][:MAX_FINDINGS]
    findings = [ReviewFinding(
        category=str(i.get("category", "")),
        severity=i.get("severity") if i.get("severity") in SEVERITY_ORDER else "major",
        finding=str(i.get("finding", "")).strip(),
        item=str(i.get("item", "")).strip(),
        report_text=_strip_quote(str(i.get("report_text", ""))),
        evidence_id=str(i.get("evidence_id", "")).strip().strip("[]").upper(),
        evidence_quote=_strip_quote(str(i.get("evidence_quote", ""))),
    ) for i in items]

    # Harness step 2 is "every differs becomes a dose_error finding". When the
    # model skipped it, code does it - only from a check whose quote is real.
    dosed = [norm(f.finding + " " + f.report_text) for f in findings if f.category == "dose_error"]
    for dc in checks:
        if dc.verdict == "differs" and dc.quote_found and dc.drug and not any(norm(dc.drug) in t for t in dosed):
            findings.append(ReviewFinding(
                category="dose_error", severity="major", origin="dose_check",
                finding=f"{dc.drug}: the report's dose differs from the passage's dose for this use.",
                report_text=dc.report_dose, evidence_id=dc.passage_id or "", evidence_quote=dc.passage_dose,
            ))

    ok, bad, dropped = [], [], []
    for f in findings:
        if not f.finding:
            continue
        if f.category in MISSING_CATEGORIES:
            if f.item and already_covered(f.item, report_stems):
                f.reason = f"the report already contains '{f.item}'"
                dropped.append(f)
                continue
            if len(norm(f.evidence_quote)) >= MIN_QUOTE_CHARS and norm(f.evidence_quote) in n_report:
                f.reason = "the report already quotes this passage"
                dropped.append(f)
                continue
        reasons = _check_quote(f, n_sources, n_intake, n_report)
        if f.report_text and norm(f.report_text) not in n_report:
            reasons.append("the report text it disputes is not in the report")
        extra = _quantities(f.finding) - _quantities(f.evidence_quote) - _quantities(f.report_text)
        if extra:
            reasons.append("states a number that is not in its quote")
        f.verified = not reasons
        f.reason = "; ".join(reasons)
        (ok if f.verified else bad).append(f)
    key = lambda f: SEVERITY_ORDER.get(f.severity, 3)
    return sorted(ok, key=key), sorted(bad, key=key), dropped, checks


# ------------------------------------------------------------------ transport
_key_cache: str | None = None


def _api_key() -> str:
    global _key_cache
    if config.REVIEWER_API_KEY:
        return config.REVIEWER_API_KEY
    if _key_cache is None:
        try:
            out = subprocess.run(
                (["security", "find-generic-password", "-s", config.REVIEWER_KEYCHAIN_SERVICE, "-w"]
                 if config.KKM_PLATFORM == "macos" else
                 ["secret-tool", "lookup", "service", config.REVIEWER_KEYCHAIN_SERVICE]),
                capture_output=True, text=True, timeout=10,
            )
            _key_cache = out.stdout.strip() if out.returncode == 0 else ""
        except Exception:
            _key_cache = ""
    return _key_cache


class Unavailable(RuntimeError):
    """The reviewer machine could not be reached or did not answer in time."""


def _request(path: str, body: dict | None, timeout: float) -> dict:
    req = urllib.request.Request(
        f"{config.REVIEWER_URL}{path}",
        data=json.dumps(body).encode("utf-8") if body is not None else None,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {_api_key()}"},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise RuntimeError("the reviewer rejected the API key (check the Keychain / GNOME Keyring entry)") from exc
        raise RuntimeError(f"reviewer HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise Unavailable(f"reviewer unreachable or too slow: {exc}") from exc


def _post(path: str, body: dict, timeout: float) -> dict:
    return _request(path, body, timeout)


# The context the server was started with (llama-server -c), so raising it on
# the Dell takes effect here without a Mac config change. Re-read every 10 min.
_ctx_cache: tuple[float, int] | None = None


def server_context() -> int:
    global _ctx_cache
    if _ctx_cache and time.time() - _ctx_cache[0] < 600:
        return _ctx_cache[1]
    ctx = config.REVIEWER_CONTEXT_TOKENS
    try:
        props = _request("/props", None, timeout=20)
        n = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
        if n >= 4096:
            ctx = min(n, config.REVIEWER_CONTEXT_MAX)
    except Unavailable:
        raise
    except Exception:
        pass
    _ctx_cache = (time.time(), ctx)
    return ctx


# MedGemma 2 opens a reasoning channel ("<|channel>thought ...") ON ITS OWN on a
# long review prompt, even with enable_thinking=False - and llama-server's
# per-request reasoning_budget does not stop it. Measured 2026-12-04 on a real
# dengue report: 1,500 tokens of reasoning, no answer. Banning the token that
# opens the channel gave a schema-valid answer in 1,040 tokens. Its id is read
# from the server, not hard-coded, so a different GGUF cannot silently break it.
_THOUGHT_OPENERS = ("<|channel>",)
_banned: list[int] | None = None


def _thought_tokens() -> list[int]:
    global _banned
    if _banned is None:
        ids = []
        for piece in _THOUGHT_OPENERS:
            try:
                out = _post("/tokenize", {"content": piece, "add_special": False,
                                          "parse_special": True, "with_pieces": True}, timeout=20)
                toks = out.get("tokens") or []
                if len(toks) == 1 and isinstance(toks[0], dict) and toks[0].get("piece") == piece:
                    ids.append(int(toks[0]["id"]))
            except Unavailable:
                raise
            except Exception:
                pass                                   # unknown server: no ban, the answer check below still holds
        _banned = ids
    return _banned


def _call(messages: list[dict], thinking: bool = False) -> tuple[dict, str]:
    """One review. `thinking` (experiment, 2026-12-05) lets MedGemma reason
    before it answers, with REVIEWER_THINK_TOKENS more output allowance; the
    default bans its thought channel so the answer fits the allowance."""
    body = {
        "messages": messages,
        "temperature": 0,
        "max_tokens": config.REVIEWER_MAX_TOKENS + (config.REVIEWER_THINK_TOKENS if thinking else 0),
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "review", "schema": SCHEMA}},
    }
    banned = [] if thinking else _thought_tokens()
    if banned:
        body["logit_bias"] = [[t, False] for t in banned]
    payload = _post("/v1/chat/completions", body, timeout=config.REVIEWER_TIMEOUT_S)
    choice = payload["choices"][0]
    content = choice["message"].get("content") or ""
    if not content.strip():
        why = ("it spent its output allowance reasoning" if choice["message"].get("reasoning_content")
               else f"finish reason {choice.get('finish_reason')}")
        raise RuntimeError(f"the reviewer returned no answer ({why})")
    if choice.get("finish_reason") == "length":
        raise RuntimeError("the reviewer's answer was cut off at the output limit")
    data = json.loads(content)
    model = str(payload.get("model") or "medgemma-2").replace("\\", "/").rsplit("/", 1)[-1]
    return (data if isinstance(data, dict) else {}), model


# ------------------------------------------------------------------ queue + store
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reviewer")
_results: "OrderedDict[str, ReviewResult]" = OrderedDict()
_lock = threading.Lock()
_KEEP = 200


def enabled() -> bool:
    return bool(config.REVIEWER_ENABLED and config.REVIEWER_URL)


def _put(result: ReviewResult) -> None:
    with _lock:
        _results[result.key] = result
        _results.move_to_end(result.key)
        while len(_results) > _KEEP:
            _results.popitem(last=False)


def get(key: str) -> ReviewResult | None:
    with _lock:
        r = _results.get(key)
        return r.model_copy(deep=True) if r else None


def submit(result: TriageResponse, job_id: str = "") -> ReviewTicket:
    """Queue a review of a finished report and return at once."""
    audit_id = result.provenance.audit_id if result.provenance else ""
    key = audit_id or f"review-{uuid.uuid4().hex[:12]}"
    _put(ReviewResult(key=key, status="pending"))
    snapshot = result.model_copy(deep=True)        # the caller's object is returned to the UI
    _executor.submit(_run, key, snapshot, job_id, audit_id, time.perf_counter())
    return ReviewTicket(key=key, status="pending")


def _run(key: str, result: TriageResponse, job_id: str, audit_id: str, queued: float) -> None:
    started = time.perf_counter()
    _put(ReviewResult(key=key, status="running"))
    out = ReviewResult(key=key, status="error", harness=HARNESS_ID)
    try:
        ctx = server_context()
        messages, sent, n_full = build_messages(result, ctx)
        out.passages_sent, out.passages_full, out.passages_total = len(sent), n_full, len(result.sources)
        out.context_tokens = ctx
        raw, model = _call(messages)
        out.model = model
        out.verified, out.unverified, out.dropped, out.drug_checks = verify(
            raw, sent, intake_text(result), report_plain(result))
        out.status = "done"
        notes = []
        if out.passages_sent < out.passages_total:
            notes.append(f"{out.passages_total - out.passages_sent} of {out.passages_total} passages did not "
                         f"fit the reviewer's {ctx:,}-token context and were not sent")
        if out.dropped:
            notes.append(f"{len(out.dropped)} 'missing' point(s) dropped because the report already contains them")
        out.note = "; ".join(notes)
    except Unavailable as exc:
        out.status, out.error = "unavailable", str(exc)
    except Exception as exc:                        # never let a review take the API down
        out.status, out.error = "error", f"{type(exc).__name__}: {exc}"
    out.elapsed_s = round(time.perf_counter() - started, 1)
    log.info("review %s: %s, %d checked / %d unchecked / %d dropped, %.1f s", key, out.status,
             len(out.verified), len(out.unverified), len(out.dropped), out.elapsed_s)
    # Audit first, publish second: whoever sees "done" can also find the row.
    audit.record(
        mode="R", status="ok" if out.status == "done" else "error", origin="reviewer",
        job_id=job_id, request={"report_id": audit_id, "harness": HARNESS_ID,
                                "passages_sent": out.passages_sent, "passages_full": out.passages_full,
                                "passages_total": out.passages_total, "context_tokens": out.context_tokens},
        response=out.model_dump(mode="json"), error=out.error,
        provenance={"model": out.model or "medgemma-2"},
        queue_wait_ms=int((started - queued) * 1000),
        latency_ms=int(out.elapsed_s * 1000),
    )
    _put(out)
