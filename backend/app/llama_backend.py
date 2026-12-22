"""llama.cpp engine: the Linux counterpart of the Mac's MLX path.

Used when config.LLM_ENGINE is "llamacpp" (platforms/linux.env). Why not MLX on
Linux, where it now installs too: measured 2026-12-22 on the Dell G3 (GTX 1660
Ti, 6 GB), Fedora 45, Qwen3-8B-4bit under MLX CUDA read at 8 tok/s and was out
of memory at a 4,096-token prompt; llama-server handles 8k prompts on the same
card. The server's flags are in tools/run_llama_server.sh.

Same contract as rag_engine._generate: greedy decoding, streamed progress, the
same loop stop, and the same `stats` keys.
"""
from __future__ import annotations

import json
import logging
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config, progress

log = logging.getLogger(__name__)


class ServerError(RuntimeError):
    """llama-server could not be reached, or refused the request."""


def _request(path: str, body: dict | None = None, base: str | None = None):
    base = base or config.LLAMA_SERVER_URL
    req = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=config.LLAMA_TIMEOUT_S)
    except urllib.error.HTTPError as exc:  # e.g. the prompt does not fit -c
        raise ServerError(f"llama-server {exc.code}: {exc.read().decode()[:300]}") from exc
    except OSError as exc:
        raise ServerError(f"The local model server at {base} is not reachable ({exc}). "
                          "Start it with backend/tools/run_llama_server.sh.") from exc


def model_name(props: dict) -> str:
    """What reports and the audit log record, e.g. "llama.cpp:Qwen3-8B-Q4_K_M.gguf"."""
    return f"llama.cpp:{Path(props.get('model_path') or '?').name}"


def load():
    """(server properties, tokenizer). Raises if the server is not up."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    with _request("/props") as r:
        props = json.load(r)
    return props, AutoTokenizer.from_pretrained(config.LLAMA_TOKENIZER)


def generate(prompt: str, max_tokens: int, job_id: str = "",
             stats: dict | None = None, repeating=None) -> str:
    body = {"prompt": prompt, "n_predict": max_tokens, "temperature": 0, "stream": True,
            "cache_prompt": True, "return_progress": True}
    out: list[str] = []
    n = 0
    final: dict = {}
    t_start = time.perf_counter()
    t_first = None
    try:
        with _request("/completion", body) as resp:
            for raw in resp:
                if not raw.startswith(b"data: "):
                    if raw.startswith(b"error:"):
                        raise ServerError(f"llama-server: {raw.decode()[:300]}")
                    continue
                event = json.loads(raw[6:])
                if "error" in event:
                    raise ServerError(f"llama-server: {event['error']}")
                prog = event.get("prompt_progress")
                if prog and job_id:
                    progress.prefill(job_id, prog.get("processed", 0), prog.get("total", 0))
                if event.get("content"):
                    t_first = t_first or time.perf_counter()
                    out.append(event["content"])
                    n += 1
                    if job_id and n % 8 == 0:
                        progress.decode(job_id, n)
                    if repeating and n % 64 == 0 and repeating("".join(out)[-3000:], times=8):
                        log.warning("Generation stopped at %d tokens: the output is repeating itself.", n)
                        break
                if event.get("stop"):
                    final = event
                    break
    except OSError as exc:
        raise ServerError(f"llama-server stopped answering: {exc}") from exc
    t_end = time.perf_counter()
    t_first = t_first or t_end
    if final.get("truncated") or final.get("stop_type") == "limit":
        log.warning("llama-server stopped on a limit, not at the end of the answer.")
    if stats is not None:
        t = final.get("timings", {})
        read, cached = t.get("prompt_n", 0), t.get("cache_n", 0)
        stats.update(prompt_tokens=read + cached, reused_tokens=cached,
                     output_tokens=t.get("predicted_n", n),
                     prefill_ms=int((t_first - t_start) * 1000),
                     decode_ms=int((t_end - t_first) * 1000))
    if job_id:
        progress.decode(job_id, n)
    return "".join(out)


class Reranker:
    """The cross-encoder on a second llama-server, with CrossEncoder's `predict`.

    Same model, 32-bit weights: 0.43 s per 15-passage call against 2.5 s on the
    CPU, and the same passages chosen in 25 of 26 recorded calls (2026-12-22).
    8-bit weights are faster still but changed 5 of the 26, so they are not used.
    If the server fails, `fallback()` supplies the CPU model for the rest of the run."""

    def __init__(self, fallback):
        from transformers import AutoTokenizer  # noqa: PLC0415

        with _request("/health", base=config.RERANK_SERVER_URL):
            pass
        self._tokenizer = AutoTokenizer.from_pretrained(config.RERANKER_MODEL)
        self._fallback, self._cpu = fallback, None

    def _cut(self, query: str, docs: list[str]) -> list[str]:
        """Each passage cut where CrossEncoder would cut it (RERANK_MAX_LENGTH
        tokens for query and passage together); the server does not truncate."""
        enc = self._tokenizer([query] * len(docs), docs, truncation=True,
                              max_length=config.RERANK_MAX_LENGTH, return_offsets_mapping=True)
        out = []
        for i, doc in enumerate(docs):
            ends = [end for (_, end), part in zip(enc["offset_mapping"][i], enc.sequence_ids(i)) if part == 1]
            out.append(doc[:max(ends, default=len(doc))])
        return out

    def predict(self, pairs, show_progress_bar: bool = False) -> list[float]:
        if self._cpu is None:
            try:
                return self._ask(pairs[0][0], [doc for _, doc in pairs])
            except (ServerError, OSError, KeyError, ValueError) as exc:
                log.warning("GPU reranker failed (%s); using the CPU from here on.", exc)
                self._cpu = self._fallback()
        return self._cpu.predict(pairs, show_progress_bar=show_progress_bar)

    def _ask(self, query: str, docs: list[str]) -> list[float]:
        with _request("/v1/rerank", {"query": query, "documents": self._cut(query, docs)},
                      base=config.RERANK_SERVER_URL) as r:
            results = json.load(r)["results"]
        if len(results) != len(docs):
            raise ServerError(f"{len(results)} scores for {len(docs)} passages")
        scores = [0.0] * len(docs)
        for item in results:  # raw logits; CrossEncoder returns their sigmoid
            scores[item["index"]] = 1 / (1 + math.exp(-item["relevance_score"]))
        return scores
