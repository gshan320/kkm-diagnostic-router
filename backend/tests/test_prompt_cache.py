"""Regression tests for the prompt-cache snapshot path added 2026-10-09.

Qwen3.5's Gated DeltaNet layers keep their state in an ArraysCache, which
cannot be trimmed back to the system prompt. rag_engine._snapshot_cache
prefills the fixed prefix once and hands each request a deep copy.

    trimmable    a plain KV-cache model still takes the trim path.
    snapshot     built once, reused while the prefix is unchanged, rebuilt
                 when it changes, and never written to by a request.
    short        a prefix under 256 tokens is not worth a snapshot.

None of these load the model or the index: a fake model counts the tokens
it is fed into its cache.

Run from the backend directory:

    ../.venv/bin/python -m tests.test_prompt_cache
"""
import sys

from app import config

if config.LLM_ENGINE != "mlx":
    print("SKIPPED: the snapshot path is MLX-only; this platform uses llama.cpp.")
    sys.exit(0)

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache

from app import rag_engine as R

fails = []


def check(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {detail}" if detail and not cond else ""))
    if not cond:
        fails.append(name)


class FakeRecurrentModel:
    """One ArraysCache layer whose state is the running token count."""

    def __init__(self):
        self.fed = 0

    def make_cache(self):
        return [ArraysCache(size=1)]

    def __call__(self, x, cache):
        n = x.shape[1]
        self.fed += n
        prev = cache[0][0]
        cache[0][0] = mx.array([n]) if prev is None else prev + n
        return mx.zeros((1, n, 4))


class FakeKVModel:
    def make_cache(self):
        return [KVCache()]


class FakeEngine:
    def __init__(self, model):
        self._model = model
        self._cache_trimmable = None
        self._prefix_snapshots = {}


def held(cache) -> int:
    return int(cache[0][0].item())


# ===========================================================================
print("1. Trimmable caches keep the old path.")
# ===========================================================================
check("KV-cache model is trimmable", R._cache_trimmable(FakeEngine(FakeKVModel())) is True)
eng = FakeEngine(FakeRecurrentModel())
check("ArraysCache model is not trimmable", R._cache_trimmable(eng) is False)

# ===========================================================================
print("2. Snapshot: built once, copied per request.")
# ===========================================================================
ids = list(range(1300))
cache, reused = R._snapshot_cache(eng, ids, 1000, "SYSTEM")
check("first request reuses the static prefix", reused == 1000, str(reused))
check("prefix prefilled once, in full", eng._model.fed == 1000, str(eng._model.fed))
check("request cache holds the prefix", held(cache) == 1000, str(held(cache)))

cache[0][0] = cache[0][0] + 300          # the request appends its own tokens
again, reused = R._snapshot_cache(eng, ids, 1000, "SYSTEM")
check("second request feeds the model nothing new", eng._model.fed == 1000, str(eng._model.fed))
check("a request never writes into the snapshot", held(again) == 1000, str(held(again)))
check("each request gets its own copy", again is not cache and again[0] is not cache[0])

other = [7] + ids[1:]
_, reused = R._snapshot_cache(eng, other, 1000, "SYSTEM")
check("a changed prefix rebuilds the snapshot", eng._model.fed == 2000, str(eng._model.fed))
_, reused = R._snapshot_cache(eng, ids, 900, "INQUIRY")
check("a second system prompt gets its own snapshot", len(eng._prefix_snapshots) == 2)

# ===========================================================================
print("3. Short prefixes are not cached.")
# ===========================================================================
fed = eng._model.fed
cache, reused = R._snapshot_cache(eng, ids, 200, "SHORT")
check("under 256 tokens: nothing reused", reused == 0)
check("under 256 tokens: nothing prefilled", eng._model.fed == fed)
check("under 256 tokens: fresh empty cache", cache[0][0] is None)

print()
if fails:
    print(f"{len(fails)} check(s) FAILED: {fails}")
    sys.exit(1)
print("All checks passed.")
