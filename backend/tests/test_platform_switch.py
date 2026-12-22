"""The macOS / Linux switch (KKM_PLATFORM, platforms/*.env) added 2026-12-22.

    settings    each platform file selects its engine; the shell environment beats
                the file; an unknown platform is refused; the shell scripts and
                config.py read the same values.
    no MLX      choosing Linux imports the engine without mlx installed.
    USB files   the "._x.pdf" files macOS writes on USB drives are never corpus.
    index       the ChromaDB index opens from several threads at once.
    server      llama_backend against a fake llama-server: text, stats, loop stop,
                errors. No model and no real corpus are loaded.
    reranker    llama_backend.Reranker: scores in passage order, passages cut to the
                token limit, and the CPU model taking over when the server fails.

Run from the backend directory:

    ../.venv/bin/python -m tests.test_platform_switch
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from app import config, ingest, llama_backend

BACKEND = Path(__file__).resolve().parents[1]
KEYS = ("KKM_PLATFORM", "LLM_ENGINE", "RERANK_DEVICE")
fails = []


def check(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {detail}" if detail and not cond else ""))
    if not cond:
        fails.append(name)


# This process has already loaded a platform file into its environment, so the
# children start without anything either file or backend/.env could have set.
SET_BY_FILES = {line.split("=")[0].strip(" #") for f in [*BACKEND.glob("platforms/*.env"), BACKEND / ".env"]
                if f.exists() for line in f.read_text().splitlines() if "=" in line}


def child(cmd, **env):
    base = {k: v for k, v in os.environ.items() if k not in SET_BY_FILES}
    return subprocess.run(cmd, cwd=BACKEND, env={**base, **env}, capture_output=True, text=True)


def python(code, **env):
    return child([sys.executable, "-c", code], **env)


SHOW = f"from app import config as c; print(*[getattr(c, k) for k in {KEYS}])"

print("settings")
mac = python(SHOW, KKM_PLATFORM="macos").stdout.split()
lin = python(SHOW, KKM_PLATFORM="linux").stdout.split()
check("macos selects MLX", mac == ["macos", "mlx", "auto"], mac)
check("linux selects llama.cpp for Qwen and the reranker", lin == ["linux", "llamacpp", "llama-server"], lin)
got = python(SHOW, KKM_PLATFORM="linux", RERANK_DEVICE="cuda").stdout.split()
check("the shell environment beats the platform file", got[-1:] == ["cuda"], got)
bad = python(SHOW, KKM_PLATFORM="beos")
check("an unknown platform is refused by name", bad.returncode != 0 and "beos" in bad.stderr)
sh = child(["bash", "-c", "source tools/platform_env.sh; echo $KKM_PLATFORM $LLM_ENGINE $RERANK_DEVICE"],
           KKM_PLATFORM="linux").stdout.split()
check("the shell scripts read the same values as config.py", sh == lin, (sh, lin))

print("no MLX")
r = python("import sys; sys.modules['mlx'] = sys.modules['mlx_lm'] = None; import app.rag_engine", KKM_PLATFORM="linux")
check("the engine imports on Linux with MLX absent", r.returncode == 0, r.stderr[-300:])

print("USB files")
with tempfile.TemporaryDirectory() as d:
    for n in ("CPG A 2020.pdf", "._CPG A 2020.pdf", "b.txt"):
        (Path(d) / n).write_bytes(b"x")
    names = [p.name for p in config.visible_files(Path(d), "*.pdf")]
check("._ files are not treated as PDFs", names == ["CPG A 2020.pdf"], names)

print("index")
with tempfile.TemporaryDirectory() as d:
    real_dir, real_fn, errors = config.CHROMA_DIR, ingest.build_embedding_function, []
    config.CHROMA_DIR, ingest.build_embedding_function = Path(d), lambda: None
    gate = threading.Barrier(6)

    def opener():
        gate.wait()
        try:
            ingest.get_collection().count()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")
    threads = [threading.Thread(target=opener) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    config.CHROMA_DIR, ingest.build_embedding_function = real_dir, real_fn
check("six threads can open the index at once", not errors, errors[:2])

print("server")
REPLY = {"mode": "ok"}
# 66 characters: _repetition samples every 30, so it only sees loops whose length
# shares a factor with that. A limit of the detector, not of the engine.
LOOP = "Give 1 litre of saline and recheck the blood pressure after that. "


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/rerank":
            REPLY["docs"] = body["documents"]
            self.send_response(200)
            self.end_headers()
            # Best first, as the real server answers: not in passage order.
            self.wfile.write(json.dumps({"results": [{"index": 1, "relevance_score": 2.0},
                                                     {"index": 0, "relevance_score": 0.0}]}).encode())
            return
        if REPLY["mode"] == "too long":
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"exceeds the available context size"}}')
            return
        self.send_response(200)
        self.end_headers()
        pieces = ["{", '"a": 1', "}"] if REPLY["mode"] == "ok" else [LOOP] * 2000
        try:
            for p in pieces:
                self.wfile.write(b"data: " + json.dumps({"content": p, "stop": False}).encode() + b"\n\n")
            self.wfile.write(b"data: " + json.dumps({"content": "", "stop": True, "timings": {
                "prompt_n": 10, "cache_n": 90, "predicted_n": 3}}).encode() + b"\n\n")
        except OSError:
            REPLY["cut"] = True


srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
threading.Thread(target=srv.serve_forever, daemon=True).start()
config.LLAMA_SERVER_URL = f"http://127.0.0.1:{srv.server_port}"
stats = {}
check("streamed pieces are joined", llama_backend.generate("p", 50, stats=stats) == '{"a": 1}')
check("stats count cached and new prompt tokens",
      (stats["prompt_tokens"], stats["reused_tokens"], stats["output_tokens"]) == (100, 90, 3), stats)
REPLY["mode"] = "loop"
from app.rag_engine import _repetition  # noqa: E402

text = llama_backend.generate("p", 5000, repeating=_repetition)
check("a repeating answer is stopped early", 0 < text.count(LOOP) < 2000, text.count(LOOP))
REPLY["mode"] = "too long"
try:
    llama_backend.generate("p", 50)
    check("a prompt that does not fit is an error", False)
except llama_backend.ServerError as exc:
    check("a prompt that does not fit is an error", "context size" in str(exc), exc)

print("reranker")


class CPU:
    def predict(self, pairs, show_progress_bar=False):
        return [0.25] * len(pairs)


config.RERANK_SERVER_URL = config.LLAMA_SERVER_URL
rr = llama_backend.Reranker(fallback=CPU)
got = rr.predict([("q", "short"), ("q", "chest pain " * 900)])
check("scores come back in passage order, as sigmoids", got[0] == 0.5 and round(got[1], 4) == 0.8808, got)
n = len(rr._tokenizer("q", REPLY["docs"][1])["input_ids"])
check("a long passage is cut to the token limit", config.RERANK_MAX_LENGTH - 2 <= n <= config.RERANK_MAX_LENGTH, n)
check("a short passage is sent whole", REPLY["docs"][0] == "short")
srv.shutdown()
srv.server_close()
check("the CPU model takes over when the server stops", rr.predict([("q", "a"), ("q", "b")]) == [0.25, 0.25])
try:
    llama_backend.Reranker(fallback=CPU)
    check("no server at start is reported", False)
except llama_backend.ServerError:
    check("no server at start is reported", True)
try:
    llama_backend.generate("p", 50)
    check("a stopped server names the script that starts it", False)
except llama_backend.ServerError as exc:
    check("a stopped server names the script that starts it", "run_llama_server.sh" in str(exc), exc)

print(f"\n{len(fails)} FAILED: {fails}" if fails else "\nAll checks passed.")
sys.exit(1 if fails else 0)
