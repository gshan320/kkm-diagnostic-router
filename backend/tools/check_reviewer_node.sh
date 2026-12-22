#!/usr/bin/env bash
# Gate 3 + structured-output smoke test for the Dell MedGemma 2 node.
# See docs/workstation-setup-mac-dell.md, steps M1-M2. Synthetic text only - never patient data.
#
# Usage:   DELL=<dell-ip> backend/tools/check_reviewer_node.sh   [PORT=8080]
# The API key is read from the OS key store (service "kkm-reviewer-key"), stored once with
# (both prompt, so nothing lands in the shell history):
#   macOS   security add-generic-password -a "$USER" -s kkm-reviewer-key -w
#   Linux   secret-tool store --label="KKM reviewer key" service kkm-reviewer-key
set -uo pipefail

DELL="${DELL:?set DELL=<dell-ip>}"
PORT="${PORT:-8080}"
BASE="http://$DELL:$PORT"
if [[ "$(uname -s)" == Darwin ]]; then
  KEY="$(security find-generic-password -s kkm-reviewer-key -w 2>/dev/null)" || KEY=""
else
  KEY="$(secret-tool lookup service kkm-reviewer-key 2>/dev/null)" || KEY=""
fi
[[ -n "$KEY" ]] || { echo "FAIL  no key in the OS key store - see the top of this script"; exit 1; }
AUTH() { printf 'Authorization: Bearer %s' "$KEY"; }   # passed via -H @<(...) so the key never shows in `ps`
fails=0
pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; fails=$((fails + 1)); }

# 1. reachable + model loaded
health=$(curl -s --max-time 5 -H @<(AUTH) "$BASE/health")
[[ "$health" == *'"ok"'* ]] && pass "health: $health" || fail "health: '${health:-no response}' (server down, wrong IP, or firewall)"

# 2. key enforced (a request without the key must be refused)
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}')
[[ "$code" == 401 ]] && pass "no-key request refused (401)" || fail "no-key request returned HTTP $code (expected 401)"

# 3. structured output: schema-valid JSON, cites P1 with a verbatim quote, report speed
read -r -d '' BODY <<'JSON'
{"messages":[{"role":"user","content":"Passage P1: \"Give paracetamol 1 g every 6 hours, maximum 4 g per day.\"\nReport says: paracetamol 1 g every 4 hours.\nList any contradiction between the report and P1. Quote P1 word for word."}],
 "temperature":0, "max_tokens":300,
 "chat_template_kwargs":{"enable_thinking":false},
 "response_format":{"type":"json_schema","json_schema":{"name":"review","schema":{"type":"object",
   "properties":{"findings":{"type":"array","items":{"type":"object",
     "properties":{"claim":{"type":"string"},"passage_id":{"type":"string"},"quote":{"type":"string"}},
     "required":["claim","passage_id","quote"]}}},"required":["findings"]}}}}
JSON
resp=$(curl -s --max-time 120 "$BASE/v1/chat/completions" -H @<(AUTH) -H 'Content-Type: application/json' -d "$BODY")
python3 -I - "$resp" <<'PY' || fails=$((fails + 1))
import json, sys
P1 = "Give paracetamol 1 g every 6 hours, maximum 4 g per day."
try:
    r = json.loads(sys.argv[1])
    out = json.loads(r["choices"][0]["message"]["content"])
except Exception as e:
    print(f"FAIL  structured output: {e}: {sys.argv[1][:300]}"); sys.exit(1)
f = out.get("findings") or []
ok = bool(f) and any(x["passage_id"].strip().upper() == "P1" and x["quote"].strip(' "“”') and x["quote"].strip(' "“”') in P1 for x in f)
print(("PASS" if ok else "FAIL") + f"  structured output: {json.dumps(out)[:300]}")
t = r.get("timings") or {}
if t:
    print(f"INFO  prompt {t.get('prompt_n')} tok @ {t.get('prompt_per_second', 0):.0f} tok/s, "
          f"output {t.get('predicted_n')} tok @ {t.get('predicted_per_second', 0):.1f} tok/s")
sys.exit(0 if ok else 1)
PY

echo "MANUAL  phone on the same Wi-Fi with Tailscale OFF: open http://<dell-LAN-ip>:$PORT/health - it must NOT respond (firewall)."
[[ $fails -eq 0 ]] && echo "RESULT  all automatic checks passed" || echo "RESULT  $fails check(s) failed"
exit $fails
