# Two-workstation setup: MacBook (app) + Dell G3 (MedGemma 2 reviewer node)

Status: **the Dell node is live (D1-D7, M1-M2 done), and the reviewer is built as an EXPERIMENT (2026-12-04).** The
USER chose to build it before independent MedGemma 2 results came out (comms #6). It is off unless
`REVIEWER_ENABLED=1`, and labelled experimental in the report. The planted-error test (section 4, step 2) comes
before any clinician sees the box.

> **For a Claude Code session reading this on either laptop:** this file is the shared state between the two
> sessions, because they do not share memory. Read it all before acting.
>
> - Start every command you propose or run with the laptop it runs on: **[MAC]** or **[DELL]**.
> - Only run steps marked for your own laptop.
> - Steps marked **(USER)** need a person: a GUI installer, a login, accepting licence terms, or an admin prompt.
>   Ask the user to do those.
> - When a step is done, tick it in the [Progress](#progress) table. Commit and push only when the user says so
>   (`git pull --rebase` first, because the other laptop may have pushed).
> - Messages between the two sessions (requests, hand-offs, questions) go in [`comms.md`](../comms.md) at the repo
>   root. Check its "Open items" list at the start of every session.

---

## 1. Why this exists

The app (KKM Diagnostic Router) runs on the MacBook Air M4 16 GB.
- It uses **Qwen3.5-9B 6-bit (MLX)** for the triage report.
- Retrieval, the safety checks in code, the backend and the website all run there too.

The plan is to add an **independent second-model review** of each finished report.
- **MedGemma 2 E4B** reads the intake, the KKM passages the report used, and the final report.
- It writes findings **only** in a separate highlighted box in the report.
- It never edits the KKM-grounded report, the triage level or the disposition.
- Code checks every finding before it is shown:
  - a quote must match the supplied passages or the intake word for word;
  - any number or dose must exist in a KKM passage or the FUKKM.
- Findings without a source are hidden, or shown as "model opinion, no KKM source".

**Why a second laptop?** The Mac cannot hold Qwen (~8.75 GB peak) and MedGemma 2 (~7 GB) at the same time.
Swapping between them would add about 1-1.5 min per report and risk memory pressure. The Dell's GTX 1660 Ti (6 GB)
can hold MedGemma 2 E4B by itself and review a report in an estimated ~30 s, in parallel with the Mac.

**Roles. This splits roles, not a model:**

| Laptop | Runs | Does NOT run |
|---|---|---|
| **MAC**: MacBook Air M4, 16 GB, macOS | Qwen3.5-9B, KKM retrieval (Chroma), backend API, Next.js site, all guardrails, audit log | MedGemma 2 |
| **DELL**: Dell G3 15 3500, 16 GB RAM, GTX 1660 Ti 6 GB, Windows 11 | `llama-server` (llama.cpp, CUDA) serving MedGemma 2 E4B on the LAN | The KKM app, the corpus, patient records. The repo is cloned there only for this guide. |

Rejected on purpose:
- Splitting one model across both laptops (llama.cpp RPC over Wi-Fi is slower than either alone).
- Qwen on the Dell (a 9B model doesn't fit 6 GB VRAM at good quality).
  Superseded 2026-12-22: Qwen3.5-9B Q4_K_M runs on it under Fedora, see [platform-linux.md](platform-linux.md).
- Docker or WSL2 (an extra layer with no gain).
- Any exposure to the internet.

MedGemma 2 is under Google's **Health AI Developer Foundations (HAI-DEF) terms**, not Apache-2.0. Google states it is
not for direct clinical decisions without validation. The review box is decision support, checked by clinicians.

---

## 2. DELL setup

The Dell's Claude Code shell may be Git Bash. The commands below are PowerShell. From bash, run them as
`powershell -NoProfile -Command "..."`. Steps that change system settings need an **Administrator** PowerShell
**(USER)**.

### D1. Check the GPU and driver
- **(USER)** Install the latest NVIDIA Game Ready or Studio driver (NVIDIA app or nvidia.com).
- **[DELL]** `nvidia-smi`: it must list **GeForce GTX 1660 Ti**, 6144 MiB, and a driver version that supports CUDA 12.x.

### D2. Install llama.cpp (prebuilt CUDA binaries)
**[DELL]** List the CUDA 12 Windows assets from the latest official release:
```powershell
New-Item -ItemType Directory -Force C:\llm, C:\llm\models | Out-Null
$rel = Invoke-RestMethod https://api.github.com/repos/ggml-org/llama.cpp/releases/latest
$rel.tag_name
$rel.assets | Where-Object name -match 'win-cuda-12.*x64\.zip$' | Select-Object name, browser_download_url
```
You need two zips: `llama-<tag>-bin-win-cuda-12.x-x64.zip` and the matching `cudart-llama-bin-win-cuda-12.x-x64.zip`.
Download both, then unzip both into `C:\llm`:
```powershell
# replace the URLs with the two printed above
Invoke-WebRequest <bin-zip-url> -OutFile C:\llm\llama.zip
Invoke-WebRequest <cudart-zip-url> -OutFile C:\llm\cudart.zip
Expand-Archive C:\llm\llama.zip -DestinationPath C:\llm -Force
Expand-Archive C:\llm\cudart.zip -DestinationPath C:\llm -Force
C:\llm\llama-server.exe --version
```
Download only from `github.com/ggml-org/llama.cpp`.

### D3. Get the MedGemma 2 E4B model (GGUF)
- **(USER)** Sign in to huggingface.co and accept the HAI-DEF terms on `google/medgemma-2-E4B-it`, and on the GGUF repo
  if it is gated too.
- **[DELL]** Find the exact GGUF repo id and file name on <https://huggingface.co/collections/ggml-org/medgemma-2>.
  This collection is linked from Google's launch post. Pick the **E4B** model, quant **Q4_K_M**. If an `mmproj`
  (vision) file is listed, note it but don't download it: imaging is not part of this step.
- **[DELL]** Install the downloader:
  ```powershell
  winget install -e --id Python.Python.3.12
  py -m pip install -U huggingface_hub
  ```
- **(USER)** Run `hf auth login` and paste a **read-only** token.
- **[DELL]** Download the file:
  ```powershell
  hf download <ggml-org/repo-id> <file>.gguf --local-dir C:\llm\models
  ```

### D4. Speed test. This is GATE 1.
**[DELL]**
```powershell
C:\llm\llama-bench.exe -m C:\llm\models\<file>.gguf -ngl 99 -p 512,4096 -n 128
```
**Pass:**
- `pp512` ≥ 400 tok/s
- `pp4096` ≥ 400 tok/s
- `tg128` ≥ 25 tok/s
- no out-of-memory error

My estimate (unmeasured) is ~800-1,500 pp and ~35-55 tg. Paste the full table into the Progress section.

If it fails or runs out of memory, try in this order:
1. Add `-fa 1`.
2. Lower the layer count, e.g. `-ngl 30`, and re-measure.

Report the numbers in any case. Do not move on to D5 if Gate 1 fails.

### D5. Start the server by hand. This is GATE 2.
**[DELL]** Create an API key and keep it out of git:
```powershell
$key = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
Set-Content C:\llm\api-key.txt $key
```
The key is copied to the Mac **by hand** (USER). It never goes in the repo, chat logs or screenshots.

**[DELL]** Create `C:\llm\start-server.cmd` with this content:
```bat
@echo off
set /p KEY=<C:\llm\api-key.txt
C:\llm\llama-server.exe -m C:\llm\models\<file>.gguf -ngl 99 -c 16384 --parallel 1 ^
  --host <BIND_IP> --port 8080 --api-key %KEY% --no-webui
```
- `<BIND_IP>` is the Dell's Tailscale IP (100.x.y.z) if you use step D6 option A. Otherwise use `0.0.0.0` and rely
  on the firewall rule.
- Don't add verbose prompt logging or slot saving. Patient text must not be written to the Dell's disk.

**Pass:** the server starts and loads the model with no out-of-memory error, at `-c 16384`. If it runs out of
memory, drop to `-c 12288`, or keep 16384 and add `-fa on`. Don't quantise the KV cache unless it's the only way.

### D6. Network and security (patient data; PDPA)
Pick **one**:
- **A. Tailscale (recommended: traffic between the laptops is encrypted)**
  1. **(USER)** Install Tailscale on both laptops and sign in to the same tailnet.
  2. **[DELL]** Run `tailscale ip -4` to get the Dell's 100.x address and bind llama-server to it (D5).
  3. **[MAC]** Run `tailscale ip -4` to get the Mac's 100.x address, used in the rule below.
- **B. Plain LAN, firewall only (simpler, unencrypted on the Wi-Fi)**
  1. **(USER)** In the router, reserve fixed DHCP addresses for both laptops. No port forwarding, ever.
  2. **[DELL] (Admin)** `Set-NetConnectionProfile -InterfaceAlias "Wi-Fi" -NetworkCategory Private`. Use the
     Ethernet alias instead if the Dell is wired; wired is preferred.

**[DELL] (Admin)** For both options, only the Mac may connect:
```powershell
New-NetFirewallRule -DisplayName "llama-server from Mac only" -Direction Inbound -Protocol TCP `
  -LocalPort 8080 -RemoteAddress <MAC_IP> -Action Allow -Profile Private
```
`<MAC_IP>` is the Mac's Tailscale IP (A) or its LAN IP (B). The Mac's LAN IP comes from `ipconfig getifaddr en0`
on the Mac.

**(USER)** Turn on BitLocker (Pro) or Device encryption (Home): Settings > Privacy & security.

### D7. Keep it running
**[DELL] (Admin)**
```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0   # lid close on AC: do nothing
powercfg /setactive SCHEME_CURRENT
schtasks /Create /TN "llama-server" /TR "C:\llm\start-server.cmd" /SC ONLOGON /RL HIGHEST
```
**(USER)**
- Set Power mode to Best performance.
- Set Windows Update active hours to cover clinic time.
- Keep the Dell plugged in.
- Reboot once and confirm the server comes back by itself. A logon-triggered task needs the user to log in. If that
  is a problem, switch to NSSM (run as a service) later, and check that CUDA works under it.

---

## 3. MAC setup

### M1. Reach the Dell. This is GATE 3.
**Shortcut:** `backend/tools/check_reviewer_node.sh` runs M1 and M2 in one go. Store the key in the Keychain once
**(USER)**: `security add-generic-password -a "$USER" -s kkm-reviewer-key -w`. Then run
`DELL=<dell-ip> backend/tools/check_reviewer_node.sh`. The manual commands below do the same thing.

**[MAC]** Put the key in the environment by hand, then:
```bash
DELL=<dell-ip>
KEY=<paste>
curl -s -H "Authorization: Bearer $KEY" http://$DELL:8080/health
# expect {"status":"ok"}
```
Also check that the key is enforced: a request without the header must be refused. And check that the port is
closed to everyone else: from a phone on the same Wi-Fi, the URL must not respond.

### M2. Structured-output smoke test (synthetic text only, no patient data)
**[MAC]**
```bash
curl -s http://$DELL:8080/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d '{
  "messages":[{"role":"user","content":"Passage P1: \"Give paracetamol 1 g every 6 hours, maximum 4 g per day.\" Report says: paracetamol 1 g every 4 hours. List any contradiction with P1."}],
  "temperature":0, "max_tokens":300,
  "response_format":{"type":"json_schema","json_schema":{"name":"r","schema":{"type":"object","properties":{"findings":{"type":"array","items":{"type":"object","properties":{"claim":{"type":"string"},"passage_id":{"type":"string"},"quote":{"type":"string"}},"required":["claim","passage_id","quote"]}}},"required":["findings"]}}}
}'
```
**Pass:**
- The output is valid JSON matching the schema.
- It cites P1 with a word-for-word quote.
- The response's `timings` show tokens per second close to the D4 numbers.

### M3. Config placeholders (no code reads these yet)
When the reviewer is built, `backend/.env` will gain the lines below. `.env` is git-ignored, so the key stays local:
```
REVIEWER_ENABLED=0
REVIEWER_URL=http://<dell-ip>:8080
REVIEWER_API_KEY=<key>
REVIEWER_TIMEOUT_S=120
```

---

## 4. The reviewer: what was built, what comes next


### Built 2026-12-04 (MAC), the USER's chosen scope: module + experimental box
- **Backend `app/reviewer.py`.**
  - After a Mode A report is returned and audited, it is queued (one at a time, FIFO) for MedGemma 2 on the Dell.
  - The Dell gets the intake, the report as shown (empty fields removed) and the passages, cited ones first,
    trimmed to fit 16k context.
  - Output is forced to a JSON schema with up to 8 findings: category, evidence id + verbatim quote, the disputed
    report text, finding, severity.
- **Code checks every finding.**
  - The quote must be found word for word in the cited passage, the intake, or (only for internal contradictions)
    the report. A right quote with a wrong id gets its id corrected.
  - The disputed text must be in the report.
  - Every quantity in the finding must be in its quote or the disputed text.
  - Failures are kept but marked unverified, with the reason.
- **Never blocks the report.** An unreachable or slow Dell becomes a status ("unavailable"), not an error. Each
  review is appended to the audit store as a mode "R" row that names its report.
- **API:**
  - `TriageResponse.review` = `{key, status}`.
  - `GET /api/v1/review/{key}` returns the result.
  - Config: `REVIEWER_ENABLED`, `REVIEWER_URL`, `REVIEWER_TIMEOUT_S=240`, `REVIEWER_MAX_TOKENS=2500`,
    `REVIEWER_CONTEXT_TOKENS=16384`. The key comes from the Keychain (`kkm-reviewer-key`) unless
    `REVIEWER_API_KEY` is set.
- **Frontend.**
  - `ReviewBox.tsx` polls the review and shows a violet "Second-model review (MedGemma 2) — unverified ·
    EXPERIMENTAL" box after "Evidence gaps".
  - Checked findings are listed. Unchecked ones sit in a collapsed, greyed "model opinion, not checked" section.
  - The downloaded/printed report includes the same block if the review had finished at download time.
- **Finding: MedGemma 2 reasons on its own.** On a long review prompt it opens a reasoning channel
  (`<|channel>thought`) even with `enable_thinking=false`. llama-server's per-request `reasoning_budget` doesn't
  stop it. On a real dengue report it spent all 1,500 tokens reasoning and gave no answer. Fix: the request bans
  the channel-opening token through `logit_bias`; the token id is read from the server's `/tokenize`, not
  hard-coded. Result: schema-valid answer, 8 findings (6 checked, 2 unchecked), ~45 s with the prompt cached.
  No server change was needed.
- **Tests:** `backend/tests/test_reviewer.py` (20 checks, no model, no Dell). All 18 backend test modules pass;
  `tsc --noEmit` is clean.

### Revision 2 (2026-12-04, after the USER reviewed an ACS report)
The first version raised 8 points on an ACS report. 7 were noise: things the report already contained, or
hospital-level policy. It missed the real error: enoxaparin 40 mg once daily, a prophylaxis dose, given where ACS
treatment needs 1 mg/kg twice daily. Changes:
- **Harness:** the reviewer's instructions are now `backend/app/reviewer_harness.md`, editable and versioned. The
  file's hash is recorded in every audit row and shown in the box.
  - Role: a patient-safety checker for **red-flag errors only**, never an editor.
  - Categories: dose_error, contraindicated, under_triage, missed_danger_sign, missed_critical_action, wrong_fact,
    internal_contradiction. Severities: critical and major only.
  - It has an explicit do-not-report list (already in the report, non-urgent good practice, hospital/system items,
    background facts, style).
  - The report's own safety notes are to be checked too.
- **Per-drug dose comparison first:** the schema makes the model fill `drug_checks` (report dose vs passage dose,
  verdict) before any finding. A `differs` with a verified passage quote that the model didn't report becomes a
  dose_error finding, made by code (`origin: dose_check`).
- **Full passages:** sources now carry their whole cleaned chunk (`RetrievedSource.full_text`). It's excluded from
  the API response and the audit row. The reviewer gets full text first for drug passages, then cited ones, then
  the rest, falling back to the 600-character excerpt, and leaves a passage out only if even that doesn't fit.
- **Already-covered points are dropped by code:** a missed_danger_sign or missed_critical_action names its item in
  1-5 words. If every content word of that item appears in the report (5-letter stems, generic verbs ignored), or
  the report already quotes the same passage, the point is dropped. It stays in the audit row's `dropped` list,
  with a count in the box.
- **Smaller input:**
  - The report is sent as compact JSON without its citation list: 7,849 → ~5,400 tokens on the ACS report, measured
    with the Dell's tokenizer.
  - The context size is read from the Dell's `/props` (`n_ctx`), so raising `-c` on the Dell takes effect on the Mac
    automatically (capped by `REVIEWER_CONTEXT_MAX=32768`).
  - Quoted report text is checked against the report's plain text, not escaped JSON.
- **Live check on the same ACS report (one case: not an evaluation, and nothing was tuned on it):**
  - Noise: 8 points → 0.
  - It flagged enoxaparin as a **critical dose_error**, but its reasoning borrowed the "aged 75 and over" rule from
    the report's own faulty safety note, and its quote wasn't verbatim. Code correctly left it unchecked (greyed).
  - Its morphine point was dropped, because the report already mentions IV morphine.
  - 11 of 32 passages fit at 16k context. More would fit if the Dell ran `-c 32768`: comms #9.

### Still to do
Step 1 below is done (above). Step 3 is done as an experimental, flag-gated box. **Step 2 is next**, before any clinician sees the box:
1. Build the Mac reviewer module.
   - It sends the intake, the KKM passages and the report JSON to the Dell, using `response_format` json_schema and
     greedy decoding.
   - Code checks each finding: word-for-word quotes against passages or intake, numbers against KKM/FUKKM.
   - Findings go to the audit log.
   - If the Dell is offline, the box says "Review unavailable". The report is never blocked.
2. **Planted-error test before any UI.**
   - Plant known errors (wrong dose, missing red flag, under-triage, contradiction) in reports for the ~22 clinical
     cases in `backend/tests/eval/cases`. Measure the catch rate.
   - Measure false alarms on clean reports.
   - Control arm: Qwen reviewing its own reports.
   - A clinician scores findings blind.
   - The user sets the thresholds. Suggested: ≥ 70% caught, ≤ 1 false alarm per clean report, 0 harmful findings.
3. Only if it passes, add the highlighted box to `frontend/src/lib/report.ts`, after "Safety checks", with the
   neutral label "Second-model review (MedGemma 2), unverified".

Later options:
- The Dell serves Mode B imaging. Open decision: images would leave the Mac.
- 32 GB RAM in the Dell for the 26B-A4B model.

---

## Progress

| Step | Laptop | Status | Notes / measured numbers |
|---|---|---|---|
| D1 driver + `nvidia-smi` | DELL | ☑ | GTX 1660 Ti, 6144 MiB, driver 621.47 (CUDA UMD 13.5). No update needed. |
| D2 llama.cpp CUDA build | DELL | ☑ | release tag: **b12974** (CUDA 12.4 x64, commit 72a780e6a). SHA-256 of both zips verified. See note 1. |
| D3 MedGemma 2 E4B Q4_K_M GGUF | DELL | ☑ | repo/file: `ggml-org/medgemma-2-E4B-it-GGUF` / `medgemma-2-E4B-it-Q4_K_M.gguf` (5.25 GiB). SHA-256 verified. See note 2. |
| D4 GATE 1 llama-bench | DELL | ☑ accepted (USER, 2026-12-04) | pp512 / pp4096 / tg128: **431.0 / 394.7 / 49.5** (`-fa 1 -ub 512`). pp4096 is 1.3% under the 400 target; pp512 and tg128 pass; no OOM. First run (185 pp) was power-capped, fixed (note 3). Full table in [Dell measurements](#dell-measurements). |
| D5 GATE 2 llama-server @16k | DELL | ☑ | offloaded 43/43 layers, `-c 16384`, flash attention on, no OOM. VRAM used: **3735 MiB / 6144 MiB** (whole GPU). See note 4. |
| D6 network + firewall (A or B) | DELL + MAC | ☑ Dell side | option: **A (Tailscale)**. Dell 100.64.51.118, Mac 100.84.248.30. Rule "llama-server from Mac only" is on (remote = Mac only); no other inbound rule for `llama-server.exe`. Request without a key → 401. See note 5. Mac checks it in M1. |
| D7 power + autostart + reboot test | DELL | ☑ | Never sleep/hibernate on AC, lid close on AC = do nothing, logon task `llama-server` (highest privileges). Reboot test: see [Dell measurements](#dell-measurements). |
| M1 GATE 3 reach Dell, key enforced, port closed to others | MAC | ☑ | `/health` ok over Tailscale; no-key request → 401. Phone test skipped (USER decision): the server binds only to the Tailscale IP, and the firewall allows only the Mac. |
| M2 structured-output smoke test | MAC | ☑ (capped speed accepted, USER) | Schema-valid JSON; cites P1 word for word. tok/s: **before the restart: 5.3k prompt 390, output 46.8; after the restart: 180 / 28**. Speed fell to the power-capped level; see [Mac measurements](#mac-measurements). |

### Dell notes (2026-12-04): how the Dell setup differs from the steps above

1. **D2.** `releases/latest` now points to `v1.1.0`, which has no binaries (only `nightly-tag.txt`). The Windows CUDA
   builds are published as numbered `bNNNNN` pre-releases. Pick the newest `b` tag that has
   `llama-bNNNNN-bin-win-cuda-12.4-x64.zip` and the matching `cudart-...-cuda-12.4-x64.zip`.
2. **D3.** The `ggml-org` GGUF repo is **not gated**. It downloads without `hf auth login`, a token or Python 3.12.
   The HAI-DEF terms still apply to use, and the user accepts them on `google/medgemma-2-E4B-it`. A plain `curl`
   download stalled on the US CDN, so the official CLI was used instead, through the existing `uv`:
   `uvx --python 3.12 --from "huggingface_hub[hf_xet]" hf download ...` (~6 MB/s).
3. **D4.** Prompt processing is limited by a capped GPU clock, not by the model. With Windows power mode already at
   Best performance, the GPU boosts to 1455 MHz for a few seconds and then stays at 855 MHz. Suspects, all (USER):
   the Dell Power Manager thermal mode, the charger's wattage (the battery was charging at 42%), or a lower-wattage
   charger. llama.cpp also warns that the 1660 Ti has no tensor cores. A source build with `GGML_CUDA_FORCE_MMQ=ON`
   is a later option if the power fix is not enough.
   **Fixed:** the user set Dell Power Manager to Ultra Performance and rebooted. Prompt speed roughly doubled
   (pp4096 185 → 395); the GPU now runs at ~1875 MHz and ~43 W under load.
4. **D5.** `start-server.cmd` passes `--api-key-file C:\llm\api-key.txt` instead of `--api-key %KEY%`, so the key
   does not appear in the process command line. The key file's ACL allows only the Dell user. The script binds to
   the Dell's Tailscale IP and waits up to ~5 min for that address at logon, because Tailscale can start after the
   task.
5. **D6.** The firewall rule is narrower than the one in D6: remote address = the Mac's Tailscale IP,
   `-InterfaceAlias Tailscale`, `-Program C:\llm\llama-server.exe`, any profile. The Tailscale adapter's network
   category is not relied on. The script also disables any broad inbound rule Windows creates for
   `llama-server.exe` if someone clicks Allow on the first-run pop-up.
6. **Speed after the restart (comms #3).** After the 17:31 restart the GPU is held at **855 MHz** again under load
   (max 2100). A 5,102-token synthetic prompt ran at 178 tok/s and output at 25 tok/s, matching the Mac's 180 / 28.
   - **It is not:** heat (58-64 °C), the GPU power limit (80 W allowed, ~28 W drawn, driver reports no active
     throttle reason), Windows power mode (still Best performance), the llama-server flags, or the task's priority.
     The cap is the same 855 MHz the bench hit before the power fix.
   - **The settings are correct:** BIOS `ThermalManagement = UltraPerformance` (read through Dell's BIOS WMI as
     Admin), `TurboMode = Enabled`, and Dell Power Manager shows Ultra Performance. The charger is the 240 W Dell.
   - **Most likely cause: the worn battery.** It holds 13.7 Wh of its 68 Wh design (about 20%), and Dell reports
     "Poor health". It was charging slowly (~1 W) at ~53%. Dell firmware limits the GPU when the battery can't
     help with peak power. The cap comes and goes: the same battery gave full speed at ~17:00-17:15.
   - **USER decision (2026-12-04):** accept the capped speed for now and test with the app. Expect about 180 tok/s
     prompt and 25-28 tok/s output, about 75 s per review. Lasting fix: a new battery. Untested options:
     BIOS `PrimaryBattChargeCfg = PrimAcUse` (it's `Adaptive` now), or try running without the battery on AC.

## Dell measurements

Measured 2026-12-04 on the Dell G3 15 3500, plugged in.

**GPU and driver** (`nvidia-smi`):
```
| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: 13.5     |
|   0  NVIDIA GeForce GTX 1660 Ti   WDDM  |   00000000:01:00.0 Off |                  N/A |
```

**llama.cpp release:** `b12974` (Windows CUDA 12.4 x64 build, commit `72a780e6a`).

**Model:** repo `ggml-org/medgemma-2-E4B-it-GGUF`, file `medgemma-2-E4B-it-Q4_K_M.gguf` (5.25 GiB).

**llama-bench** (server stopped first; the 6 GB card cannot hold both):
```
C:\llm\llama-bench.exe -m C:\llm\models\medgemma-2-E4B-it-Q4_K_M.gguf -ngl 99 -p 512,4096 -n 128 -fa 0,1 -ub 512,1024
```
| model                          |       size |     params | backend    | ngl | n_ubatch |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | --: | --------------: | -------------------: |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |      512 |   0 |           pp512 |        432.29 ± 1.55 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |      512 |   0 |          pp4096 |        393.79 ± 1.46 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |      512 |   0 |           tg128 |         49.16 ± 0.12 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |      512 |   1 |           pp512 |        431.00 ± 0.40 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |      512 |   1 |          pp4096 |        394.71 ± 1.24 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |      512 |   1 |           tg128 |         49.49 ± 0.35 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |     1024 |   0 |           pp512 |        422.15 ± 0.49 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |     1024 |   0 |          pp4096 |        373.44 ± 1.60 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |     1024 |   0 |           tg128 |         46.08 ± 0.16 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |     1024 |   1 |           pp512 |        417.38 ± 3.47 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |     1024 |   1 |          pp4096 |        382.12 ± 1.30 |
| gemma4 E4B Q4_K - Medium       |   5.25 GiB |     7.52 B | CUDA       |  99 |     1024 |   1 |           tg128 |         46.80 ± 0.11 |

build: 72a780e6a (12974)

**Chosen flags:** `-fa on -ub 512` (best pp4096, 394.7; also the best tg128, 49.5). The full line in
`C:\llm\start-server.cmd`:
```
llama-server.exe -m C:\llm\models\medgemma-2-E4B-it-Q4_K_M.gguf -ngl 99 -fa on -ub 512 -c 32768 --parallel 1
  --host 100.64.51.118 --port 8080 --api-key-file C:\llm\api-key.txt --no-webui
```
`-fa on` is the server syntax in this build (`-fa, --flash-attn [on|off|auto]`, default `auto`). `-ub 512` is the
default, written out so the choice is visible. **Gate 1 is borderline:** pp4096 is 394.7, 1.3% under the 400 target.

**Offload log line** (this build hides it at the default log level; seen once with `-lv 4` on 127.0.0.1, with no
requests sent; the verbose flag is not in `start-server.cmd`):
```
load_tensors: offloaded 43/43 layers to GPU
load_tensors:        CUDA0 model buffer size =  3167.22 MiB
load_tensors:   CPU_Mapped model buffer size =  2205.00 MiB   (per-layer embedding tables, kept in RAM by design)
llama_context: flash_attn            = enabled
llama_kv_cache:      CUDA0 KV buffer size =   256.00 MiB  (+ 40.00 MiB)
```

**VRAM used** with the server running at `-c 16384`: **3735 MiB / 6144 MiB** for the whole GPU (llama.cpp's own
estimate: 3588 MiB = 3167 model + 296 KV cache + 125 compute). About 2.4 GB free.

**Context raised to 32k (2026-12-04, comms #9/#10, USER agreed).** `start-server.cmd` now has `-c 32768` instead of
`-c 16384`; nothing else changed. After the task restarted:
- `/props` → `n_ctx` 32768. Without the key, `/props` and `/v1/models` → 401.
- VRAM: **3995 MiB / 6144 MiB** idle (+260 MiB vs 16k). Peak **4110 MiB** while filling 25.5k tokens. No OOM,
  ~2 GB free.
- Speed at that depth, capped GPU (855 MHz), synthetic text, cache off: 25,517-token prompt at **133 tok/s**
  (~192 s), output **19 tok/s**. Long prompts are slower per token than the 5k test (178 / 25), because attention
  cost grows with length.

**Power mode:** Windows plan "Ultimate Power Plan", power mode overlay **Best performance** (on AC and battery),
Dell Power Manager **Ultra Performance** (set by the user). Sleep and hibernate on AC: never. Lid close on AC: do
nothing. On AC power. Under load the GPU runs at ~1875 MHz and ~43 W (it was capped at 855 MHz / ~30 W before).

**Restart result: PASS.** The user restarted the Dell after the flag change. It booted at 17:31:08; the user logged
in and the logon task ran at 17:31:30. llama-server (with `-fa on -ub 512`) was up at 17:31:52 and loaded the model
in ~14 s. `curl http://100.64.51.118:8080/health` → `{"status":"ok"}`. `/v1/models` without the key → 401, with the
key → 200. VRAM 3736 MiB / 6144 MiB. (An earlier reboot at 16:58, before the flag change, also auto-started it.)

## Mac measurements

Taken from the Mac over Tailscale (direct LAN path, ~8 ms), using `backend/tools/check_reviewer_node.sh` plus a
5,312-token synthetic prompt sent with `cache_prompt:false` and a unique first line, so the cache doesn't help.
Synthetic text only.

| When | Dell server flags | Prompt (5.3k tok) | Output | Checks |
|---|---|---|---|---|
| 2026-12-04 ~17:00, before the flag change and restart | first D5 flags | **385 / 391 tok/s** (13.7 s) | **46.8 tok/s** | all pass |
| 2026-12-04 17:40, after the restart (`-fa on -ub 512`) | final | **180 / 181 tok/s** (29.5 s) | **28.0 tok/s** | all pass |
| 2026-12-04 17:55, re-measured after Dell note 6 (worn-battery cap) | final | **186 / 180 tok/s** (28.5-29.5 s) | **25.1-25.4 tok/s** | — |

After the restart, both speeds match the power-capped state in Dell note 3 (pp ~185, GPU held at 855 MHz).
`-fa on -ub 512` measured as the fastest in llama-bench, so the flags can't explain a 2x drop. The likely cause is
the GPU clock or power limit coming back after the restart: Dell Power Manager mode, charger or battery state, or
heat. The Dell checks this; see comms #3.

Estimated time per review (~9k input tokens + ~600 output tokens): about **35-40 s** at the uncapped speed, about
**75 s** capped.

