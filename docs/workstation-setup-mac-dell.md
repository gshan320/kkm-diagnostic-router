# Two-workstation setup: MacBook (app) + Dell G3 (MedGemma 2 reviewer node)

Status: **preparation only.** Hardware and network setup can be done now. The reviewer code on the Mac is not built
yet. It waits until independent MedGemma 2 regression tests and comparisons are published (user decision,
2026-12-04).

> **For a Claude Code session reading this on either laptop:** this file is the shared state between the two
> sessions, because they do not share memory. Read it all before acting.
>
> - Start every command you propose or run with the laptop it runs on: **[MAC]** or **[DELL]**.
> - Only run steps marked for your own laptop.
> - Steps marked **(USER)** need a person: a GUI installer, a login, accepting licence terms, or an admin prompt.
>   Ask the user to do those.
> - When a step is done, tick it in the [Progress](#progress) table. Commit and push only when the user says so
>   (`git pull --rebase` first, because the other laptop may have pushed).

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

## 4. What comes next (NOT now)

After independent MedGemma 2 results are published and the user gives the go-ahead:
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
| D1 driver + `nvidia-smi` | DELL | ☐ | |
| D2 llama.cpp CUDA build | DELL | ☐ | release tag: |
| D3 MedGemma 2 E4B Q4_K_M GGUF | DELL | ☐ | repo/file: |
| D4 GATE 1 llama-bench | DELL | ☐ | pp512 / pp4096 / tg128: |
| D5 GATE 2 llama-server @16k | DELL | ☐ | VRAM used: |
| D6 network + firewall (A or B) | DELL + MAC | ☐ | option: |
| D7 power + autostart + reboot test | DELL | ☐ | |
| M1 GATE 3 reach Dell, key enforced, port closed to others | MAC | ☐ | |
| M2 structured-output smoke test | MAC | ☐ | tok/s: |
