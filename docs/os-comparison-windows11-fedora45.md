# Dell G3 15 3500: Windows 11 vs Fedora 45

Measured 2026-12-22. Windows was not re-run; its figures come from `workstation-setup-mac-dell.md` and `comms.md`
(2026-12-04).

**What can be compared.** Under Windows this Dell only ever ran MedGemma 2 E4B, so section 1 is the only OS
comparison. Qwen and the app ran on the MacBook Air M4 before, so section 2 is Dell against Mac.

## 1. Windows 11 vs Fedora 45 (MedGemma 2 E4B Q4_K_M)

Same laptop, model file, llama.cpp commit (`72a780e6a`, b12974) and flags (`-ngl 99 -fa 1 -ub 512`).

| Test | Windows 11, full speed | Fedora 45 | Change |
|---|---:|---:|---:|
| pp512, tok/s | 431.0 | 440.5 | +2.2 % |
| pp4096, tok/s | 394.7 | 405.8 | +2.8 % |
| tg128, tok/s | 49.5 | 52.5 | +6.1 % |
| Server, ~5k prompt, read tok/s | 385 / 391 | 397 / 397 | +1 to 3 % |
| Server, ~5k prompt, write tok/s | 46.8 | 46.8 / 46.6 | none |
| VRAM idle / peak at `-c 32768`, MiB | 3995 / 4110 | 3967 / 4087 | about the same |

Against Windows with the GPU held at 855 MHz:

| Test | Windows 11, capped | Fedora 45 | Ratio |
|---|---:|---:|---:|
| ~5k prompt, read / write tok/s | 178 / 25 | 397 / 47 | 2.2x / 1.9x |
| ~25k prompt, read / write tok/s | 133 / 19 | 312 / 38 | 2.3x / 2.0x |

- The cap came and went on Windows and was blamed on the battery, which still holds about 20 % of its design charge
  (903 of 4474 mAh). It was not seen on 2026-12-22: 1425-1875 MHz under load, up to 84 C. One day does not show that
  Fedora prevents it.
- Other things changed too: driver 620.85 vs 621.47, and a local CUDA 13.5 build vs the prebuilt CUDA 12.4 one.
- The Windows server figures were taken from the Mac over Tailscale, the Fedora ones locally, on similar but not
  identical text.
- MedGemma has not been measured on the faster CUDA 12 build the app now uses.

## 2. Report quality and time: Dell on Fedora vs MacBook Air M4

Recorded case `acs-stemi-58m`. The Mac answers were rescored with today's answer key; their scores did not change.

| Machine, model | Date | Time | Score | Disposition (key: ICU/HDU) |
|---|---|---:|---:|---|
| Mac, Qwen3-8B 4-bit | 2026-09-30 | 146.6 s | 73 % | ward, too low |
| Mac, MedGemma 1.5 4B | 2026-10-02 | 144.8 s | 66 % | ward, too low |
| Fedora, Qwen3-8B Q4_K_M | 2026-12-22 | 96.2 s | 68 % | ward, too low |
| Fedora, Qwen3.5-9B Q4_K_M, run 1 | 2026-12-22 | 81.6 s | 89 % | ICU/HDU |
| Fedora, Qwen3.5-9B Q4_K_M, run 2 | 2026-12-22 | 82.8 s | 84 % | ICU/HDU |
| Fedora, Qwen3.5-9B Q4_K_M, run 3 | 2026-12-22 | 66.2 s | 84 % | ICU/HDU |

- **The better reports come from the model, not the OS.** The same model scored 68 % on Fedora and 73 % on the Mac.
- Qwen3.5-9B named aortic dissection, immediate reperfusion and the right disposition. Qwen3-8B missed all three on
  both machines.
- Qwen3.5-9B has no recorded chest pain run on the Mac, so it is not known whether the Mac would score the same.
- This is one case. The code and corpus also changed after the Mac runs, so the time difference is not purely the
  machine.
- These runs predate the stored sentence vectors, which cut run 2's time to 65.7 s with identical content
  ([platform-linux.md](platform-linux.md)).
- Runs 1 and 2 used identical input and differ by 5 points. The server had 0 prompt tokens cached in run 1 and 1,546 in
  run 2; runs 2 and 3 gave identical answers. Run 3 is faster because the whole prompt was cached.

### Errors to know about in the Qwen3.5-9B reports

- **Enoxaparin 40 mg once daily** was written in all three runs and in the website sample. That is below the treatment
  dose the formulary gives for this condition (1 mg/kg every 12 hours). The app flags it in red, "BELOW THIS
  CONDITION'S DOSE". Since these runs the app also replaces it with the formulary dose for the patient's weight and
  marks it as corrected. It leaves the flag only, with no change, for patients aged 75 or over, over 100 kg, pregnant,
  already anticoagulated or with any renal concern. No report has been generated since that change.
- None of the three `acs-stemi-58m` runs listed cardiogenic shock as a red flag.

## 3. Website sample "Adult chest pain, shocked"

A different patient from section 2, with no answer key, so there is no score.

| | Qwen3-8B | Qwen3.5-9B |
|---|---|---|
| Time | 95.3 s | 86.6 s |
| Triage | Level 1 | Level 1 |
| Diagnosis | ACS | ACS, likely STEMI |
| Differentials | pulmonary embolism | aortic dissection, pulmonary embolism |
| Investigations | 1 | 6 |
| Drugs | 2 | 6 |
| Checklist items reported missing | 8, including the reperfusion decision | none |
| Disposition | resuscitation bay (raised by the app's guardrail) | ICU/HDU |

The Qwen3-8B run had the reranker on the CPU and the Qwen3.5-9B run had it on the GPU. Reports, screenshots and raw
answers are in `backend/data/eval_runs/fedora-20261222-*` and `20261222-163154` (not in git).
