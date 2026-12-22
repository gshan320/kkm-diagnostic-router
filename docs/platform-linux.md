# Running on Linux with an NVIDIA GPU

Measured 2026-12-22 on the Dell G3 15 3500: i7-10750H, 16 GB RAM, GTX 1660 Ti 6 GB, Fedora Workstation 45,
driver 620.85.02. Results against Windows and the Mac are in
[os-comparison-windows11-fedora45.md](os-comparison-windows11-fedora45.md).

## Setup

```bash
backend/tools/build_llama_cpp.sh      # llama-server, built in a CUDA 12.9 container (podman)
./init_project.sh                     # Python environment, frontend packages, checks
backend/tools/get_llama_models.sh     # Qwen3.5-9B (5.7 GB) and the reranker, into ~/llm/models
(cd backend && ../.venv/bin/python -m app.sentence_vectors)   # optional, once the index exists: see "Stored sentence vectors"
./backend/run.sh                      # starts both model servers and the API, stops them on exit
cd frontend && npm run build && npm run start
```

- Python must be 3.14 or older: ChromaDB needs `onnxruntime`, which has no wheel for Fedora's Python 3.15.
- The corpus (`backend/data/chroma_db`, `raw_pdfs`, `raw_json`, `condition_cards.json`, `sections.json`) is not in
  git. Copy it, or run `python -m app.ingest --reset`.
- Scanned PDFs only: `sudo dnf install tesseract tesseract-langpack-eng`, then `tools/ocr_pdf.py`.

## The switch

`KKM_PLATFORM` in `backend/.env` is `auto`, `macos` or `linux`, and selects `backend/platforms/<name>.env`. Override a
line in `backend/.env` or the shell, not in the platform file. To go back to Qwen3-8B:

```bash
LLAMA_MODEL=${HOME}/llm/models/Qwen3-8B-Q4_K_M.gguf
LLAMA_TOKENIZER=mlx-community/Qwen3-8B-4bit
LLAMA_GPU_LAYERS=99
RERANK_DEVICE=cpu
```

## Why these settings

**llama.cpp, not MLX.** MLX installs on Linux, but on this card Qwen3-8B read at 8 tok/s and ran out of memory at a
4,096-token prompt.

**A CUDA 12 build.** llama.cpp's start-up message recommends its Pascal integer path for GTX 16-series cards, and
CUDA 13 can no longer compile it. Qwen3-8B, tok/s:

| Build | Read, 512 tokens | Read, 4,096 tokens | Write |
|---|---:|---:|---:|
| CUDA 13.5 (host) | 158 | 136 | 41.4 |
| CUDA 12.9 with the Pascal path | 517 | 411 | 41.8 |

**Qwen3.5-9B with an 8-bit KV cache.** At an 8k prompt it read 436 tok/s, against 351 with a 16-bit cache, and used
less memory.

**The reranker on the GPU.** It was the slowest stage: 13 calls of 2.5 s per report on the CPU.

| Reranker, 26 recorded calls | Seconds per call | Same passages as PyTorch |
|---|---:|---:|
| PyTorch, CPU | 2.5 | reference |
| OpenVINO, CPU (7 calls) | 2.5 | 7 of 7 |
| llama-server, 32-bit | 0.43 | 25 of 26 |
| llama-server, 16-bit | 1.6 | 25 of 26 |
| llama-server, 8-bit | 0.24 | 21 of 26 |

32-bit is the default: 16-bit is slow on this card and 8-bit changes the evidence. If the server is not running, or
fails during a report, the app uses the CPU model.

**32 of Qwen's 33 layers on the GPU.** Beside the reranker, all 33 left 6 MiB free. 32 leaves about 140 MiB and costs
writing speed (34.6 to 30.1 tok/s). With `RERANK_DEVICE=cpu`, or a card with 8 GB or more, use `LLAMA_GPU_LAYERS=99`.

**Performance mode.** `tools/hold_performance.py` holds the system's Performance profile while a model server runs and
releases it afterwards. No root needed. `KKM_HOLD_PERFORMANCE=0` turns it off.

## Where the time goes

Website sample "Adult chest pain, shocked", seconds:

| Stage | Qwen3-8B, reranker on CPU | Qwen3.5-9B, reranker on GPU |
|---|---:|---:|
| First model call | 2.7 | 4.2 |
| Retrieval | 50.4 | 21.6 |
| Reading the prompt | 21.8 | 17.4 |
| Writing the answer | 17.8 (501 tokens) | 43.1 (1,291 tokens) |
| Checks | 2.6 | 0.2 |
| **Total** | **95.3** | **86.6** |

These runs were made before the sentence vectors below were stored.

## Stored sentence vectors

Every report ranks 100-200 guideline sentences against the patient's problem. Embedding them took 9-16 s of CPU each
time. `app/sentence_vectors.py` now keeps the vectors in `backend/data/sentence_vectors.db`, on macOS as well.

- Checked on six cases (ACS, dengue, asthma, eclampsia, snakebite, rhabdomyolysis): the sentences sent to the model were
  identical with and without the store, and the step fell to 0.4 s.
- Full report, `acs-stemi-58m`, both runs straight after a restart: 82.8 s before, 65.7 s with the vectors stored.
  Website sample: 86.6 s before, 76.5 s after. The clinical content was identical in both.
- A report saves the vectors it is missing, so only the first report on a topic pays. The command above fills all
  83,000 in advance; it can be stopped and restarted. The full file is 391 MB.
- Filling everything on the CPU was stopped early: an estimated two hours or more, at 92-93 C. This machine's file was
  made on the GPU instead (23 minutes, a separate PyTorch CUDA environment, not part of the project). Of 6,656
  sentences computed both ways, no value differed by more than 0.000005, and the six cases above were identical.
- Only guideline sentences are stored, as a hash and a vector. Text from the patient's intake is never written there.
- After a re-ingest, run it again for new text. Old rows are harmless; delete the file to reclaim the space.
- `SENTENCE_VECTORS=0` in `backend/.env` turns it off.

## Known limits

- VRAM is nearly full. Do not start games, CUDA programs or the MedGemma reviewer beside the app.
- The same patient can get differently worded reports. See the comparison document.
- `tests/test_prompt_cache.py` tests the MLX cache and skips itself on Linux.
