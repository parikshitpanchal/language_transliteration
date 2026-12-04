# Project Analysis Report — `language_transliteration`

**Project:** Indic Address Transliteration Microservice (English → Gujarati / Hindi)
**Report generated:** 2026-12-04
**Location analyzed:** `/run/media/parik/OS/My Project/language_transliteration`
**Method:** full source inspection + direct binary parsing of the ONNX model files + analysis of the recorded load-test CSV. No code was executed against an external service.

---

## 1. Executive Summary

| Question | Answer |
| :--- | :--- |
| What is this project? | A REST microservice that transliterates Indian address text from Roman English into Gujarati (`gu`) and Hindi (`hi`), with grammar-aware restructuring of prepositions into Indic postpositions. |
| What does it use? | Python 3.12 standard-library `http.server`, NumPy, ONNX Runtime, INT8-quantized ONNX models, JSON dictionaries, Docker. |
| Which model is used? | **AI4Bharat IndicXlit** — a multilingual encoder–decoder Transformer. Exported and dynamically INT8-quantized to ONNX in this repo. |
| Local or cloud? | **100% local / on-premise.** Inference runs on the local CPU via ONNX Runtime (`CPUExecutionProvider`). There is **no LLM, no API key, no OpenAI/Gemini/Anthropic call, and no cloud inference**. The only outbound URL anywhere is a Google Fonts CSS link in the standalone web UI (browser-side styling). |
| How many parameters? | **≈ 11.49 million parameters per language model** (4,753,408 encoder + 6,734,336 decoder). The Gujarati and Hindi ONNX files are **byte-identical** — it is one shared multilingual checkpoint addressed via a different language token. |
| How is inference done? | Greedy decoding (`argmax`, top-1), max 40 generated tokens, ONNX opset 17, single-threaded CPU, dynamic QuantType.QUInt8 weight quantization. |
| Performance (recorded CSV) | 150/150 requests successful, avg 11.07 ms latency, avg 87.17 MiB RAM, avg ~1% CPU. |

---

## 2. What the Project Does

Input: an English/Romanized address string.
Output: the same address rendered in Gujarati or Hindi script, with:
- English prepositions converted to Indic postpositions (`behind bus station` → `બસ સ્ટેશન ની પાછળ` / `बस स्टेशन के पीछे`),
- numbers, flat/plot numbers, pincodes, phone numbers and alphanumeric codes (`B-401`, `12/A`) preserved verbatim,
- acronyms spelled phonetically letter-by-letter (`KD` → `કેડી` / `केडी`),
- known address terms handled by hot-reloadable dictionaries,
- unknown words (proper nouns) handled by the neural model.

### 3-Tier Hybrid Pipeline

```
Input address
   │
   ├─ 1. Rule & grammar pre-processor (regex + Python)
   │     • normalize commas / abbreviation periods / colons
   │     • split mid-clause prepositions into separate clauses
   │     • detect & invert prepositions → postpositions
   │
   ├─ 2. Domain dictionary matcher (hot-reloadable JSON)
   │     • longest multi-word phrase match first
   │     • single-word lookup
   │     • letter-map for ALL-CAPS abbreviations
   │
   └─ 3. Neural fallback — quantized ONNX INT8 IndicXlit
         • greedy encoder–decoder inference per unknown word
         • result cached in memory (word → transliteration)
```

Code reference: `transliterator.py` → `AddressTransliterator.transliterate()` → `_process_segment()` → `_transliterate_text()` → `_transliterate_token()` → `_transliterate_word()` → `OnnxXlitEngine.translit_word()`.

---

## 3. Technology Stack

### Runtime / framework
| Component | Version / detail | Source |
| :--- | :--- | :--- |
| Python | 3.12 (`python:3.12-slim` base image) | `Dockerfile` |
| Web server | Built-in `http.server.HTTPServer` + `BaseHTTPRequestHandler` — **no Flask/FastAPI/Django** | `api.py`, `web_ui.py` |
| Numerical | NumPy `2.5.3` | `requirements.txt` (UTF-16LE encoded) |
| Inference | ONNX Runtime `1.30.0`, `CPUExecutionProvider` | `requirements.txt`, `transliterator.py` |
| Supporting | `flatbuffers==25.12.1`, `packaging==26.3`, `protobuf==7.36.2` | `requirements.txt` |
| Container | Docker + Docker Compose v3.8, image `language_transliteration:latest`, container `translit-api` | `Dockerfile`, `docker-compose.yml` |
| Optional (dev/export only) | PyTorch + `ai4bharat.transliteration.XlitEngine` (fairseq) — used only in `export_onnx.py` and as a runtime fallback; **not installed in the production image** | `export_onnx.py`, `transliterator.py` |
| Benchmark extras | `psutil` (used by `benchmark*.py`, not in `requirements.txt`) | `benchmark.py` |

### Dependencies as declared
`requirements.txt` contains exactly 5 packages:
```
flatbuffers==25.12.1
numpy==2.5.3
onnxruntime==1.30.0
packaging==26.3
protobuf==7.36.2
```
(Note: the file is saved in UTF-16LE with BOM, which is unusual and may confuse some tooling.)

---

## 4. The Model — AI4Bharat IndicXlit

### 4.1 Identity and provenance
- Name: **IndicXlit** from **AI4Bharat** (Indian multilingual transliteration model).
- Original framework: **PyTorch + fairseq**, loaded via `ai4bharat.transliteration.XlitEngine`.
- In production it is used as a **converted, quantized ONNX model**, exported by `export_onnx.py` with `torch.onnx.export(..., opset_version=17)` and `onnxruntime.quantization.quantize_dynamic(weight_type=QuantType.QUInt8, per_channel=False)`.
- Multilingual design: a single source vocabulary of 54 Roman characters and a single shared target vocabulary of 806 subword units covering many Indic scripts. Language is selected by a language token (`__gu__`, `__hi__`).

### 4.2 Architecture (extracted from the ONNX graphs)
| Property | Value | Evidence |
| :--- | :--- | :--- |
| Type | Transformer encoder–decoder (fairseq style) | Weight names `encoder.layers.*`, `decoder.layers.*` |
| Encoder layers | **6** | `encoder.layers.0` … `encoder.layers.5` |
| Decoder layers | **6** | `decoder.layers.0` … `decoder.layers.5` |
| Model / embedding dim (`d_model`) | **256** | all `[256]` and `[256,256]` tensors |
| Attention heads | **4** | attention reshape constants `4`, `4`; head dim 64 = 256/4 |
| Feed-forward hidden dim | **1024** | `fc1.bias [1024]`, `[256,1024]` and `[1024,256]` matrices |
| Source vocab | **54** characters (a–z, `<s>`,`<pad>`,`</s>`,`<unk>`, madeupwords, 30+ `__lang__` tokens) | `src_vocab.json` |
| Target vocab | **806** subword units (shared across Indic scripts) | `tgt_vocab.json` |
| Encoder embedding | `[54, 256]` quantized | initializer `encoder.embed_tokens.weight_quantized` |
| Decoder embedding | `[806, 256]` quantized | initializer `decoder.embed_tokens.weight_quantized` |
| Output projection | `[256, 806]` | initializer with dims `[256,806]` |
| Language token index | gu: **37** (`__gu__`), hi: **38** (`__hi__`) | `model_config.json` |
| Decoder start token | EOS (index 2) | `decoder_start_token_idx = 2` |
| ONNX IR version | **8** | parsed `ModelProto.ir_version` |
| ONNX opset | **17** (configured; `OperatorSetIdProto` not explicitly serialized in these files) | `model_config.json`, `export_onnx.py` |
| Quantization | **Dynamic INT8 (QUInt8 weights), per_tensor, per_channel=False** | `export_onnx.py`, `quantized: true` in config |
| Generation | Greedy `argmax`, `topk=1`, ≤ 40 steps, PAD/UNK masked to `-inf` | `OnnxXlitEngine.translit_word()` |

### 4.3 Parameter count (directly computed)
I decoded the ONNX protobuf initializers directly (no `onnx`/`onnxruntime` installed in this environment) and summed the element counts of all weight tensors:

| Component | Initializers | Raw tensor entries | Quantization metadata (scale/zero-point) | **Actual parameters** |
| :--- | ---: | ---: | ---: | ---: |
| `encoder.int8.onnx` | 175 | 4,753,482 | 74 | **4,753,408** |
| `decoder.int8.onnx` | 286 | 6,734,460 | 124 | **6,734,336** |
| **Total per language** | 461 | 11,487,942 | 198 | **≈ 11,487,744 (~11.49 M)** |

Note: weights are stored as INT8 bytes, so the on-disk model is ~14.1 MB per language rather than ~46 MB at FP32. The parameter **count is unchanged** by quantization.

**Important finding:** `md5sum` shows the Gujarati and Hindi `.onnx` files are **byte-for-byte identical**:
```
f487aa06a9d23c1f7114d9a4881ddbee  gu/decoder.int8.onnx
662a749d62b769cfd215c5c4179ecebb  gu/encoder.int8.onnx
f487aa06a9d23c1f7114d9a4881ddbee  hi/decoder.int8.onnx   ← same
662a749d62b769cfd215c5c4179ecebb  hi/encoder.int8.onnx   ← same
```
Both vocab files are also identical. Therefore this is **one shared 11.49M-parameter multilingual checkpoint**, duplicated into two directories; the only difference at runtime is `src_lang_token_idx` (37 vs 38) in `model_config.json`. Because `api.py` pre-warms both engines in separate ONNX sessions, both copies (~23 M parameter-weights, ~28 MB on disk) are resident at runtime.

### 4.4 Model files
| File | Size | Role |
| :--- | ---: | :--- |
| `onnx_models/gu/encoder.int8.onnx` | 6,104,410 B (5.9 MiB) | Encoder graph |
| `onnx_models/gu/decoder.int8.onnx` | 8,300,000 B (~8.0 MiB) | Decoder graph |
| `onnx_models/hi/encoder.int8.onnx` | 6,104,410 B | Same as gu (identical bytes) |
| `onnx_models/hi/decoder.int8.onnx` | ~8.3 MB | Same as gu (identical bytes) |
| `src_vocab.json` (×2) | small | 54-token Roman source vocabulary |
| `tgt_vocab.json` (×2) | 8 KB | 806-token target vocabulary |
| `model_config.json` (×2) | small | Language token index, special token IDs, opset 17, `quantized: true` |

### 4.5 Backend selection / fallback
`AddressTransliterator._load_neural_engine(backend="auto")`:
1. **ONNX first** — loads `onnx_models/<lang>/encoder.int8.onnx` and `decoder.int8.onnx` with `sess_options.intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `ORT_ENABLE_ALL`, CPU provider. This is the active production path.
2. **PyTorch fallback** — if ONNX is absent/fails, it patches `torch.load` and loads `ai4bharat.transliteration.XlitEngine(lang, beam_width=4, rescore=False)`. This path is **not used in the Docker image** (torch/fairseq are not in `requirements.txt`) and exists for local development.
3. If neither works, it degrades to dictionary-only mode.

A per-process registry `_TRANSLITERATOR_REGISTRY` caches one `AddressTransliterator` per `(lang, backend)`, and each instance caches neural word results in `self.cache`.

---

## 5. Local vs Cloud — definitive answer

**This project does not call any cloud model API.** There is no:
- `openai`, `anthropic`, `google.generativeai`, `transformers`, `huggingface_hub`, `requests` library usage,
- API key or token in `.env` / `.env.example` / source (the only `.env` keys are `PORT`, `RESERVED_MEMORY`, `MAX_MEMORY`, `RESERVED_CPU`, `MAX_CPU`),
- external inference endpoint.

All inference is **local, on CPU**, using ONNX Runtime and the bundled INT8 files. `api.py` and `web_ui.py` are local HTTP servers. `load_test_transliteration.py` posts to `http://localhost:8000/transliterate`. `benchmark.py` explicitly reports `CUDA available` and CPU-only execution.

The single external URL in the whole codebase is in `web_ui.py` lines 40–42: Google Fonts CSS (`fonts.googleapis.com` / `fonts.gstatic.com`) loaded by the browser for styling — no data is sent to it, and it is unrelated to inference.

### What is *not* in this project
No LLM, no RAG, no embedding database, no vector store, no fine-tuning/training code (only export/quantization), no GPU inference, no beam search in the active ONNX path, no batching (one word at a time, greedy).

---

## 6. File-by-File Inventory

| File | Lines | Purpose |
| :--- | ---: | :--- |
| `transliterator.py` | 501 | Core engine: `OnnxXlitEngine`, `AddressTransliterator`, grammar rules, dictionaries, acronym maps, CLI. |
| `api.py` | 152 | Zero-dependency REST API. Pre-warms gu + hi engines at boot. Endpoints `/transliterate`, `/health`. CORS enabled. |
| `web_ui.py` | 819 | Standalone local browser UI (port 5000/5005) for single and batch transliteration; uses the same core engine. |
| `export_onnx.py` | 319 | Converts AI4Bharat IndicXlit PyTorch/fairseq model → ONNX → INT8 dynamic quantization; writes vocab/config sidecars; sanity-checks outputs. |
| `benchmark.py` | 100 | PyTorch-backend resource benchmark (RAM, CPU, throughput, cached vs uncached). |
| `benchmark_onnx.py` | 66 | ONNX-backend resource benchmark. |
| `load_test_transliteration.py` | 203 | Load test: 150 addresses at configurable RPM, measures HTTP latency + Docker CPU/RAM, writes timestamped CSV. |
| `address_terms.json` | — | Gujarati dictionary: 27 prepositions, 47 phrases, 156 words. |
| `address_terms_hi.json` | — | Hindi dictionary: 28 prepositions, 63 phrases, 180 words. |
| `ahmedabad_150_addresses.json` | — | Benchmark dataset: 150 real Ahmedabad addresses with `id`, `address`, `language`. |
| `load_test_20260930_154623.csv` | 150 rows | Recorded load-test results (latency, Docker CPU/RAM, inputs/outputs). |
| `requirements.txt` | 5 pkgs | Production dependencies (UTF-16LE encoded). |
| `Dockerfile` | 28 | `python:3.12-slim`, installs requirements, copies code + models, healthcheck on `/health`, runs `api.py`. |
| `docker-compose.yml` | 24 | Builds image, binds `${PORT:-8000}`, mounts dictionaries read-only (hot reload), CPU/RAM limits. |
| `.env` | 14 | `PORT=8000`, `RESERVED_MEMORY=128M`, `MAX_MEMORY=512M`, `RESERVED_CPU=0.25`, `MAX_CPU=1.00`. |
| `.env.example` | 16 | **Misnamed** — contains `.gitignore` patterns (pycache, venv, `load_test_*.csv`, `.DS_Store`), not example env vars. |
| `.dockerignore`, `.gitignore` | small | Ignore rules for Docker build and git. |
| `README.md`, `QUICKSTART.md` | 178 / 89 | Documentation (note: README's Indic-script examples are mojibake/garbled in the file). |
| `language_transliteration.rar` | 22.6 MB | RAR v5 archive — likely a project backup; not needed at runtime (not copied into the image). |
| `onnx_models/{gu,hi}/` | ~14 MB each | Quantized ONNX models, vocabularies, configs (see §4). |
| `__pycache__/transliterator.cpython-312.pyc` | — | Compiled Python cache. |

---

## 7. API Reference

### `GET /health` (also `/api/health`, `/`)
```json
{ "status": "healthy", "service": "Address Transliteration API",
  "supported_languages": ["gu", "hi"], "engine": "ONNX INT8 (~80MB RAM)" }
```

### `POST /transliterate` (also `/api/transliterate`)
Request:
```json
{ "address": "B-401, KD residency, behind bus station, vastral", "language": "hi" }
```
- `language` accepts `"gu"` (default) or `"hi"`; also accepts `lang` as alias.
- Unsupported language → HTTP 400 with an error message.

Response:
```json
{ "success": true, "language": "hi", "original": "...",
  "transliterated": "B-401, केडी रेजिडेन्सी, बस स्टेशन के पीछे, वस्द्राल",
  "time_ms": 18.42 }
```
CORS headers (`Access-Control-Allow-Origin: *`) and an `OPTIONS` preflight handler are included so browser frontends can call the API.

---

## 8. Deployment & Configuration

- `docker compose up -d` → container `translit-api`, port 8000, image `language_transliteration:latest`.
- Resource governance from `.env`: memory reservation 128 MiB / limit 512 MiB; CPU reservation 0.25 / limit 1.00 core.
- Dictionary JSON files are mounted read-only as volumes → editing them triggers hot reload via mtime check (`reload_dict_if_modified()`), no container restart needed.
- Healthcheck: `python -c "urllib.request.urlopen('http://localhost:8000/health')"` every 30 s.
- Local (no Docker): `pip install -r requirements.txt && python api.py`, or CLI `python transliterator.py "<address>" --lang hi|gu`, or `python web_ui.py`.

---

## 9. Performance / Benchmarks

### 9.1 Recorded measurements — `load_test_20260930_154623.csv` (ground truth from the repo)
| Metric | Value |
| :--- | :--- |
| Requests | 150 (successful: **150/150**) |
| Rate used | 50 requests/minute (2 s interval) |
| Languages | both `gu` and `hi` |
| Average latency | **11.07 ms** |
| Max latency | 91.53 ms |
| Average RAM (container) | **87.17 MiB** |
| RAM range | 85.09 – 97.45 MiB |
| Average CPU | ~1.0% (max sample 28.33%) |

### 9.2 README claims vs measured CSV
The README reports ~23.7 ms average latency, 104.8 MiB RAM, <0.05% CPU. The checked-in CSV actually shows **11.07 ms**, **87.17 MiB**, and ~1% CPU. Both agree on 100% success and a small, flat memory footprint; the README numbers appear to be from an earlier run/different environment and should be treated as approximate.

### 9.3 Resource notes
- README: model footprint ~85–104 MB RAM; Docker image ~230 MB; ONNX files ~28 MB total.
- ONNX threads pinned to 1 each for encoder/decoder → deterministic, low CPU.
- Hot in-memory word cache makes dictionary/cached-word requests effectively sub-millisecond.

---

## 10. How the Model Was Exported (reproducibility)

`export_onnx.py` workflow:
1. `XlitEngine(lang, beam_width=1, rescore=False, src_script_type="en")` loads the AI4Bharat model via `ai4bharat.transliteration` (fairseq).
2. Encoder and decoder are wrapped to export-only, stateless graphs (`EncoderWrapper`, `DecoderWrapper` returning logits at the last position only).
3. PyTorch greedy sanity check vs the reference engine must match for all test words (`adarsh`, `vastral`, `rajat`, `shreeji`, `naman`, `odhav`, `nikol`, `maninagar`).
4. `torch.onnx.export` with opset 17 and dynamic axes → `encoder.fp32.onnx`, `decoder.fp32.onnx`.
5. `quantize_dynamic(..., weight_type=QuantType.QUInt8, per_channel=False)` → `.int8.onnx`; FP32 files deleted unless `--keep-fp32`.
6. Writes `src_vocab.json`, `tgt_vocab.json`, `model_config.json`; then runs an ONNX greedy sanity check.

---

## 11. Limitations, Quirks & Observations

1. **Greedy, not beam search** in the ONNX path (`argmax`); the PyTorch fallback uses `beam_width=4`. This trades some accuracy for ~15–25 ms latency.
2. **One shared checkpoint duplicated** — gu and hi directories are equal; only the language-token index differs. Both are loaded into memory simultaneously by `api.py`.
3. **Single-word-at-a-time inference**, no batching; per-word cache mitigates repeats.
4. **`requirements.txt` is UTF-16LE**, which some tools/`pip` may misread; `psutil` is used by benchmark scripts but not declared.
5. **`.env.example` is misnamed** — its content is `.gitignore` rules, not example environment variables.
6. **README examples are mojibake** (Indic text replaced with `?`/invalid bytes), though the underlying dictionaries and model outputs are correct UTF-8.
7. **ONNX `opset_import`** is not present in the serialized graphs (the field is empty on parsed ModelProto); opset 17 is recorded in `model_config.json` and was used at export time. IR version is 8.
8. **No external/cloud dependency** — the service continues to work fully offline; the only network calls are loopback HTTP (API/load test) and optional browser-side Google Fonts.
9. **`language_transliteration.rar`** (RAR v5, 22.6 MB) is an unused archive duplicate; it is excluded from the Docker image and from the runtime path.
10. `web_ui.py` only initializes a Gujarati engine at import time (`AddressTransliterator()` default `gu`) but supports `lang=hi` per request via `transliterate(..., lang=...)`.

---

## 12. Bottom Line

This is a **self-contained, CPU-only, ONNX-accelerated transliteration microservice**. Its "AI" component is the **AI4Bharat IndicXlit multilingual encoder–decoder Transformer (~11.49 M parameters, 6+6 layers, 256-d, 4 heads, 1024-d FFN)**, converted to **INT8 ONNX** and served locally by **ONNX Runtime 1.30.0** on Python 3.12. It does **not** use any cloud LLM or paid API, and no API keys exist in the project. Dictionaries provide deterministic address-term accuracy, and the neural model handles unseen words as a fallback. Recorded real-world performance is 100% success over 150 addresses at ~11 ms average latency and ~87 MiB RAM.

---

## 13. Update — model replaced with official IndicXlit (post-report change)

After this analysis, the project was changed at the user's request:

| | Before | After (current) |
| :--- | :--- | :--- |
| Neural backend | INT8 ONNX, greedy top‑1 | **Official `ai4bharat.transliteration.XlitEngine` (PyTorch/fairseq)** |
| Settings | greedy, no rescoring | **`beam_width=4`, `rescore=True`, `src_script_type="en"`** (from AI4Bharat's official installation guide) |
| Project rules/dictionaries | always active | **bypassed by default** (`USE_DICTIONARY=false`) so raw model quality can be tested |
| Model identity | same 11M IndicXlit checkpoint, INT8 quantized | same 11M IndicXlit checkpoint, full precision (`indicxlit-en-indic-v1.0`) |
| Cloud/API | none | still **none** — the model runs locally; weights are downloaded once from GitHub releases |
| Container memory | 128M reserved / 512M limit | 1024M reserved / 4096M limit |
| Dependencies | 5 small packages | adds `ai4bharat-transliteration==1.1.3` (torch, fairseq, etc.) |

The configured settings are exposed via `.env` (`USE_DICTIONARY`, `XLIT_RESCORE`,
`XLIT_BEAM_WIDTH`), via the API field `use_dictionary`, and via CLI flags
`--dictionary` / `--no-dictionary`. The legacy ONNX engine and the old
rule/dictionary pipeline remain available for A/B comparison. Performance
numbers in section 9 describe the **old** ONNX path, not the current one.
