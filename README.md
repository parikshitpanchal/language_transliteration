# Indic Address Transliteration Microservice

> **Production-grade, grammar-aware phonetic transliteration from English to Gujarati (`gu`) and Hindi (`hi`).**  
> Optimized with **Quantized ONNX INT8** for a lightweight **~85?104 MB RAM** footprint and sub-30ms latency.

---

## Key Highlights

* **Multi-Language Support**: English to **Gujarati (`gu`)** and **Hindi (`hi`)** in a single unified API.
* **Grammar-Aware Restructuring**: Automatically inverts English prepositions to Indic postpositions:
  * `behind bus station` $\rightarrow$ `?? ?????? ?? ????` (Gujarati) / `?? ?????? ?? ????` (Hindi)
  * `opposite party plot` $\rightarrow$ `?????? ????? ?? ????` (Gujarati) / `?????? ????? ?? ?????` (Hindi)
  * `near civil hospital` $\rightarrow$ `????? ???????? ?? ????` (Gujarati) / `????? ???????? ?? ???` (Hindi)
* **Numeric & Code Preservation**: Flat/apartment numbers (`B-401`, `12/A`), plot numbers, pincodes, and phone numbers remain untouched.
* **Phonetic Acronym Handling**: Letter-by-letter phonetic expansion for abbreviations:
  * `KD Residency` $\rightarrow$ `???? ??????????` (Gujarati) / `???? ?????????` (Hindi)
  * `SG Highway` $\rightarrow$ `???? ?????` (Gujarati) / `???? ?????` (Hindi)
* **Ultra-Lightweight ONNX Runtime**: Replaced PyTorch & Fairseq (~470 MB RAM) with INT8 quantized ONNX models (**~85 MB RAM total**).
* **Hot-Reloading Dictionaries**: Add or modify terms in `address_terms.json` and `address_terms_hi.json` with immediate live updates (zero downtime, no rebuild needed).
* **Docker Resource Governance**: Configured via `.env` with CPU and RAM reservations and ceilings.
* **Validated Performance**: 100% success rate on 150 real Ahmedabad addresses benchmarked at ~23ms average latency.

---

## Current Engine (changed from the original design)

The active engine is now the official **AI4Bharat IndicXlit** model loaded via
`ai4bharat.transliteration.XlitEngine`, using the exact settings from AI4Bharat's
installation guide:

```python
XlitEngine(["gu", "hi"], beam_width=4, rescore=True, src_script_type="en")
```

It is a **local** PyTorch/fairseq model (not a cloud API, not an LLM). One shared
11M-parameter multilingual checkpoint serves both Gujarati and Hindi.

**The project's rule/dictionary pipeline is bypassed by default** so the raw
model output can be tested. Control this with:

- `.env`: `USE_DICTIONARY=false` (default, raw model) / `true` (old 3-tier pipeline)
- API request: `"use_dictionary": true|false` (per-request override)
- CLI: `--dictionary` / `--no-dictionary`
- `XLIT_RESCORE=true|false`, `XLIT_BEAM_WIDTH=4` also configurable via `.env`

The previous INT8 ONNX engine and the rule/dictionary pipeline remain in the
code and can still be selected (`backend="onnx"`, `use_dictionary=True`) for
comparison. Because PyTorch/fairseq is much heavier than ONNX Runtime, raise
the container memory limit (`.env` now defaults to 4 GB) and expect slower
inference than the old ~11 ms benchmark.

---

## Why raw-model output differs from the website

The website demo output is a **custom pipeline**, not pure IndicXlit. With
`use_dictionary: false` (the current default) our API returns raw IndicXlit
transliteration, so:

| Difference | Why | Fix |
| :--- | :--- | :--- |
| `42` stays `42` instead of `૪૨` | IndicXlit leaves digits untouched by default | `NATIVIZE_NUMERALS=true` in `.env` (now the default) converts digits natively |
| `Near C.G. Road` → `નિયર સી.જી. રોડ` instead of `સી.જી. રોડ નજીક` | Preposition→postposition inversion is a **project rule**, not a model feature | Set `use_dictionary: true` (or `USE_DICTIONARY=true`) to restore the rule/dictionary layer |
| `India`/`Ahmedabad` transliterated phonetically (`ઇન્ડિયા`, `અહમદાબાદ`) rather than `ભારત`/`અમદાવાદ` | That is semantic translation/lexical correction, which a transliteration model cannot do | Add `india`, `ahmedabad` etc. to `address_terms.json` under `"words"` (hot-reloaded) with `use_dictionary: true` |

To get output closest to the website, use `use_dictionary: true` and add any
desired lexical corrections to the dictionaries. To test the model alone,
keep `use_dictionary: false`.

## Architecture

The engine uses a **3-tier hybrid pipeline**:

```text
[ Incoming Address: "B-401, KD residency, behind bus station, vastral" ]
                                  ?
                                  ?
?????????????????????????????????????????????????????????????????????
? 1. Rule & Grammar Pre-Processor                                  ?
?    ? Preserves alphanumeric tokens (B-401, 102, #4)              ?
?    ? Identifies prepositions: "behind X" ? "X behind"            ?
?    ? Maps letter abbreviations: "KD" ? "????" / "????"           ?
?????????????????????????????????????????????????????????????????????
                                  ?
                                  ?
?????????????????????????????????????????????????????????????????????
? 2. Domain Dictionary Matcher (Hot-Reloadable JSON)                ?
?    ? Matches multi-word phrases ("bus station" ? "?? ??????")    ?
?    ? Maps address terms ("residency" ? "??????????")              ?
?    ? Appends localized postpositions ("?? ????" / "?? ????")      ?
?????????????????????????????????????????????????????????????????????
                                  ?
                                  ?
?????????????????????????????????????????????????????????????????????
? 3. Neural Fallback (Quantized ONNX INT8 IndicXlit Model)          ?
?    ? Phonetically transliterates unknown words ("vastral")       ?
?    ? Fast encoder-decoder beam inference in ~15-25ms              ?
?????????????????????????????????????????????????????????????????????
                                  ?
                                  ?
[ Result: "B-401, ???? ??????????, ?? ?????? ?? ????, ????????" ]
```

---

## Project Structure

```text
language_transliteration/
??? onnx_models/                    # Quantized INT8 ONNX models (~28 MB total)
?   ??? gu/                         # Gujarati encoder, decoder, vocabularies
?   ??? hi/                         # Hindi encoder, decoder, vocabularies
??? address_terms.json              # Gujarati dictionary & postposition rules
??? address_terms_hi.json           # Hindi dictionary & postposition rules
??? ahmedabad_150_addresses.json    # Real-world benchmark dataset (150 addresses)
??? load_test_transliteration.py     # Automated performance & resource load test script
??? api.py                          # Zero-dependency REST API service (http.server)
??? transliterator.py               # Core transliteration engine & preprocessor
??? Dockerfile                      # Production slim container specification
??? docker-compose.yml              # Container orchestration & volume bindings
??? .env                            # Port and Docker resource limit configuration
??? requirements.txt                # Production dependencies (numpy, onnxruntime)
??? export_onnx.py                  # PyTorch -> ONNX export & quantization script
??? QUICKSTART.md                   # Fast 2-minute setup guide
??? README.md                       # Comprehensive documentation
```

---

## Configuration (`.env`)

Resource limits and port bindings are managed via `.env`:

```env
PORT=8000

# Minimum guaranteed RAM (Our dual ONNX engine needs ~85-100 MB)
RESERVED_MEMORY=128M

# Maximum RAM ceiling (Prevents memory spikes or runaway leaks)
MAX_MEMORY=512M

# CPU allocations
RESERVED_CPU=0.25
MAX_CPU=1.00
```

---

## API Documentation

### 1. Transliterate Address
* **URL:** `/transliterate`
* **Method:** `POST`
* **Headers:** `Content-Type: application/json`

#### Request Payload:
```json
{
  "address": "B-401, KD residency, behind bus station, vastral",
  "language": "hi",
  "use_dictionary": false
}
```

`use_dictionary` is optional and defaults to `USE_DICTIONARY` from `.env`
(`false`). Set it to `true` to restore the old rule + dictionary pipeline.
*(Supported `language` values: `"gu"` for Gujarati, `"hi"` for Hindi. Default is `"gu"`).*

#### Success Response (`200 OK`):
```json
{
  "success": true,
  "language": "hi",
  "original": "B-401, KD residency, behind bus station, vastral",
  "transliterated": "B-401, ???? ?????????, ?? ?????? ?? ????, ????????",
  "time_ms": 18.42
}
```

---

### 2. Health Check
* **URL:** `/health`
* **Method:** `GET`

#### Success Response (`200 OK`):
```json
{
  "status": "healthy",
  "service": "Address Transliteration API",
  "supported_languages": ["gu", "hi"],
  "engine": "ONNX INT8 (~80MB RAM)"
}
```

---

## Benchmarks & Resource Metrics

Running `load_test_transliteration.py` against 150 real Ahmedabad addresses produces:

| Metric | Result |
| :--- | :--- |
| **Total Test Requests** | **150** |
| **Success Rate** | **100% (150/150)** |
| **Average Latency** | **~23.7 ms** |
| **Dictionary Cache Hit Latency** | **< 1.0 ms** |
| **RAM Footprint (Dual Engine Loaded)** | **104.8 MiB** (Flat, zero memory leak) |
| **CPU Utilization** | **< 0.05%** |
| **Container RAM Ceiling** | **512.0 MiB** |

---

## Extensibility

### 1. Adding or Modifying Words
Because dictionaries are mounted as live volumes in `docker-compose.yml` and the engine supports hot-reloading:
1. Open `address_terms.json` (Gujarati) or `address_terms_hi.json` (Hindi).
2. Add your term under `"words"`, `"phrases"`, or `"postpositions"`.
3. Save the file. The changes are active immediately on your next request without restarting the container!

### 2. Adding a New Language (e.g., Marathi `mr` or Bengali `bn`)
1. Place quantized ONNX models into `onnx_models/<lang>/`.
2. Add `address_terms_<lang>.json` for grammar rules.
3. Rebuild with `docker compose up -d --build`. The engine dynamically resolves models matching `onnx_models/{lang}`.
