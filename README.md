# Indic Address Transliteration & Translation API

> **100% local REST API for converting English Indian addresses into Gujarati (`gu`) and Hindi (`hi`).**
> Combines **AI4Bharat IndicXlit** (11M-parameter phonetic transliteration) with **hot-reloading address dictionaries** and an **offline IndicTrans2 auto-dictionary expander**.

---

## Key Features

- **Switchable Local Models (via `.env` or per-request):**
  - **`indicxlit` + Dictionary (Default):** Fast phonetic transliteration (~300 MB RAM, ~1–2 req/s on CPU) paired with rule-based preposition reordering (`Near C.G. Road` → `સી.જી. રોડ નજીક`) and hot-reloading JSON dictionaries.
  - **`indictrans2` (`200M` or `1B`):** Full English → Gujarati/Hindi neural translation via Hugging Face `transformers` + `IndicTransToolkit`.
  - **`onnx`:** Legacy INT8 ONNX greedy transliteration engine.
- **Auto-Dictionary Expansion (`POST /addresses` + `expand_dictionary.py`):**
  - Collect real addresses from your database/system into `pending_addresses.jsonl` via `POST /addresses`.
  - Run `expand_dictionary.py` offline to compare `IndicXlit` vs `IndicTrans2` on frequent unknown words, apply automatic guardrails, update `address_terms.json` / `address_terms_hi.json` (with `.bak` backups), and clear the queue automatically.
- **Hot-Reloading Dictionaries:** Changes to `address_terms.json` and `address_terms_hi.json` take effect immediately without restarting `api.py`.
- **Zero-Framework HTTP Server & LAN Access:** Built on Python's `http.server` (`0.0.0.0:8000`) with CORS enabled (`Access-Control-Allow-Origin: *`).

---

## How the System Works

```text
Live API (api.py):
  Address ─▶ Rules (preserve B-401, invert "Near X" -> "X નજીક")
          ─▶ Hot-Reloaded Dictionary (address_terms.json / address_terms_hi.json)
          ─▶ IndicXlit 11M (phonetic fallback for unknown names)

Offline Dictionary Expansion:
  Senior's System ─▶ POST /addresses ─▶ pending_addresses.jsonl
                                              │
                                              ▼
                                    expand_dictionary.py
                         (IndicXlit vs IndicTrans2 + Guardrails)
                                              │
                                              ▼
                     Updates "words" in address_terms*.json + clears queue
```

### Automatic Guardrails in `expand_dictionary.py`
- **Consonant-skeleton similarity (`>= 0.65`):** Accepts local spelling/exonym fixes (e.g. `ahmedabad`: `અહમદાબાદ` → `અમદાવાદ`) and rejects meaning translations of proper names (e.g. `lifestyle`: `લાઇફસ્ટાઇલ` → `જીવનશૈલી`).
- **Location-tail exception:** Words appearing predominantly in the final comma segment (`>= 70%` across `>= 5` addresses, e.g. `india` → `ભારત`) are accepted even with low phonetic similarity.
- **Existing dictionary protection:** Never overwrites existing keys in `prepositions`, `phrases`, or `words`.

---

## Quick Setup & How to Run

### 1. Prerequisites
- **Python 3.10** is required (`fairseq`, a dependency of `ai4bharat-transliteration`, does not build cleanly on Python 3.12+).
- See [PYTHON_SETUP.md](PYTHON_SETUP.md) for full OS-level Python 3.10 installation steps if needed.

### 2. Create Virtual Environment & Install Dependencies
Install **CPU-only PyTorch first** (avoids downloading ~2.5 GB of CUDA libraries):

```bash
python3.10 -m venv .venv310
source .venv310/bin/activate
python -m pip install --upgrade "pip<24.1" setuptools wheel
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.2.2"
python -m pip install --no-cache-dir "numpy==1.26.4"
python -m pip install --no-cache-dir -r requirements.txt
```

*(Optional — only needed when using `indictrans2` or running `expand_dictionary.py`):*
IndicTrans2 models on Hugging Face are gated. Accept the repository terms on Hugging Face (`ai4bharat/indictrans2-en-indic-dist-200M` and/or `ai4bharat/indictrans2-en-indic-1B`) and log in once:
```bash
huggingface-cli login
```

### 3. Start the API Server
```bash
source .venv310/bin/activate
python api.py
```
The server starts on `http://0.0.0.0:8000` (accessible from `localhost:8000` or `http://<your-lan-ip>:8000` from other devices on the same network).

### 4. Run Automated Smoke Tests
```bash
.venv310/bin/python test_api.py
```
Runs 51 offline checks (using mocked neural engines) covering all endpoints, model switching, address ingestion, and dictionary guardrails.

---

## Switching Models (`.env`)

[transliterator.py](transliterator.py) automatically loads `.env` at startup. In [.env](.env), keep **only one** model block uncommented, then restart `api.py`:

```env
# --- Option 1: IndicXlit + Dictionary (Active: fast, ~300 MB RAM) ---
MODEL_BACKEND=indicxlit
USE_DICTIONARY=true
XLIT_RESCORE=true
XLIT_BEAM_WIDTH=4

# --- Option 2: IndicTrans2 200M (Translation, ~1.5 GB RAM) ---
# MODEL_BACKEND=indictrans2
# INDICTRANS2_MODEL=ai4bharat/indictrans2-en-indic-dist-200M
# INDICTRANS2_BEAMS=1
# USE_DICTIONARY=false

# --- Option 3: IndicTrans2 1B (High accuracy translation, ~4.5+ GB RAM) ---
# MODEL_BACKEND=indictrans2
# INDICTRANS2_MODEL=ai4bharat/indictrans2-en-indic-1B
# INDICTRANS2_BEAMS=1
# USE_DICTIONARY=false

# --- Option 4: Legacy ONNX (Minimal RAM) ---
# MODEL_BACKEND=onnx
# USE_DICTIONARY=true
```

Shared settings in `.env`:
- `PORT=8000` — Server port.
- `NATIVIZE_NUMERALS=false` — Set `true` to convert ASCII digits (`42`) to Gujarati/Hindi digits (`૪૨` / `४२`).
- `PENDING_ADDRESSES_FILE=pending_addresses.jsonl` — Queue file for `POST /addresses`.

---

## API Reference

### 1. Transliterate / Translate Address
- **URL:** `POST /transliterate` (alias: `POST /api/transliterate`)
- **Headers:** `Content-Type: application/json`

**Request Body:**
```json
{
  "address": "42, Navrangpura Cross Road, Near C.G. Road, Navrangpura, Ahmedabad, Gujarat 380009, India",
  "language": "gu",
  "use_dictionary": true,
  "model": "indicxlit"
}
```
- `address` *(required)*: Input address string.
- `language` / `lang` *(optional, default `"gu"`)*: `"gu"` (Gujarati) or `"hi"` (Hindi).
- `use_dictionary` *(optional)*: Overrides `USE_DICTIONARY` from `.env`.
- `model` / `backend` *(optional)*: Overrides `MODEL_BACKEND` per request (`"indicxlit"`, `"indictrans2"`, or `"onnx"`).

**Response (`200 OK`):**
```json
{
  "success": true,
  "language": "gu",
  "original": "42, Navrangpura Cross Road, Near C.G. Road, Navrangpura, Ahmedabad, Gujarat 380009, India",
  "transliterated": "42, નવરંગપુરા ક્રોસ રોડ, સી.જી. રોડ નજીક, નવરંગપુરા, અમદાવાદ, ગુજરાત 380009, ભારત",
  "time_ms": 14.25,
  "backend": "indicxlit",
  "use_dictionary": true
}
```

---

### 2. Health Check
- **URL:** `GET /health` (aliases: `GET /api/health`, `GET /`)

**Response (`200 OK`):**
```json
{
  "status": "healthy",
  "service": "Address Transliteration API",
  "supported_languages": ["gu", "hi"],
  "supported_models": ["indictrans2", "indicxlit", "onnx"],
  "engine": "AI4Bharat IndicXlit (PyTorch, local)",
  "backend": "indicxlit",
  "indictrans2_model": "ai4bharat/indictrans2-en-indic-dist-200M",
  "indictrans2_beams": 5,
  "beam_width": 4,
  "rescore": true,
  "use_dictionary": true,
  "nativize_numerals": false,
  "pending_addresses_count": 0
}
```

---

### 3. Ingest Addresses for Auto-Dictionary Expansion
- **URL:** `POST /addresses` (alias: `POST /api/addresses`)
- **Headers:** `Content-Type: application/json`

Accepts any of these three JSON formats:
```json
{ "addresses": ["Address 1", "Address 2"] }
```
```json
{ "address": "Single address string" }
```
```json
["Address 1", "Address 2"]
```

**Response (`200 OK`):**
```json
{
  "success": true,
  "queued": 2,
  "file": "pending_addresses.jsonl"
}
```

---

### 4. Check Pending Queue Status
- **URL:** `GET /addresses/status` (alias: `GET /api/addresses/status`)

**Response (`200 OK`):**
```json
{
  "success": true,
  "pending_count": 2,
  "file": "pending_addresses.jsonl"
}
```

---

### 5. CORS Preflight
- **URL:** `OPTIONS /transliterate` (or any path) → `204 No Content` with `Access-Control-Allow-Origin: *`.

---

## CLI Tools

### Direct Transliteration CLI (`transliterator.py`)
```bash
python transliterator.py "B-401, KD residency, behind bus station, vastral" --lang gu
python transliterator.py "Near C.G. Road" --lang gu --model indictrans2
python transliterator.py "B-401, KD residency" --lang hi --no-dictionary
```

### Offline Auto-Dictionary Expander (`expand_dictionary.py`)
Processes queued addresses in `pending_addresses.jsonl` (or a file via `--input`), updates `address_terms.json` / `address_terms_hi.json` (saving `.bak` backups and `auto_dict_log.json`), and clears the queue on success:

```bash
# Process pending_addresses.jsonl for Gujarati (faster greedy decoding)
INDICTRANS2_BEAMS=1 python expand_dictionary.py --lang gu

# Process both Gujarati and Hindi
INDICTRANS2_BEAMS=1 python expand_dictionary.py

# Dry-run on a file without modifying dictionaries or clearing queue
python expand_dictionary.py --input ahmedabad_150_addresses.json --lang gu --min-freq 2 --dry-run
```

---

## Project Structure

```text
language_transliteration/
├── api.py                        # REST API server (http.server)
├── transliterator.py             # Switchable backends + 3-tier dictionary/rule pipeline
├── expand_dictionary.py          # Offline IndicTrans2 vs IndicXlit dictionary expander
├── address_terms.json            # Gujarati prepositions, phrases, and words dictionary
├── address_terms_hi.json         # Hindi prepositions, phrases, and words dictionary
├── test_api.py                   # Automated API & guardrail smoke tests (51 checks)
├── requirements.txt              # Python dependencies
├── .env / .env.example           # Model selection, flags, and port configuration
├── PYTHON_SETUP.md               # Python 3.10 setup guide
├── Dockerfile / docker-compose.yml
└── onnx_models/                  # Legacy INT8 ONNX assets (used when MODEL_BACKEND=onnx)
```
