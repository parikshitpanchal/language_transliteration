# Quick Start Guide: Indic Address Transliteration

Get the microservice and benchmark tests up and running in **under 2 minutes**.

> **NEW DEFAULT:** The service now uses the official **AI4Bharat IndicXlit**
> PyTorch model directly (`beam_width=4`, `rescore=True`) with the project's
> rule/dictionary pipeline **bypassed**, so you can evaluate raw model output.
> First boot downloads ~274 MB of model + rescore dictionaries into
> `~/.AI4Bharat_Xlit_Models`. To restore the old pipeline, set
> `USE_DICTIONARY=true` in `.env`, or send `"use_dictionary": true` in a request.

---

## Option 1: Run with Docker Compose (Recommended)

### Step 1: Start the Service
```bash
docker compose up -d
```
Docker will read `.env`, spin up the container with RAM limits (`128M` reserve, `512M` max), and bind to port `8000`.

### Step 2: Verify Health Check
Open in your browser or run:
```bash
curl http://localhost:8000/health
```

### Step 3: Test Transliteration
**Hindi Test:**
```bash
curl -X POST http://localhost:8000/transliterate \
  -H "Content-Type: application/json" \
  -d '{"address": "B-401, KD residency, behind bus station, vastral", "language": "hi"}'
```

**Gujarati Test:**
```bash
curl -X POST http://localhost:8000/transliterate \
  -H "Content-Type: application/json" \
  -d '{"address": "B-401, KD residency, behind bus station, vastral", "language": "gu"}'
```

---

## Option 2: Run the 150-Address Load Test

To verify performance, latency, and container CPU/RAM consumption:

```bash
python load_test_transliteration.py
```

* Executes 150 real Ahmedabad addresses from `ahmedabad_150_addresses.json`.
* Measures live Docker container RAM and CPU utilization.
* Outputs a final summary report and saves a detailed timestamped CSV (`load_test_YYYYMMDD_HHMMSS.csv`) containing latencies and transliterations.

#### Customizing the test:
* **Test first 10 addresses:** `python load_test_transliteration.py --limit 10`
* **Test at 100 requests/minute:** `python load_test_transliteration.py --rpm 100`

---

## Compare raw model vs old dictionary pipeline

```bash
python compare_modes.py --limit 20 --show 10
```

### API smoke test (no model download needed)

```bash
python test_api.py
```

Stubs IndicXlit and exercises every endpoint (`/health` variants, both
transliterate paths, `use_dictionary` overrides, error cases, CORS preflight,
404s). 33 checks; exits non-zero on failure.

Prints side-by-side outputs and writes `mode_comparison_<timestamp>.csv`.

> **Note:** IndicXlit downloads ~274 MB of weights + rescore dictionaries on
> first use into `~/.AI4Bharat_Xlit_Models`. The `ai4bharat-transliteration`
> stack pulls in PyTorch/fairseq; if `pip install` fails on numpy binary
> compatibility, reinstall with `pip install --upgrade numpy` (this project
> pins numpy to 1.26.4 for fairseq compatibility).

---

## Option 3: Run Locally with Python (Without Docker)

### Step 1: Install Requirements (Python 3.10 recommended)
```bash
bash install.sh   # CPU-only install; avoids the ~2.5 GB CUDA download
```

> fairseq (used by IndicXlit) does not build on Python 3.12+ with modern pip.
> See **PYTHON_SETUP.md** for installing a separate Python 3.10 and selecting
> it in VS Code. It also covers the `omegaconf`/pip<24.1 workaround.

### Step 2: Start the API
```bash
python api.py
```
API runs on `http://localhost:8000`.

### Step 3: One-off CLI Testing
You can also test directly from the command line without starting a server:
```bash
# Hindi
python transliterator.py "B-401, KD residency, behind bus station, vastral" --lang hi

# Gujarati
python transliterator.py "B-401, KD residency, behind bus station, vastral" --lang gu

# Raw model only (default); add --dictionary to use the old rule/dictionary pipeline
python transliterator.py "B-401, KD residency, behind bus station, vastral" --lang gu --dictionary

# For website-like output (postpositions + lexical corrections), use the dictionary pipeline
python transliterator.py "42, Navrangpura Cross Road, India" --lang gu --dictionary
```

---

## Useful Docker Management Commands

| Action | Command |
| :--- | :--- |
| **Start Service** | `docker compose up -d` |
| **View Live Logs** | `docker compose logs -f` |
| **Rebuild after Code Changes** | `docker compose up -d --build` |
| **Stop Service** | `docker compose down` |
| **Check Container Stats** | `docker stats translit-api --no-stream` |
