# Quick Start Guide: Indic Address Transliteration

Get the microservice and benchmark tests up and running in **under 2 minutes**.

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

## Option 3: Run Locally with Python (Without Docker)

### Step 1: Install Minimal Requirements
```bash
pip install -r requirements.txt
```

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
