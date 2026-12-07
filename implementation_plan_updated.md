# Implementation Plan: Address Ingestion Endpoint & Auto-Dictionary Expansion (Approach 2)

## Goal Description

Switch the live API back to **IndicXlit + Dictionary mode** (`MODEL_BACKEND=indicxlit`, `USE_DICTIONARY=true`) for fast, low-RAM inference (~300 MB RAM, ~1–2 req/s on CPU), while using **IndicTrans2 offline** to automatically expand `address_terms.json` (Gujarati) and `address_terms_hi.json` (Hindi) from real company addresses collected via a new ingestion endpoint.

```mermaid
flowchart LR
    S["Senior's System"] -->|"POST /addresses (batch or single)"| API["api.py"]
    API -->|"Appends safely"| Q["pending_addresses.jsonl"]
    Q -->|"1. Atomic rename to .processing"| EXP["expand_dictionary.py (Offline)"]
    EXP -->|"2. Compare IndicXlit vs IndicTrans2 + Guardrails"| DICT["address_terms.json & address_terms_hi.json"]
    EXP -->|"3. Delete .processing on success + write log"| LOG["auto_dict_log.json"]
    DICT -->|"Hot-reloaded automatically"| API
```

---

## User Review Required

> [!IMPORTANT]
> **Better Queue Handling (Atomic Rotation vs. Plain Truncate):**
> Instead of reading `pending_addresses.jsonl` and truncating it at the end (which risks losing new addresses sent by your senior while `expand_dictionary.py` is still running), `expand_dictionary.py` will:
> 1. Atomically rename `pending_addresses.jsonl` → `pending_addresses.processing.jsonl`.
> 2. Create backups `address_terms.json.bak` / `address_terms_hi.json.bak` before writing.
> 3. Only delete `pending_addresses.processing.jsonl` **after** the dictionary files are written cleanly. If anything crashes mid-run, no addresses are lost and the next run recovers `.processing.jsonl` automatically.

> [!NOTE]
> **Existing Endpoints Unchanged:**
> `GET /health`, `GET /api/health`, `GET /`, `POST /transliterate`, `POST /api/transliterate`, and `OPTIONS /transliterate` remain completely unchanged.

---

## Open Questions

1. **Payload format from your senior's system:** To make integration effortless, `POST /addresses` (and `/api/addresses`) will accept **all three** common formats:
   - Single: `{"address": "..."}`
   - Batch object: `{"addresses": ["...", "..."]}`
   - Raw JSON array: `["...", "..."]`
   Let me know if your senior's payload uses a different field name (e.g. `"data"` or `"items"`).
2. **Target languages for expansion:** By default, `expand_dictionary.py` can expand **both** `gu` (`address_terms.json`) and `hi` (`address_terms_hi.json`), or only `--lang gu` if you only need Gujarati right now. Which do you prefer?
3. **Auth:** Should `POST /addresses` stay open (like `POST /transliterate`) or check an optional `INGEST_API_KEY` header?

---

## Proposed Changes

### 1. Address Ingestion Endpoint (`api.py`)

#### [MODIFY] `api.py`

- Add a thread-safe file lock (`threading.Lock()`) and `PENDING_ADDRESSES_FILE` (default `pending_addresses.jsonl`, configurable via `PENDING_ADDRESSES_FILE` env var).
- Add `POST /addresses` and `POST /api/addresses` in `TransliterationAPIHandler.do_POST`:
  - Accepts `{"address": "..."}`, `{"addresses": [...]}`, or a raw JSON list `[...]`.
  - Filters out empty/non-string entries, strips whitespace, and appends each address as a JSON line `{"address": "...", "received_at": "..."}` to `pending_addresses.jsonl`.
  - Returns `200 OK` with `{"success": true, "queued": <count>, "file": "pending_addresses.jsonl"}` (or `400` on invalid JSON / missing address fields).
- Add `GET /addresses/status` (or include `pending_addresses_count` in `GET /health`) so you can check how many addresses are waiting in the queue without touching the file.

### 2. Offline Auto-Dictionary Expander (`expand_dictionary.py`)

#### [NEW] `expand_dictionary.py`

A standalone CLI script (`python expand_dictionary.py`) that:

1. **Collects input addresses:**
   - Default: atomically claims `pending_addresses.jsonl` → `pending_addresses.processing.jsonl` (recovering any leftover `.processing.jsonl` from an interrupted run).
   - Optional `--input <file>` (supports `.jsonl`, `.json`, `.txt`, `.csv`) and `--dry-run` (preview changes without modifying dictionaries or clearing the queue).
2. **Tokenizes & counts frequencies:**
   - Extracts candidate words (lowercase, strips punctuation, skips numbers, codes like `B-401`, tokens `<= 2` chars, and words already in `prepositions` / `phrases` / `words` of the target dictionary).
   - Filters by `--min-freq` (default `2` for large batches, or `1` via `--min-freq 1` for small test batches).
   - Tracks whether each word appears predominantly in the **final comma segment** (for the Location-Tail Exception).
3. **Compares `IndicXlit` vs `IndicTrans2`:**
   - Loads `IndicXlit` and `IndicTrans2` (`200M`) sequentially or together offline.
   - For each candidate word:
     - Gets `xlit_out = IndicXlit(word)`.
     - Gets `it2_out = IndicTrans2(sample_context_or_word)` (using a short representative phrase/word so `IndicTrans2` translates cleanly).
     - Skips if `xlit_out == it2_out`.
4. **Applies Automatic Guardrails:**
   - **Consonant-Skeleton Similarity (`>= 0.65`):** Strips Gujarati/Hindi vowels & matras and normalizes close consonants (`શ/ષ/સ`, `ન/ણ`). High match → **Accept** (e.g. `ahmedabad` → `અમદાવાદ`). Low match → **Reject** (e.g. `lifestyle` → `જીવનશૈલી`).
   - **Location-Tail Exception:** If a word appears in the final comma segment in `>= 70%` of its occurrences across `>= 5` addresses (e.g. `india` → `ભારત`), **Accept** even with low phonetic similarity.
   - **Existing Dictionary Protection:** Never overwrites existing keys in `prepositions`, `phrases`, or `words`.
5. **Writes safely & cleans up:**
   - Saves `.bak` backups of `address_terms.json` / `address_terms_hi.json`.
   - Merges accepted words into `"words"` and writes `auto_dict_log.json` (accepted, rejected, skipped counts + details).
   - Deletes `pending_addresses.processing.jsonl` **only after** dictionaries are saved successfully.

### 3. Configuration & Documentation

#### [MODIFY] `.env` & `.env.example`

Switch runtime defaults to:

```env
MODEL_BACKEND=indicxlit
USE_DICTIONARY=true
NATIVIZE_NUMERALS=true
PENDING_ADDRESSES_FILE=pending_addresses.jsonl
```

#### [MODIFY] `.gitignore`

Ignore runtime queue/backup/log artifacts:

```gitignore
pending_addresses*.jsonl
auto_dict_log.json
*.json.bak
```

---

## Tests (`test_api.py`)

- Keep all 40 existing API checks passing.
- Add tests for:
  - `POST /addresses` (single string, list of addresses, invalid payload `400`).
  - `expand_dictionary.py` guardrail unit tests (verifying `ahmedabad` accepted, `lifestyle` rejected, existing dict entries preserved, and queue file cleared only on success).

---

## Verification Plan

### Automated Tests

1. Run the API & guardrail test suite:

   ```bash
   .venv310/bin/python test_api.py
   ```

2. Dry-run `expand_dictionary.py` on the existing sample dataset without mutating dictionaries:

   ```bash
   .venv310/bin/python expand_dictionary.py --input ahmedabad_150_addresses.json --lang gu --min-freq 2 --dry-run
   ```

### Manual Verification

1. Start the server:

   ```bash
   .venv310/bin/python api.py
   ```

2. Send sample addresses to `POST http://localhost:8000/addresses` and verify `pending_addresses.jsonl` is populated.

3. Run:

   ```bash
   .venv310/bin/python expand_dictionary.py
   ```

4. Verify:
   - `address_terms.json` / `address_terms_hi.json` are updated with valid entries.
   - `pending_addresses.jsonl` is cleared.
   - `POST /transliterate` immediately reflects the new dictionary entries via `reload_dict_if_modified()` without restarting `api.py`.
