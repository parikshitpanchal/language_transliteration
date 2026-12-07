#!/usr/bin/env python3
"""Smoke test for the REST API without downloading the real model.

Stubs `ai4bharat.transliteration.XlitEngine`, starts api.py's HTTP handler in
a background thread, and checks every endpoint / parameter path.

    python test_api.py

For real-model testing, install requirements first and use the curl commands
in QUICKSTART.md or run `python compare_modes.py`.
"""

import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))

# --- Stub both official engines before importing transliterator ---
os.environ["MODEL_BACKEND"] = "indicxlit"
os.environ["USE_DICTIONARY"] = "false"
os.environ["NATIVIZE_NUMERALS"] = "true"
_TMP_QUEUE_DIR = tempfile.TemporaryDirectory()
_TMP_QUEUE_FILE = Path(_TMP_QUEUE_DIR.name) / "test_pending.jsonl"
os.environ["PENDING_ADDRESSES_FILE"] = str(_TMP_QUEUE_FILE)

fake_pkg = types.ModuleType("ai4bharat")
fake_trans = types.ModuleType("ai4bharat.transliteration")


class FakeEngine:
    def __init__(self, langs, beam_width=4, rescore=True, src_script_type="en"):
        self.init = dict(langs=langs, beam_width=beam_width,
                         rescore=rescore, src_script_type=src_script_type)

    def _map(self, text):
        # crude digit nativization matching the adapter
        return text.translate(str.maketrans("0123456789", "૦૧૨૩૪૫૬૭૮૯"))

    def translit_word(self, word, lang_code="hi", topk=1):
        return {lang_code: [f"<{word}-{lang_code}>"]}

    def translit_sentence(self, text, lang_code="hi", transliterate_numerals=False):
        out, cur = [], ""
        for ch in text:
            if ch.isalnum():
                cur += ch
            else:
                if cur:
                    out.append(f"<{cur}-{lang_code}>")
                    cur = ""
                out.append(ch)
        if cur:
            out.append(f"<{cur}-{lang_code}>")
        return self._map("".join(out))


fake_trans.XlitEngine = FakeEngine
fake_pkg.transliteration = fake_trans
sys.modules["ai4bharat"] = fake_pkg
sys.modules["ai4bharat.transliteration"] = fake_trans

import transliterator
transliterator.reset_xlit_engine()
transliterator.reset_indictrans2_engine()

# Also stub IndicTrans2Engine's loader so switching to "indictrans2" is testable offline
class FakeIndicTrans2:
    def __init__(self, lang="gu", nativize_numerals=True):
        self.lang = lang
        self.nativize_numerals = nativize_numerals

    def translit_sentence(self, text):
        return f"<it2-{self.lang}:{text}>"

    def translit_word(self, word, topk=1):
        return {self.lang: [f"<it2-{self.lang}:{word}>"]}


transliterator.IndicTrans2Engine = FakeIndicTrans2

spec = importlib.util.spec_from_file_location("api_under_test", BASE / "api.py")
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)

from http.server import HTTPServer

PORT = 8137
httpd = HTTPServer(("127.0.0.1", PORT), api.TransliterationAPIHandler)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
time.sleep(0.3)


def call(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )

    def parse(r):
        raw = r.read().decode()
        return json.loads(raw) if raw.strip() else {}

    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, parse(r), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, parse(e), dict(e.headers)


checks = []


def check(name, cond, detail=""):
    checks.append((name, cond))
    print(("PASS" if cond else "FAIL"), name, detail)


for p in ("/health", "/api/health", "/"):
    st, body, hdrs = call("GET", p)
    check(f"GET {p} 200", st == 200)
    check(f"GET {p} engine", body.get("engine") == "AI4Bharat IndicXlit (PyTorch, local)")
    check(f"GET {p} backend", body.get("backend") == "indicxlit")
    check(f"GET {p} use_dictionary false", body.get("use_dictionary") is False)
    check(f"GET {p} beam/rescore", body.get("beam_width") == 4 and body.get("rescore") is True)
    check(f"GET {p} nativize digits", body.get("nativize_numerals") is True)
    check(f"GET {p} CORS", hdrs.get("Access-Control-Allow-Origin") == "*")

st, body, _ = call("POST", "/transliterate", {"address": "B-401, KD residency, vastral", "language": "hi"})
check("POST raw model default", st == 200 and "<KD-hi>" in body.get("transliterated", ""), str(body))
check("POST backend indicxlit", body.get("backend") == "indicxlit")
check("POST use_dictionary false", body.get("use_dictionary") is False)
check("POST time_ms", "time_ms" in body)

st, body, _ = call("POST", "/transliterate", {"address": "Near C.G. Road", "language": "gu", "model": "indictrans2"})
check("POST model=indictrans2 switch", st == 200 and body.get("backend") == "indictrans2" and "<it2-gu:Near C.G. Road>" == body.get("transliterated"), str(body))

st, body, _ = call("POST", "/transliterate", {"address": "test", "language": "gu", "model": "unknown_model"})
check("POST unknown model 400", st == 400 and "Unsupported" in body.get("error", ""))

st, body, _ = call("POST", "/transliterate", {"address": "42, Navrangpura 380009", "language": "gu"})
check("POST nativized digits in output",
      "૪૨" in body.get("transliterated", "") and "૩૮૦૦૦૯" in body.get("transliterated", ""),
      body.get("transliterated"))

st, body, _ = call("POST", "/api/transliterate", {"address": "naman park", "lang": "gu"})
check("POST alias path + lang alias", st == 200 and body.get("language") == "gu")

st, body, _ = call("POST", "/transliterate", {"address": "behind bus station", "language": "hi", "use_dictionary": True})
check("POST use_dictionary=true", st == 200 and body.get("use_dictionary") is True)
check("POST dictionary maps preposition", body.get("transliterated", "").endswith("के पीछे"), body.get("transliterated"))

st, body, _ = call("POST", "/transliterate", {"address": "near civil hospital", "language": "gu", "use_dictionary": "false"})
check("POST use_dictionary string", st == 200 and body.get("use_dictionary") is False)

st, body, _ = call("POST", "/transliterate", {"address": "", "language": "gu"})
check("POST empty address", st == 200 and body.get("transliterated") == "")

st, body, _ = call("POST", "/transliterate")
check("POST empty body 400", st == 400)

st, body, _ = call("POST", "/transliterate", {"address": "test", "language": "bn"})
check("POST unsupported lang 400", st == 400 and "Unsupported" in body.get("error", ""))

st, _, hdrs = call("OPTIONS", "/transliterate")
check("OPTIONS 204", st == 204)
check("OPTIONS CORS methods", "POST" in hdrs.get("Access-Control-Allow-Methods", ""))

check("GET unknown 404", call("GET", "/nope")[0] == 404)
check("POST unknown 404", call("POST", "/nope", {"address": "x"})[0] == 404)

init = api.engine_gu.engine._engine.init
check("XlitEngine init settings",
      set(init["langs"]) == {"gu", "hi"} and init["beam_width"] == 4
      and init["rescore"] is True and init["src_script_type"] == "en", str(init))

# --- Address ingestion endpoint tests ---
st, body, _ = call("POST", "/addresses", {"address": "42, Navrangpura, Ahmedabad"})
check("POST /addresses single", st == 200 and body.get("queued") == 1, str(body))

st, body, _ = call("POST", "/api/addresses", {"addresses": ["Addr 1", "", "Addr 2"]})
check("POST /api/addresses batch", st == 200 and body.get("queued") == 2, str(body))

st, body, _ = call("POST", "/addresses", ["Addr 3", "Addr 4"])
check("POST /addresses raw list", st == 200 and body.get("queued") == 2, str(body))

st, body, _ = call("POST", "/addresses", {"wrong_key": "x"})
check("POST /addresses invalid 400", st == 400)

st, body, _ = call("GET", "/addresses/status")
check("GET /addresses/status count", st == 200 and body.get("pending_count") == 5, str(body))

# --- Offline auto-dictionary guardrail unit tests ---
import expand_dictionary

dec1, rsn1, _ = expand_dictionary.evaluate_candidate(
    "ahmedabad", "અહમદાબાદ", "અમદાવાદ", "gu",
    {"count": 10, "final_ratio": 0.2}, set(),
)
check("Guardrail accepts ahmedabad", dec1 == "accept" and rsn1 == "phonetic_match", rsn1)

dec2, rsn2, _ = expand_dictionary.evaluate_candidate(
    "lifestyle", "લાઇફસ્ટાઇલ", "જીવનશૈલી", "gu",
    {"count": 10, "final_ratio": 0.0}, set(),
)
check("Guardrail rejects lifestyle", dec2 == "reject" and rsn2 == "low_phonetic_similarity", rsn2)

dec3, rsn3, _ = expand_dictionary.evaluate_candidate(
    "india", "ઇન્ડિયા", "ભારત", "gu",
    {"count": 10, "final_ratio": 0.9}, set(),
)
check("Guardrail accepts india tail", dec3 == "accept" and rsn3 == "location_tail_exception", rsn3)

dec4, rsn4, _ = expand_dictionary.evaluate_candidate(
    "road", "રોડ", "માર્ગ", "gu",
    {"count": 10, "final_ratio": 0.0}, {"road"},
)
check("Guardrail protects existing dict", dec4 == "skip" and rsn4 == "already_in_dictionary", rsn4)

claimed, should_del = expand_dictionary._claim_queue_file(_TMP_QUEUE_FILE, dry_run=False)
check("Queue claimed atomically",
      claimed is not None and should_del is True and not _TMP_QUEUE_FILE.exists(),
      str(claimed))
if claimed is not None:
    loaded = expand_dictionary._load_addresses_from_file(claimed)
    check("Queue loaded 5 addresses", len(loaded) == 5, str(len(loaded)))
    claimed.unlink(missing_ok=True)
_TMP_QUEUE_DIR.cleanup()

httpd.shutdown()
failed = [n for n, c in checks if not c]
print(f"\nTOTAL {len(checks)} FAILED {len(failed)}")
if failed:
    print("Failures:", failed)
    sys.exit(1)
print("ALL API TESTS PASSED")
