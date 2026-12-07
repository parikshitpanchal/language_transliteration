#!/usr/bin/env python3
"""
Lightweight REST API Service for Address Transliteration (Gujarati & Hindi)

Zero external web framework dependencies (uses Python's built-in http.server).
Ready for Docker and production deployment.

Endpoint:
    POST /transliterate
    Payload:
        {
            "address": "B-401, naman park, behind vastral party plot",
            "language": "hi",  // or "gu" (default is "gu")
            "use_dictionary": false  // optional; false = raw IndicXlit model output
        }
    Response:
        {
            "success": true,
            "language": "hi",
            "original": "B-401, naman park, behind vastral party plot",
            "transliterated": "B-401, नमन पार्क, वस्त्राल पार्टी प्लॉट के पीछे",
            "time_ms": 1.4
        }
"""

import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

# Force UTF-8 stdout
sys.stdout.reconfigure(encoding='utf-8')

from transliterator import (
    AddressTransliterator,
    get_transliterator,
    normalize_backend,
    MODEL_BACKEND,
    INDICTRANS2_MODEL,
    INDICTRANS2_BEAMS,
    BEAM_WIDTH,
    RESCORE,
    USE_DICTIONARY,
)

# Pre-warm transliterators so the model download/load happens at boot time.
# A single checkpoint is shared by both languages.
print(f"Pre-warming {MODEL_BACKEND} engines...")
engine_gu = get_transliterator(lang="gu", backend=MODEL_BACKEND)
engine_hi = get_transliterator(lang="hi", backend=MODEL_BACKEND)
print(f"[OK] Both Gujarati and Hindi engines ready ({MODEL_BACKEND})!")

_PENDING_LOCK = threading.Lock()


def _get_pending_file() -> Path:
    raw = os.environ.get("PENDING_ADDRESSES_FILE", "pending_addresses.jsonl")
    p = Path(raw)
    return p if p.is_absolute() else (Path(__file__).parent / p)


def _count_pending_addresses() -> int:
    path = _get_pending_file()
    if not path.is_file():
        return 0
    with _PENDING_LOCK:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return sum(1 for line in f if line.strip())
        except OSError:
            return 0


def _extract_addresses_from_payload(data) -> list[str]:
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        if "addresses" in data:
            if not isinstance(data["addresses"], list):
                raise ValueError("'addresses' must be a JSON array")
            items = data["addresses"]
        elif "address" in data:
            items = [data["address"]]
        else:
            raise ValueError("Expected 'address', 'addresses', or a JSON array")
    else:
        raise ValueError("Expected a JSON object or array")

    cleaned = []
    for item in items:
        if isinstance(item, str):
            text = item.strip()
            if text:
                cleaned.append(text)
    return cleaned


_ENGINE_NAMES = {
    'indictrans2': f'AI4Bharat IndicTrans2 ({INDICTRANS2_MODEL}, local)',
    'indicxlit': 'AI4Bharat IndicXlit (PyTorch, local)',
    'onnx': 'Legacy INT8 ONNX (local)',
}


class TransliterationAPIHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ('/health', '/api/health', '/'):
            # Health check for Docker / Kubernetes
            active_backend = engine_gu.backend or MODEL_BACKEND
            self._send_json({
                'status': 'healthy',
                'service': 'Address Transliteration API',
                'supported_languages': ['gu', 'hi'],
                'supported_models': ['indictrans2', 'indicxlit', 'onnx'],
                'engine': _ENGINE_NAMES.get(active_backend, active_backend),
                'backend': active_backend,
                'indictrans2_model': INDICTRANS2_MODEL,
                'indictrans2_beams': INDICTRANS2_BEAMS,
                'beam_width': BEAM_WIDTH,
                'rescore': RESCORE,
                'use_dictionary': USE_DICTIONARY,
                'nativize_numerals': engine_gu.nativize_numerals,
                'pending_addresses_count': _count_pending_addresses()
            })
        elif self.path in ('/addresses/status', '/api/addresses/status'):
            pending_file = _get_pending_file()
            self._send_json({
                'success': True,
                'pending_count': _count_pending_addresses(),
                'file': pending_file.name,
            })
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path in ('/transliterate', '/api/transliterate'):
            content_len = int(self.headers.get('Content-Length', 0))
            if content_len == 0:
                self._send_json({'success': False, 'error': 'Empty request body'}, status=400)
                return

            try:
                raw_body = self.rfile.read(content_len).decode('utf-8')
                data = json.loads(raw_body)
            except Exception as e:
                self._send_json({'success': False, 'error': f'Invalid JSON: {str(e)}'}, status=400)
                return

            address = data.get('address', '')
            language = data.get('language', data.get('lang', 'gu')).lower()

            # Per-request override. Default comes from USE_DICTIONARY env var.
            raw_use_dict = data.get('use_dictionary', USE_DICTIONARY)
            if isinstance(raw_use_dict, str):
                use_dictionary = raw_use_dict.strip().lower() in ('1', 'true', 'yes', 'on')
            else:
                use_dictionary = bool(raw_use_dict)

            # Per-request model override: "model" or "backend" (e.g. "indictrans2", "indicxlit", "onnx")
            raw_model = data.get('model', data.get('backend', MODEL_BACKEND))
            try:
                backend = normalize_backend(raw_model)
            except ValueError as e:
                self._send_json({'success': False, 'error': str(e)}, status=400)
                return

            if language not in ('gu', 'hi'):
                self._send_json({
                    'success': False,
                    'error': f"Unsupported language '{language}'. Supported: 'gu' (Gujarati), 'hi' (Hindi)"
                }, status=400)
                return

            if not address:
                self._send_json({
                    'success': True,
                    'language': language,
                    'original': '',
                    'transliterated': '',
                    'time_ms': 0,
                    'backend': backend,
                })
                return

            t0 = time.time()
            engine = get_transliterator(
                lang=language,
                backend=backend,
                use_dictionary=use_dictionary,
            )
            output = engine.transliterate(address)
            elapsed_ms = round((time.time() - t0) * 1000, 2)

            self._send_json({
                'success': True,
                'language': language,
                'original': address,
                'transliterated': output,
                'time_ms': elapsed_ms,
                'backend': engine.backend or backend,
                'use_dictionary': engine.use_dictionary
            })
        elif self.path in ('/addresses', '/api/addresses'):
            content_len = int(self.headers.get('Content-Length', 0))
            if content_len == 0:
                self._send_json({'success': False, 'error': 'Empty request body'}, status=400)
                return

            try:
                raw_body = self.rfile.read(content_len).decode('utf-8')
                data = json.loads(raw_body)
                addresses = _extract_addresses_from_payload(data)
            except ValueError as e:
                self._send_json({'success': False, 'error': str(e)}, status=400)
                return
            except Exception as e:
                self._send_json({'success': False, 'error': f'Invalid JSON: {str(e)}'}, status=400)
                return

            if not addresses:
                self._send_json({'success': False, 'error': 'No non-empty addresses provided'}, status=400)
                return

            pending_file = _get_pending_file()
            now = datetime.now(timezone.utc).isoformat()
            with _PENDING_LOCK:
                pending_file.parent.mkdir(parents=True, exist_ok=True)
                with open(pending_file, 'a', encoding='utf-8') as f:
                    for addr in addresses:
                        f.write(json.dumps({'address': addr, 'received_at': now}, ensure_ascii=False) + '\n')

            self._send_json({
                'success': True,
                'queued': len(addresses),
                'file': pending_file.name,
            })
        else:
            self.send_response(404)
            self.end_headers()

    def _send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        # Enable CORS so frontend apps can call this API
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        # Handle CORS preflight
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def log_message(self, format, *args):
        # Clean production log output
        sys.stderr.write(f"[{self.log_date_time_string()}] {args[0]} {args[1]} {args[2]}\n")


def run_api(host='0.0.0.0', port=8000):
    server_address = (host, port)
    httpd = HTTPServer(server_address, TransliterationAPIHandler)
    print("=" * 60)
    print(f"Address Transliteration API running at http://{host}:{port}")
    print("Endpoint: POST /transliterate")
    print("Health check: GET /health")
    print("=" * 60)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping API server...")
        httpd.server_close()
        print("API server stopped.")


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8000))
    run_api(port=port)
