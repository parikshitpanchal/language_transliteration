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
            "language": "hi"   // or "gu" (default is "gu")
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
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

# Force UTF-8 stdout
sys.stdout.reconfigure(encoding='utf-8')

from transliterator import AddressTransliterator, get_transliterator

# Pre-warm transliterators so cold starts happen at boot time
print("Pre-warming transliteration engines...")
engine_gu = get_transliterator(lang="gu")
engine_hi = get_transliterator(lang="hi")
print("[OK] Both Gujarati and Hindi engines ready!")


class TransliterationAPIHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ('/health', '/api/health', '/'):
            # Health check for Docker / Kubernetes
            self._send_json({
                'status': 'healthy',
                'service': 'Address Transliteration API',
                'supported_languages': ['gu', 'hi'],
                'engine': 'ONNX INT8 (~80MB RAM)'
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
                    'time_ms': 0
                })
                return

            t0 = time.time()
            engine = get_transliterator(lang=language)
            output = engine.transliterate(address)
            elapsed_ms = round((time.time() - t0) * 1000, 2)

            self._send_json({
                'success': True,
                'language': language,
                'original': address,
                'transliterated': output,
                'time_ms': elapsed_ms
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
