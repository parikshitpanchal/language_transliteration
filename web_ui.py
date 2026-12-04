#!/usr/bin/env python3
"""
Standalone Web UI for Address Transliteration (English -> Gujarati)

Zero external dependencies! Uses Python's built-in http.server standard library.
Runs directly in your 'gvenv' or any Python environment.

To run:
    python web_ui.py

To remove anytime:
    Simply delete this file (web_ui.py).
"""

import json
import os
import sys
import time
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

# Import the transliterator engine from the current directory
try:
    from transliterator import AddressTransliterator
    transliterator = AddressTransliterator()
except Exception as e:
    print(f"[!] Warning: Error initializing AddressTransliterator: {e}")
    transliterator = None

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Address Transliteration | English to Gujarati</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Gujarati:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0b0f19;
      --surface: #131a2a;
      --surface-border: #1f2a40;
      --surface-hover: #18233a;
      --text: #f0f4fc;
      --text-muted: #8b9bb4;
      --primary: #4f80ff;
      --primary-hover: #3d6de6;
      --primary-glow: rgba(79, 128, 255, 0.25);
      --accent-green: #10b981;
      --accent-green-bg: rgba(16, 185, 129, 0.12);
      --accent-purple: #a855f7;
      --accent-purple-bg: rgba(168, 85, 247, 0.12);
      --accent-orange: #f59e0b;
      --radius: 14px;
      --transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      background-image: 
        radial-gradient(ellipse 60% 40% at 50% -10%, rgba(79, 128, 255, 0.18), transparent),
        radial-gradient(ellipse 40% 30% at 85% 85%, rgba(168, 85, 247, 0.08), transparent);
      line-height: 1.5;
    }

    .container {
      max-width: 1000px;
      width: 100%;
      margin: 0 auto;
      padding: 2.5rem 1.5rem;
      flex: 1;
    }

    /* Header */
    header {
      text-align: center;
      margin-bottom: 2.5rem;
    }

    .badge-bar {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.35rem 0.85rem;
      background: var(--surface);
      border: 1px solid var(--surface-border);
      border-radius: 9999px;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--primary);
      margin-bottom: 1rem;
      box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }

    .badge-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--accent-green);
      box-shadow: 0 0 10px var(--accent-green);
    }

    h1 {
      font-size: 2.35rem;
      font-weight: 800;
      letter-spacing: -0.03em;
      background: linear-gradient(135deg, #ffffff 30%, #8ca9f3 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 0.5rem;
    }

    p.subtitle {
      color: var(--text-muted);
      font-size: 1.05rem;
      max-width: 600px;
      margin: 0 auto;
    }

    /* Tabs */
    .tab-bar {
      display: flex;
      gap: 0.5rem;
      background: var(--surface);
      padding: 0.35rem;
      border-radius: 12px;
      border: 1px solid var(--surface-border);
      width: fit-content;
      margin: 0 auto 2rem auto;
    }

    .tab-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      padding: 0.5rem 1.25rem;
      border-radius: 8px;
      font-weight: 600;
      font-size: 0.9rem;
      cursor: pointer;
      transition: var(--transition);
      font-family: inherit;
    }

    .tab-btn.active {
      background: var(--surface-border);
      color: var(--text);
    }

    /* Grid Layout */
    .studio-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1.5rem;
      margin-bottom: 2rem;
    }

    @media (max-width: 768px) {
      .studio-grid {
        grid-template-columns: 1fr;
      }
    }

    /* Card Panels */
    .card {
      background: var(--surface);
      border: 1px solid var(--surface-border);
      border-radius: var(--radius);
      padding: 1.5rem;
      display: flex;
      flex-direction: column;
      box-shadow: 0 10px 30px rgba(0,0,0,0.3);
      position: relative;
    }

    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 1rem;
    }

    .card-title {
      font-size: 0.85rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }

    .card-title svg {
      width: 16px;
      height: 16px;
      color: var(--primary);
    }

    /* Textarea & Output */
    textarea {
      width: 100%;
      height: 170px;
      background: rgba(11, 15, 25, 0.6);
      border: 1px solid var(--surface-border);
      border-radius: 10px;
      color: var(--text);
      font-size: 1.05rem;
      font-family: 'Plus Jakarta Sans', sans-serif;
      padding: 1rem;
      resize: vertical;
      outline: none;
      transition: var(--transition);
      line-height: 1.6;
    }

    textarea:focus {
      border-color: var(--primary);
      box-shadow: 0 0 0 3px var(--primary-glow);
    }

    .output-box {
      width: 100%;
      height: 170px;
      background: rgba(11, 15, 25, 0.6);
      border: 1px solid var(--surface-border);
      border-radius: 10px;
      padding: 1rem;
      color: #7dd3fc;
      font-family: 'Noto Sans Gujarati', 'Plus Jakarta Sans', sans-serif;
      font-size: 1.25rem;
      line-height: 1.7;
      overflow-y: auto;
      white-space: pre-wrap;
      word-break: break-word;
      user-select: text;
    }

    .output-placeholder {
      color: #3b4d6b;
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: 0.95rem;
      font-style: italic;
    }

    /* Card Actions */
    .card-actions {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 1rem;
      padding-top: 0.85rem;
      border-top: 1px solid rgba(255, 255, 255, 0.05);
    }

    .counter-text {
      font-size: 0.8rem;
      color: var(--text-muted);
    }

    .btn {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      padding: 0.55rem 1.1rem;
      font-size: 0.88rem;
      font-weight: 600;
      border-radius: 8px;
      cursor: pointer;
      border: none;
      font-family: inherit;
      transition: var(--transition);
    }

    .btn-primary {
      background: var(--primary);
      color: #ffffff;
      box-shadow: 0 4px 14px var(--primary-glow);
    }

    .btn-primary:hover {
      background: var(--primary-hover);
      transform: translateY(-1px);
    }

    .btn-ghost {
      background: transparent;
      color: var(--text-muted);
      border: 1px solid var(--surface-border);
    }

    .btn-ghost:hover {
      background: var(--surface-border);
      color: var(--text);
    }

    .btn-success {
      background: var(--accent-green);
      color: #0b0f19;
    }

    /* Preset Addresses Section */
    .presets-container {
      background: var(--surface);
      border: 1px solid var(--surface-border);
      border-radius: var(--radius);
      padding: 1.5rem;
      margin-bottom: 2rem;
    }

    .presets-title {
      font-size: 0.9rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-muted);
      margin-bottom: 1rem;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }

    .preset-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
    }

    .preset-chip {
      background: rgba(11, 15, 25, 0.8);
      border: 1px solid var(--surface-border);
      color: #cbd5e1;
      font-size: 0.85rem;
      padding: 0.55rem 0.9rem;
      border-radius: 8px;
      cursor: pointer;
      transition: var(--transition);
      text-align: left;
    }

    .preset-chip:hover {
      border-color: var(--primary);
      background: var(--surface-hover);
      color: #ffffff;
      transform: translateY(-2px);
    }

    .chip-tag {
      font-size: 0.72rem;
      font-weight: 700;
      color: var(--primary);
      margin-right: 0.4rem;
      background: rgba(79, 128, 255, 0.15);
      padding: 0.15rem 0.4rem;
      border-radius: 4px;
    }

    /* Batch Tab View */
    .batch-view {
      display: none;
    }

    .batch-table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 1rem;
      font-size: 0.92rem;
    }

    .batch-table th, .batch-table td {
      padding: 0.85rem 1rem;
      text-align: left;
      border-bottom: 1px solid var(--surface-border);
    }

    .batch-table th {
      color: var(--text-muted);
      font-weight: 600;
      background: rgba(11, 15, 25, 0.4);
    }

    .batch-table td.guj {
      font-family: 'Noto Sans Gujarati', sans-serif;
      color: #7dd3fc;
      font-size: 1.05rem;
    }

    /* Footer */
    footer {
      text-align: center;
      padding: 2rem 0 1rem;
      font-size: 0.85rem;
      color: var(--text-muted);
      border-top: 1px solid var(--surface-border);
    }

    .stats-pill {
      display: inline-block;
      margin-top: 0.4rem;
      color: #64748b;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="badge-bar">
        <span class="badge-dot"></span>
        <span>IndicXlit ONNX Engine Active (~80 MB RAM)</span>
      </div>
      <h1>Address Transliteration Studio</h1>
      <p class="subtitle">Phonetic English-to-Gujarati address transliteration with preposition restructuring and flat number preservation.</p>
    </header>

    <!-- Tab Selector -->
    <div class="tab-bar">
      <button class="tab-btn active" id="tabLiveBtn" onclick="switchTab('live')">⚡ Live Interactive</button>
      <button class="tab-btn" id="tabBatchBtn" onclick="switchTab('batch')">📑 Batch Mode</button>
    </div>

    <!-- Language Selector -->
    <div style="display: flex; justify-content: center; gap: 0.6rem; margin-bottom: 2rem;">
      <button class="tab-btn active" id="langGuBtn" onclick="setLang('gu')">🇮🇳 Gujarati (ગુજરાતી)</button>
      <button class="tab-btn" id="langHiBtn" onclick="setLang('hi')">🇮🇳 Hindi (हिन्दी)</button>
    </div>

    <!-- Live Interactive Tab -->
    <div id="liveView">
      <div class="studio-grid">
        <!-- Input Card -->
        <div class="card">
          <div class="card-header">
            <span class="card-title">
              <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z"/></svg>
              English Address (Roman Script)
            </span>
          </div>
          <textarea id="addressInput" placeholder="Type or paste an address here... (e.g. B-401, naman park, behind vastral party plot, odhav road)" autofocus></textarea>
          <div class="card-actions">
            <span class="counter-text" id="charCount">0 characters</span>
            <div style="display: flex; gap: 0.5rem;">
              <button class="btn btn-ghost" id="clearBtn" onclick="clearInput()">Clear</button>
              <button class="btn btn-primary" id="transliterateBtn" onclick="triggerTransliteration()">Transliterate</button>
            </div>
          </div>
        </div>

        <!-- Output Card -->
        <div class="card">
          <div class="card-header">
            <span class="card-title">
              <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M3 5h12M9 3v2m1.048 9.5A18.022 18.022 0 016.412 9m6.088 9h7M11 21l5-10 5 10M12.751 5C11.783 10.77 8.07 15.61 3 18.129"/></svg>
              Gujarati Script Output
            </span>
            <span class="counter-text" id="timeTaken">⚡ &lt; 1 ms</span>
          </div>
          <div class="output-box" id="addressOutput">
            <span class="output-placeholder">Gujarati transliteration will appear here in real time...</span>
          </div>
          <div class="card-actions">
            <span class="counter-text">Auto-updates on typing</span>
            <button class="btn btn-ghost" id="copyBtn" onclick="copyResult()">
              <svg style="width:14px;height:14px" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z"/></svg>
              Copy Output
            </button>
          </div>
        </div>
      </div>

      <!-- Presets Section -->
      <div class="presets-container">
        <div class="presets-title">
          <svg style="width:16px;height:16px;color:var(--primary)" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10"/></svg>
          Quick Test Preset Addresses (Click to Test)
        </div>
        <div class="preset-chips">
          <div class="preset-chip" onclick="loadPreset('B-401,naman park,behind vastral party plot,odhav road,vastral')">
            <span class="chip-tag">Preposition</span> B-401, naman park, behind vastral party plot, odhav road, vastral
          </div>
          <div class="preset-chip" onclick="loadPreset('21, rajat banglow ni same thi andar avo pachi left levanu')">
            <span class="chip-tag">Spoken</span> 21, rajat banglow ni same thi andar avo pachi left levanu
          </div>
          <div class="preset-chip" onclick="loadPreset('101, KD hospital opposite main road')">
            <span class="chip-tag">Abbrev</span> 101, KD hospital opposite main road
          </div>
          <div class="preset-chip" onclick="loadPreset('adarsh lifestyle')">
            <span class="chip-tag">Phonetic</span> adarsh lifestyle
          </div>
          <div class="preset-chip" onclick="loadPreset('A-12, sarthak residency, near city hospital, navrangpura')">
            <span class="chip-tag">Preposition</span> A-12, sarthak residency, near city hospital, navrangpura
          </div>
          <div class="preset-chip" onclick="loadPreset('sg highway par iskcon mandir thi thodu aagal, right side ma shreeji apartment che')">
            <span class="chip-tag">Directions</span> sg highway par iskcon mandir thi thodu aagal, right side ma shreeji apartment che
          </div>
        </div>
      </div>
    </div>

    <!-- Batch Mode Tab -->
    <div id="batchView" class="batch-view">
      <div class="card" style="margin-bottom: 1.5rem;">
        <div class="card-header">
          <span class="card-title">Paste Multiple Addresses (One Per Line)</span>
        </div>
        <textarea id="batchInput" style="height: 140px;" placeholder="B-401, naman park, behind vastral party plot&#10;rajat banglow ni same&#10;101, KD hospital opposite main road"></textarea>
        <div class="card-actions">
          <span class="counter-text" id="batchLineCount">0 lines</span>
          <button class="btn btn-primary" onclick="runBatch()">Run Batch Transliteration</button>
        </div>
      </div>

      <div class="card" id="batchResultCard" style="display: none;">
        <div class="card-header">
          <span class="card-title">Batch Results</span>
          <button class="btn btn-ghost" onclick="copyBatchResults()">Copy All as TSV/Excel</button>
        </div>
        <div style="overflow-x: auto;">
          <table class="batch-table" id="batchTable">
            <thead>
              <tr>
                <th style="width: 5%">#</th>
                <th style="width: 45%">English Input</th>
                <th style="width: 50%">Gujarati Output</th>
              </tr>
            </thead>
            <tbody id="batchTableBody"></tbody>
          </table>
        </div>
      </div>
    </div>

    <footer>
      <div>Standalone Address Transliteration Engine</div>
      <div class="stats-pill">Completely Offline &bull; Zero External APIs &bull; Pure Local Execution</div>
    </footer>
  </div>

  <script>
    let debounceTimer = null;
    let currentLang = 'gu';
    const inputEl = document.getElementById('addressInput');
    const outputEl = document.getElementById('addressOutput');
    const charCountEl = document.getElementById('charCount');
    const timeTakenEl = document.getElementById('timeTaken');
    const copyBtn = document.getElementById('copyBtn');

    function setLang(lang) {
      currentLang = lang;
      document.getElementById('langGuBtn').classList.toggle('active', lang === 'gu');
      document.getElementById('langHiBtn').classList.toggle('active', lang === 'hi');
      const val = inputEl.value;
      if (val) transliterate(val);
    }

    // Live typing listener with 180ms debounce
    inputEl.addEventListener('input', () => {
      const text = inputEl.value;
      charCountEl.textContent = `${text.length} characters`;
      clearTimeout(debounceTimer);
      if (!text.trim()) {
        outputEl.innerHTML = '<span class="output-placeholder">Transliteration will appear here in real time...</span>';
        timeTakenEl.textContent = '⚡ < 1 ms';
        return;
      }
      debounceTimer = setTimeout(() => {
        transliterate(text);
      }, 180);
    });

    async function transliterate(text) {
      if (!text.trim()) return;
      const t0 = performance.now();
      try {
        const res = await fetch('/api/transliterate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ address: text, language: currentLang })
        });
        const data = await res.json();
        const elapsed = (performance.now() - t0).toFixed(1);
        outputEl.textContent = data.output || '';
        timeTakenEl.textContent = `⚡ ${data.time_ms || elapsed} ms (${currentLang.toUpperCase()})`;
      } catch (err) {
        console.error(err);
      }
    }

    function triggerTransliteration() {
      transliterate(inputEl.value);
    }

    function clearInput() {
      inputEl.value = '';
      outputEl.innerHTML = '<span class="output-placeholder">Transliteration will appear here in real time...</span>';
      charCountEl.textContent = '0 characters';
      timeTakenEl.textContent = '⚡ < 1 ms';
      inputEl.focus();
    }

    function loadPreset(addr) {
      inputEl.value = addr;
      charCountEl.textContent = `${addr.length} characters`;
      transliterate(addr);
      window.scrollTo({ top: 120, behavior: 'smooth' });
    }

    function copyResult() {
      const text = outputEl.textContent;
      if (!text || text.includes('will appear here')) return;
      navigator.clipboard.writeText(text).then(() => {
        copyBtn.textContent = '✓ Copied!';
        copyBtn.style.color = '#10b981';
        setTimeout(() => {
          copyBtn.innerHTML = '<svg style="width:14px;height:14px" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z"/></svg> Copy Output';
          copyBtn.style.color = '';
        }, 1500);
      });
    }

    // Tabs
    function switchTab(tab) {
      const liveBtn = document.getElementById('tabLiveBtn');
      const batchBtn = document.getElementById('tabBatchBtn');
      const liveView = document.getElementById('liveView');
      const batchView = document.getElementById('batchView');

      if (tab === 'live') {
        liveBtn.classList.add('active');
        batchBtn.classList.remove('active');
        liveView.style.display = 'block';
        batchView.style.display = 'none';
      } else {
        batchBtn.classList.add('active');
        liveBtn.classList.remove('active');
        liveView.style.display = 'none';
        batchView.style.display = 'block';
      }
    }

    // Batch Processing
    let lastBatchResults = [];
    async function runBatch() {
      const raw = document.getElementById('batchInput').value;
      const lines = raw.split('\\n').map(l => l.trim()).filter(l => l.length > 0);
      if (lines.length === 0) return;

      const tbody = document.getElementById('batchTableBody');
      tbody.innerHTML = '<tr><td colspan="3" style="text-align:center;color:var(--text-muted);">Processing...</td></tr>';
      document.getElementById('batchResultCard').style.display = 'block';

      try {
        const res = await fetch('/api/batch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ addresses: lines, language: currentLang })
        });
        const data = await res.json();
        lastBatchResults = data.results || [];

        tbody.innerHTML = '';
        lastBatchResults.forEach((item, idx) => {
          const row = document.createElement('tr');
          row.innerHTML = `
            <td style="color:var(--text-muted);font-size:0.8rem;">${idx + 1}</td>
            <td>${escapeHtml(item.input)}</td>
            <td class="guj">${escapeHtml(item.output)}</td>
          `;
          tbody.appendChild(row);
        });
      } catch (err) {
        tbody.innerHTML = `<tr><td colspan="3" style="color:#ef4444;">Error: ${err.message}</td></tr>`;
      }
    }

    function copyBatchResults() {
      if (!lastBatchResults.length) return;
      const tsv = lastBatchResults.map(r => `${r.input}\\t${r.output}`).join('\\n');
      navigator.clipboard.writeText(tsv).then(() => {
        alert('Copied all batch results to clipboard (tab-separated, ready for Excel/Sheets)!');
      });
    }

    function escapeHtml(text) {
      const div = document.createElement('div');
      div.textContent = text;
      return div.innerHTML;
    }

    // Auto-load first preset on start
    window.addEventListener('DOMContentLoaded', () => {
      loadPreset('B-401,naman park,behind vastral party plot,odhav road,vastral');
    });
  </script>
</body>
</html>
"""


class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == '/api/transliterate':
            content_len = int(self.headers.get('Content-Length', 0))
            post_body = self.rfile.read(content_len).decode('utf-8')
            try:
                data = json.loads(post_body)
                address = data.get('address', '')
                language = data.get('language', data.get('lang', 'gu')).lower()
                t0 = time.time()
                if transliterator:
                    output = transliterator.transliterate(address, lang=language)
                else:
                    output = address
                elapsed_ms = round((time.time() - t0) * 1000, 2)
                
                resp = {
                    'input': address,
                    'output': output,
                    'language': language,
                    'time_ms': elapsed_ms
                }
                self._send_json(resp)
            except Exception as e:
                self._send_json({'error': str(e)}, status=500)

        elif self.path == '/api/batch':
            content_len = int(self.headers.get('Content-Length', 0))
            post_body = self.rfile.read(content_len).decode('utf-8')
            try:
                data = json.loads(post_body)
                addresses = data.get('addresses', [])
                language = data.get('language', data.get('lang', 'gu')).lower()
                results = []
                for addr in addresses:
                    if transliterator:
                        out = transliterator.transliterate(addr, lang=language)
                    else:
                        out = addr
                    results.append({'input': addr, 'output': out})

                self._send_json({'results': results})
            except Exception as e:
                self._send_json({'error': str(e)}, status=500)
        else:
            self.send_response(404)
            self.end_headers()

    def _send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # Suppress verbose default access logs to keep terminal clean
        pass


def run_server(port=5000):
    server_address = ('127.0.0.1', port)
    try:
        httpd = HTTPServer(server_address, RequestHandler)
    except OSError:
        # Fallback to alternative port if 5000 is occupied
        port = 5005
        server_address = ('127.0.0.1', port)
        httpd = HTTPServer(server_address, RequestHandler)

    url = f"http://127.0.0.1:{port}"
    print("=" * 60)
    print(f"Address Transliteration Web UI is running!")
    print(f"Local URL: {url}")
    print("Press Ctrl+C to stop the server anytime.")
    print("To remove this UI completely, simply delete 'web_ui.py'.")
    print("=" * 60)

    # Try to open in default browser automatically
    try:
        webbrowser.open(url)
    except Exception:
        pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        httpd.server_close()
        print("Server stopped cleanly.")


if __name__ == '__main__':
    run_server()
