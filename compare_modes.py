#!/usr/bin/env python3
"""Compare raw IndicXlit output (dictionary bypassed) vs the old dictionary pipeline.

Usage:
    python compare_modes.py                 # all 150 addresses, both languages
    python compare_modes.py --limit 20      # first 20 addresses
    python compare_modes.py --show 10       # print 10 examples to stdout

Writes mode_comparison_<timestamp>.csv with both outputs and timings.
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from transliterator import AddressTransliterator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file', default='ahmedabad_150_addresses.json')
    ap.add_argument('--limit', type=int, default=150)
    ap.add_argument('--show', type=int, default=10)
    ap.add_argument('--lang', default=None, help='gu or hi; default uses each item language')
    args = ap.parse_args()

    data = json.loads(Path(args.file).read_text(encoding='utf-8'))
    items = data['addresses'][:args.limit]

    print('Loading engines (first run downloads the IndicXlit model)...')
    raw = {lang: AddressTransliterator(lang=lang, use_dictionary=False)
           for lang in ('gu', 'hi')}
    dict_mode = {lang: AddressTransliterator(lang=lang, use_dictionary=True)
                 for lang in ('gu', 'hi')}
    print('Ready.\n')

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = Path(f'mode_comparison_{stamp}.csv')
    rows = []

    with out_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'id', 'language', 'address',
            'raw_model_ms', 'raw_model_output',
            'dictionary_ms', 'dictionary_output',
        ])
        writer.writeheader()

        for n, item in enumerate(items, 1):
            lang = (args.lang or item.get('language', 'gu')).lower()
            address = item['address']

            t0 = time.time()
            raw_out = raw[lang].transliterate(address)
            raw_ms = round((time.time() - t0) * 1000, 2)

            t0 = time.time()
            dict_out = dict_mode[lang].transliterate(address)
            dict_ms = round((time.time() - t0) * 1000, 2)

            row = {
                'id': item.get('id', n),
                'language': lang,
                'address': address,
                'raw_model_ms': raw_ms,
                'raw_model_output': raw_out,
                'dictionary_ms': dict_ms,
                'dictionary_output': dict_out,
            }
            writer.writerow(row)
            f.flush()
            rows.append(row)

            if n <= args.show:
                print(f'[{n:03d}] {lang} | {address}')
                print(f'   RAW : {raw_out}   ({raw_ms} ms)')
                print(f'   DICT: {dict_out}  ({dict_ms} ms)')
                print()

    print('=' * 70)
    print(f'Compared {len(rows)} addresses')
    print(f'Avg raw-model latency   : {sum(r["raw_model_ms"] for r in rows) / len(rows):.1f} ms')
    print(f'Avg dictionary latency  : {sum(r["dictionary_ms"] for r in rows) / len(rows):.1f} ms')
    print(f'Saved: {out_path.resolve()}')
    print('=' * 70)


if __name__ == '__main__':
    main()
