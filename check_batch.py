#!/usr/bin/env python3
"""
Check a single batch file from address_batches_3000/ against the running
Address Transliteration API.

Usage:
    python check_batch.py addresses_batch_001.json
    python check_batch.py addresses_batch_001.json --lang hi
    python check_batch.py addresses_batch_001.json --limit 20
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BATCH_DIR = BASE_DIR / "address_batches_3000"
DEFAULT_OUTPUT_DIR = BASE_DIR / "batch_results"


def resolve_batch_file(raw_path: str) -> Path:
    """Resolve a batch filename or path, falling back to address_batches_3000/."""
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    in_batch_dir = DEFAULT_BATCH_DIR / raw_path
    if in_batch_dir.is_file():
        return in_batch_dir
    raise FileNotFoundError(
        f"Batch file not found: '{raw_path}' (also checked '{in_batch_dir}')"
    )


def load_addresses(batch_path: Path) -> list[str]:
    """Load addresses from a batch JSON file."""
    with open(batch_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and isinstance(data.get("addresses"), list):
        items = data["addresses"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError(
            f"Expected {batch_path.name} to contain a JSON object with 'addresses' list or a JSON array."
        )

    return [str(item) for item in items]


def http_json(url: str, payload: dict | None = None, timeout: float = 30.0) -> dict:
    """Send a GET (payload=None) or POST JSON request and return parsed JSON."""
    data = None
    headers = {}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
        method = "POST"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_bool_flag(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: '{value}'")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Run address transliteration API checks on one batch JSON file."
    )
    parser.add_argument(
        "batch_file",
        help="Batch filename (e.g. addresses_batch_001.json) or path to JSON file.",
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of the running API server (default: http://localhost:8000).",
    )
    parser.add_argument(
        "--lang",
        "-l",
        choices=["gu", "hi"],
        default="gu",
        help="Target language: 'gu' (Gujarati) or 'hi' (Hindi). Default: gu.",
    )
    parser.add_argument(
        "--use-dictionary",
        type=parse_bool_flag,
        default=None,
        help="Optional override for use_dictionary (true/false).",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=None,
        help="Process only the first N addresses (useful for quick testing).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output file path (default: batch_results/<batch_stem>_<lang>.<format>).",
    )
    parser.add_argument(
        "--format",
        "-f",
        choices=["json", "jsonl", "tsv"],
        default="json",
        help="Output format, always 1 address per line: 'json' (default, {\"...\"} per line), 'jsonl', or 'tsv'.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request timeout in seconds (default: 30).",
    )
    args = parser.parse_args()

    base_url = args.url.rstrip("/")

    try:
        batch_path = resolve_batch_file(args.batch_file)
        addresses = load_addresses(batch_path)
    except Exception as e:
        print(f"Error loading batch file: {e}", file=sys.stderr)
        return 1

    if args.limit is not None:
        addresses = addresses[: max(0, args.limit)]

    if not addresses:
        print("No addresses to process.")
        return 0

    # Verify the server is reachable before looping over thousands of addresses.
    try:
        health = http_json(f"{base_url}/health", timeout=args.timeout)
        print(
            f"Connected to {base_url} | backend={health.get('backend')} | "
            f"use_dictionary={health.get('use_dictionary')}"
        )
    except Exception as e:
        print(f"Cannot reach API server at {base_url}/health: {e}", file=sys.stderr)
        return 1

    output_path = (
        Path(args.output)
        if args.output
        else DEFAULT_OUTPUT_DIR / f"{batch_path.stem}_{args.lang}.{args.format}"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(addresses)
    succeeded = 0
    failed = 0
    api_time_ms_sum = 0.0
    t_start = time.time()
    json_addresses = []

    print(f"Checking {total} addresses from {batch_path.name} (lang={args.lang})...")

    out_f = None
    if args.format != "json":
        out_f = open(output_path, "w", encoding="utf-8")

    try:
        for idx, addr in enumerate(addresses, start=1):
            payload = {"address": addr, "language": args.lang}
            if args.use_dictionary is not None:
                payload["use_dictionary"] = args.use_dictionary

            transliterated = ""
            error_msg = None
            try:
                resp = http_json(
                    f"{base_url}/transliterate", payload=payload, timeout=args.timeout
                )
                if resp.get("success"):
                    succeeded += 1
                    time_ms = float(resp.get("time_ms", 0.0))
                    api_time_ms_sum += time_ms
                    transliterated = resp.get("transliterated", "")
                else:
                    failed += 1
                    error_msg = resp.get("error", "Unknown API error")
            except urllib.error.HTTPError as e:
                failed += 1
                err_body = e.read().decode("utf-8", errors="replace")
                error_msg = f"HTTP {e.code}: {err_body}"
            except Exception as e:
                failed += 1
                error_msg = str(e)

            clean_orig = addr.replace("\r", " ").replace("\n", " ")
            clean_trans = transliterated.replace("\r", " ").replace("\n", " ")

            if args.format == "json":
                val = clean_trans if error_msg is None else f"ERROR: {error_msg}"
                json_addresses.append(val)
            elif args.format == "jsonl":
                record = {"original": clean_orig, "transliterated": clean_trans}
                if error_msg is not None:
                    record["error"] = error_msg
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            else:  # tsv
                val = clean_trans if error_msg is None else f"ERROR: {error_msg}"
                out_f.write(f"{clean_orig}\t{val}\n")

            if idx % 100 == 0 or idx == total:
                if out_f is not None:
                    out_f.flush()
                elapsed = time.time() - t_start
                print(
                    f"  [{idx}/{total}] ok={succeeded} err={failed} elapsed={elapsed:.1f}s"
                )
    finally:
        if out_f is not None:
            out_f.close()

    if args.format == "json":
        with open(output_path, "w", encoding="utf-8") as jf:
            json.dump({"addresses": json_addresses}, jf, ensure_ascii=False, indent=2)
            jf.write("\n")

    total_wall_s = round(time.time() - t_start, 2)
    avg_api_ms = round(api_time_ms_sum / succeeded, 2) if succeeded else 0.0

    print("\nDone.")
    print(f"  Succeeded : {succeeded}/{total}")
    print(f"  Failed    : {failed}/{total}")
    print(f"  Wall time : {total_wall_s}s (avg API: {avg_api_ms} ms/address)")
    print(f"  Saved to  : {output_path}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
