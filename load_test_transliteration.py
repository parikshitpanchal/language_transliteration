#!/usr/bin/env python3
"""A4Bharat API load test: 150 requests at 50 requests/minute."""

import argparse
import csv
import json
import shutil
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path

DOCKER_BIN = shutil.which("docker") or "docker"


def post(url, payload, timeout):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
            return r.status, (time.perf_counter() - t0) * 1000, data, ""
    except Exception as e:
        return 0, (time.perf_counter() - t0) * 1000, {}, str(e)


def docker_stats(container):
    """Return CPU %, RAM used MiB, RAM limit MiB, RAM %."""
    try:
        cmd = [
            DOCKER_BIN, "stats", container, "--no-stream",
            "--format", "{{.CPUPerc}}|{{.MemUsage}}|{{.MemPerc}}"
        ]
        s = subprocess.check_output(cmd, text=True, timeout=10).strip()
        cpu, mem, mempct = s.split("|")
        used, limit = mem.split("/")

        def size_mib(x):
            x = x.strip()
            units = {"GiB": 1024.0, "MiB": 1.0, "KiB": 1/1024.0, "GB": 1000.0, "MB": 1.0, "KB": 1/1000.0, "B": 1/1048576.0}
            for unit, factor in units.items():
                if x.endswith(unit):
                    return float(x[:-len(unit)].strip()) * factor
            return 0.0

        return {
            "cpu": float(cpu.strip().replace("%", "")),
            "ram": size_mib(used),
            "limit": size_mib(limit),
            "ram_pct": float(mempct.strip().replace("%", ""))
        }
    except Exception:
        return None


def docker_config(container):
    """Return configured Docker RAM limit and reservation."""
    try:
        cmd = [
            DOCKER_BIN, "inspect", container,
            "--format", "{{.HostConfig.Memory}}|{{.HostConfig.MemoryReservation}}"
        ]
        a, b = subprocess.check_output(cmd, text=True, timeout=10).strip().split("|")
        return {
            "limit": int(a) / 1048576 if int(a) else 0,
            "reservation": int(b) / 1048576 if int(b) else 0
        }
    except Exception:
        return {"limit": 0, "reservation": 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000/transliterate")
    p.add_argument("--file", default="ahmedabad_150_addresses.json")
    p.add_argument("--container", default="translit-api")
    p.add_argument("--rpm", type=float, default=50)
    p.add_argument("--limit", type=int, default=150)
    p.add_argument("--timeout", type=float, default=30)
    args = p.parse_args()

    data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    addresses = data["addresses"][:args.limit]
    interval = 60.0 / args.rpm

    config = docker_config(args.container)
    print("=" * 70)
    print("A4Bharat Transliteration API Load Test")
    print("=" * 70)
    print(f"Requests       : {len(addresses)}")
    print(f"Rate           : {args.rpm:g} requests/minute")
    print(f"Interval       : {interval:.2f} seconds")
    print(f"Container      : {args.container}")
    print(f"RAM limit      : {config['limit']:.2f} MiB" if config["limit"] else "RAM limit      : not configured")
    print(f"RAM reservation: {config['reservation']:.2f} MiB" if config["reservation"] else "RAM reservation: not configured")
    print("=" * 70)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = Path(f"load_test_{stamp}.csv")

    rows = []
    cpu = []
    ram = []
    latency = []
    start = time.perf_counter()

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "timestamp", "request", "address_id", "language", "status",
            "success", "latency_ms", "cpu_percent", "ram_mib",
            "ram_limit_mib", "ram_percent", "original_address", "transliterated_address", "error"
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for n, item in enumerate(addresses, 1):
            target = start + (n - 1) * interval
            wait = target - time.perf_counter()
            if wait > 0:
                time.sleep(wait)

            status, ms, response, error = post(
                args.url,
                {"address": item["address"], "language": item["language"]},
                args.timeout
            )
            stats = docker_stats(args.container)

            ok = status == 200 and response.get("success") is True
            latency.append(ms)

            if stats:
                cpu.append(stats["cpu"])
                ram.append(stats["ram"])

            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "request": n,
                "address_id": item["id"],
                "language": item["language"],
                "status": status,
                "success": ok,
                "latency_ms": round(ms, 2),
                "cpu_percent": round(stats["cpu"], 2) if stats else "",
                "ram_mib": round(stats["ram"], 2) if stats else "",
                "ram_limit_mib": round(stats["limit"], 2) if stats else "",
                "ram_percent": round(stats["ram_pct"], 2) if stats else "",
                "original_address": item["address"],
                "transliterated_address": response.get("transliterated", ""),
                "error": error
            }
            writer.writerow(row)
            f.flush()

            if stats:
                print(
                    f"[{n:03d}/{len(addresses)}] "
                    f"{item['language']} | {ms:8.2f} ms | "
                    f"CPU {stats['cpu']:6.2f}% | RAM {stats['ram']:8.2f} MiB"
                )
            else:
                print(f"[{n:03d}/{len(addresses)}] {item['language']} | {ms:8.2f} ms")

            rows.append(row)

    successful = sum(r["success"] for r in rows)
    total = len(rows)
    elapsed = time.perf_counter() - start

    print("\n" + "=" * 70)
    print("FINAL RESOURCE REPORT")
    print("=" * 70)
    print(f"Successful requests : {successful}/{total}")
    print(f"Failed requests     : {total - successful}")
    print(f"Average latency     : {sum(latency)/len(latency):.2f} ms")
    print(f"Maximum latency     : {max(latency):.2f} ms")

    if cpu:
        print(f"Average CPU         : {sum(cpu)/len(cpu):.2f}%")
        print(f"Maximum CPU         : {max(cpu):.2f}%")

    if ram:
        print(f"Average RAM         : {sum(ram)/len(ram):.2f} MiB")
        print(f"Maximum RAM         : {max(ram):.2f} MiB")

    if config["limit"]:
        print(f"Docker RAM limit    : {config['limit']:.2f} MiB")
    if config["reservation"]:
        print(f"Docker RAM reserved : {config['reservation']:.2f} MiB")

    print(f"Test duration       : {elapsed:.2f} seconds")
    print(f"Detailed CSV        : {csv_path.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
