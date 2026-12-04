"""Measure actual resource usage of AddressTransliterator with ONNX backend."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import os
import time
import psutil

process = psutil.Process(os.getpid())

# --- Baseline ---
ram_before = process.memory_info().rss / (1024 * 1024)  # MB
print(f"RAM before loading: {ram_before:.1f} MB")

# --- Load the transliterator with ONNX ---
print("\n--- Loading AddressTransliterator (ONNX Engine) ---")
t1 = time.time()

from transliterator import AddressTransliterator
t = AddressTransliterator(use_neural=True, backend="onnx")

load_time = time.time() - t1
ram_after_load = process.memory_info().rss / (1024 * 1024)
print(f"\nModel load time: {load_time:.2f} seconds")
print(f"Total process RAM: {ram_after_load:.1f} MB")
print(f"RAM consumed by ONNX model + dictionary: {ram_after_load - ram_before:.1f} MB")

# --- Measure transliteration speed ---
test_addresses = [
    "B-401,naman park,behind vastral party plot,odhav road,vastral",
    "rajat banglow ni same",
    "adarsh lifestyle",
    "101, KD hospital opposite main road",
    "shivam society, ni pachal, sector 7",
    "A-12, sarthak residency, near city hospital, navrangpura",
    "302, swastik apartment, beside anand park, maninagar",
    "sg highway par iskcon mandir thi thodu aagal",
]

# Warm-up run
for addr in test_addresses:
    t.transliterate(addr)

# Timed run
t2 = time.time()

iterations = 20
total_calls = iterations * len(test_addresses)
for _ in range(iterations):
    for addr in test_addresses:
        t.transliterate(addr)

elapsed = time.time() - t2
ram_during = process.memory_info().rss / (1024 * 1024)

print("\n--- Performance Results ---")
print(f"Processed {total_calls} addresses in {elapsed:.2f} seconds")
print(f"Average time per address: {(elapsed / total_calls) * 1000:.2f} ms")
print(f"Throughput: {total_calls / elapsed:.1f} addresses / sec")
print(f"Peak RAM during transliteration: {ram_during:.1f} MB")

print("\n--- Sample Outputs ---")
for addr in test_addresses[:4]:
    print(f"  EN: {addr}")
    print(f"  GU: {t.transliterate(addr)}")
    print()
