"""Measure actual resource usage of the AddressTransliterator."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import os
import time
import psutil

process = psutil.Process(os.getpid())

# --- Baseline ---
ram_before = process.memory_info().rss / (1024 * 1024)  # MB
print(f"RAM before loading: {ram_before:.1f} MB")

# --- Check PyTorch device ---
import torch
print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("GPU: NOT USED - running on CPU only")

# --- Load the transliterator ---
print("\n--- Loading AI4Bharat model ---")
t1 = time.time()

from transliterator import AddressTransliterator
t = AddressTransliterator(use_neural=True)

load_time = time.time() - t1
ram_after_load = process.memory_info().rss / (1024 * 1024)
print(f"\nModel load time: {load_time:.1f} seconds")
print(f"RAM after loading: {ram_after_load:.1f} MB")
print(f"RAM used by model: {ram_after_load - ram_before:.1f} MB")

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
cpu_before = process.cpu_times()
t2 = time.time()

iterations = 10
for _ in range(iterations):
    for addr in test_addresses:
        t.transliterate(addr)

elapsed = time.time() - t2
cpu_after = process.cpu_times()
total_calls = iterations * len(test_addresses)

ram_during = process.memory_info().rss / (1024 * 1024)

print(f"\n--- Transliteration Performance ---")
print(f"Total calls: {total_calls}")
print(f"Total time: {elapsed:.3f} seconds")
print(f"Avg per address: {(elapsed / total_calls) * 1000:.1f} ms")
print(f"Throughput: {total_calls / elapsed:.0f} addresses/second")
print(f"RAM during usage: {ram_during:.1f} MB")
print(f"CPU time (user): {cpu_after.user - cpu_before.user:.2f}s")

# --- Simulate API load (cached vs uncached) ---
print(f"\n--- Cached vs Uncached ---")
# All words are now cached from the warm-up
t3 = time.time()
for _ in range(100):
    t.transliterate("B-401,naman park,behind vastral party plot,odhav road,vastral")
cached_time = time.time() - t3
print(f"100x same address (cached): {cached_time*1000:.1f} ms total, {cached_time*10:.2f} ms/call")

# New words that need neural model
t.cache.clear()
t4 = time.time()
t.transliterate("prakash kumar patel, gandhinagar, sabarmati, chandkheda")
uncached_time = time.time() - t4
print(f"1x new address (uncached):  {uncached_time*1000:.1f} ms")

print(f"\n--- Summary for Production ---")
print(f"{'='*50}")
print(f"  GPU:            {'Yes' if torch.cuda.is_available() else 'No (CPU only)'}")
print(f"  RAM (idle):     {ram_after_load:.0f} MB")
print(f"  RAM (active):   {ram_during:.0f} MB")
print(f"  Startup time:   {load_time:.0f} seconds")
print(f"  Per address:    {(elapsed / total_calls) * 1000:.1f} ms (cached)")
print(f"  Throughput:     ~{total_calls / elapsed:.0f} addresses/sec")
print(f"{'='*50}")
