"""Offline demo: the reel's story, start to finish. Run: python demo.py

One model, Qwen3 8B, on one 8 GB card. Everything here is arithmetic; no model is downloaded or run.
"""
from pathlib import Path

from fitcheck import (GB, GIB, check_fit, fixes, gb, kv_cache_bytes, load_shape, ollama_default, quick_guess)
from fitcheck.ollama_ps import parse_ps

HERE = Path(__file__).parent
FILE = 5_225_374_496          # bytes, from Ollama's listing for qwen3:8b
CARD = 8 * GB                 # the reel's simple, slightly strict reading of "8 GB"
shape = load_shape(HERE / "examples/qwen3-8b.json")


def line(context, **kw):
    f = check_fit(FILE, shape, context, CARD, **kw)
    return f"{gb(f.weights)} + {gb(f.cache)} = {gb(f.total)} against {gb(f.budget)}: {'fits on paper' if f.fits else 'does not fit'}"


print("=== The problem: a 5.2 GB download that needs about 10 GB")
print(f"32K context: {line(32_768)}")

print("\n=== Step 1: read the real file size")
print(f"quick guess: 8 billion x 4 bits / 8 = {gb(quick_guess(8e9, 4))}")
print(f"listed size: {gb(FILE)}")

print("\n=== Step 2: pick the context")
print(f"Ollama's default on an 8 GB card: {ollama_default(8 * GIB):,} tokens")
print(f"32,768 tokens is {32_768 // 4_096} times more")

print("\n=== Step 3: work out the KV cache")
print(f"{shape.layers} layers x 2 x {shape.kv_heads} heads x {shape.head_dim} = {shape.numbers_per_token:,} numbers per token")
for tokens in (4_096, 32_768):
    print(f"x 2 bytes x {tokens:>6,} tokens = {gb(kv_cache_bytes(shape, tokens))}")

print("\n=== Step 4: add up and leave room")
print(f"4K context:  {line(4_096)}")

print("\n=== Step 5: after the download, load it and check")
print("command: ollama ps   (the goal is 100% GPU)")

print("\n=== The silent killer: raise the context, never check again")
print(f"4K context:  {line(4_096)}")
print(f"32K context: {line(32_768)}")
print("example ollama ps when part of it spills:")
for model in parse_ps((HERE / "examples/ollama_ps_split.txt").read_text()):
    print(f"  {model}")

print("\n=== The fix, in order")
for n, fix in enumerate(fixes(FILE, shape, 32_768, CARD), 1):
    print(f"{n}. {fix}")
print(f"q8_0 at 32K: {line(32_768, cache_type='q8_0')}")

print("\n=== Recap")
print("file size -> context -> cache -> add and compare -> check")
print("change the context? Do the sum again.")
