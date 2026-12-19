"""Huffman & arithmetic coding: compression = prediction.

Builds the optimal code tree, then compresses the same message with an
arithmetic coder, which turns the whole message into a single number.
"""
import heapq
from fractions import Fraction
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SYMBOLS = 3         # 2 to 6
SKEW = 0.3          # each symbol is this much as likely as the one before
BLOCK = 1           # Huffman codes blocks of this many symbols (tree plot)
MODEL = "true"      # arithmetic coder's model: true, adaptive, uniform
LENGTH = 1000       # message length
SHOWN = 6           # symbols shown in the interval plot
SEED = 11

NAMES = "ABCDEF"[:SYMBOLS]
p = SKEW ** np.arange(SYMBOLS)
p /= p.sum()


def huffman(prob):
    """Merge the two least likely nodes until one is left. Returns {symbol: code}."""
    heap = [(q, i, [s]) for i, (s, q) in enumerate(prob.items())]
    heapq.heapify(heap)
    codes = {s: "" for s in prob}
    while len(heap) > 1:
        small, large = heapq.heappop(heap), heapq.heappop(heap)
        for node, bit in [(large, "0"), (small, "1")]:
            for s in node[2]:
                codes[s] = bit + codes[s]       # everything below the new node gets one more bit in front
        heapq.heappush(heap, (small[0] + large[0], small[1], large[2] + small[2]))
    return codes


def block_code(n):
    prob = {"".join(b): np.prod([p[NAMES.index(s)] for s in b]) for b in product(NAMES, repeat=n)}
    codes = huffman(prob)
    return prob, codes, sum(prob[b] * len(codes[b]) for b in prob) / n


def model_weights(counts):
    """Whole-number weights of the next symbol, given how often each was seen so far."""
    if MODEL == "true":
        return [max(1, round(q * 65536)) for q in p]
    return [c + 1 for c in counts] if MODEL == "adaptive" else [1] * SYMBOLS


def arithmetic_encode(message):
    """Zoom into the slice of each symbol, with exact big integers: interval = [low, low + width) / scale."""
    low, width, scale, counts = 0, 1, 1, [0] * SYMBOLS
    for s in message:
        w = model_weights(counts)
        low, width, scale = low * sum(w) + width * sum(w[:s]), width * w[s], scale * sum(w)
        counts[s] += 1
    bits = 0
    while True:                                  # the shortest binary number whose whole cell fits inside
        bits = max(bits + 1, scale.bit_length() - width.bit_length())
        number = -(-(low << bits) // scale)      # round up to the next multiple of 2^-bits
        if (number + 1) * scale <= (low + width) << bits:
            return number, bits


def arithmetic_decode(number, bits, length):
    """Run the same model and look up which slice the number falls in."""
    value, size, counts, out = number, 1 << bits, [0] * SYMBOLS, []
    for _ in range(length):
        w = model_weights(counts)
        position = value * sum(w) // size
        s = next(i for i in range(SYMBOLS) if position < sum(w[:i + 1]))
        value, size = value * sum(w) - size * sum(w[:s]), size * w[s]
        counts[s] += 1
        out.append(s)
    return out


# --- compute ------------------------------------------------------------
counts = np.round(p * LENGTH).astype(int)
counts[0] += LENGTH - counts.sum()
message = np.random.default_rng(SEED).permutation(np.repeat(np.arange(SYMBOLS), counts)).tolist()
H = -(p * np.log2(p)).sum()
longest = int(np.log(1300) / np.log(SYMBOLS) + 1e-9)
lengths = range(1, min(6, longest) + 1)
averages = [block_code(n)[2] for n in lengths]
number, bits = arithmetic_encode(message)
decoded = arithmetic_decode(number, bits, LENGTH)
single = block_code(1)[1]
huffman_bits = sum(len(single[NAMES[s]]) for s in message)

# --- draw ---------------------------------------------------------------
fig, (tree, zoom, rate) = plt.subplots(3, 1, figsize=(8, 10), height_ratios=[1, 1.2, 1], layout="constrained")
prob, codes, average = block_code(BLOCK)
leaves = sorted(codes, key=codes.get)
x = {codes[b]: float(i) for i, b in enumerate(leaves)}
for node in sorted({c[:k] for c in codes.values() for k in range(len(c))}, key=len, reverse=True):
    x[node] = (x[node + "0"] + x[node + "1"]) / 2
for node in x:
    if node:
        weight = sum(q for b, q in prob.items() if codes[b].startswith(node))
        tree.plot([x[node], x[node[:-1]]], [-len(node), -len(node) + 1], "0.6", lw=1 + 5 * weight)
if len(leaves) <= 32:
    for b in leaves:
        tree.text(x[codes[b]], -len(codes[b]) - 0.1, f"{b}\n{codes[b]}", ha="center", va="top", fontsize=8)
tree.set(title=f"Huffman tree: {average:.3f} bits per symbol (entropy {H:.3f})",
         ylim=(-max(map(len, codes.values())) - 0.9, 0.2))
tree.axis("off")

low, high, seen = Fraction(0), Fraction(1), [0] * SYMBOLS
for row, s in enumerate(message[:SHOWN] + [None]):
    w = model_weights(seen)
    for i in range(SYMBOLS):
        left, size = sum(w[:i]) / sum(w), w[i] / sum(w)
        zoom.barh(row, size, left=left, color=f"C{i}", alpha=1 if i == s else 0.3, edgecolor="white",
                  height=0.6)
        if size > 0.04:
            zoom.text(left + size / 2, row, NAMES[i], ha="center", va="center")
    if s is not None:
        zoom.plot([sum(w[:s]) / sum(w), 0], [row + 0.3, row + 0.7], "0.6", lw=1)
        zoom.plot([sum(w[:s + 1]) / sum(w), 1], [row + 0.3, row + 0.7], "0.6", lw=1)
        width = high - low
        low, high = low + width * Fraction(sum(w[:s]), sum(w)), low + width * Fraction(sum(w[:s + 1]), sum(w))
        seen[s] += 1
shown = "".join(NAMES[s] for s in message[:SHOWN])
zoom.set(title=f"arithmetic coding of {shown}: [{float(low):.5f}, {float(high):.5f})",
         xlabel="position inside the current interval", ylabel="symbols coded")
zoom.invert_yaxis()
zoom.grid(False)

rate.plot(lengths, averages, "C1o-", label="Huffman on blocks")
rate.axhline(bits / LENGTH, color="C2", lw=2, label=f"arithmetic coder, measured ({MODEL} model)")
rate.axhline(H, color="k", ls="--", label="entropy limit")
rate.set(xlabel="block length", ylabel="bits per symbol", xticks=list(lengths))
rate.legend()

print("probabilities        " + " ".join(f"{q:.3f}" for q in p))
print(f"entropy              {H:.3f} bits per symbol")
print("Huffman, blocks 1..  " + " ".join(f"{a:.3f}" for a in averages))
print(f"{LENGTH} symbols: Huffman {huffman_bits} bits, arithmetic {bits} bits, ideal {H * LENGTH:.1f}")
print(f"decoded correctly    {decoded == message}")
plt.show()
