"""Roofline model & arithmetic intensity.

Places the main operations of an LLM under the roof of a chip and asks which
upgrade, more computing power or more memory bandwidth, speeds up decoding.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CHIP = "H100"             # any key of CHIPS
BYTES_PER_WEIGHT = 2      # 2 (16 bits), 1 (8 bits) or 0.5 (4 bits)
BATCH = 8                 # users decoded together
CONTEXT = 1000            # tokens in every user's KV cache
PROMPT = 1000             # prompt tokens processed at once

CHIPS = {                 # peak calculations per second (dense, 16-bit), memory bandwidth in bytes per second
    "H100": (989e12, 3.35e12),
    "H200": (989e12, 4.8e12),
    "B200": (2250e12, 8e12),
    "desktop CPU": (1.5e12, 0.09e12),     # typical values
}

# an 8-billion-parameter model: 32 layers, width 4096, four query heads share one cached head
N_WEIGHTS = 8e9
CACHE_BYTES = 131072                      # KV cache per token
ATTENTION_FLOP = 4 * 32 * 4096            # calculations per cached token


def roof(intensity, peak, bandwidth):
    """The best possible speed for an operation with this many calculations per byte."""
    return np.minimum(peak, intensity * bandwidth)


def decode_step(batch):
    """Calculations and bytes of one decode step for the whole batch."""
    calculations = batch * (2 * N_WEIGHTS + ATTENTION_FLOP * CONTEXT)
    bytes_read = N_WEIGHTS * BYTES_PER_WEIGHT + batch * CONTEXT * CACHE_BYTES
    return calculations, bytes_read


def tokens_per_second(batch, peak, bandwidth):
    calculations, bytes_read = decode_step(batch)
    return batch / np.maximum(calculations / peak, bytes_read / bandwidth)


# --- compute ------------------------------------------------------------
peak, bandwidth = CHIPS[CHIP]
corner = peak / bandwidth
operations = {
    "reading the KV cache": ATTENTION_FLOP / CACHE_BYTES,
    "decode, 1 user": 2 / BYTES_PER_WEIGHT,
    f"decode, batch of {BATCH}": 2 * BATCH / BYTES_PER_WEIGHT,
    f"prompt, {PROMPT:,} tokens at once": 2 * PROMPT / BYTES_PER_WEIGHT,
}
calculations, bytes_read = decode_step(BATCH)
step_intensity = calculations / bytes_read
best_intensity = (2 * N_WEIGHTS + ATTENTION_FLOP * CONTEXT) / (CONTEXT * CACHE_BYTES)     # batch -> infinity
batches = np.geomspace(1, 512, 200)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
intensity = np.geomspace(0.1, 3e4, 400)
left.loglog(intensity, roof(intensity, peak, bandwidth) / 1e12, "k", lw=2)
left.axvline(corner, color="0.6", ls="--", label=f"corner: {corner:.0f} FLOP/byte")
for (name, I), color in zip(operations.items(), ["C4", "C2", "C1", "C6"]):
    left.plot(I, roof(I, peak, bandwidth) / 1e12, "o", ms=9, color=color, label=name)
left.set(title=f"roofline of the {CHIP}", xlabel="calculations per byte fetched (FLOP/byte)",
         ylabel="speed (TFLOP/s)")
left.legend(loc="upper left")

for name, p, b, style in [("2× memory bandwidth", peak, 2 * bandwidth, "C0-"),
                          ("this chip", peak, bandwidth, "k-"),
                          ("2× computing power", 2 * peak, bandwidth, "C1--")]:
    right.loglog(batches, tokens_per_second(batches, p, b), style, lw=2, label=name)
right.axvline(BATCH, color="0.8", lw=6, zorder=0)
right.set(title=f"decoding with {CONTEXT:,} tokens of context", xlabel="users decoded together (batch)",
          ylabel="tokens per second, all users")
right.legend()

print(f"corner of the roof        {corner:.0f} FLOP/byte")
for name, I in operations.items():
    print(f"{name:<32} {I:7.1f} FLOP/byte, at most {roof(I, peak, bandwidth) / peak:6.1%} of the peak")
print(f"whole decode step         {step_intensity:.1f} FLOP/byte, "
      f"{tokens_per_second(BATCH, peak, bandwidth):,.0f} tokens/s")
print(f"highest for any batch     {best_intensity:,.0f} FLOP/byte")
plt.show()
