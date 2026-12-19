"""Quantization: storing weights with a few bits.

Snaps a weight matrix with outliers to small grids (INT, NF4, FP4) using one scale per
matrix, per row or per group, and measures how much the output of the layer changes.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
BITS = 4                   # 2 to 8 (NF and FP use at most 4)
FORMAT = "INT"             # INT (uniform), NF (normal quantiles), FP (exponent grid)
GRANULARITY = "tensor"     # tensor, row, group: how many weights share one scale
GROUP = 64                 # group size
OUTLIER = 20               # size of an outlier, in multiples of a typical weight
OUTLIERS_PER_10K = 6
SEED = 2
ROWS, COLS, SIGMA = 32, 256, 0.02


def make_grid(fmt, bits):
    """All values that can be stored, scaled to [-1, 1]."""
    if fmt == "INT":                                     # evenly spaced integers
        q_max = 2 ** (bits - 1) - 1
        levels = np.arange(-q_max, q_max + 1.0)
    elif fmt == "NF":                                    # QLoRA: equally likely slices of a normal curve
        half = 2 ** (bits - 1)
        positive = norm.ppf(np.linspace(0.9677, 0.5, half + 1)[:-1])
        negative = -norm.ppf(np.linspace(0.9677, 0.5, half)[:-1])
        levels = np.r_[negative, 0, positive]
    else:                                                # tiny floats: powers of two times a mantissa
        exponent_bits = 1 if bits <= 3 else 2
        steps = 2 ** (bits - 1 - exponent_bits)
        mantissa = np.arange(steps) / steps
        positive = np.r_[mantissa, [2.0**e * (1 + m) for e in range(2**exponent_bits - 1) for m in mantissa]]
        levels = np.r_[-positive, positive]
    return np.unique(levels) / abs(levels).max()


def scales(W, granularity):
    """The largest absolute weight of everyone who shares a scale (absmax)."""
    if granularity == "tensor":
        return np.full_like(W, abs(W).max())
    size = GROUP if granularity == "group" else COLS
    s = np.empty_like(W)
    for start in range(0, COLS, size):
        block = slice(start, start + size)
        s[:, block] = abs(W[:, block]).max(1, keepdims=True)
    return s


def quantize(W, fmt, bits, granularity):
    grid, s = make_grid(fmt, bits), scales(W, granularity)
    code = abs((W / s)[..., None] - grid).argmin(-1)     # the small integer that is stored
    return grid[code] * s                                # what the layer computes with


def output_error(W, W_quantized, x):
    return np.linalg.norm((W - W_quantized) @ x) / np.linalg.norm(W @ x)


# --- compute ------------------------------------------------------------
def make_weights(rng):
    W = rng.normal(0, SIGMA, (ROWS, COLS))
    n = round(OUTLIERS_PER_10K * W.size / 1e4)
    size = OUTLIER * SIGMA * rng.uniform(0.7, 1.3, n) * rng.choice([-1, 1], n)
    W[rng.integers(ROWS, size=n), rng.integers(COLS, size=n)] = size
    return W, rng.normal(size=COLS)


W, x = make_weights(np.random.default_rng(SEED))
effective_bits = {"INT": BITS, "NF": min(BITS, 4), "FP": min(BITS, 4)}
bits = effective_bits[FORMAT]
Q = quantize(W, FORMAT, bits, GRANULARITY)
options = ["tensor", "row", "group"]
errors = {f: [output_error(W, quantize(W, f, b, g), x) for g in options] for f, b in effective_bits.items()}
more = [make_weights(np.random.default_rng(1000 + i)) for i in range(100)]   # how typical is this matrix?
usual = np.percentile([output_error(M, quantize(M, FORMAT, bits, GRANULARITY), v) for M, v in more], [25, 75])

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), height_ratios=[1.3, 1], layout="constrained")
zoom = 0.08
counts, edges, _ = top.hist(W[abs(W) < zoom], bins=np.linspace(-zoom, zoom, 81), color="C0", alpha=0.5,
                            label="original weights")
after, fine = np.histogram(Q[abs(Q) < zoom], bins=np.linspace(-zoom, zoom, 161))
top.bar(fine[:-1], after / after.max() * counts.max(), np.diff(fine), align="edge", color="C1",
        label="after quantization (height rescaled)")
levels = make_grid(FORMAT, bits) * scales(W, GRANULARITY)[0, 0]
for k, level in enumerate(levels[abs(levels) < zoom]):
    top.axvline(level, color="k", lw=1, alpha=0.5, label="grid levels of the first group" if k == 0 else None)
top.set(title=f"{FORMAT}, {bits} bits, one scale per {GRANULARITY} (outliers lie outside the picture)",
        xlabel="weight", ylabel="count", xlim=(-zoom, zoom), ylim=(0, counts.max() * 1.35))
top.legend(loc="upper right")

for j, (fmt, color) in enumerate(zip(errors, ["C1", "C6", "C2"])):
    bars = bottom.bar(np.arange(3) + 0.27 * (j - 1), errors[fmt], 0.25, color=color,
                      label=f"{fmt}, {effective_bits[fmt]} bits",
                      edgecolor=["k" if (fmt, g) == (FORMAT, GRANULARITY) else "none" for g in options], lw=2)
    bottom.bar_label(bars, [f"{e:.1%}" for e in errors[fmt]], fontsize=8)
bottom.set(title="relative error of the output y = Wx (framed: your choice)", ylabel="error (log scale)",
           yscale="log")
bottom.set_xticks(range(3), ["one scale per tensor", "per row", f"per group of {GROUP}"])
bottom.margins(y=0.15)
bottom.legend()

scale_bits = {"tensor": 0, "row": 16 / COLS, "group": 16 / GROUP}[GRANULARITY]     # one 16-bit scale each
calm = abs(W).max(1).argmin()                                                      # a row without outliers
print(f"bits per weight with scales   {bits + scale_bits:.3f}")
print(f"70B model                     {70 * (bits + scale_bits) / 8:.1f} GB (FP16: 140 GB)")
print(f"grid levels                   {len(make_grid(FORMAT, bits))}")
print(f"values in a row w/o outliers  {len(np.unique(Q[calm]))} different ones")
print(f"output error                  {output_error(W, Q, x):.1%}")
print(f"100 other random matrices     usually {usual[0]:.1%} to {usual[1]:.1%} (middle half)")
plt.show()
