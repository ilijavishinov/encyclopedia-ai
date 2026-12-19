"""Minimum description length: model selection as compression.

Sends noisy data as "a polynomial with rounded coefficients, plus the errors",
counts every bit, and picks the polynomial with the shortest total message.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DEGREE = 10        # polynomial shown in the top plot, 0 to 12
BITS = 9           # bits per coefficient
N = 50             # number of data points
NOISE = 0.3        # standard deviation of the noise
TRUTH = "cubic"    # cubic, sine, noise
SEED = 3

MAX_DEGREE = 12
RESOLUTION = 0.01  # the data are recorded to two decimals
RANGE = 2          # coefficients are coded on [-RANGE, RANGE]
TRUTHS = {
    "cubic": lambda x: 0.05 - 1.6 * x + 0.9 * x**2 + 2.9 * x**3,
    "sine": lambda x: np.sin(4.5 * x + 0.6),
    "noise": lambda x: 0 * x,
}


def orthogonal_polynomials(x):
    """Columns 1, x, x^2, ... made orthogonal on the data: each coefficient can be rounded on its own."""
    q, r = np.linalg.qr(np.vander(x, MAX_DEGREE + 1, increasing=True))
    scale = np.sign(np.diag(r)) * np.sqrt(len(x))
    return q * scale, r / scale[:, None]


def message_length(degree, bits):
    """Bits of the two-part message: (model, data, rounded coefficients)."""
    step = 2 * RANGE / 2**bits
    rounded = np.clip(np.round(best_fit[:degree + 1] / step) * step, -RANGE, RANGE - step)
    errors = y - basis[:, :degree + 1] @ rounded
    log_s = np.clip(np.round(4 * np.log2(np.sqrt(np.mean(errors**2)))) / 4, -7, 0.75)
    s = 2**log_s  # noise level: one of 32 values = 5 bits
    model = np.log2(MAX_DEGREE + 1) + 5 + (degree + 1) * bits
    surprise = errors**2 / (2 * s**2 * np.log(2)) + np.log2(np.sqrt(2 * np.pi) * s / RESOLUTION)
    return model, surprise.sum(), rounded


# --- data ---------------------------------------------------------------
rng = np.random.default_rng(SEED)
x = -1 + 2 * (np.arange(N) + 0.5) / N
y = np.round((TRUTHS[TRUTH](x) + NOISE * rng.normal(size=N)) / RESOLUTION) * RESOLUTION
basis, to_basis = orthogonal_polynomials(x)
best_fit = basis.T @ y / N  # least squares, one coefficient at a time

# --- all messages -------------------------------------------------------
degrees, precisions = np.arange(MAX_DEGREE + 1), np.arange(1, 15)
total = np.array([[sum(message_length(d, b)[:2]) for b in precisions] for d in degrees])
best_degree, best_index = np.unravel_index(total.argmin(), total.shape)
best_bits = precisions[best_index]

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8, 10), height_ratios=[1.2, 1.1, 0.9],
                                          layout="constrained")
fine = np.linspace(-1, 1, 400)
fine_basis = np.linalg.solve(to_basis.T, np.vander(fine, MAX_DEGREE + 1, increasing=True).T).T
top.plot(x, y, "k.", ms=6)
top.plot(fine, TRUTHS[TRUTH](fine), "0.5", ls="--", label="truth")
for d, b, color in [(DEGREE, BITS, "C1"), (best_degree, best_bits, "C0")]:
    model, data, rounded = message_length(d, b)
    top.plot(fine, fine_basis[:, :d + 1] @ rounded, color, lw=2,
             label=f"degree {d}, {b} bits each: {model + data:.0f} bits in total")
top.set(xlabel="x", ylabel="y", ylim=(1.2 * y.min() - 0.2, 1.2 * y.max() + 0.2))
top.legend()

parts = np.array([message_length(d, best_bits)[:2] for d in degrees])
middle.bar(degrees, parts[:, 1], color="C1", label="bits for the data (errors)")
middle.bar(degrees, parts[:, 0], bottom=parts[:, 1], color="C0", label="bits for the model")
low, high = parts[:, 1].min(), parts.sum(1).max()
middle.set(title=f"message length at {best_bits} bits per coefficient", xlabel="degree", ylabel="bits",
           ylim=(low - 0.35 * (high - low), high + 0.3 * (high - low)), xticks=degrees)
middle.legend(ncols=2, loc="upper left")

bottom.plot(precisions, total[best_degree], "C6o-")
bottom.set(title=f"degree {best_degree}: too coarse on the left, wasted digits on the right",
           xlabel="bits per coefficient", ylabel="total bits", ylim=(total.min() - 5, total.min() + 110))

model, data, _ = message_length(DEGREE, BITS)
print(f"degree {DEGREE}, {BITS} bits each   model {model:.1f} + data {data:.1f} = {model + data:.1f} bits")
print(f"shortest message        degree {best_degree}, {best_bits} bits each: {total.min():.1f} bits")
print(f"raw data, no model      {N * np.log2(8 / RESOLUTION):.0f} bits")
print(f"half log2 n             {0.5 * np.log2(N):.2f} bits per coefficient")
plt.show()
