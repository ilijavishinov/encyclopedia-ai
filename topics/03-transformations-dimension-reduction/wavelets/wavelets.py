"""Haar wavelets: compressing and denoising a signal.

Splits a signal into averages and differences at 8 scales, keeps only the
large coefficients, and compares the result with Fourier on the same budget.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# --- knobs (same as on the page) ---------------------------------------
SIGNAL = "blocks"   # blocks, bumps, chirp, sines
KEEP = 20           # number of coefficients kept, out of 256
NOISE = 0.0         # standard deviation of the added noise, 0 to 0.6
DENOISE = False     # True: ignore KEEP and keep all coefficients above sigma * sqrt(2 log n)
SEED = 0

N = 256             # a power of 2
t = np.arange(N) / N
SIGNALS = {
    "blocks": (1.2 * (t > 0.1) - 2 * (t > 0.25) + 1.5 * (t > 0.4) + 0.6 * (t > 0.55) - 1.8 * (t > 0.7)
               + 0.9 * (t > 0.85)),
    "bumps": 1.5 * np.exp(-((t - 0.2) / 0.02)**2) + np.exp(-abs(t - 0.5) / 0.03) + 0.8 * (t > 0.7) - 0.4,
    "chirp": np.sin(2 * np.pi * (3 * t + 22 * t**2)) * (0.4 + t),
    "sines": np.sin(2 * np.pi * 3 * t) + 0.5 * np.sin(2 * np.pi * 11 * t + 1),
}


def haar(x):
    """Returns [overall average, coarsest difference, ..., 128 finest differences]: 256 numbers again."""
    average, details = x, []
    while len(average) > 1:
        left, right = average[::2], average[1::2]
        details.insert(0, (left - right) / np.sqrt(2))
        average = (left + right) / np.sqrt(2)       # only the averages go on to the next, coarser level
    return np.concatenate([average, *details])


def inverse_haar(coefficients):
    average, start = coefficients[:1], 1
    while start < N:
        detail = coefficients[start:2 * start]
        pairs = np.column_stack([average + detail, average - detail]) / np.sqrt(2)
        average, start = pairs.ravel(), 2 * start
    return average


def largest(coefficients, k):
    """Mask of the k largest coefficients."""
    mask = np.zeros(N, bool)
    mask[np.argsort(-abs(coefficients), kind="stable")[:k]] = True
    return mask


def keep_wavelets(c, k):
    """The k - 1 largest differences plus the overall average, which is always kept."""
    size = abs(c)
    size[0] = np.inf
    return largest(size, k)


# --- compute ------------------------------------------------------------
clean = SIGNALS[SIGNAL]
x = clean + NOISE * np.random.default_rng(SEED).normal(size=N)
c, f = haar(x), np.fft.fft(x)
threshold = NOISE * np.sqrt(2 * np.log(N))
if DENOISE:
    kept = abs(c) > max(threshold, 1e-9)
    kept[0] = True
else:
    kept = keep_wavelets(c, KEEP)
count = kept.sum()
from_haar = inverse_haar(c * kept)
from_fourier = np.fft.ifft(f * largest(f, count)).real


def error(y):
    return np.mean((y - clean)**2)


budgets = np.arange(1, 129)
haar_errors = [error(inverse_haar(c * keep_wavelets(c, k))) for k in budgets]
fourier_errors = [error(np.fft.ifft(f * largest(f, k)).real) for k in budgets]

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(9, 9), height_ratios=[1.5, 1, 1],
                                          layout="constrained")
top.plot(x, color="0.7", lw=3 if NOISE == 0 else 1.2, label="noisy signal" if NOISE else "signal")
top.plot(from_fourier, color="C1", lw=1.5, label=f"Fourier, {count} coefficients")
top.plot(from_haar, color="C0", lw=2, label=f"Haar, {count} coefficients")
top.set(title=f"signal: {SIGNAL}", xlim=(0, N), xlabel="sample")
top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3)

levels = int(np.log2(N))
picture = np.array([np.repeat(abs(c[2**j:2**(j + 1)]), N // 2**j) for j in range(levels)])
middle.imshow(np.sqrt(picture), aspect="auto", extent=(0, N, levels, 0), interpolation="nearest")
for index in np.nonzero(kept)[0][1:]:                # coefficient number 2^j + k sits at scale j, position k
    j = int(np.log2(index))
    width = N / 2**j
    middle.add_patch(Rectangle(((index - 2**j) * width, j), width, 1, fill=False, edgecolor="C7", lw=1.3))
middle.set(title="size of the Haar coefficients (dark = large, red frame = kept)", xlabel="position",
           ylabel="scale j", yticks=np.arange(levels) + 0.5, yticklabels=range(levels))
middle.grid(False)

floor = 1e-5                                         # exact reconstructions would be at minus infinity
bottom.semilogy(budgets, np.maximum(fourier_errors, floor), color="C1", label="Fourier")
bottom.semilogy(budgets, np.maximum(haar_errors, floor), color="C0", label="Haar")
bottom.axvline(count, color="0.5", ls="--", lw=1, label=f"shown above: {count}")
bottom.set(title="mean squared error against the clean signal (cut off at 0.00001)",
           xlabel="coefficients kept", xlim=(0, 128))
bottom.legend()

print(f"signal                    {SIGNAL}, noise {NOISE}")
if DENOISE:
    print(f"threshold                 {threshold:.3f}")
print(f"coefficients kept         {count} of {N}")
print(f"error vs clean signal     Haar {error(from_haar):.4f}, Fourier {error(from_fourier):.4f}, "
      f"nothing removed {error(x):.4f}")
print(f"non-zero coefficients     Haar {(abs(haar(clean)) > 1e-9).sum()}, "
      f"Fourier {(abs(np.fft.fft(clean)) > 1e-9).sum()}   (of the clean signal)")
print(f"energy                    signal {np.sum(x**2):.3f}, Haar coefficients {np.sum(c**2):.3f}")
plt.show()
