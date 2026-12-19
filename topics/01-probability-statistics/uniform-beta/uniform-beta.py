"""Uniform & beta: sorted uniform points follow beta distributions.

Throws n uniform points many times, keeps the k-th smallest and compares it with
Beta(k, n-k+1), then draws any Beta(α, β) with its mean, mode and central 95% interval.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import betaincinv, betaln, xlog1py, xlogy

# --- knobs (same as on the page) ---------------------------------------
N = 9           # uniform points per throw
K = 5           # look at the k-th smallest
THROWS = 5000
ALPHA = 2.0     # shape explorer
BETA = 5.0
SEED = 21


def beta_pdf(x, a, b):
    """x^(a-1) (1-x)^(b-1) / B(a, b), computed with logs."""
    return np.exp(xlogy(a - 1, x) + xlog1py(b - 1, -x) - betaln(a, b))


def beta_mean_sd(a, b):
    mean = a / (a + b)
    return mean, np.sqrt(mean * (1 - mean) / (a + b + 1))


def describe(a, b):
    if a == b == 1:
        return "flat (the uniform)"
    if a < 1 and b < 1:
        return "U-shaped"
    if a <= 1 <= b:
        return "J-shaped, mass at 0"
    if b <= 1 <= a:
        return "J-shaped, mass at 1"
    return "single hump"


# --- compute ------------------------------------------------------------
k = min(K, N)
points = np.sort(np.random.default_rng(SEED).random((THROWS, N)), axis=1)
kth = points[:, k - 1]
mean_k, sd_k = beta_mean_sd(k, N - k + 1)

mean, sd = beta_mean_sd(ALPHA, BETA)
low, high = betaincinv(ALPHA, BETA, [0.025, 0.975])
mode = (ALPHA - 1) / (ALPHA + BETA - 2) if ALPHA > 1 and BETA > 1 else None

# --- draw ---------------------------------------------------------------
fig, (line, ax, shape) = plt.subplots(3, 1, figsize=(8.5, 9), height_ratios=[0.6, 2, 2], layout="constrained")
last, xk = points[-1], kth[-1]
line.axvspan(0, xk, color="C0", alpha=0.15)
line.axvspan(xk, 1, color="C2", alpha=0.15)
line.plot(last, np.zeros(N), "o", color="0.4")
line.plot(xk, 0, "o", color="C1", ms=12)
line.set(title=f"last throw: {k - 1} points below (blue), {N - k} above (green) the orange one, at {xk:.3f}",
         xlim=(0, 1), yticks=[])

x = np.linspace(0.0005, 0.9995, 1000)
ax.hist(kth, bins=40, range=(0, 1), density=True, color="C1", alpha=0.45, label=f"{THROWS} throws")
ax.plot(x, beta_pdf(x, k, N - k + 1), "C1", lw=2.4, label=f"Beta({k}, {N - k + 1}) density")
ax.set(title=f"position of the k-th smallest of n points (n = {N}, k = {k})",
       xlabel="position", ylabel="density", xlim=(0, 1))
ax.margins(y=0.15)
ax.legend()

y = beta_pdf(x, ALPHA, BETA)
inside = (x >= low) & (x <= high)
shape.fill_between(x[inside], y[inside], color="C0", alpha=0.22,
                   label=f"central 95%: {low:.3f} to {high:.3f}")
shape.plot(x, y, "C0", lw=2.4, label=f"Beta({ALPHA:g}, {BETA:g})")
shape.axhline(1, color="0.5", ls="--", lw=1.2, label="uniform = Beta(1, 1)")
shape.axvline(mean, color="k", ls=":", label=f"mean {mean:.3f}")
if mode is not None:
    shape.plot(mode, beta_pdf(mode, ALPHA, BETA), "o", color="C0", label=f"mode {mode:.3f}")
middle = (x > 0.01) & (x < 0.99)         # U- and J-shapes shoot up to infinity at the edges
shape.set(title=f"shape explorer: {describe(ALPHA, BETA)}", xlabel="x (a probability)", ylabel="density",
          xlim=(0, 1), ylim=(0, min(12, 1.15 * max(2.2, y[middle].max()))))
shape.legend()

print(f"k-th smallest of n uniform points, n = {N}, k = {k}: Beta({k}, {N - k + 1})")
print(f"  mean   theory k/(n+1) = {mean_k:.3f}   simulated {kth.mean():.3f}")
print(f"  sd     theory         = {sd_k:.3f}   simulated {kth.std(ddof=1):.3f}\n")
print(f"Beta({ALPHA:g}, {BETA:g}): {describe(ALPHA, BETA)}")
print(f"  mean {mean:.3f}, sd {sd:.3f}, mode {'at an edge / none' if mode is None else f'{mode:.3f}'}")
print(f"  95% interval {low:.3f} to {high:.3f}")
plt.show()
