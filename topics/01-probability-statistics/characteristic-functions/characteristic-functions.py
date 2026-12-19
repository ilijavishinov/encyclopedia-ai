"""Characteristic functions: Fourier transforms of distributions.

Adds n independent variables by raising one characteristic function to the n-th power, compares
the result with the normal's, and recovers the density with an inverse Fourier transform.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DIST = "uniform"        # uniform, exponential, coin, laplace, cauchy
N_SUM = 1               # how many values are summed (then standardised), 1 to 30
CUTOFF = 12             # highest frequency T kept in the inversion, 2 to 40
SHOW_EMPIRICAL = False  # also average the spinning arrow over 300 samples
SEED = 9

ROOT3 = np.sqrt(3)
DISTRIBUTIONS = {  # name: (phi(t) = E[exp(itX)], sampler, skewness); all but Cauchy: mean 0, variance 1
    "uniform": (lambda t: np.sinc(ROOT3 * t / np.pi),   # = sin(sqrt(3) t) / (sqrt(3) t)
                lambda rng, size: rng.uniform(-ROOT3, ROOT3, size), 0),
    "exponential": (lambda t: np.exp(-1j * t) / (1 - 1j * t),
                    lambda rng, size: rng.exponential(1, size) - 1, 2),
    "coin": (np.cos, lambda rng, size: rng.choice([-1.0, 1.0], size), 0),
    "laplace": (lambda t: 1 / (1 + t**2 / 2),
                lambda rng, size: rng.laplace(0, 1 / np.sqrt(2), size), 0),
    "cauchy": (lambda t: np.exp(-abs(t)), lambda rng, size: rng.standard_cauchy(size), np.nan),
}
phi_one, sampler, skewness = DISTRIBUTIONS[DIST]
# a sum is rescaled by sqrt(n); the Cauchy has no variance and needs n (so its "sum" is the average)
scale = N_SUM if DIST == "cauchy" else np.sqrt(N_SUM)


def phi(t):
    """Characteristic function of the rescaled sum: stretch by the scale, then multiply n copies."""
    return phi_one(t / scale).astype(complex) ** N_SUM


def normal_phi(t):
    return np.exp(-t**2 / 2)


def invert(x, cutoff, steps=1000):
    """f(x) = 1/(2 pi) * integral of exp(-itx) phi(t) over |t| <= cutoff, by the trapezoid rule.

    phi(-t) is the complex conjugate of phi(t), so the half t >= 0 and the real part are enough.
    """
    t = np.linspace(0, cutoff, steps)
    values = (np.exp(-1j * np.outer(x, t)) * phi(t)).real
    return np.trapezoid(values, t, axis=1) / np.pi


# --- compute ------------------------------------------------------------
t = np.linspace(-4 * np.pi, 4 * np.pi, 900)
x = np.linspace(-4.5, 4.5, 301)
phi_sum = phi(t)
density = invert(x, CUTOFF)
sums = sampler(np.random.default_rng(SEED), (20_000, N_SUM)).sum(1) / scale
gap = abs(phi_sum - normal_phi(t)).max()

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), layout="constrained")
if CUTOFF < t[-1]:
    top.axvspan(t[0], -CUTOFF, color="0.6", alpha=0.25, label="frequencies beyond the cutoff T")
    top.axvspan(CUTOFF, t[-1], color="0.6", alpha=0.25)
top.plot(t, normal_phi(t), "k--", lw=1.5, label="normal: exp(−t²/2)")
if SHOW_EMPIRICAL:
    top.plot(t, np.exp(1j * np.outer(t, sums[:300])).mean(1).real, color="C3", lw=1.2,
             label="empirical (300 samples), real part")
top.plot(t, phi_sum.imag, color="C1", label="Im φ(t)")
top.plot(t, phi_sum.real, color="C0", lw=2.2, label="Re φ(t)")
top.set(title=f"characteristic function: {DIST}, n = {N_SUM}", xlabel="frequency t", ylabel="φ(t)",
        xlim=(t[0], t[-1]), ylim=(-1.05, 1.1))
top.legend(loc="lower right", ncols=2)

edges = np.linspace(-4.5, 4.5, 91)
heights = np.histogram(sums, edges)[0] / (len(sums) * np.diff(edges))
bottom.stairs(heights, edges, fill=True, color="0.6", alpha=0.4, label="histogram of 20,000 simulated sums")
bottom.plot(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), "k--", lw=1.5, label="standard normal")
bottom.plot(x, density, color="C0", lw=2.2, label=f"inverse Fourier transform, cut at |t| ≤ {CUTOFF}")
highest = max(heights.max(), density.max())
bottom.set(title="back to value space", xlabel="x", ylabel="density", xlim=(-4.5, 4.5),
           ylim=(min(0, max(density.min(), -0.15)) - 0.02, np.clip(1.1 * highest, 0.5, 1.6)))
bottom.legend(loc="upper right")

p1 = phi(np.array([1.0]))[0]
print(f"distribution          {DIST}, n = {N_SUM}, T = {CUTOFF}")
print(f"phi(1)                {p1.real:.3f} {'-' if p1.imag < 0 else '+'} {abs(p1.imag):.3f}i")
print(f"max |phi - normal|    {gap:.3f}")
print(f"density at 0          {density[150]:.3f}   (standard normal 0.399)")
print(f"skewness of the sum   {'undefined' if DIST == 'cauchy' else round(skewness / np.sqrt(N_SUM), 3)}")
plt.show()
