"""The normal distribution: probabilities are areas under the bell curve.

Draws the density and its running area (the CDF), and computes the probability
of an interval in two ways: with the error function and by adding thin slices.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

# --- knobs (same as on the page) ---------------------------------------
MU = 0.0              # mean: where the centre is
SIGMA = 1.0           # standard deviation: how wide the bell is
A, B = -1.0, 1.0      # the interval; try MU - 1.96 * SIGMA, MU + 1.96 * SIGMA
SHOW_BANDS = False    # the 68-95-99.7 rule
SHOW_STANDARD = True  # overlay the standard normal N(0, 1)


def density(x, mu=0.0, sigma=1.0):
    z = (x - mu) / sigma                          # distance from the centre, in sigmas
    return np.exp(-z**2 / 2) / (sigma * np.sqrt(2 * np.pi))


def cdf(x, mu=0.0, sigma=1.0):
    """P(X <= x). The integral has no closed form, so it is written with erf."""
    z = (x - mu) / sigma
    return 0.5 * (1 + erf(z / np.sqrt(2)))


# --- compute ------------------------------------------------------------
a, b = min(A, B), max(A, B)
probability = cdf(b, MU, SIGMA) - cdf(a, MU, SIGMA)

# the same number without erf: 10 000 thin slices, each (height in the middle) x (width)
edges = np.linspace(a, b, 10_001)
slices = density((edges[1:] + edges[:-1]) / 2, MU, SIGMA) * np.diff(edges)

# --- draw ---------------------------------------------------------------
x = np.linspace(-8, 8, 1000)
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), height_ratios=[2, 1], sharex=True, layout="constrained")

if SHOW_BANDS:
    for k, alpha in [(3, 0.12), (2, 0.2), (1, 0.28)]:
        inside = np.linspace(MU - k * SIGMA, MU + k * SIGMA, 300)
        share = cdf(k) - cdf(-k)                  # does not depend on MU or SIGMA
        top.fill_between(inside, density(inside, MU, SIGMA), color="C2", alpha=alpha, lw=0,
                         label=f"±{k}σ holds {share:.1%}")
inside = np.linspace(a, b, 400)
top.fill_between(inside, density(inside, MU, SIGMA), color="C0", alpha=0.35, lw=0,
                 label=f"P({a:g} < X < {b:g}) = {probability:.2%}")
if SHOW_STANDARD:
    top.plot(x, density(x), "--", color="0.4", lw=1.5, label="standard normal N(0, 1)")
top.plot(x, density(x, MU, SIGMA), color="C0", lw=2.5, label=f"N(μ = {MU:g}, σ = {SIGMA:g})")
top.axvline(MU, color="0.4", ls=":", lw=1)
top.set(title="density: the shaded area is the probability", ylabel="density f(x)",
        ylim=(0, 1.1 * max(0.45, density(MU, MU, SIGMA))))
top.legend(loc="upper right")

bottom.plot(x, cdf(x, MU, SIGMA), color="C0", lw=2.5)
for edge in (a, b):
    height = cdf(edge, MU, SIGMA)
    bottom.plot([edge, edge, -8], [0, height, height], "--", color="0.4", lw=1)
    bottom.plot(edge, height, "o", color="C0")
bottom.plot([-7.9, -7.9], [cdf(a, MU, SIGMA), cdf(b, MU, SIGMA)], color="C1", lw=5, solid_capstyle="butt",
            label="rise from a to b = the same probability")
bottom.set(title="CDF: area collected from the left", xlabel="x", ylabel="P(X ≤ x)", xlim=(-8, 8), ylim=(0, 1.03))
bottom.legend(loc="lower right")

print(f"P(a < X < b)          {probability:.2%}   (with the error function)")
print(f"                      {slices.sum():.2%}   (adding 10 000 thin slices)")
print(f"z-scores of a and b   {(a - MU) / SIGMA:.2f}, {(b - MU) / SIGMA:.2f}")
print(f"height of the peak    {density(MU, MU, SIGMA):.3f}   (a wider bell is lower)")
print(f"P(X > b)              {1 - cdf(b, MU, SIGMA):.2%}")
for k in (1, 2, 3):
    print(f"within {k} sigma        {cdf(k) - cdf(-k):.2%}")
plt.show()
