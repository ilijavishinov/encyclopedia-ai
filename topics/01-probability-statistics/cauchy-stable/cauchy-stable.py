"""Cauchy & stable distributions: no mean, no CLT.

Follows running means and medians of heavy-tailed draws, and checks that a rescaled sum of n stable
draws has exactly the distribution of a single draw.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ALPHA = 1.0          # stability index: 2 = Gaussian, 1 = Cauchy (0.6 to 2)
N_SUM = 10           # draws per sum in the bottom panel (1 to 100)
SHOW_MEDIANS = True
SEQUENCES = 5
DRAWS = 10_000       # length of each sequence
SUMS = 4000          # rescaled sums in the histogram
SEED = 13


def stable(rng, alpha, size):
    """Chambers-Mallows-Stuck: symmetric draws with characteristic function exp(-|t|^alpha)."""
    u = np.pi * (rng.uniform(size=size) - 0.5)       # the angle of the lighthouse beam
    if np.isclose(alpha, 1):
        return np.tan(u)                             # Cauchy: where the beam hits the coast
    w = rng.exponential(size=size)
    return np.sin(alpha * u) / np.cos(u) ** (1 / alpha) * (np.cos(u - alpha * u) / w) ** ((1 - alpha) / alpha)


def stable_density(x, alpha):
    """f(x) = 1/pi * integral of exp(-t^alpha) cos(tx) over t > 0, by Simpson's rule."""
    end = 36 ** (1 / alpha)                          # exp(-36) is negligible beyond this
    panels = 2 * int(np.ceil(end / 0.06 / 2))
    t, h = np.linspace(0, end, panels + 1, retstep=True)
    weights = np.where(np.arange(panels + 1) % 2 == 1, 4.0, 2.0)
    weights[[0, -1]] = 1
    return np.cos(np.outer(x, t)) @ (weights * np.exp(-t**alpha)) * h / 3 / np.pi


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x = stable(rng, ALPHA, (SEQUENCES, DRAWS))
n = np.arange(1, DRAWS + 1)
running_mean = x.cumsum(1) / n
checkpoints = np.unique(np.logspace(0, np.log10(DRAWS), 41).round().astype(int))
running_median = np.array([np.median(x[:, :c], axis=1) for c in checkpoints])
sums = stable(rng, ALPHA, (SUMS, N_SUM)).sum(1) / N_SUM ** (1 / ALPHA)
grid = np.linspace(-8, 8, 321)
density = stable_density(grid, ALPHA)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), layout="constrained")
if ALPHA == 2:                                       # finite variance (2): the usual 1/sqrt(n) funnel
    funnel = 2 * np.sqrt(2 / n)
    top.fill_between(n, -funnel, funnel, color="0.6", alpha=0.3, label="±2 sd of the mean, 1/√n")
for s in range(SEQUENCES):
    top.plot(n, running_mean[s], color=f"C{s}", lw=1.6, label="running means" if s == 0 else None)
    if SHOW_MEDIANS:
        top.plot(checkpoints, running_median[:, s], "--", color=f"C{s}", lw=1,
                 label="running medians" if s == 0 else None)
limit = 2 if ALPHA >= 1.5 else 4 if ALPHA >= 1 else 12
top.axhline(0, color="k", lw=0.8)
top.set(title=f"averages of {SEQUENCES} sequences, α = {ALPHA}", xlabel="number of draws n",
        ylabel="running mean / median", xscale="log", xlim=(1, DRAWS), ylim=(-limit, limit))
top.legend(loc="upper right", frameon=True, framealpha=0.9)

edges = np.linspace(-8, 8, 65)
heights = np.histogram(sums, edges)[0] / (SUMS * np.diff(edges))   # divided by ALL sums, also those outside
bottom.stairs(heights, edges, fill=True, color="C0", alpha=0.4, label=f"histogram of {SUMS} rescaled sums")
bottom.plot(grid, density, color="C0", lw=2.2, label="α-stable density (same for every n)")
if ALPHA < 2:
    bottom.plot(grid, np.exp(-grid**2 / 4) / np.sqrt(4 * np.pi), "--", color="0.4", lw=1.4,
                label="normal N(0, 2) = the α = 2 member")
bottom.set(title=f"sum of {N_SUM} draws ÷ {N_SUM}^(1/α)" if N_SUM > 1 else "one draw X", xlabel="x",
           ylabel="density", xlim=(-8, 8))
bottom.legend(loc="upper right")

print(f"alpha                   {ALPHA}   (a mean exists: {'yes' if ALPHA > 1 else 'no'})")
print(f"scale of the average    n^{1 / ALPHA - 1:.2f}")
print(f"running means, n={DRAWS}  " + ", ".join(f"{m:.2f}" for m in running_mean[:, -1]))
print(f"running medians         " + ", ".join(f"{m:.2f}" for m in running_median[-1]))
print(f"largest |x| / sum |x|   {abs(x[0]).max() / abs(x[0]).sum():.2%}   (sequence 1)")
print(f"density at 0            {density[160]:.4f}")
print(f"rescaled sums beyond 8  {np.mean(abs(sums) > 8):.1%}")
plt.show()
