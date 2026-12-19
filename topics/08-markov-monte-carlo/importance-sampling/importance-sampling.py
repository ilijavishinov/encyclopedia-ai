"""Importance sampling: sample where it matters, then reweight.

Estimates either the probability of a rare event or the mean of a distribution
known only up to a constant, using draws from a proposal that you choose.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, stats

# --- knobs (same as on the page) ---------------------------------------
JOB = "tail"          # tail: P(X > THRESHOLD) for X ~ N(0, 1);  bumps: mean of a two-bump target
SHAPE = "normal"      # normal, t (Student-t with 3 degrees of freedom: heavy tails)
THRESHOLD = 4.0       # only for JOB = "tail"
PROPOSAL_MEAN = 4.0
PROPOSAL_SD = 1.0
N = 5000              # number of draws
SEED = 1


def target(x):
    """The density we care about. For "bumps" it is 3 times too big: its constant is "unknown"."""
    if JOB == "tail":
        return stats.norm.pdf(x)
    return 3 * (0.6 * stats.norm.pdf(x, -1.5, 0.7) + 0.4 * stats.norm.pdf(x, 4, 0.6))


def f(x):
    """The quantity whose average we want."""
    return (x > THRESHOLD).astype(float) if JOB == "tail" else x


standard = stats.norm() if SHAPE == "normal" else stats.t(3)


def proposal(x):
    return standard.pdf((x - PROPOSAL_MEAN) / PROPOSAL_SD) / PROPOSAL_SD


def running(values):
    return np.cumsum(values) / np.arange(1, len(values) + 1)


# --- importance sampling ------------------------------------------------
rng = np.random.default_rng(SEED)
x = PROPOSAL_MEAN + PROPOSAL_SD * standard.rvs(N, random_state=rng)
w = target(x) / proposal(x)                      # how much each draw should count
if JOB == "tail":
    path = running(w * f(x))                     # constant known: divide by n
    share = w * f(x)
else:
    path = running(w * f(x)) / running(w)        # constant unknown: divide by the total weight
    share = w
estimate = path[-1]
ess = share.sum()**2 / np.sum(share**2) if share.any() else 0

# honest sampling from the target itself, for comparison
if JOB == "tail":
    direct = rng.normal(size=N)
else:
    direct = np.where(rng.random(N) < 0.6, rng.normal(-1.5, 0.7, N), rng.normal(4, 0.6, N))
direct_path = running(f(direct))

# --- exact answer and exact variance per draw (numerical integration) ----
grid = np.linspace(THRESHOLD, THRESHOLD + 22, 40001) if JOB == "tail" else np.linspace(-12, 14, 40001)
p = target(grid) / (1 if JOB == "tail" else 3)
q = np.maximum(proposal(grid), 1e-300)           # avoids 0 / 0 far from a narrow proposal
if JOB == "tail":
    truth = stats.norm.sf(THRESHOLD)
    variance_direct = truth * (1 - truth)
    variance_is = integrate.simpson(p**2 / q, x=grid) - truth**2
    widest = 1.0
else:
    truth = 0.6 * -1.5 + 0.4 * 4
    variance_direct = integrate.simpson(p * (grid - truth)**2, x=grid)
    variance_is = integrate.simpson(p**2 * (grid - truth)**2 / q, x=grid)
    widest = 0.7
if SHAPE == "normal" and PROPOSAL_SD**2 <= widest**2 / 2:
    variance_is = np.inf                         # p²/q grows without bound in the tails

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7.5), height_ratios=[1.5, 1], layout="constrained")
g = np.linspace(-5, 7, 1200)
density = target(g) / (1 if JOB == "tail" else 3)
ideal = np.abs(f(g) - (0 if JOB == "tail" else truth)) * density
top.fill_between(g, density, alpha=0.16, color="C0")
top.plot(g, density, lw=2.2, label="target p(x)")
top.plot(g, proposal(g), lw=2.2, label="proposal q(x)")
top.plot(g, 0.4 * ideal / ideal.max(), "C2--", label="ideal proposal (rescaled)")
shown = slice(0, 250)                            # bubble area = share of the total weight
height = top.get_ylim()[1]
y = -height * rng.uniform(0.05, 0.38, 250)
size = 250 * 22 * share[shown] / (share[shown].sum() or 1)
top.scatter(x[shown], y, s=np.minimum(size, 1500), color="C1", alpha=0.5, edgecolor="white", lw=0.5)
top.plot(x[shown][size < 1], y[size < 1], ".", color="0.6", ms=3)
top.axhline(0, color="0.6", lw=0.8)
if JOB == "tail":
    top.axvspan(THRESHOLD, 7, color="C2", alpha=0.1)
top.set(xlim=(-5, 7), xlabel="x   (bubbles: the first 250 draws, area = weight)", ylabel="density")
top.legend(loc="upper left")

scale = 1 / truth if JOB == "tail" else 1
n = np.arange(1, N + 1)
bottom.semilogx(n, direct_path * scale, "C0", label="honest sampling from p")
bottom.semilogx(n, path * scale, "C1", lw=2, label="importance sampling")
bottom.axhline(truth * scale, color="k", ls="--", lw=1, label="exact answer")
bottom.set(xlim=(10, N), xlabel="draws used so far",
           ylabel="estimate / truth" if JOB == "tail" else "estimate",
           ylim=(-0.15, 2.6) if JOB == "tail" else (-2.2, 3))
bottom.legend(loc="upper right", ncols=3)

print(f"exact answer            {truth:.4g}")
print(f"honest sampling         {direct_path[-1]:.4g}")
print(f"importance sampling     {estimate:.4g}")
if JOB == "tail":
    print(f"relative standard error {np.std(share) / np.sqrt(N) / max(estimate, 1e-300):.1%}")
else:
    print(f"estimated constant      {w.mean():.3f}   (true: 3)")
print(f"effective sample size   {ess:.0f} of {N}")
print(f"1 draw from q is worth  {variance_direct / variance_is:.4g} honest draws (exact)")
plt.show()
