"""M-estimators and estimating equations.

Finds an estimate as the point where the pulls of all observations cancel, computes its
sandwich standard error, and shows how far outliers can move each kind of estimator.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
PULL = "Huber"    # mean, median, Huber, Tukey
C = None          # tuning constant; None = the usual 1.345 (Huber) or 4.685 (Tukey)
OUTLIERS = 0.1    # share of outliers
DISTANCE = 8.0    # where the outliers sit (their sd is 0.5; the good data are standard normal)
N = 20
SEED = 6

TUNING = {"mean": 1.0, "median": 1.0, "Huber": 1.345, "Tukey": 4.685}
if C is not None:
    TUNING[PULL] = C


def psi(u, kind):
    """Pull of an observation at distance u from the estimate."""
    c = TUNING[kind]
    if kind == "mean":
        return u                                     # spring: the further, the stronger
    if kind == "median":
        return np.sign(u)                            # same force at every distance
    if kind == "Huber":
        return np.clip(u, -c, c)                     # spring that stops pulling harder at c
    return np.where(abs(u) < c, u * (1 - (u / c) ** 2) ** 2, 0)   # string that snaps at c


def psi_slope(u, kind):
    c = TUNING[kind]
    q = (u / c) ** 2
    return {"mean": np.ones_like(u), "median": np.zeros_like(u), "Huber": (abs(u) < c) * 1.0,
            "Tukey": (1 - q) * (1 - 5 * q) * (q < 1)}[kind]


def balance(x, w, kind):
    """Solve sum(w * psi(x - t)) = 0: repeat a weighted mean with weights psi(u)/u."""
    order = np.argsort(x)
    t = x[order][np.searchsorted(np.cumsum(w[order]), 0.5 * w.sum())]   # start at the median
    if kind == "median":
        return t
    for _ in range(300):
        u = x - t
        weight = w * np.divide(psi(u, kind), u, out=np.ones_like(u), where=abs(u) > 1e-9)
        new = weight @ x / weight.sum()
        if abs(new - t) < 1e-10:
            break
        t = new
    return t


def population(share, distance):
    """The whole contaminated distribution as a fine grid with probability weights."""
    z = np.linspace(-6, 6, 4001)
    p = norm.pdf(z) * (z[1] - z[0])
    return np.r_[z, distance + 0.5 * z], np.r_[(1 - share) * p, share * p]


def efficiency(kind):
    """Variance of the mean divided by the estimator's sandwich variance, on clean normal data."""
    if kind == "median":
        return 4 * norm.pdf(0) ** 2
    z, p = population(0, 0)
    return (p @ psi_slope(z, kind)) ** 2 / (p @ psi(z, kind) ** 2)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
bad = round(OUTLIERS * N)
x = np.r_[rng.normal(DISTANCE, 0.5, bad), rng.normal(0, 1, N - bad)]
estimate = np.median(x) if PULL == "median" else balance(x, np.ones(N), PULL)
u = x - estimate
bread, filling = psi_slope(u, PULL).mean(), (psi(u, PULL) ** 2).mean()
distances = np.linspace(0, 10, 41)
error = {k: [balance(*population(OUTLIERS, d), k) for d in distances] for k in TUNING}

# --- draw ---------------------------------------------------------------
color = dict(zip(TUNING, ["C1", "C6", "C0", "C2"]))
fig, ax = plt.subplot_mosaic([["pull", "pull"], ["psi", "error"]], figsize=(9, 7.5), height_ratios=[1.4, 1],
                             layout="constrained")
t = np.linspace(-4, 12, 800)
total = psi(x[:, None] - t, PULL).mean(0)
unit = np.abs(total).max()
ax["pull"].plot(t, total / unit, color=color[PULL], lw=2.5, label="average pull at a trial value")
ax["pull"].axhline(0, color="0.6", ls="--")
ax["pull"].axvline(estimate, color="k", label=f"balance point {estimate:.2f}")
ax["pull"].plot(x, np.full(N, -1.3), "o", color="0.5", label="data")
for row, (xi, p) in enumerate(sorted(zip(x, psi(x - estimate, PULL)))):   # each observation's tug
    height = -1.5 - 1.2 * row / N
    ax["pull"].plot([estimate, estimate + 1.5 * p], [height, height], color="C3" if p > 0 else "C7", lw=2)
ax["pull"].set(yticks=[0], xlabel="x, and trial value", title=f"{PULL}: red and yellow pulls cancel")
ax["pull"].legend(loc="upper right")
grid = np.linspace(-6, 6, 601)
for kind in TUNING:
    lw = 3 if kind == PULL else 1.5
    ax["psi"].plot(grid, psi(grid, kind), color=color[kind], lw=lw, label=kind)
    ax["error"].plot(distances, error[kind], color=color[kind], lw=lw)
ax["psi"].set(ylim=(-3.2, 3.2), title="pull of one observation", xlabel="distance u")
ax["psi"].legend()
ax["error"].axvline(DISTANCE, color="0.6", ls=":")
ax["error"].set(ylim=(0, max(0.3, 1.8 * max(error["Huber"]))),
                title=f"large-sample error, {OUTLIERS:.0%} outliers",
                xlabel="distance of the outliers")

print(f"balance point       {estimate:.3f}")
if PULL != "median":   # the median's pull has no slope: its standard error needs the density instead
    print(f"sandwich SE         {np.sqrt(filling / N) / bread:.3f}")
print(f"\n{'':<10}{'error at d = ' + format(DISTANCE, 'g'):>18}{'efficiency on clean data':>28}")
for kind in TUNING:
    print(f"{kind:<10}{balance(*population(OUTLIERS, DISTANCE), kind):>18.3f}{efficiency(kind):>28.0%}")
plt.show()
