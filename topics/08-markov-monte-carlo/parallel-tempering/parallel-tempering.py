"""Parallel tempering & SMC samplers: cross valleys on a ladder of flattened targets.

Samples a three-peaked distribution with one ordinary chain, with parallel
tempering, or with a sequential Monte Carlo sampler.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ALGORITHM = "pt"      # one (ordinary chain), pt (parallel tempering), smc (SMC sampler)
PEAK_DISTANCE = 5.0
RUNGS = 8             # length of the ladder (at least 2)
DIMENSION = 4         # only the first coordinate has three peaks
PARTICLES = 500       # SMC only
SWEEPS = 20000        # chain and parallel tempering
SEED = 1

SHARES, WIDTHS = np.array([0.2, 0.5, 0.3]), np.array([0.4, 0.3, 0.5])
CENTRES = PEAK_DISTANCE * np.array([-1, 0, 1])
WIDE, NARROW = 4.0, 0.4               # sd of the reference p0, and of the target in the other coordinates
rng = np.random.default_rng(SEED)


def log_normal(x, sd):
    return -0.5 * (x / sd)**2 - np.log(sd * np.sqrt(2 * np.pi))


def log_peaks(x):
    """Three peaks, multiplied by 10: the constant that the SMC sampler has to discover."""
    logs = np.log(SHARES) + log_normal(x[..., None] - CENTRES, WIDTHS)
    return np.log(10) + np.logaddexp.reduce(logs, axis=-1)


def log_target(x):
    return log_peaks(x[..., 0]) + log_normal(x[..., 1:], NARROW).sum(axis=-1)


def log_reference(x):
    return log_normal(x, WIDE).sum(axis=-1)


def log_ratio(x):
    return log_target(x) - log_reference(x)


def metropolis(x, beta):
    """One random-walk step for every row of x on its own rung beta."""
    size = 2.4 / np.sqrt(DIMENSION) / np.sqrt((1 - beta) / WIDE**2 + beta / NARROW**2)
    y = x + size[:, None] * rng.normal(size=x.shape)
    gain = (1 - beta) * (log_reference(y) - log_reference(x)) + beta * (log_target(y) - log_target(x))
    ok = np.log(rng.random(len(x))) < gain
    return np.where(ok[:, None], y, x)


# the ladder: widths shrink by equal factors from p0 (beta = 0) to the target (beta = 1)
ladder = ((WIDE / NARROW)**(2 * np.arange(RUNGS) / (RUNGS - 1)) - 1) / ((WIDE / NARROW)**2 - 1)
left_peak = np.r_[-PEAK_DISTANCE, np.zeros(DIMENSION - 1)]
report = {}

if ALGORITHM == "smc":
    x = rng.normal(0, WIDE, (PARTICLES, DIMENSION))
    stages, log_constant, smallest = [x[:, 0]], 0.0, 1.0
    for before, beta in zip(ladder, ladder[1:]):
        w = np.exp((beta - before) * log_ratio(x))                    # reweight to the next rung
        log_constant += np.log(w.mean())
        smallest = min(smallest, w.sum()**2 / np.sum(w**2) / PARTICLES)
        points = (np.arange(PARTICLES) + rng.random()) / PARTICLES    # systematic resampling
        x = x[np.minimum(np.searchsorted(np.cumsum(w) / w.sum(), points), PARTICLES - 1)]
        for _ in range(5):                                            # move on the new rung
            x = metropolis(x, np.full(PARTICLES, beta))
        stages.append(x[:, 0])
    draws = stages[-1]
    report["estimated constant (true 10)"] = f"{np.exp(log_constant):.2f}"
    report["smallest effective share"] = f"{smallest:.0%}"
else:
    if ALGORITHM == "one":
        ladder = np.array([1.0])
    x = np.vstack([rng.normal(0, WIDE, (len(ladder) - 1, DIMENSION)), left_peak])
    history, swaps, tries = np.empty((SWEEPS, len(ladder))), 0, 0
    for t in range(SWEEPS):
        x = metropolis(x, ladder)
        for k in range(t % 2, len(ladder) - 1, 2):                    # even and odd neighbours take turns
            tries += 1
            if np.log(rng.random()) < (ladder[k] - ladder[k + 1]) * (log_ratio(x[k + 1]) - log_ratio(x[k])):
                x[[k, k + 1]] = x[[k + 1, k]]
                swaps += 1
        history[t] = x[:, 0]
    draws, stages = history[:, -1], list(history[-500:].T)
    which = np.abs(draws[:, None] - CENTRES).argmin(axis=1)
    report["peak changes"] = f"{np.count_nonzero(np.diff(which)):,} in {SWEEPS:,} sweeps"
    report["swaps accepted"] = f"{swaps / tries:.0%}" if tries else "-"

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 8), height_ratios=[2, 1], layout="constrained")
g = np.linspace(-9, 9, 600)
for row, (beta, dots) in enumerate(zip(ladder[::-1], stages[::-1])):
    shape = (1 - beta) * log_normal(g, WIDE) + beta * log_peaks(g)
    shape = row + 0.75 * np.exp(shape - shape.max())
    color = "C0" if beta == 1 else "0.5"
    top.fill_between(g, row, shape, color=color, alpha=0.2)
    top.plot(g, shape, color=color, lw=1.5)
    top.plot(dots, row + 0.05 + 0.2 * rng.random(len(dots)), ".", color="C1", ms=3, alpha=0.4)
top.set(xlim=(-9, 9), xlabel="x (first coordinate)",
        yticks=range(len(ladder)), yticklabels=[f"β = {b:.2f}" for b in ladder[::-1]],
        title="the ladder: " + ("crowd" if ALGORITHM == "smc" else "last 500 sweeps") + " on every rung")
top.grid(False)
bottom.hist(draws, bins=np.linspace(-9, 9, 121), density=True, color="C1", alpha=0.7, label="draws at β = 1")
bottom.plot(g, np.exp(log_peaks(g)) / 10, "C0", lw=2, label="target")
bottom.set(xlabel="x", ylabel="density", xlim=(-9, 9))
bottom.legend()

nearest = np.abs(draws[:, None] - CENTRES).argmin(axis=1)
print("share of the three peaks      " + " / ".join(f"{np.mean(nearest == j):.0%}" for j in range(3)))
print("exact shares                  " + " / ".join(f"{s:.0%}" for s in SHARES))
for name, value in report.items():
    print(f"{name:<30}{value}")
plt.show()
