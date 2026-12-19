"""Regression discontinuity.

A rule treats everyone above a cutoff. Fits a weighted line on each side of the
cutoff and reads off the jump, for one bandwidth and for all of them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RULE = "sharp"        # "sharp" (everyone above is treated) or "fuzzy" (20% below, 80% above)
DEGREE = 1            # polynomial on each side: 0, 1, 2, 5
EFFECT = 0.5
BANDWIDTH = 0.3
CURVATURE = 0.5
MANIPULATION = 0.0    # share of people just below the cutoff who push themselves over it
N = 1000
SEED = 1


def simulate(rng):
    x = rng.normal(0, 0.5, 4 * N)
    x = x[abs(x) <= 1][:N]
    ability = rng.normal(0, 0.4, N)
    baseline = 0.3 * x + CURVATURE * np.tanh(3.5 * x)       # S-shaped, but continuous at the cutoff
    # the more able people just below the line are the ones who manage to cross it
    crosses = rng.random(N) < 1.6 * MANIPULATION / (1 + np.exp(-5 * ability))
    movers = (x < 0) & (x > -0.15) & crosses
    x = np.where(movers, 0.08 * rng.random(N), x)
    if RULE == "sharp":
        t = x >= 0
    else:
        t = rng.random(N) < np.where(x >= 0, 0.8, 0.2)
    return x, t.astype(float), baseline + EFFECT * t + ability


def fit_side(x, y, h):
    """Weighted polynomial fit. Returns coefficients and the variance of the value at the cutoff."""
    near = abs(x) < h
    x, y = x[near], y[near]
    w = 1 - abs(x) / h                                      # triangular kernel
    A = (x[:, None] / h) ** np.arange(DEGREE + 1)
    gram = np.linalg.inv((A.T * w) @ A)
    beta = gram @ (A.T * w) @ y
    pull = gram[0] @ (A.T * w)                              # how much each point moves the intercept
    return beta, np.sum((pull * (y - A @ beta)) ** 2)


def jump(x, y, h):
    (right, v1), (left, v0) = fit_side(x[x >= 0], y[x >= 0], h), fit_side(x[x < 0], y[x < 0], h)
    return right[0] - left[0], np.sqrt(v1 + v0), left, right


def rd(x, t, y, h):
    """Estimate and standard error; a fuzzy rule divides by the jump in the treatment rate."""
    jump_y, se, *_ = jump(x, y, h)
    if RULE == "sharp":
        return jump_y, se, jump_y, 1.0
    jump_t = jump(x, t, h)[0]
    estimate = jump_y / jump_t
    return estimate, jump(x, y - estimate * t, h)[1] / abs(jump_t), jump_y, jump_t


# --- compute ------------------------------------------------------------
x, t, y = simulate(np.random.default_rng(SEED))
estimate, se, jump_y, jump_t = rd(x, t, y, BANDWIDTH)
_, _, left, right = jump(x, y, BANDWIDTH)
widths = np.linspace(0.06 if DEGREE < 3 else 0.12, 1, 60)
sweep = np.array([rd(x, t, y, h)[:2] for h in widths])
just_below, just_above = np.sum((x < 0) & (x > -0.08)), np.sum((x >= 0) & (x < 0.08))

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8.5, 9), height_ratios=[2.4, 0.8, 1.5],
                                          layout="constrained")
for g, color, name in [(0, "C0", "untreated"), (1, "C1", "treated")]:
    top.scatter(x[t == g], y[t == g], s=7, alpha=0.35, color=color, lw=0, label=name)
edges = np.linspace(-1, 1, 41)
which = np.digitize(x, edges) - 1
bins = [k for k in range(40) if np.sum(which == k) > 3]
top.plot(edges[bins] + 0.025, [y[which == k].mean() for k in bins], "o", ms=4, color="0.35",
         label="bin averages")
for beta, side in [(left, np.linspace(-BANDWIDTH, 0, 50)), (right, np.linspace(0, BANDWIDTH, 50))]:
    top.plot(side, (side[:, None] / BANDWIDTH) ** np.arange(DEGREE + 1) @ beta, color="C2", lw=3)
top.plot([0, 0], [left[0], right[0]], color="C7", lw=5, label=f"jump in Y: {jump_y:.2f}")
top.axvspan(-BANDWIDTH, BANDWIDTH, color="C2", alpha=0.08)
top.set(title=f"{RULE} rule, degree {DEGREE}, bandwidth {BANDWIDTH}", ylabel="outcome",
        ylim=np.quantile(y, [0.002, 0.998]) + [-0.1, 0.1])
top.legend(loc="upper left")

middle.hist(x[x < 0], np.linspace(-1, 0, 26), color="C0", alpha=0.75)
middle.hist(x[x >= 0], np.linspace(0, 1, 26), color="C1", alpha=0.75)
middle.set(title=f"density check: {just_below} people just below, {just_above} just above",
           xlabel="running variable (0 = cutoff)", ylabel="people")

low, high = sweep[:, 0] - 1.96 * sweep[:, 1], sweep[:, 0] + 1.96 * sweep[:, 1]
bottom.fill_between(widths, low, high, color="C7", alpha=0.18, label="95% interval")
bottom.plot(widths, sweep[:, 0], color="C7", label="estimate")
bottom.plot(BANDWIDTH, estimate, "o", color="C7")
bottom.axhline(EFFECT, color="k", ls="--", label="true effect")
bottom.set(xlabel="bandwidth h", ylabel="estimated effect", ylim=(EFFECT - 1, EFFECT + 1))
bottom.legend(ncols=3)

print(f"true effect                  {EFFECT:.2f}")
print(f"RD estimate                  {estimate:.2f} ± {1.96 * se:.2f}")
if RULE == "fuzzy":
    print(f"  jump in Y / jump in T      {jump_y:.2f} / {jump_t:.2f}")
print(f"naive treated − untreated    {y[t == 1].mean() - y[t == 0].mean():.2f}")
print(f"people inside the window     {np.sum(abs(x) < BANDWIDTH)} of {N}")
for h in (0.1, 0.3, 1.0):
    e, s, *_ = rd(x, t, y, h)
    print(f"  bandwidth {h:<4}             {e:.2f} ± {1.96 * s:.2f}")
plt.show()
