"""Potential outcomes: the Rubin causal model.

Gives 40 people two possible outcomes each, hides one of them, and repeats the
study thousands of times to see when the observed difference is a fair estimate.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MECHANISM = "need"   # who gets treated? "random", "need" (worst off) or "gain" (who benefits most)
STRENGTH = 2.0       # how strongly the mechanism selects
AVERAGE_EFFECT = 5.0
SPREAD = 4.0         # standard deviation of the individual effects
N = 40
REPEATS = 4000
SEED = 6

rng = np.random.default_rng(SEED)


def standardize(v):
    return (v - v.mean()) / v.std()


def assign():
    """One draw of the treatment for everybody (True = treated)."""
    if MECHANISM == "random":                       # exactly half, by shuffling
        return rng.permutation(N) < N // 2
    score = -standardize(y0) if MECHANISM == "need" else benefit
    while True:
        t = rng.random(N) < 1 / (1 + np.exp(-STRENGTH * score))
        if 3 <= t.sum() <= N - 3:                   # both groups need a few people
            return t


def decompose(t):
    """naive difference = effect on the treated + selection bias (an exact identity)."""
    naive = y1[t].mean() - y0[~t].mean()
    att = (y1 - y0)[t].mean()
    selection_bias = y0[t].mean() - y0[~t].mean()
    return naive, att, selection_bias


# --- the full table, which no real study ever sees ----------------------
a = np.sort(standardize(rng.normal(size=N)))
b = standardize(rng.normal(size=N))
benefit = standardize(b - (a @ b / N) * a)          # unrelated to the untreated outcome
y0 = 50 + 10 * a
effect = AVERAGE_EFFECT + SPREAD * benefit
y1 = y0 + effect

treated = assign()
naive, att, selection_bias = decompose(treated)
estimates = np.array([decompose(assign())[0] for _ in range(REPEATS)])

# Neyman (1923): exact variance of the difference in means when half are treated at random
half = N // 2
neyman_sd = np.sqrt(y1.var(ddof=1) / half + y0.var(ddof=1) / half - effect.var(ddof=1) / N)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), height_ratios=[1.4, 1], layout="constrained")
unit = np.arange(1, N + 1)
top.vlines(unit, y0, y1, color="0.6", lw=1, label="individual effect")
for y, seen, color, name in [(y1, treated, "C1", "Y(1)"), (y0, ~treated, "C0", "Y(0)")]:
    top.scatter(unit[seen], y[seen], color=color, zorder=3, label=f"{name} observed")
    top.scatter(unit[~seen], y[~seen], color="white", edgecolor=color, zorder=3, label=f"{name} never seen")
    top.axhline(y[seen].mean(), color=color, ls="--", lw=1.5)
top.set(title=f"one study, treatment by {MECHANISM} (dashed: observed group means)",
        xlabel="unit, sorted by Y(0)", ylabel="outcome")
top.legend(ncols=2, loc="upper left")

bottom.hist(estimates, bins=50, density=True, color="C2", label=f"{REPEATS} repeated assignments")
bottom.axvline(effect.mean(), color="k", lw=2, label="true average effect")
bottom.axvline(naive, color="C7", ls="--", label="this study")
if MECHANISM == "random":
    x = np.linspace(estimates.min(), estimates.max(), 200)
    z = (x - effect.mean()) / neyman_sd
    bell = np.exp(-z**2 / 2) / (neyman_sd * np.sqrt(2 * np.pi))
    bottom.plot(x, bell, color="C6", label="normal with Neyman SD")
bottom.set(title="what the naive comparison says over and over", xlabel="naive difference", ylabel="density")
bottom.legend()

print(f"true ATE            {effect.mean():6.2f}")
print(f"naive difference    {naive:6.2f}  = ATT {att:.2f} + selection bias {selection_bias:.2f}")
print(f"mean of repeats     {estimates.mean():6.2f}")
print(f"SD of repeats       {estimates.std():6.2f}  (Neyman's formula for a coin flip: {neyman_sd:.2f})")
plt.show()
