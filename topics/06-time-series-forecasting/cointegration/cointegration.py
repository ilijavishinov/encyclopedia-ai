"""Cointegration & error correction.

Simulates two wandering series that are tied together (or not), runs the
Engle-Granger test from scratch, and shows why an ordinary regression is fooled.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RELATION = "tied"     # tied (a drunk and her dog), strangers (independent walks)
GAP_MEMORY = 0.8      # share of the gap that survives each step; 1 = the leash is cut
SLOPE = 1.0           # long-run slope beta
DOG_NOISE = 1.0       # size of the dog's own moves
N = 250
SEED = 9

rng = np.random.default_rng(SEED)


def random_walk(n):
    return np.cumsum(rng.normal(size=n))


def simulate(n):
    x = random_walk(n)
    if RELATION == "strangers":
        return x, 5 + DOG_NOISE * random_walk(n)
    gap = np.zeros(n)
    for t in range(n):
        gap[t] = GAP_MEMORY * (gap[t - 1] if t else 0) + DOG_NOISE * rng.normal()
    return x, 5 + SLOPE * x + gap


def regress(x, y):
    """Ordinary least squares of y on x: slope, intercept, R² and the naive t-value."""
    dx, dy = x - x.mean(), y - y.mean()
    slope = dx @ dy / (dx @ dx)
    spread = dy - slope * dx
    r2 = 1 - spread @ spread / (dy @ dy)
    standard_error = np.sqrt(spread @ spread / (len(x) - 2) / (dx @ dx))
    return slope, y.mean() - slope * x.mean(), r2, slope / standard_error, spread


def engle_granger(spread):
    """Dickey-Fuller regression on the spread: does a wide gap tend to close at the next step?"""
    step = np.diff(spread)
    X = np.column_stack([spread[1:-1], step[:-1]])       # yesterday's gap and yesterday's change
    inverse = np.linalg.inv(X.T @ X)
    beta = inverse @ X.T @ step[1:]
    error = step[1:] - X @ beta
    variance = error @ error / (len(error) - 2)
    return beta[0] / np.sqrt(variance * inverse[0, 0]), beta[0]


def cutoff(n):      # 5% critical value for two series, MacKinnon (2010)
    return -3.33613 - 6.1101 / n - 6.823 / n**2


# --- compute ------------------------------------------------------------
x, y = simulate(N)
slope, intercept, r2, t_value, spread = regress(x, y)
tau, adjustment = engle_granger(spread)

# what the statistic looks like for two unrelated random walks
null = np.array([engle_granger(regress(random_walk(200), random_walk(200))[-1])[0] for _ in range(3000)])

runs = 300
says_tied = naive_significant = 0
for _ in range(runs):
    result = regress(*simulate(N))
    says_tied += engle_granger(result[-1])[0] < cutoff(N)
    naive_significant += abs(result[3]) > 1.96

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["series", "series"], ["spread", "spread"], ["path", "null"]], figsize=(9, 8),
                             height_ratios=[1.4, 0.8, 1.4], layout="constrained")
fitted = intercept + slope * x
ax["series"].plot(x, label="x")
ax["series"].plot(y, label="y")
ax["series"].plot(fitted, "--", color="0.35", lw=1, label="fit of y on x")
ax["series"].fill_between(np.arange(N), fitted, y, color="C3", alpha=0.35, label="spread")
ax["series"].set_title(f"R² = {r2:.2f}, naive t-value of the slope = {t_value:.0f}")
ax["series"].legend(ncols=4)
ax["spread"].axhspan(-2 * spread.std(), 2 * spread.std(), color="0.9")
ax["spread"].axhline(0, color="0.4", lw=0.8)
ax["spread"].plot(spread, color="C3")
ax["spread"].set(title="spread = y − fit (grey: ±2 sd)", xlabel="time")
ax["path"].scatter(x, y, c=np.arange(N), s=9, cmap="viridis_r")
ax["path"].plot(x[[x.argmin(), x.argmax()]], fitted[[x.argmin(), x.argmax()]], "C7", lw=2)
ax["path"].set(title="joint path (dark = late)", xlabel="x", ylabel="y")
_, edges, bars = ax["null"].hist(null, np.linspace(-8, 1, 46), density=True, color="C6", rwidth=0.92)
for edge, bar in zip(edges, bars):
    if edge < cutoff(200):
        bar.set_facecolor("C7")
ax["null"].axvline(-2.86, ls="--", color="0.4", label="ordinary ADF cut-off")
ax["null"].axvline(np.clip(tau, -8, 1), color="k", lw=2, label=f"this pair: τ = {tau:.2f}")
ax["null"].set(title="statistic for unrelated walks (red: reject)", xlabel="Engle-Granger τ", ylim=(0, 0.7))
ax["null"].legend(loc="upper right")

print(f"slope              {slope:.2f}" + (f"   (true {SLOPE})" if RELATION == "tied" else "   (there is no true slope)"))
print(f"R², naive t        {r2:.2f}, {t_value:.1f}")
print(f"Engle-Granger τ    {tau:.2f}   cut-off {cutoff(N):.2f}   {'cointegrated' if tau < cutoff(N) else 'no evidence'}")
print(f"gap closed         {max(0, -adjustment):.0%} per step")
print(f"{runs} reruns         test says tied: {says_tied / runs:.0%},  naive |t| > 1.96: {naive_significant / runs:.0%}")
print(f"unrelated walks    {np.mean(null < cutoff(200)):.1%} below the right cut-off, {np.mean(null < -2.86):.1%} below -2.86")
plt.show()
