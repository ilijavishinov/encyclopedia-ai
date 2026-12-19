"""Geometric & negative binomial: how many failures before the r-th success?

Counts the failures in simulated trials (or draws a Poisson count whose rate is itself
random, which gives the same distribution) and compares the counts with the exact formula.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
P = 0.3               # success probability per trial
R = 1                 # successes to wait for; R = 1 is the geometric distribution
GENERATOR = "trials"  # trials (count failures), mixture (Poisson with a Gamma-random rate)
SHOW_POISSON = True   # overlay a Poisson with the same mean
RUNS = 6000
SEED = 7
ROWS = 12             # experiments shown in the top panel


def nb_pmf(k, r, p):
    """(k+r-1 choose k) p^r (1-p)^k. Logs keep the factorials from overflowing."""
    return np.exp(gammaln(k + r) - gammaln(k + 1) - gammaln(r) + r * np.log(p) + k * np.log(1 - p))


def poisson_pmf(k, mean):
    return np.exp(k * np.log(mean) - mean - gammaln(k + 1))


def count_failures(rng, runs, r, p):
    """One long stream of trials, cut after every r-th success. K = failures in each piece."""
    stream = rng.random(int(1.2 * runs * r / p + 1000 / p)) < p
    ends = np.flatnonzero(stream)[r - 1::r][:runs] + 1
    starts = np.r_[0, ends[:-1]]
    pieces = [stream[a:b] for a, b in zip(starts[-ROWS:], ends[-ROWS:])]
    return ends - starts - r, pieces


def poisson_with_random_rate(rng, runs, r, p):
    """Every unit has its own rate from a Gamma(shape r, scale (1-p)/p), then a Poisson count."""
    rates = rng.gamma(r, (1 - p) / p, runs)
    return rng.poisson(rates), rates


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
if GENERATOR == "trials":
    K, pieces = count_failures(rng, RUNS, R, P)
else:
    K, rates = poisson_with_random_rate(rng, RUNS, R, P)

mean = R * (1 - P) / P
variance = mean / P                     # the same number as mean + mean**2 / R
cumulative = np.cumsum(nb_pmf(np.arange(20000), R, P))
k_max = max(np.searchsorted(cumulative, 0.995) + 1, 10)
k = np.arange(k_max + 1)

# simulated share of each k; for a wide range average over `width` neighbouring values
width = int(np.ceil((k_max + 1) / 70))
n_bins = int(np.ceil((k_max + 1) / width))
counts = np.bincount(K, minlength=n_bins * width)[:n_bins * width]
simulated = counts.reshape(n_bins, width).mean(axis=1) / RUNS
centers = np.arange(n_bins) * width + (width - 1) / 2

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), height_ratios=[1, 1.4], layout="constrained")
if GENERATOR == "trials":
    columns = min(110, max(16, int(np.ceil(1.5 * R / P))))
    cells = np.full((ROWS, columns), np.nan)
    for row, piece in zip(cells, pieces):
        row[:len(piece)] = piece[:columns]
    top.pcolormesh(np.arange(columns + 1) + 0.5, np.arange(ROWS + 1) - 0.5, cells,
                   cmap=ListedColormap(["0.82", "C0"]), vmin=0, vmax=1, edgecolor="white", lw=0.8)
    top.set(title=f"the last {ROWS} experiments (blue = success, grey = failure)", xlabel="trial")
    labels = [f"K = {v}" + (" …" if v + R > columns else "") for v in K[-ROWS:]]
else:
    top.barh(range(ROWS), rates[-ROWS:], 0.45, color="C2", alpha=0.6, label="the unit's own rate λ")
    top.plot(K[-ROWS:], range(ROWS), "o", color="C0", label="its Poisson count K")
    top.set(title=f"the last {ROWS} units", xlabel="rate λ (bar) and count K (dot)")
    top.legend()
    labels = [f"λ = {a:.1f}, K = {b}" for a, b in zip(rates[-ROWS:], K[-ROWS:])]
top.yaxis.tick_right()
top.set_yticks(range(ROWS), labels)
top.grid(False)

exact = nb_pmf(k, R, P)
name = f"exact NB(r = {R}, p = {P})"
if k_max <= 70:
    bottom.bar(k, exact, 0.8, color="C0", alpha=0.7, label=name)
else:
    bottom.fill_between(k, exact, color="C0", alpha=0.35, label=name)
if SHOW_POISSON:
    bottom.plot(k, poisson_pmf(k, mean), "C1", lw=2, label="Poisson with the same mean")
bottom.plot(centers, simulated, "k.", ms=7, label=f"simulated ({RUNS} runs)")
bottom.set(xlabel="K = failures before the r-th success", ylabel="probability", xlim=(-0.8, k_max + 0.8))
bottom.xaxis.get_major_locator().set_params(integer=True)
bottom.legend()

print(f"{'':<18}{'theory':>9}{'simulated':>11}")
print(f"{'mean of K':<18}{mean:9.2f}{K.mean():11.2f}")
print(f"{'variance of K':<18}{variance:9.2f}{K.var(ddof=1):11.2f}")
print(f"{'variance / mean':<18}{1 / P:9.2f}{K.var(ddof=1) / K.mean():11.2f}   (a Poisson has 1)")
if R == 1 and (K >= 3).any():           # having waited 3 trials changes nothing about the rest
    print(f"memoryless: P(K>=5 | K>=3) = {(K >= 5).sum() / (K >= 3).sum():.3f},  "
          f"P(K>=2) = {(K >= 2).mean():.3f},  theory {(1 - P)**2:.3f}")
plt.show()
