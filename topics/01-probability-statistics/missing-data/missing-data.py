"""Missing data: MCAR, MAR, MNAR and four ways to handle the gaps.

Simulates surveys in which some incomes are missing for a known reason, repairs them in four ways, and
checks over many surveys whether each repair finds the true answer.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import expit

# --- knobs (same as on the page) ---------------------------------------
MECHANISM = "MAR"        # MCAR (pure chance), MAR (older people skip), MNAR (high earners skip)
MISSING = 0.36           # share of incomes that are missing (0.05 to 0.7)
STRENGTH = 2.0           # how strongly age or income drives the gaps (0 to 4)
CORRELATION = 0.6        # between age and income
SHOWN = "multiple imputation"   # repair shown in the scatter plot: any key of METHODS
N, SURVEYS, COPIES = 300, 200, 10
SEED = 1

rng = np.random.default_rng(SEED)
AGE, INCOME = (45, 12), (50, 12)      # true mean and SD

# choose the intercept so that the average probability of a gap equals MISSING
z = np.linspace(-6, 6, 2001)
weight = stats.norm.pdf(z) * (z[1] - z[0])
offset = brentq(lambda a: weight @ expit(a + STRENGTH * z) - MISSING, -30, 30)


def survey():
    """Ages, true incomes, and which incomes were actually reported."""
    age = rng.normal(size=N)
    income = CORRELATION * age + np.sqrt(1 - CORRELATION**2) * rng.normal(size=N)
    driver = {"MCAR": None, "MAR": age, "MNAR": income}[MECHANISM]
    p_missing = np.full(N, MISSING) if driver is None else expit(offset + STRENGTH * driver)
    seen = rng.random(N) >= p_missing
    return AGE[0] + AGE[1] * age, INCOME[0] + INCOME[1] * income, seen


def estimates(x, y):
    """Mean, SD, correlation, and the usual standard error of the mean."""
    return np.array([y.mean(), y.std(ddof=1), np.corrcoef(x, y)[0, 1], y.std(ddof=1) / np.sqrt(len(y))])


def fill_mean(x, y, seen):
    return np.where(seen, y, y[seen].mean())


def fill_prediction(x, y, seen, noisy=False):
    """Regression of income on age, fitted to the complete rows. noisy=True: one plausible random fill."""
    xs, ys = x[seen], y[seen]
    n, centre = len(xs), xs.mean()
    sxx = ((xs - centre)**2).sum()
    slope, level = (xs - centre) @ ys / sxx, ys.mean()
    sigma = 0
    if noisy:            # the fitted line itself is uncertain: draw a plausible one first
        rss = ((ys - level - slope * (xs - centre))**2).sum()
        sigma = np.sqrt(rss / rng.chisquare(n - 2))
        level, slope = level + rng.normal(0, sigma / np.sqrt(n)), slope + rng.normal(0, sigma / np.sqrt(sxx))
    prediction = level + slope * (x - centre) + sigma * rng.normal(size=len(x))
    return np.where(seen, y, prediction)


def once(fill):
    """Treat the filled values as if they were real data."""
    def method(x, y, seen):
        mean, sd, r, se = estimates(x, fill(x, y, seen))
        return mean, sd, r, 1.96 * se
    return method


def complete_cases(x, y, seen):
    mean, sd, r, se = estimates(x[seen], y[seen])
    return mean, sd, r, 1.96 * se


def multiple_imputation(x, y, seen):
    """Rubin's rules: average the copies, and add their disagreement to the variance."""
    q = np.array([estimates(x, fill_prediction(x, y, seen, noisy=True)) for _ in range(COPIES)])
    within, between = np.mean(q[:, 3]**2), (1 + 1 / COPIES) * q[:, 0].var(ddof=1)
    dof = (COPIES - 1) * (1 + within / between)**2
    return *q[:, :3].mean(0), stats.t.ppf(0.975, dof) * np.sqrt(within + between)


METHODS = {"complete cases": (complete_cases, None), "fill with the mean": (once(fill_mean), fill_mean),
           "fill with the prediction": (once(fill_prediction), fill_prediction),
           "multiple imputation": (multiple_imputation, lambda *d: fill_prediction(*d, noisy=True))}

# --- compute ------------------------------------------------------------
x, y, seen = survey()
fill = METHODS[SHOWN][1]
filled = fill(x, y, seen) if fill else None
results = {name: [] for name in METHODS}
for _ in range(SURVEYS):
    data = survey()
    for name, (method, _) in METHODS.items():
        results[name].append(method(*data))
results = {name: np.array(v) for name, v in results.items()}      # columns: mean, SD, r, half interval
TRUTH = {"mean income": INCOME[0], "SD of income": INCOME[1], "correlation": CORRELATION}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["scatter"] * 3, list(TRUTH)], figsize=(9.5, 8), height_ratios=[1.5, 1],
                             layout="constrained")
a = ax["scatter"]
a.scatter(x[seen], y[seen], s=14, label="observed")
a.scatter(x[~seen], y[~seen], s=18, facecolor="none", edgecolor="C1", label="missing (true value)")
if filled is not None:
    a.scatter(x[~seen], filled[~seen], s=14, color="C2", label=f"filled in ({SHOWN})")
a.axhline(INCOME[0], color="k", ls="--", lw=1.2, label="true mean")
a.axhline(y[seen].mean() if filled is None else filled.mean(), color="C0" if filled is None else "C2",
          label="mean after the repair")
a.set(title=f"one survey, {MECHANISM}: {(~seen).sum()} of {N} incomes missing",
      xlabel="age (known for everybody)", ylabel="income (thousands)")
a.legend(ncols=2, loc="upper left")
for column, (key, truth) in enumerate(TRUTH.items()):
    for row, (name, color) in enumerate(zip(METHODS, ["C0", "C7", "C3", "C2"])):
        values = results[name][:, column]
        ax[key].plot(np.quantile(values, [0.025, 0.975]), [-row, -row], color=color, lw=7, alpha=0.45)
        ax[key].plot(values.mean(), -row, "o", color=color)
    ax[key].axvline(truth, color="k", ls="--", lw=1.2)
    ax[key].set(title=f"{key}, {SURVEYS} surveys", yticks=range(0, -4, -1), ylim=(-3.5, 0.5),
                yticklabels=METHODS if column == 0 else [])

print(f"{MECHANISM}, {MISSING:.0%} missing, averages over {SURVEYS} surveys")
print(f"{'':<26}{'mean':>7}{'SD':>7}{'r':>7}{'95% CI right':>15}")
print(f"{'truth':<26}{INCOME[0]:>7.1f}{INCOME[1]:>7.1f}{CORRELATION:>7.2f}")
for name, r in results.items():
    covered = np.mean(abs(r[:, 0] - INCOME[0]) < r[:, 3])
    print(f"{name:<26}{r[:, 0].mean():>7.1f}{r[:, 1].mean():>7.1f}{r[:, 2].mean():>7.2f}{covered:>15.0%}")
plt.show()
