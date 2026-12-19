"""Mixed-effects (multilevel) models.

Repeated reaction times of sleep-deprived people: gives everybody their own line,
but lets the group steady the lines of those with little data. Fitted by EM.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as t_dist

# --- knobs (same as on the page) ---------------------------------------
PEOPLE = 12
SD_SLOPE = 6.0          # how much slopes differ between people (ms per day)
SD_LEVEL = 25.0         # how much levels differ (ms)
NOISE = 25.0            # noise within a person (ms)
RANDOM_SLOPE = True     # False = random intercept only
UNEVEN = True           # every third person dropped out after 3 days
SELECTED = 2            # person shown in the top plot
STUDIES = 200           # repeated studies for the coverage check
SEED = 5
AVERAGE = np.array([260.0, 10.0])   # true average level on day 0 and slope
MID = 4.5                           # days are centred here


def simulate(rng):
    """A list of (X, y, true coefficients), one entry per person. Columns of X: 1, day - 4.5."""
    data = []
    for j in range(PEOPLE):
        level, slope = AVERAGE + rng.normal(size=2) * [SD_LEVEL, SD_SLOPE]
        days = np.arange(3 if UNEVEN and j % 3 == 2 else 10)
        y = level + slope * days + rng.normal(0, NOISE, len(days))
        data.append((np.column_stack([np.ones(len(days)), days - MID]), y,
                     np.array([level + MID * slope, slope])))
    return data


def fit_mixed(data, random_slope, iterations):
    """REML by the EM algorithm, working only with each person's X'X, X'y and y'y."""
    XX, Xy = np.array([X.T @ X for X, _, _ in data]), np.array([X.T @ y for X, y, _ in data])
    yy, n = np.array([y @ y for _, y, _ in data]), sum(len(y) for _, y, _ in data)
    mask = np.array([[1, random_slope], [random_slope, random_slope]], float)
    Psi, s2, eye = np.diag([600.0, 40.0]) * mask, 600.0, np.eye(2)
    for _ in range(iterations):
        D = np.linalg.inv(Psi @ XX / s2 + eye) @ Psi           # uncertainty of each person's deviation
        # average line: generalized least squares with correlated measurements within a person
        cov_beta = np.linalg.inv((XX / s2 - XX @ D @ XX / s2**2).sum(0))
        beta = cov_beta @ (Xy / s2 - np.einsum("jab,jbc,jc->ja", XX, D, Xy) / s2**2).sum(0)
        b = np.einsum("jab,jb->ja", D, Xy - XX @ beta) / s2    # predicted deviations (BLUPs)
        A = D @ XX / s2
        keep = eye - A
        # re-estimate the spread between people and the noise, including what we are still unsure about
        Psi = (b[:, :, None] * b[:, None, :] + D + A @ cov_beta @ A.transpose(0, 2, 1)).mean(0) * mask
        line = beta + b
        rss = yy - 2 * (line * Xy).sum(1) + np.einsum("ja,jab,jb->j", line, XX, line)
        unsure = np.einsum("jab,jba->j", XX, D + keep @ cov_beta @ keep.transpose(0, 2, 1))
        s2 = (rss + unsure).sum() / n
    return beta, np.sqrt(cov_beta[1, 1]), b, Psi, s2


def fit_pooled(data):
    """One line through everything, pretending that all measurements are independent."""
    X, y = np.vstack([d[0] for d in data]), np.concatenate([d[1] for d in data])
    beta, rss = np.linalg.lstsq(X, y, rcond=None)[:2]
    return beta, np.sqrt(rss[0] / (len(y) - 2) * np.linalg.inv(X.T @ X)[1, 1]), len(y)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
data = simulate(rng)
truth = np.array([d[2] for d in data])
pooled, pooled_se, _ = fit_pooled(data)
separate = np.array([np.linalg.lstsq(X, y, rcond=None)[0] for X, y, _ in data])
beta, se, b, Psi, s2 = fit_mixed(data, RANDOM_SLOPE, 400)
mixed = beta + b

# repeat the study: how often does the 95% interval for the average slope contain the truth?
hits = np.zeros(3)
for _ in range(STUDIES):
    new = simulate(rng)
    slope0, se0, n = fit_pooled(new)
    intercept_only, with_slope = fit_mixed(new, False, 60), fit_mixed(new, True, 120)
    for k, (estimate, error, df) in enumerate([(slope0[1], se0, n - 2),
                                               (intercept_only[0][1], intercept_only[1], n - PEOPLE - 1),
                                               (with_slope[0][1], with_slope[1], PEOPLE - 1)]):
        hits[k] += abs(estimate - AVERAGE[1]) <= t_dist.ppf(0.975, df) * error

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["shrink", "coverage"]], figsize=(9, 8),
                             height_ratios=[1.2, 1],
                             width_ratios=[1.5, 1], layout="constrained")
for X, y, _ in data:
    ax["data"].plot(X[:, 1] + MID, y, "o-", color="0.75", ms=2.5, lw=0.8)
X, y, _ = data[SELECTED]
ax["data"].plot(X[:, 1] + MID, y, "o", ms=8, label=f"selected person, {len(y)} days")
g = np.array([0, 9])
for line, style, color, name in [(pooled, "--", "k", "one line for everybody"),
                                 (separate[SELECTED], "-", "C1", "this person's data only"),
                                 (mixed[SELECTED], "-", "C6", "mixed model"),
                                 (truth[SELECTED], ":", "C2", "truth")]:
    ax["data"].plot(g, line[0] + line[1] * (g - MID), style, color=color, lw=2.5, label=name)
ax["data"].set(xlabel="days with too little sleep", ylabel="reaction time (ms)")
ax["data"].legend(loc="upper left", ncols=2)

for start, end in zip(separate, mixed):
    ax["shrink"].annotate("", end, start, arrowprops=dict(arrowstyle="->", color="0.5"))
ax["shrink"].plot(*separate.T, "o", color="C1", label="separate fits")
ax["shrink"].plot(*mixed.T, "o", color="C6", label="mixed model")
ax["shrink"].plot(*beta, "kx", ms=10, mew=2.5, label="average line")
ax["shrink"].set(title="shrinkage toward the average", xlabel="level on day 4.5 (ms)",
                 ylabel="slope (ms/day)")
ax["shrink"].legend()

bars = ax["coverage"].bar(["ignore\npeople", "random\nintercept", "+ random\nslope"], hits / STUDIES,
                          color=["0.5", "C4", "C6"])
ax["coverage"].bar_label(bars, fmt="{:.0%}", label_type="center")
ax["coverage"].axhline(0.95, color="k", ls="--")
ax["coverage"].set(title=f"coverage of 95% intervals, {STUDIES} studies")


def line_error(lines):
    """Typical distance (ms) between a person's estimated and true line over the ten days."""
    gap = lines - truth
    return np.sqrt(np.mean((gap[:, :1] + gap[:, 1:] * (np.arange(10) - MID))**2))


print(f"error of a person's line  one for all {line_error(pooled[None]):.1f} ms, "
      f"separate {line_error(separate):.1f} ms, mixed {line_error(mixed):.1f} ms")
print(f"average slope             {beta[1]:.1f} ± {se:.2f} (true {AVERAGE[1]:g}); "
      f"ignoring people: {pooled[1]:.1f} ± {pooled_se:.2f}")
print(f"estimated sd              slopes {Psi[1, 1]**0.5:.1f}, noise {s2**0.5:.1f}")
print(f"ICC at day 4.5            {Psi[0, 0] / (Psi[0, 0] + s2):.2f}")
plt.show()
