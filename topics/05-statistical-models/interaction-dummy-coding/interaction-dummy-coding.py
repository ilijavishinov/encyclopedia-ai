"""Interaction terms & dummy coding.

Turns three groups into 0/1 columns, lets every group have its own slope, and
shows that the coding changes the coefficients but never the fitted lines.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f as f_dist, t as t_dist

# --- knobs (same as on the page) ---------------------------------------
MODEL = "interaction"  # one line, parallel, interaction
CODING = "self-study"  # reference group (self-study, classroom, tutoring), "sum", or "trap" (all dummies)
CENTER = False         # subtract the mean of x first
EXTRA_SLOPE = 1.5      # true extra slope of the tutoring group
NOISE = 6.0
PER_GROUP = 20
SEED = 6

GROUPS = ["self-study", "classroom", "tutoring"]


def simulate(rng):
    group = np.repeat([0, 1, 2], PER_GROUP)
    x = rng.uniform(1, 10, len(group))
    y = np.array([40, 50, 44])[group] + np.array([3, 3, 3 + EXTRA_SLOPE])[group] * x
    return x, group, y + rng.normal(0, NOISE, len(group))


def code_table(coding):
    """One row per group: the numbers that stand for it in the design matrix."""
    if coding == "trap":
        return np.eye(3), GROUPS
    if coding == "sum":                    # the last group gets -1 everywhere
        return np.array([[1, 0], [0, 1], [-1, -1]]), GROUPS[:2]
    keep = [g for g in range(3) if GROUPS[g] != coding]
    return np.eye(3)[:, keep], [GROUPS[g] for g in keep]


def design(x, group, model, coding):
    codes, names = code_table(coding)
    C, columns, labels = codes[group], [np.ones_like(x), x], ["intercept", "hours"]
    if model != "one line":
        columns += list(C.T)               # shifts the line of a group
        labels += names
    if model == "interaction":
        columns += list((C * x[:, None]).T)   # tilts the line of a group
        labels += ["hours x " + name for name in names]
    return np.column_stack(columns), labels


def least_squares(X, y):
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=1e-10)   # smallest solution if it is not unique
    return beta, ((y - X @ beta)**2).sum(), rank


# --- compute ------------------------------------------------------------
x, group, y = simulate(np.random.default_rng(SEED))
origin = x.mean() if CENTER else 0.0
X, labels = design(x - origin, group, MODEL, CODING)
beta, rss, rank = least_squares(X, y)
df = len(y) - rank
unique = rank == X.shape[1]
half_width = (t_dist.ppf(0.975, df) * np.sqrt(rss / df * np.diag(np.linalg.inv(X.T @ X)))
              if unique else np.zeros(len(beta)))

# do the slopes differ? compare the parallel model with the interaction model
rss_parallel = least_squares(design(x, group, "parallel", GROUPS[0])[0], y)[1]
rss_full = least_squares(design(x, group, "interaction", GROUPS[0])[0], y)[1]
F = (rss_parallel - rss_full) / 2 / (rss_full / (len(y) - 6))
p_value = f_dist.sf(F, 2, len(y) - 6)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.5, 1], layout="constrained")
g = np.linspace(0, 10.3, 50)
for k, name in enumerate(GROUPS):
    mine = group == k
    top.plot(x[mine], y[mine], "o", ms=4.5, alpha=0.75, color=f"C{k}")
    line = design(g - origin, np.full(50, k), MODEL, CODING)[0] @ beta
    top.plot(g, line, color="k" if MODEL == "one line" else f"C{k}", lw=2.5, label=name)
top.axvline(origin, color="0.5", ls=":", label="where x counts as 0")
top.set(title=f"model: {MODEL}", xlabel="hours of study per week", ylabel="exam score")
top.legend()

rows = np.arange(len(beta))[::-1]
bottom.errorbar(beta, rows, xerr=half_width, fmt="o", color="C6", lw=2.5)
for b, w, row in zip(beta, half_width, rows):
    bottom.annotate(f"{b:.2f}", (b + w, row), xytext=(8, -4), textcoords="offset points")
bottom.axvline(0, color="0.5", lw=1)
bottom.set(title=f"coefficients ± 95% interval, coding: {CODING}" + ("" if unique else " (NOT UNIQUE)"),
           yticks=rows, yticklabels=labels, ylim=(-0.6, len(beta) - 0.4))
bottom.margins(x=0.12)

for label, b, w in zip(labels, beta, half_width):
    print(f"{label:<19} {b:7.2f}" + (f"  ± {w:.2f}" if unique else "   (one of infinitely many solutions)"))
print(f"R² = {1 - rss / ((y - y.mean())**2).sum():.3f}, residual sum of squares = {rss:.1f}")
print(f"{X.shape[1]} columns, rank {rank}")
print(f"F-test for different slopes: F = {F:.2f}, p = {p_value:.4f}")
plt.show()
