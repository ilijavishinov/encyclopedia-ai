"""Stacking & blending: learn how much to trust each model.

Five simple regression models are combined with weights learned from out-of-fold predictions
(stacking), from a held-out quarter (blending) or, wrongly, from their own training rows (naive).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls

# --- knobs (same as on the page) ---------------------------------------
SHOW = "stacking"     # combination drawn in the top plot: stacking, blending, naive
META = "nonnegative"  # nonnegative, sum to one, least squares
N = 80                # training rows
FOLDS = 5
NOISE = 0.2
SEED = 4
REPEATS = 100         # training sets behind the error bars (200 on the page)

rng = np.random.default_rng(SEED)
grid = np.linspace(0.0025, 0.9975, 200)
truth = lambda x: 1.2 * x + 0.9 * (x > 0.4) + 0.3 * np.sin(20 * x)   # a trend, a jump and some detail


# --- base models: fit(x, y) returns a prediction function -------------------
def line(x, y):
    coef = np.polyfit(x, y, 1)
    return lambda t: np.polyval(coef, t)


def smoother(x, y, width=0.06):
    def predict(t):
        w = np.exp(-(((t[:, None] - x) / width) ** 2) / 2) + 1e-12
        return w @ y / w.sum(axis=1)
    return predict


def tree(x, y, depth=3, min_rows=3):
    order = np.argsort(x)
    x, y = x[order], y[order]
    cuts, values = [], []

    def grow(a, b, d):
        i = np.arange(a + min_rows, b - min_rows + 1)
        if d < depth and len(i):
            left, right = total[i] - total[a], total[b] - total[i]
            gain = left**2 / (i - a) + right**2 / (b - i)
            k = i[gain.argmax()]
            grow(a, k, d + 1)
            cuts.append((x[k - 1] + x[k]) / 2)
            grow(k, b, d + 1)
        else:
            values.append((total[b] - total[a]) / (b - a))

    total = np.r_[0, y.cumsum()]
    grow(0, len(x), 0)
    return lambda t: np.array(values)[np.searchsorted(cuts, t)]


def nearest(x, y):
    return lambda t: y[abs(t[:, None] - x).argmin(axis=1)]


def cubic(x, y):
    coef = np.polyfit(x, y, 3)
    return lambda t: np.polyval(coef, t)


MODELS = {"straight line": line, "smoother": smoother, "small tree": tree,
          "1-nearest neighbour": nearest, "cubic": cubic}


# --- the meta-model ---------------------------------------------------------
def learn_weights(Z, y):
    """Weights w that make Z @ w closest to y. Z has one column of predictions per base model."""
    if META == "least squares":
        return np.linalg.lstsq(Z, y, rcond=None)[0]
    if META == "sum to one":                   # a very heavy extra row enforces sum(w) = 1
        Z, y = np.vstack([Z, np.full(Z.shape[1], 1e4)]), np.r_[y, 1e4]
    return nnls(Z, y)[0]


def combine(x, y):
    """Predictions of the base models and of every way to combine them on the grid."""
    fit_all = lambda rows: [fit(x[rows], y[rows]) for fit in MODELS.values()]
    table = lambda models, t: np.column_stack([f(t) for f in models])
    everything, fold = np.arange(N), np.arange(N) % FOLDS

    out_of_fold = np.empty((N, len(MODELS)))   # every row is predicted by models that never saw it
    for v in range(FOLDS):
        out_of_fold[fold == v] = table(fit_all(fold != v), x[fold == v])
    full = fit_all(everything)
    held_out = everything < max(3, round(N / 4))
    part = fit_all(~held_out)

    weights = {"naive": learn_weights(table(full, x), y),
               "blending": learn_weights(table(part, x[held_out]), y[held_out]),
               "stacking": learn_weights(out_of_fold, y)}
    base = table(full, grid)
    winner = ((out_of_fold - y[:, None]) ** 2).mean(axis=0).argmin()
    curves = dict(zip(MODELS, base.T))
    curves["equal average"] = base.mean(axis=1)
    curves["best by cross-validation"] = base[:, winner]
    curves["naive"] = base @ weights["naive"]
    curves["blending"] = table(part, grid) @ weights["blending"]
    curves["stacking"] = base @ weights["stacking"]
    return curves, weights


def make_data():
    x = rng.uniform(size=N)
    return x, truth(x) + rng.normal(0, NOISE, N)


# --- compute ------------------------------------------------------------
x, y = make_data()
curves, weights = combine(x, y)
errors = []
for _ in range(REPEATS):
    many, _ = combine(*make_data())
    errors.append([np.mean((c - truth(grid)) ** 2) for c in many.values()])
errors = np.array(errors)
mean_error = dict(zip(curves, errors.mean(axis=0)))
m = len(MODELS)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(8.5, 9.5), height_ratios=[1.5, 1, 1.4], layout="constrained")
ax[0].scatter(x, y, s=9, color="0.6")
for (name, color) in zip(MODELS, ["C3", "C2", "C1", "C7", "C6"]):
    ax[0].plot(grid, curves[name], color, lw=1, alpha=0.8, label=name)
ax[0].plot(grid, truth(grid), "k--", label="truth")
ax[0].plot(grid, curves[SHOW], "C0", lw=3, label=SHOW)
ax[0].set(title="one training set", xlabel="x", ylabel="y")
ax[0].legend(ncols=2)
for i, (name, color) in enumerate([("naive", "C7"), ("blending", "C3"), ("stacking", "C0")]):
    ax[1].bar(np.arange(m) + 0.27 * (i - 1), weights[name], 0.24, color=color, label=name)
ax[1].set(title="learned weights", xticks=range(m), xticklabels=MODELS)
ax[1].legend()
colors = ["0.7"] * m + ["C2", "C6", "C7", "C3", "C0"]
bars = ax[2].barh(list(mean_error), mean_error.values(), color=colors)
ax[2].bar_label(bars, fmt="%.4f", padding=3, fontsize=8.5)
ax[2].set(title=f"error against the truth, average of {REPEATS} training sets",
          xlim=(0, 4 * np.median(errors.mean(axis=0))))
ax[2].invert_yaxis()

for name in ("stacking", "blending", "naive"):
    used = ", ".join(f"{k} {w:.2f}" for k, w in zip(MODELS, weights[name]) if abs(w) > 0.005)
    print(f"{name:<9} weights {used}; average error {mean_error[name]:.4f}")
best = min(MODELS, key=mean_error.get)
print(f"best single model: {best}, {mean_error[best]:.4f}; equal average {mean_error['equal average']:.4f}")
wins = np.mean(errors[:, -1] < errors[:, :m].min(axis=1))
print(f"stacking beats every base model in {wins:.0%} of training sets")
plt.show()
