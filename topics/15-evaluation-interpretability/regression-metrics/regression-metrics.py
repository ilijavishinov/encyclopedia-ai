"""Regression metrics: MAE, RMSE and R².

Scores four simple models on one dataset and shows which errors each metric listens to. Add an
outlier to see RMSE react strongly and MAE only mildly.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NOISE = "normal"     # normal, heavy (Student t), skew (exponential)
MODEL = "ols"        # ols, lad, bias, mean: the model shown in the figure
OUTLIER = False      # True: move one point up by 14
SEED = 8
N = 40

NAMES = {
    "ols": "least-squares line (minimizes RMSE)",
    "lad": "least-absolute-deviation line (minimizes MAE)",
    "bias": "least squares + 1 (biased)",
    "mean": "predict the mean of y",
}


def make_data(rng):
    x = rng.uniform(0, 10, N)
    if NOISE == "normal":
        noise = rng.normal(0, 1.2, N)
    elif NOISE == "heavy":     # Student t with 2.5 degrees of freedom
        noise = 0.85 * rng.standard_t(2.5, N)
    else:                      # many small negative errors, a few large positive ones; mean 0
        noise = 1.2 * (rng.exponential(1, N) - 1)
    y = 2 + 0.8 * x + noise
    if OUTLIER:
        y[7] += 14
    return x, y


def weighted_line(x, y, w):
    """Intercept and slope that minimise sum(w * (y - a - b x)²)."""
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    b = np.sum(w * (x - mx) * (y - my)) / np.sum(w * (x - mx) ** 2)
    return my - b * mx, b


def fit(model, x, y):
    if model == "mean":
        return y.mean(), 0.0
    a, b = weighted_line(x, y, np.ones(N))
    if model == "lad":         # |e| = e² / |e|: repeat least squares with weights 1/|e| until it settles
        for _ in range(60):
            a, b = weighted_line(x, y, 1 / np.maximum(1e-4, abs(y - a - b * x)))
    return (a + 1, b) if model == "bias" else (a, b)


def metrics(y, prediction):
    e = y - prediction
    return {"MAE": abs(e).mean(),
            "RMSE": np.sqrt((e**2).mean()),
            "R²": 1 - (e**2).sum() / ((y - y.mean()) ** 2).sum(),
            "median |e|": np.median(abs(e)),
            "bias": e.mean()}


# --- compute ------------------------------------------------------------
x, y = make_data(np.random.default_rng(SEED))
a, b = fit(MODEL, x, y)
prediction = a + b * x
size = np.sort(abs(y - prediction))[::-1]      # errors, largest first

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), height_ratios=[1.3, 1], layout="constrained")
top.vlines(x, prediction, y, color="C1", lw=1.6, label="errors")
top.plot([0, 10], [a, a + 10 * b], "C0", lw=2.5, label=NAMES[MODEL])
top.plot(x, y, "o", color="0.35", ms=5)
top.axhline(y.mean(), color="0.6", ls="--", label="mean of y (the R² baseline)")
top.set(title=", ".join(f"{k} = {v:.2f}" for k, v in list(metrics(y, prediction).items())[:3]),
        xlabel="x", ylabel="y", xlim=(0, 10))
top.legend(loc="upper left", frameon=True, edgecolor="none")

count = np.arange(N + 1)
for values, color, name in [(size, "C0", "share of Σ|e| (MAE)"), (size**2, "C1", "share of Σe² (MSE)")]:
    bottom.plot(count, np.r_[0, np.cumsum(values)] / values.sum(), color=color, lw=2.4, label=name)
bottom.plot([0, N], [0, 1], "--", color="0.6", label="if all errors were equal")
bottom.set(title="how much of the total comes from the largest errors", xlabel="k largest errors", ylabel="share of the total")
bottom.yaxis.set_major_formatter("{x:.0%}")
bottom.legend(loc="lower right")

print(f"{NOISE} noise, {N} points{', one outlier' if OUTLIER else ''}")
print(f"{'model':<7}{'MAE':>8}{'RMSE':>8}{'R²':>8}{'median |e|':>12}{'bias':>8}{'RMSE/MAE':>10}")
for model in NAMES:
    intercept, slope = fit(model, x, y)
    m = {name: round(value, 6) + 0.0 for name, value in metrics(y, intercept + slope * x).items()}   # no "-0.00"
    print(f"{model:<7}{m['MAE']:>8.3f}{m['RMSE']:>8.3f}{m['R²']:>8.3f}{m['median |e|']:>12.3f}{m['bias']:>8.2f}"
          f"{m['RMSE'] / m['MAE']:>10.3f}")
print(f"\nlargest error: {size[0] / size.sum():.0%} of the MAE, {size[0] ** 2 / (size**2).sum():.0%} of the MSE (model {MODEL})")
plt.show()
