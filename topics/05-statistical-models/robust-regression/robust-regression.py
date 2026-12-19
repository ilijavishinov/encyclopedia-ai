"""Robust regression: Huber, Tukey and RANSAC.

Fits one line to data with outliers in five ways and compares the slopes.
Least squares is pulled away by the outliers; the robust methods limit or remove their pull.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
HUBER_DELTA = 1.345  # scaled residual where Huber's loss turns from quadratic to linear
TUKEY_C = 4.685      # scaled residual beyond which Tukey's loss is flat
OUTLIERS = "y"       # none, y (8 points far above the line), lev (7 points far to the right)
SEED = 12

TRUE_LINE = (1.0, 0.6)  # intercept, slope
rng = np.random.default_rng(SEED)


def huber_loss(u):
    a = np.abs(u)
    return np.where(a <= HUBER_DELTA, u**2 / 2, HUBER_DELTA * a - HUBER_DELTA**2 / 2)


def tukey_loss(u):
    inside = np.clip(1 - (u / TUKEY_C) ** 2, 0, None)
    return TUKEY_C**2 / 6 * (1 - inside**3)


# the weight of a point in weighted least squares is w(u) = rho'(u) / u
def huber_weight(u):
    return HUBER_DELTA / np.maximum(np.abs(u), HUBER_DELTA)


def tukey_weight(u):
    return np.clip(1 - (u / TUKEY_C) ** 2, 0, None) ** 2


def weighted_least_squares(x, y, w):
    X = np.c_[np.ones_like(x), x]
    return np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))


def irls(x, y, weight, start):
    """Iteratively reweighted least squares: residuals -> weights -> new fit -> new residuals ..."""
    b = start
    for _ in range(50):
        r = y - b[0] - b[1] * x
        scale = np.median(np.abs(r)) / 0.6745   # MAD: a spread estimate that ignores outliers
        b = weighted_least_squares(x, y, weight(r / scale))
    return b


def theil_sen(x, y):
    """Median of the slopes over all pairs of points, then the median intercept."""
    i, j = np.triu_indices(len(x), 1)
    slope = np.median((y[j] - y[i]) / (x[j] - x[i]))
    return np.array([np.median(y - slope * x), slope])


def ransac(x, y, trials=300, tolerance=1.2):
    """Lines through random pairs of points; keep the one that most points agree with, then refit."""
    best = np.zeros(len(x), bool)
    for _ in range(trials):
        i, j = rng.choice(len(x), 2, replace=False)
        slope = (y[j] - y[i]) / (x[j] - x[i])
        agree = np.abs(y - y[i] - slope * (x - x[i])) < tolerance
        if agree.sum() > best.sum():
            best = agree
    return weighted_least_squares(x, y, best.astype(float)), best.sum()


# --- data and fits ------------------------------------------------------
x_good = rng.uniform(0, 8, 40)
y_good = TRUE_LINE[0] + TRUE_LINE[1] * x_good + rng.normal(0, 0.5, 40)
x_bad, y_bad = {
    "none": (np.array([]), np.array([])),
    "y": (rng.uniform(0, 8, 8), rng.uniform(7, 9, 8)),
    "lev": (rng.normal(11, 0.4, 7), rng.normal(-1, 0.4, 7)),
}[OUTLIERS]
x, y = np.r_[x_good, x_bad], np.r_[y_good, y_bad]

ols = weighted_least_squares(x, y, np.ones_like(x))
huber = irls(x, y, huber_weight, ols)
tukey = irls(x, y, tukey_weight, huber)   # not convex, so it starts from the Huber fit
ransac_line, inliers = ransac(x, y)
fits = [("OLS", ols, "0.6", "--"), ("Huber", huber, "C1", "-"), ("Tukey bisquare", tukey, "C2", "-"),
        ("Theil–Sen", theil_sen(x, y), "C4", ":"), ("RANSAC", ransac_line, "C3", "-.")]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["loss", "weight"]], figsize=(9, 8),
                             height_ratios=[2.2, 1], layout="constrained")
ends = np.array([-0.5, 12.5])
ax["fit"].scatter(x_good, y_good, s=22, color="C0")
ax["fit"].scatter(x_bad, y_bad, s=34, color="C7", label="outliers" if len(x_bad) else None)
for name, b, color, dash in fits:
    ax["fit"].plot(ends, b[0] + b[1] * ends, color=color, ls=dash, lw=2.2, label=f"{name}, slope {b[1]:.2f}")
ax["fit"].plot(ends, TRUE_LINE[0] + TRUE_LINE[1] * ends, "k:", lw=1, label=f"truth, slope {TRUE_LINE[1]:.2f}")
ax["fit"].set(title="five lines through the same points", xlabel="x", ylabel="y", xlim=ends, ylim=(-3, 11))
ax["fit"].legend(loc="lower left" if OUTLIERS != "lev" else "upper left", ncols=2)

u = np.linspace(-6, 6, 400)
losses = u**2 / 2, huber_loss(u), tukey_loss(u)
weights = np.ones_like(u), huber_weight(u), tukey_weight(u)
styles = [("squared (OLS)", "0.6", "--"), ("Huber", "C1", "-"), ("Tukey", "C2", "-")]
for key, title, curves in [("loss", "loss ρ(u)", losses), ("weight", "weight w(u) in the next fit", weights)]:
    for curve, (name, color, dash) in zip(curves, styles):
        ax[key].plot(u, curve, color=color, ls=dash, lw=2, label=name)
    ax[key].set(title=title, xlabel="u = residual / robust scale")
ax["loss"].set_ylim(0, 6)
ax["loss"].legend(loc="upper center")

print(f"true slope              {TRUE_LINE[1]:.3f}")
for name, b, *_ in fits:
    print(f"{name + ' slope':<24}{b[1]:.3f}")
print(f"RANSAC inliers          {inliers} / {len(x)}")
plt.show()
