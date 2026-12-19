"""Conformal prediction (split conformal).

Wraps a polynomial fit in intervals that cover the truth with a chosen
probability, using nothing but its errors on held-out calibration points.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ALPHA = 0.1               # allowed share of misses, 0.02 to 0.4
CALIBRATION_POINTS = 100  # 10 to 500
SCORE = "absolute"        # absolute: |y - fit|, normalised: |y - fit| / estimated error size at x
DEGREE = 5                # degree of the polynomial model, 1 to 9
SEED = 2


def sample(n, rng):
    """A wave whose noise grows from left to right."""
    x = rng.uniform(0, 3, n)
    return x, np.sin(3 * x) + 0.5 * x + rng.normal(0, 0.08 + 0.35 * (x / 3) ** 2)


def fit_polynomial(x, y, degree):
    def powers(x):
        return (x / 1.5 - 1)[:, None] ** np.arange(degree + 1)
    V = powers(x)
    w = np.linalg.solve(V.T @ V + 1e-8 * np.eye(degree + 1), V.T @ y)
    return lambda x_new: powers(x_new) @ w


def conformal_quantile(scores, alpha):
    """The ceil((n + 1)(1 - alpha))-th smallest score: the + 1 counts the new point."""
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    return np.sort(scores)[rank - 1] if rank <= n else np.inf    # too few points: infinite interval


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x_train, y_train = sample(150, rng)
model = fit_polynomial(x_train, y_train, DEGREE)

if SCORE == "normalised":    # how large are the errors near x? Fit a parabola to their logarithm
    log_error = fit_polynomial(x_train, np.log(abs(y_train - model(x_train)) + 1e-3), 2)
    size = lambda x: np.exp(log_error(x))
else:
    size = np.ones_like


def calibrate(x, y):
    scores = abs(y - model(x)) / size(x)
    return scores, conformal_quantile(scores, ALPHA)


def covered(x, y, q):
    return abs(y - model(x)) <= q * size(x)


x_cal, y_cal = sample(CALIBRATION_POINTS, rng)
scores, q = calibrate(x_cal, y_cal)
x_test, y_test = sample(2000, rng)
hit = covered(x_test, y_test, q)

# the guarantee is about the average over calibration sets, so repeat with fresh ones (same model)
repeats = []
for _ in range(200):
    _, q_new = calibrate(*sample(CALIBRATION_POINTS, rng))
    repeats.append(covered(*sample(300, rng), q_new).mean())

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), height_ratios=[2.4, 1], layout="constrained")
grid = np.linspace(0, 3, 150)
top.scatter(x_test[:400], y_test[:400], s=7, color="0.6", label="test points")
top.scatter(x_cal, y_cal, s=18, color="C1", label="calibration points")
if np.isfinite(q):
    top.fill_between(grid, model(grid) - q * size(grid), model(grid) + q * size(grid), color="C0", alpha=0.2,
                     label=f"{1 - ALPHA:.0%} conformal band")
top.plot(grid, model(grid), color="C0", lw=2.4, label=f"model: degree-{DEGREE} polynomial")
top.set(title=f"split conformal, {SCORE} score", xlabel="x", ylabel="y", xlim=(0, 3), ylim=(-2.5, 4))
top.legend(loc="upper left", ncols=2)

bottom.hist(scores, np.linspace(0, 1.05 * scores.max(), 31), color="C1", edgecolor="white")
if np.isfinite(q):
    bottom.axvline(q, color="C7", lw=2, label=f"conformal quantile q = {q:.3f}")
    bottom.legend()
bottom.set(title="calibration scores", ylabel="count",
           xlabel="|y − fit|" if SCORE == "absolute" else "|y − fit| / estimated error size")

left = x_test < 1.5
print(f"score {SCORE}, {CALIBRATION_POINTS} calibration points")
print(f"quantile q                 {q:.3f}")
print(f"target coverage            {1 - ALPHA:.0%}")
print(f"test coverage              {hit.mean():.1%}")
print(f"  quiet half (x < 1.5)     {hit[left].mean():.0%}")
print(f"  noisy half (x ≥ 1.5)     {hit[~left].mean():.0%}")
print(f"mean over 200 repeats      {np.mean(repeats):.1%} (sd {np.std(repeats):.1%})")
plt.show()
