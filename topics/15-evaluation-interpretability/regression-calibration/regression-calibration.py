"""Calibration for regression: reliable predicted quantiles.

Checks whether predicted quantiles keep their promise, overall and per group,
and repairs the average with a monotone map learned on separate data.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
SPREAD = 0.6                # model's sigma = SPREAD x the right one, 0.3 .. 2 (below 1 = overconfident)
HETEROSCEDASTICITY = 1.0    # how strongly the noise of the data grows with x, 0 .. 1
MODEL_SIGMA = "constant"    # constant (ignores x) or depends on x
RECALIBRATE = False         # True: apply the map learned on the calibration set
N_CALIBRATION, N_TEST = 600, 1200
SEED = 89
LEVELS = np.arange(1, 20) / 20


def mean(x):
    return 3 + 0.5 * x + np.sin(x)


def noise_sigma(x):
    return 0.4 + HETEROSCEDASTICITY * 0.25 * x


def simulate(rng):
    """Calibration set and test set, each as (x, y)."""
    sets = []
    for n in (N_CALIBRATION, N_TEST):
        x = rng.uniform(0, 10, n)
        sets.append((x, mean(x) + noise_sigma(x) * rng.normal(size=n)))
    return sets


# --- compute ------------------------------------------------------------
(x_cal, y_cal), (x, y) = simulate(np.random.default_rng(SEED))
average_sigma = np.sqrt(np.mean(noise_sigma(x) ** 2))


def model_sigma(x):
    return SPREAD * (noise_sigma(x) if MODEL_SIGMA == "depends on x" else np.full(np.shape(x), average_sigma))


def pit(x, y):
    """Predicted CDF at the outcome: the quantile level at which the outcome landed."""
    return norm.cdf((y - mean(x)) / model_sigma(x))


# The map R: promised level -> observed frequency on the calibration set. This is the empirical CDF
# of the PIT values. It never decreases, so it is already the isotonic fit.
pit_cal = np.sort(pit(x_cal, y_cal))


def recalibrate(level):
    return np.searchsorted(pit_cal, level, "right") / N_CALIBRATION


def raw_level(level):
    """The other direction: which quantile must the model report so that it holds `level` in reality?"""
    if not RECALIBRATE:
        return level
    first = np.searchsorted(np.arange(1, N_CALIBRATION + 1) / N_CALIBRATION, level)
    return np.clip(pit_cal[first], 1e-15, 1 - 1e-15)     # never exactly 0 or 1


def predicted_quantile(x, level):
    return mean(x) + model_sigma(x) * norm.ppf(raw_level(level))


u = recalibrate(pit(x, y)) if RECALIBRATE else pit(x, y)
groups = {"all test cases": np.full(N_TEST, True), "x < 5 (low noise)": x < 5, "x ≥ 5 (high noise)": x >= 5}
curves = {name: np.array([np.mean(u[g] <= p) for p in LEVELS]) for name, g in groups.items()}
errors = {name: np.mean(abs(c - LEVELS)) for name, c in curves.items()}
outside = (y < predicted_quantile(x, 0.05)) | (y > predicted_quantile(x, 0.95))
grid = np.linspace(0, 10, 80)
low, high = predicted_quantile(grid, 0.05), predicted_quantile(grid, 0.95)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 9.5), layout="constrained", height_ratios=[1.3, 1])
top.plot([0, 1], [0, 1], "--", color="0.7", lw=1.4, label="perfect calibration")
for (name, curve), color, style in zip(curves.items(), ["C0", "C2", "C6"], ["o-", "--", "--"]):
    top.plot(np.r_[0, LEVELS, 1], np.r_[0, curve, 1], style, color=color, ms=4, lw=2,
             label=f"{name}: error {errors[name]:.3f}")
top.text(0.97, 0.04, "flatter than the diagonal = overconfident", ha="right", fontsize=9, color="0.4")
top.text(0.97, 0.09, "steeper = underconfident", ha="right", fontsize=9, color="0.4")
top.set(title="reliability of the predicted quantiles" + (" (recalibrated)" if RECALIBRATE else ""),
        xlabel="promised quantile level p", ylabel="observed frequency of y ≤ predicted quantile",
        xlim=(0, 1), ylim=(0, 1))
top.legend(loc="upper left")

show = np.arange(N_TEST) < 400                  # enough points to see the pattern
bottom.fill_between(grid, low, high, color="C0", alpha=0.2, label="predicted 5–95% band")
bottom.plot(grid, mean(grid), "k", lw=1.5, label="predicted median")
bottom.scatter(x[show & ~outside], y[show & ~outside], s=6, color="0.5")
bottom.scatter(x[show & outside], y[show & outside], s=12, color="C7", label="outside (should be 10%)")
bottom.set(title=f"{outside.mean():.0%} of the outcomes fall outside the 5–95% band",
           xlabel="x", ylabel="y", xlim=(0, 10))
bottom.legend(loc="upper left")

for name, error in errors.items():
    print(f"calibration error, {name:<19} {error:.3f}")
print(f"outside the 5–95% band                 {outside.mean():.1%}")
print(f"sharpness: mean width of the band      {np.mean(high - low):.3f}")
plt.show()
