"""Errors-in-variables & Deming regression.

Measures both x and y with noise, shows how ordinary least squares flattens the
slope, and repairs it by sharing the blame between the two axes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NOISE_X = 1.2
NOISE_Y = 1.2
BETA = 1.0           # true slope
ASSUMED_RATIO = 1.0  # noise ratio you assume / true ratio (1 = you know the instruments)
N = 60
SEED = 4
SPREAD, CENTER, STUDIES = 2.0, 5.0, 1500   # sd and mean of the true x values; repeated studies

delta = ASSUMED_RATIO * NOISE_Y**2 / max(NOISE_X, 0.01)**2


def measure(shape, rng):
    """True positions lie exactly on a line through (5, 5); both coordinates are read with noise."""
    true_x = rng.normal(CENTER, SPREAD, shape)
    true_y = 5 + BETA * (true_x - CENTER)
    return true_x, true_x + rng.normal(0, NOISE_X, shape), true_y + rng.normal(0, NOISE_Y, shape)


def moments(x, y):
    dx, dy = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    m = x.shape[-1] - 1
    return (dx**2).sum(-1) / m, (dy**2).sum(-1) / m, (dx * dy).sum(-1) / m


def ols_slope(sxx, syy, sxy):
    return sxy / sxx


def deming_slope(sxx, syy, sxy, delta):
    q = syy - delta * sxx
    return (q + np.sqrt(q**2 + 4 * delta * sxy**2)) / (2 * sxy)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
true_x, x, y = measure(N, rng)
ols, deming = ols_slope(*moments(x, y)), deming_slope(*moments(x, y), delta)
a = y.mean() - deming * x.mean()
corrected_x = (delta * x + deming * (y - a)) / (delta + deming**2)   # estimated true positions

_, many_x, many_y = measure((STUDIES, N), rng)                       # repeat the whole study
sims = {"OLS": ols_slope(*moments(many_x, many_y)), "Deming": deming_slope(*moments(many_x, many_y), delta)}

# with endless data the sample moments become these exact values
limit = (SPREAD**2 + NOISE_X**2, BETA**2 * SPREAD**2 + NOISE_Y**2, BETA * SPREAD**2)
reliability = SPREAD**2 / (SPREAD**2 + NOISE_X**2)


def prediction_error(slope):
    """Typical error when y is predicted from a new x that is just as noisy."""
    return np.sqrt((BETA - slope)**2 * SPREAD**2 + slope**2 * NOISE_X**2 + NOISE_Y**2)


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["sims", "ratio"]], figsize=(9, 8),
                             height_ratios=[1.5, 1], layout="constrained")
d = ax["data"]
g = np.array([x.min(), x.max()])
d.plot([x, corrected_x], [y, a + deming * corrected_x], color="C6", lw=0.8, alpha=0.6)
d.plot(x, y, "o", color="C0", ms=5, label="measurements")
d.plot(true_x, 5 + BETA * (true_x - CENTER), ".", color="C2", label="true positions")
d.plot(g, 5 + BETA * (g - CENTER), "--", color="C2", label=f"true line, slope {BETA}")
d.plot(g, y.mean() + ols * (g - x.mean()), color="C3", lw=2.5, label=f"ordinary least squares, {ols:.2f}")
d.plot(g, a + deming * g, color="C6", lw=2.5, label=f"Deming, {deming:.2f}")
d.set(xlabel="measured x", ylabel="measured y")
d.legend()

bins = np.linspace(*np.quantile(np.r_[sims["OLS"], sims["Deming"]], [0.005, 0.995]), 45)
for (name, values), color in zip(sims.items(), ["C3", "C6"]):
    ax["sims"].hist(values, bins, color=color, alpha=0.6, label=name)
ax["sims"].axvline(BETA, color="C2", ls="--")
ax["sims"].set(title=f"slope in {STUDIES} repeated studies", xlabel="estimated slope", yticks=[])
ax["sims"].legend()

ratio = np.logspace(-2, 2, 100)
ax["ratio"].plot(ratio, deming_slope(*limit, ratio * delta / ASSUMED_RATIO), color="C6", label="Deming")
ax["ratio"].axhline(BETA * reliability, color="C3", label="ordinary least squares")
ax["ratio"].axhline(BETA, color="C2", ls="--", label="true slope")
ax["ratio"].plot(ASSUMED_RATIO, deming_slope(*limit, delta), "o", color="C6")
ax["ratio"].set(title="slope with endless data", xlabel="assumed / true noise ratio", xscale="log")
ax["ratio"].legend()

print(f"reliability of x                  {reliability:.2f}")
print("                                   OLS  Deming")
print(f"slope in this sample            {ols:6.2f}  {deming:6.2f}")
print(f"median of {STUDIES} studies          {np.median(sims['OLS']):6.2f}  {np.median(sims['Deming']):6.2f}")
low, high = np.quantile(list(sims.values()), [0.16, 0.84], axis=1)
print(f"spread (middle 68%, +-)         {(high - low)[0] / 2:6.2f}  {(high - low)[1] / 2:6.2f}")
print(f"slope with endless data         {BETA * reliability:6.2f}  {deming_slope(*limit, delta):6.2f}")
print(f"error predicting y from noisy x {prediction_error(BETA * reliability):6.2f}"
      f"  {prediction_error(deming_slope(*limit, delta)):6.2f}")
plt.show()
