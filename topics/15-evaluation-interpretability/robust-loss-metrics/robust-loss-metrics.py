"""Robust & asymmetric losses as metrics: Huber, log-cosh, pinball.

Finds the best single-number forecast of a random outcome under five losses:
squared, absolute, Huber, log-cosh and pinball. The loss decides the answer.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LOSS = "squared"         # squared, absolute, Huber, log-cosh, pinball: the one drawn in the lower plots
DISTRIBUTION = "skewed"  # skewed, normal, outliers
DELTA = 1.0              # Huber: where "large error" starts
TAU = 0.9                # pinball: target quantile level
N = 4000
SEED = 40


def sample(rng):
    if DISTRIBUTION == "skewed":
        return np.exp(rng.normal(0.5, 0.65, N))
    y = rng.normal(2, 1, N)
    if DISTRIBUTION == "outliers":       # 5% of the outcomes come from far away
        y = np.where(rng.random(N) < 0.05, rng.normal(12, 1.5, N), y)
    return y


LOSSES = {                               # each takes the error e = outcome - forecast
    "squared": lambda e: e**2 / 2,
    "absolute": abs,
    "Huber": lambda e: np.where(abs(e) <= DELTA, e**2 / 2, DELTA * (abs(e) - DELTA / 2)),
    "log-cosh": lambda e: np.logaddexp(e, -e) - np.log(2),
    "pinball": lambda e: np.maximum(TAU * e, (TAU - 1) * e),
}


def huber_location(y):
    """Iteratively reweighted mean: outcomes further away than DELTA get less weight."""
    c = np.median(y)
    for _ in range(60):
        w = np.minimum(1, DELTA / np.maximum(abs(y - c), 1e-12))
        c = w @ y / w.sum()
    return c


def logcosh_location(y):
    """The slope of the total loss at c is sum(tanh(c - y)); bisect until it is 0."""
    low, high = y.min(), y.max()
    for _ in range(50):
        mid = (low + high) / 2
        if np.tanh(mid - y).sum() > 0:
            high = mid
        else:
            low = mid
    return (low + high) / 2


# --- compute ------------------------------------------------------------
y = sample(np.random.default_rng(SEED))
best = {                                 # forecast with the lowest average loss
    "squared": y.mean(),
    "absolute": np.median(y),
    "Huber": huber_location(y),
    "log-cosh": logcosh_location(y),
    "pinball": np.quantile(y, TAU),
}
low = min(0, np.quantile(y, 0.002))
high = 15 if DISTRIBUTION == "outliers" else 1.05 * np.quantile(y, 0.995)
forecasts = np.linspace(low, high, 160)
expected = np.array([LOSSES[LOSS](y - c).mean() for c in forecasts])

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(8, 9.5), layout="constrained")
top, rest = fig.subfigures(2, 1, height_ratios=[1, 1.7])
shapes = top.subplots()
middle, bottom = rest.subplots(2, 1, sharex=True)
colors = dict(zip(LOSSES, ["C0", "C1", "C2", "C6", "C4"]))
e = np.linspace(-3, 3, 301)
names = {"Huber": f"Huber, δ = {DELTA}", "pinball": f"pinball, τ = {TAU}"}
for name, loss in LOSSES.items():
    chosen = name == LOSS
    style = dict(lw=3) if chosen else dict(lw=1.5, alpha=0.7)
    shapes.plot(e, loss(e), color=colors[name], label=names.get(name, name), **style)
shapes.set(title="what one error costs", xlabel="error e = outcome − forecast", ylabel="loss", ylim=(0, 3))
shapes.legend(loc="upper center")

middle.hist(y, np.linspace(low, high, 61), density=True, color="0.85")
middle.axvline(y.mean(), color="k", lw=1.5, label="mean")
middle.axvline(np.median(y), color="k", lw=1.5, ls="--", label="median")
middle.axvline(np.quantile(y, TAU), color="C4", lw=1.5, ls=":", label=f"{TAU:.0%} quantile")
middle.plot(best[LOSS], 0.9 * middle.get_ylim()[1], "o", ms=10, mfc="none", mew=2.5, color=colors[LOSS],
            label=f"best under {LOSS} loss")
middle.set(title="distribution of the outcome", ylabel="density")
middle.legend()
bottom.plot(forecasts, expected, color=colors[LOSS], lw=2.4)
bottom.axvline(best[LOSS], color=colors[LOSS], ls="--", lw=1.3)
reach = expected.max() - expected.min()
bottom.text(best[LOSS] + 0.01 * (high - low), expected.min() + 0.5 * reach, f"minimum at {best[LOSS]:.3f}",
            weight="bold")
bottom.set(title=f"expected {LOSS} loss of every possible forecast", xlabel="outcome y / point forecast c",
           ylabel="expected loss",
           xlim=(low, high), ylim=(expected.min() - 0.03 * reach, expected.min() + 0.6 * reach))

print(f"outcome: mean {y.mean():.3f}, median {np.median(y):.3f}, {TAU:.0%} quantile {best['pinball']:.3f}")
print("best point forecast under each loss:")
for name, value in best.items():
    print(f"  {names.get(name, name):<17} {value:.3f}")
plt.show()
