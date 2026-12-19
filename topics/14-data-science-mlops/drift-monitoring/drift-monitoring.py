"""Monitoring & drift detection: which alarm rings first, and which one rings for nothing?

120 days of one feature with a change that starts on day 50. PSI and KS compare every day with the
training data; the accuracy is only known when the labels arrive.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
CHANGE = "shift"      # shift, spread, bug, rule (the rule changes, the inputs do not)
SIZE = 0.8            # size of the change, 0 to 1.5
ROWS = 500            # rows per day
BINS = 10             # bins for the PSI
LABEL_DELAY = 30      # days
SEED = 1

DAYS, START, RAMP, REFERENCE = 120, 50, 20, 5000
KS_FACTOR = 1.63      # false alarm rate of 1%


def true_risk(x, move=0.0):
    """P(y = 1 | x). It falls again for large x, which are rare in training."""
    x = x - move
    return 0.03 + 0.94 * expit(4 * x) * (1 - 0.92 * expit(5 * (x - 1.8)))


def sample(n, size, rng):
    """Inputs and correctness of the fixed model (it says yes if x > 0)."""
    x = rng.normal(size=n)
    if CHANGE == "shift":
        x += size
    elif CHANGE == "spread":
        x *= 1 + size
    elif CHANGE == "bug":
        x[rng.random(n) < min(0.6, 0.4 * size)] = 0.0
    y = rng.random(n) < true_risk(x, size if CHANGE == "rule" else 0.0)
    return x, np.mean((x > 0) == y)


def psi(today, reference):
    """Bins hold equal shares of the reference."""
    edges = np.quantile(reference, np.arange(1, BINS) / BINS)
    e, a = [np.bincount(np.searchsorted(edges, x), minlength=BINS) / len(x) for x in (reference, today)]
    a = np.maximum(a, 0.5 / len(today))                  # an empty bin would give log 0
    return np.sum((a - e) * np.log(a / e))


def ks_distance(today, reference):
    """Largest gap between the two cumulative curves, checked at every data point."""
    points = np.concatenate([today, reference])
    f, g = [np.searchsorted(np.sort(x), points, side="right") / len(x) for x in (today, reference)]
    return abs(f - g).max()


def first_alarm(alarm, days):
    """First day with two alarms in a row after the change began."""
    hit = np.flatnonzero(alarm[1:] & alarm[:-1] & (days[:-1] > START))
    return f"day {days[hit[0] + 1]}" if len(hit) else "never"


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
days = np.arange(1, DAYS + 1)
sizes = SIZE * np.clip((days - START) / RAMP, 0, 1)
reference, _ = sample(REFERENCE, 0.0, rng)
stream = [sample(ROWS, s, rng) for s in sizes]
psi_values = np.array([psi(x, reference) for x, _ in stream])
ks_values = np.array([ks_distance(x, reference) for x, _ in stream])
accuracy = np.array([acc for _, acc in stream])

ks_limit = KS_FACTOR * np.sqrt(1 / ROWS + 1 / REFERENCE)
psi_by_chance = (BINS - 1) * (1 / ROWS + 1 / REFERENCE)
true_accuracy = np.array([sample(200_000, s, np.random.default_rng(0))[1] for s in [0.0, SIZE]])
accuracy_limit = true_accuracy[0] - 2.33 * np.sqrt(true_accuracy[0] * (1 - true_accuracy[0]) / ROWS)
known = days + LABEL_DELAY <= DAYS                       # labels that have arrived by day 120

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(4, 1, figsize=(8.5, 9.5), layout="constrained", height_ratios=[1.3, 1, 1, 1])
grid = np.linspace(-4, 4, 37)
axes[0].hist(reference, grid, density=True, color="0.6", alpha=0.6, label="reference (training)")
axes[0].hist(stream[79][0], grid, density=True, color="C0", alpha=0.6, label="day 80")
axes[0].plot(grid, 0.4 * true_risk(grid, SIZE if CHANGE == "rule" else 0), "C1--", label="true risk (0 to 100%, scaled)")
axes[0].plot(grid, norm.pdf(grid), color="k", lw=0.8)
axes[0].set(title=f"change: {CHANGE}, size {SIZE}", xlabel="value of the feature")
axes[0].legend(loc="upper left")
for ax, values, alarm, shift, limit, name in [
        (axes[1], psi_values, psi_values > 0.25, 0, 0.25, "PSI"),
        (axes[2], ks_values, ks_values > ks_limit, 0, ks_limit, "KS distance"),
        (axes[3], accuracy[known], accuracy[known] < accuracy_limit, LABEL_DELAY, accuracy_limit, "accuracy")]:
    t = days[:len(values)] + shift
    ax.axvspan(START, DAYS + 1, color="C3", alpha=0.1)
    ax.plot(t, values, color="C0", lw=0.8)
    ax.scatter(t, values, s=14, c=np.where(alarm, "C7", "C0"), zorder=3)
    ax.axhline(limit, color="C7", ls="--")
    ax.set(ylabel=name, xlim=(0, DAYS + 1))
axes[1].axhline(psi_by_chance, color="C2", ls=":", label="expected by chance")
axes[1].legend(loc="upper left")
axes[3].set(xlabel="day (accuracy is drawn when the labels arrive; red = alarm)")

quiet = days <= START
print(f"first alarm (two days in a row):  PSI {first_alarm(psi_values > 0.25, days)},  "
      f"KS {first_alarm(ks_values > ks_limit, days)},  accuracy "
      f"{first_alarm(np.r_[accuracy[known] < accuracy_limit, False], np.r_[days[known], 0])} + {LABEL_DELAY} days of waiting")
print(f"accuracy before {true_accuracy[0]:.1%}, after {true_accuracy[1]:.1%}")
print(f"false alarms in 50 quiet days:  PSI {(psi_values[quiet] > 0.25).sum()},  KS {(ks_values[quiet] > ks_limit).sum()}")
print(f"PSI in the quiet days {psi_values[quiet].mean():.3f},  expected by chance {psi_by_chance:.3f}")
plt.show()
