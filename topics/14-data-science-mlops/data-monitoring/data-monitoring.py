"""Data monitoring: which broken deliveries are caught, and how many alarms are for nothing?

A daily feed with five checks and six built-in incidents. The limits are learned from the 8 weeks before
each day (for each weekday, or all days alike) or fixed by hand.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
LIMITS = "weekday"    # weekday, all days, fixed
K = 3.0               # alarm beyond K spreads
SIZE = 1.0            # size of the incidents, 0.1 to 1.5
ROWS = 2000           # rows on a weekday
CLEAN_HISTORY = True  # keep days with an alarm out of the history
SEED = 1

DAYS, HISTORY = 60, 56
CHECKS = ["rows", "arrival (hour)", "missing prices", "duplicates", "average price"]
INCIDENTS = {9: 0, 17: 2, 25: 4, 33: 3, 41: 1, 50: 0}          # day: the check that should notice
FIXED = [(0.4 * ROWS, 1.4 * ROWS), (0, 9), (0, 0.03), (0, 0.02), (15, 25)]
rng = np.random.default_rng(SEED)


def delivery(day):
    """The five measurements of one day (day 1 is a Monday)."""
    weekend = (day - 1) % 7 >= 5
    rows = ROWS * (0.5 if weekend else 1) * np.exp(rng.normal(0, 0.05))
    hour, missing, double, cents = 6 + rng.normal(0, 0.4), 0.01, 0.005, 0.0
    rows *= {9: 1 - 0.33 * SIZE, 50: max(0.05, 1 - 0.5 * SIZE)}.get(day, 1)
    missing += 0.05 * SIZE * (day == 17)
    cents += 0.2 * SIZE * (day == 25)                          # this share of the prices arrives in cents
    double += 0.04 * SIZE * (day == 33)
    hour += 5 * SIZE * (day == 41)
    n = max(20, round(rows))
    return [n, hour, rng.binomial(n, missing) / n, rng.binomial(n, double) / n,
            20 * (1 - 0.99 * cents) + rng.normal(0, 10 / np.sqrt(n))]


def learned_limits(past, past_days, day):
    """Average of comparable days, and the usual spread around such averages."""
    group = (lambda d: (d - 1) % 7) if LIMITS == "weekday" else (lambda d: 0 * d)
    g = group(past_days)
    means = {k: past[g == k].mean() for k in np.unique(g)}
    rest = past - np.array([means[k] for k in g])
    spread = np.sqrt(np.sum(rest ** 2) / (len(past) - len(means)))
    spread *= np.sqrt(1 + len(means) / len(past))              # the average itself is uncertain
    centre = means.get(group(np.array(day)).item(), past.mean())
    return centre - K * spread, centre + K * spread


# --- compute ------------------------------------------------------------
days = np.arange(1 - HISTORY, DAYS + 1)
data = np.array([delivery(d) for d in days])
low, high = np.zeros((2, DAYS, 5))
alarm = np.zeros((len(days), 5), bool)
for j in range(5):
    x = np.log(data[:, j]) if j == 0 else data[:, j]           # rows are compared as ratios
    for i in range(HISTORY, len(days)):
        if LIMITS == "fixed":
            lo, hi = np.log(FIXED[j]) if j == 0 else FIXED[j]
        else:
            past = np.arange(i - HISTORY, i)
            past = past[~alarm[past, j]] if CLEAN_HISTORY else past
            lo, hi = learned_limits(x[past], days[past], days[i])
        alarm[i, j] = not lo <= x[i] <= hi
        low[i - HISTORY, j], high[i - HISTORY, j] = (np.exp(lo), np.exp(hi)) if j == 0 else (lo, hi)
data, alarm, days = data[HISTORY:], alarm[HISTORY:], days[HISTORY:]
real = np.zeros_like(alarm)
for day, j in INCIDENTS.items():
    real[day - 1, j] = True

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(5, 1, figsize=(9, 9), layout="constrained", sharex=True)
for j, ax in enumerate(axes):
    ax.fill_between(days, low[:, j], high[:, j], color="C2", alpha=0.25, label="normal range")
    ax.plot(days, data[:, j], color="C0", lw=1)
    ax.scatter(days, data[:, j], s=14, c=np.where(alarm[:, j], "C7", "C0"), zorder=3)
    hit = real[:, j]
    ax.scatter(days[hit], data[hit, j], s=130, facecolors="none", edgecolors="C3", lw=2, label="real incident")
    ax.set(ylabel=CHECKS[j])
axes[0].set_title(f"limits: {LIMITS}, k = {K} (red = alarm)")
axes[0].legend(loc="lower right", ncols=2)
axes[-1].set_xlabel("day")

caught, false = (alarm & real).sum(), (alarm & ~real).sum()
print(f"incidents caught: {caught} of {len(INCIDENTS)}")
print(f"false alarms in {DAYS} days: {false}" + ("" if LIMITS == "fixed" else
      f"   (expected by chance: {(~real).sum() * 2 * norm.cdf(-K):.1f})"))
print("missed on day:", ", ".join(str(d) for d, j in INCIDENTS.items() if not alarm[d - 1, j]) or "none")
plt.show()
