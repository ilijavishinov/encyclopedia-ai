"""Dashboards & metrics design: is the change real, and which driver moved?

One simulated year of a shop. Two alarm rules are compared (a 5% arrow and a normal range learned
from the past), and a change of revenue is split exactly into its three drivers.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
METRIC = "revenue"          # revenue, customers, orders per customer, money per order
BROKEN = "orders per customer"   # which driver drops in week 31
DROP = 0.14                 # size of the drop
NOISE = 1.0                 # weekly noise, 1 = normal
WEEK = 31                   # week that is explained by the driver tree
TILES = 12                  # tiles on the dashboard
SEED = 1

WEEKS, BREAK, QUIET = 52, 31, 24     # limits are learned from the first 24 weeks
DRIVERS = {"customers": (2000, 0.03), "orders per customer": (0.5, 0.04), "money per order": (40, 0.03)}


def simulate(seed):
    rng = np.random.default_rng(seed)
    week = np.arange(1, WEEKS + 1)
    data = {name: level * np.exp(NOISE * sd * rng.normal(size=WEEKS)) for name, (level, sd) in DRIVERS.items()}
    data[BROKEN][week >= BREAK] *= 1 - DROP
    return {"revenue": np.prod(list(data.values()), axis=0), **data}


def normal_range(x):
    """Mean and half-width of Wheeler's XmR chart, from the average jump between neighbours."""
    quiet = x[:QUIET]
    return quiet.mean(), 2.66 * abs(np.diff(quiet)).mean()


def arrow_alarm(x):
    return np.r_[False, abs(x[1:] / x[:-1] - 1) > 0.05]


def range_alarm(x):
    """Outside the limits, or 8 weeks in a row on the same side of the mean."""
    mean, half = normal_range(x)
    side = np.sign(x - mean)
    run = np.ones(len(x), int)
    for t in range(1, len(x)):
        if side[t] == side[t - 1]:
            run[t] = run[t - 1] + 1
    return (abs(x - mean) > half) | (run >= 8)


# --- compute ------------------------------------------------------------
data = simulate(SEED)
x = data[METRIC]
weeks = np.arange(1, WEEKS + 1)
rules = {"5% arrow": arrow_alarm, "normal range": range_alarm}
quiet_weeks = weeks < BREAK if DROP > 0 else weeks > 0

# driver tree: with logarithms the changes of the drivers add up to the change of revenue
tree = {}
for name, values in data.items():
    mean, half = normal_range(np.log(values))
    tree[name] = 100 * (np.log(values[WEEK - 1]) - mean), 100 * half

# chance of a false alarm for one tile in a quiet week
sd = NOISE * (np.sqrt(sum(s**2 for _, s in DRIVERS.values())) if METRIC == "revenue" else DRIVERS[METRIC][1])
alpha = {"5% arrow": norm.sf(np.log(1.05), scale=sd * np.sqrt(2)) + norm.cdf(np.log(0.95), scale=sd * np.sqrt(2)),
         "normal range": 2 * norm.sf(3)}

# how long does each metric need to notice the break? (average over many simulated years)
years = [simulate([SEED, i]) for i in range(400)]
delay = {}
for name in ("revenue", BROKEN):
    after = [np.flatnonzero(range_alarm(y[name])[BREAK - 1:]) for y in years]
    delay[name] = np.mean([a[0] for a in after if len(a)]) if any(len(a) for a in after) else np.nan

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["5% arrow", "normal range"], ["tree", "tiles"]], figsize=(11, 6.5), layout="constrained")
for name, rule in rules.items():
    a, on = ax[name], rule(x)
    a.plot(weeks, x, "-", lw=1.3, color="C0")
    a.plot(weeks[on & quiet_weeks], x[on & quiet_weeks], "o", color="C1", label="false alarm")
    a.plot(weeks[on & ~quiet_weeks], x[on & ~quiet_weeks], "o", color="C7", label="alarm after the break")
    a.axvline(BREAK - 0.5, color="k", ls=":", lw=1)
    a.set(title=f"{METRIC}, rule: {name}", xlabel="week")
    a.legend(loc="lower left")
mean, half = normal_range(x)
ax["normal range"].axhspan(mean - half, mean + half, color="C2", alpha=0.12)

for i, (name, (change, half)) in enumerate(tree.items()):
    ax["tree"].barh(i, 2 * half, left=-half, height=0.8, color="C2", alpha=0.15)
    ax["tree"].barh(i, change, height=0.45, color="C7" if abs(change) > half else "C0")
ax["tree"].set_yticks(range(4), list(tree))
ax["tree"].invert_yaxis()
ax["tree"].axvline(0, color="k", lw=1)
ax["tree"].set(title=f"week {WEEK}: revenue is the sum of its drivers", xlabel="change against weeks 1–24 (log %)")

tiles = np.arange(1, 61)
for (name, p), color in zip(alpha.items(), ["C1", "C2"]):
    ax["tiles"].plot(tiles, 1 - (1 - p)**tiles, color=color, label=name)
ax["tiles"].axvline(TILES, color="k", ls=":", lw=1)
ax["tiles"].set(title="chance of a false alarm somewhere in a quiet week", xlabel="number of tiles", ylim=(0, 1.02))
ax["tiles"].legend(loc="center right")

for name, rule in rules.items():
    on = rule(x)
    first = weeks[on & ~quiet_weeks]
    print(f"{name:<14} false alarms {(on & quiet_weeks).sum():>2} of {quiet_weeks.sum()},  first alarm after the break: "
          f"{f'week {first[0]}' if len(first) else 'none'},  false alarm chance {alpha[name]:.1%} per tile, "
          f"{1 - (1 - alpha[name])**TILES:.0%} with {TILES} tiles")
print(f"week {WEEK}: " + ", ".join(f"{name} {change:+.1f}" for name, (change, _) in tree.items()))
print("weeks until the break is noticed (normal range rule): " + ", ".join(f"{n} {d:.1f}" for n, d in delay.items()))
plt.show()
