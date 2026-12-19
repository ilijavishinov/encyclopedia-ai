"""Outlier detection rules: four rulers, and how outliers bend them.

Applies the z-score, repeated Grubbs tests, the MAD-based z-score and the IQR fences to one dataset, then
simulates how often each rule finds planted outliers and how often it flags perfectly clean data.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
ORDINARY = 18            # number of ordinary points
OUTLIERS = 2             # planted outliers (0 to 8)
DISTANCE = 8.0           # how many SDs away from the centre they are
SHAPE = "normal"         # normal, skewed, heavy tails (always mean 0, SD 1)
ALPHA = 0.05             # false-alarm rate of Grubbs' test
REPEATS = 400
SEED = 1

SHAPES = {
    "normal": lambda rng, n: rng.normal(size=n),
    "skewed": lambda rng, n: (np.exp(0.6 * rng.normal(size=n)) - 1.197) / 0.790,
    "heavy tails": lambda rng, n: rng.standard_t(4, n) / np.sqrt(2),
}


def z_rule(x):
    return x.mean() - 3 * x.std(ddof=1), x.mean() + 3 * x.std(ddof=1)


def modified_z_rule(x):
    median = np.median(x)
    reach = 3.5 * np.median(abs(x - median)) / 0.6745
    return median - reach, median + reach


def iqr_rule(x):
    q1, q3 = np.quantile(x, [0.25, 0.75])
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


CRITICAL = {}                # Grubbs' cut-offs, computed once per sample size


def grubbs_critical(n):
    if n not in CRITICAL:
        t = stats.t.ppf(1 - ALPHA / (2 * n), n - 2)
        CRITICAL[n] = (n - 1) / np.sqrt(n) * np.sqrt(t**2 / (n - 2 + t**2))
    return CRITICAL[n]


def grubbs_rule(x):
    """Test the most extreme point; if it fails, remove it and test again."""
    while len(x) > 3:
        score = abs(x - x.mean()) / x.std(ddof=1)
        if score.max() <= grubbs_critical(len(x)):
            break
        x = np.delete(x, score.argmax())
    reach = grubbs_critical(len(x)) * x.std(ddof=1)
    return x.mean() - reach, x.mean() + reach


# Every rule returns the interval of values it accepts as ordinary.
RULES = {"z-score > 3": (z_rule, "C7"), "Grubbs, repeated": (grubbs_rule, "C3"),
         "modified z > 3.5": (modified_z_rule, "C0"), "IQR fences": (iqr_rule, "C2")}


def make_data(rng, ordinary, outliers):
    return np.r_[SHAPES[SHAPE](rng, ordinary), rng.normal(DISTANCE, 0.3, outliers)]


def flagged(rule, x):
    low, high = rule(x)
    return (x < low) | (x > high)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x = make_data(rng, ORDINARY, OUTLIERS)
numbers, sizes = np.arange(1, 9), [6, 10, 15, 25, 40, 65, 100, 150, 200]
found = {name: np.zeros(len(numbers)) for name in RULES}
false_alarm = {name: np.zeros(len(sizes)) for name in RULES}
for _ in range(REPEATS):
    for i, k in enumerate(numbers):           # masking: do several outliers hide each other?
        sample = make_data(rng, ORDINARY, k)
        for name, (rule, _c) in RULES.items():
            found[name][i] += flagged(rule, sample)[ORDINARY:].mean() / REPEATS
    for i, n in enumerate(sizes):             # false alarms: is anything flagged in clean data?
        sample = make_data(rng, n, 0)
        for name, (rule, _c) in RULES.items():
            false_alarm[name][i] += flagged(rule, sample).any() / REPEATS

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["mask", "false"]], figsize=(9, 7), layout="constrained")
a = ax["data"]
for row, (name, (rule, color)) in enumerate(RULES.items()):
    low, high = rule(x)
    y, hit = 4 - row, flagged(rule, x)
    a.plot([low, high], [y, y], color=color, lw=10, alpha=0.3, solid_capstyle="butt")
    a.plot([low, high], [y, y], "|", color=color, ms=16, mew=2.5)
    a.plot(x[hit], np.full(hit.sum(), y), "kx", ms=7, mew=2)
jitter = rng.uniform(-0.3, 0.3, len(x))
a.scatter(x[:ORDINARY], jitter[:ORDINARY], s=24, color="0.4", label="ordinary")
a.scatter(x[ORDINARY:], jitter[ORDINARY:], s=24, color="C1", label="planted outlier")
a.set(title="bar = values each rule accepts, × = flagged", xlabel="value", yticks=[4, 3, 2, 1, 0],
      yticklabels=[*RULES, "data"])
a.legend(loc="lower left")
for name, (_, color) in RULES.items():
    ax["mask"].plot(numbers, found[name], "o-", color=color, ms=4, label=name)
    ax["false"].plot(sizes, false_alarm[name], "o-", color=color, ms=4)
ax["mask"].set(title="masking", xlabel=f"planted outliers among {ORDINARY} ordinary points",
               ylabel="share of outliers found")
ax["false"].axhline(ALPHA, color="0.4", ls="--", lw=1)
ax["false"].set(title="false alarms in clean data", xlabel="sample size n", ylabel="samples with a flag",
                xscale="log", xticks=sizes, xticklabels=sizes)
ax["false"].minorticks_off()
for key in ("mask", "false"):
    ax[key].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
    ax[key].set_ylim(-0.03, 1.05)
fig.legend(*ax["mask"].get_legend_handles_labels(), loc="outside lower center", ncols=4)

n = len(x)
print(f"largest z-score {abs(x - x.mean()).max() / x.std(ddof=1):.2f}, "
      f"largest possible for n = {n}: {(n - 1) / np.sqrt(n):.2f}\n"
      f"Grubbs' cut-off {grubbs_critical(n):.2f}\n")
print(f"{'':<18}{'found':>8}{'false':>7}{'3 planted':>12}{'clean, n=200':>15}")
for name, (rule, _) in RULES.items():
    hit = flagged(rule, x)
    print(f"{name:<18}{f'{hit[ORDINARY:].sum()} of {OUTLIERS}':>8}{hit[:ORDINARY].sum():>7}"
          f"{found[name][2]:>12.0%}{false_alarm[name][-1]:>15.0%}")
print("(3 planted: share found; clean: share of samples with a false flag)")
plt.show()
