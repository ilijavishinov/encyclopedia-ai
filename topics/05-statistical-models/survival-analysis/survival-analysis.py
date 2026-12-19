"""Survival analysis: Kaplan-Meier and the log-rank test.

Simulates two groups with censored event times, estimates their survival curves
and shows the bias of simply dropping the censored subjects.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

# --- knobs (same as on the page) ---------------------------------------
N = 80              # subjects per group, 10 .. 300
HAZARD_RATIO = 1.8  # hazard of group B / hazard of group A, 0.3 .. 3
SHAPE = 1.4         # Weibull shape: 1 = constant hazard, above 1 = wear-out, 0.5 .. 3
CENSORING = 0.4     # rate at which subjects drop out, 0 .. 1.5
END = 3.0           # the study stops here: whoever is left is censored
SEED = 2

rng = np.random.default_rng(SEED)


def simulate(hazard):
    """Observed time and whether it is an event. True survival is exp(-hazard * t^SHAPE)."""
    event_time = (rng.exponential(size=N) / hazard) ** (1 / SHAPE)
    dropout = rng.exponential(1 / CENSORING, N) if CENSORING > 0 else np.full(N, np.inf)
    time = np.minimum(np.minimum(event_time, dropout), END)
    return time, event_time <= np.minimum(dropout, END)


def kaplan_meier(time, event):
    """Event times and the survival estimate just after each of them."""
    t = np.unique(time[event])
    at_risk = np.sum(time[:, None] >= t, axis=0)            # still being watched just before t
    deaths = np.sum(time[event][:, None] == t, axis=0)
    return t, np.cumprod(1 - deaths / at_risk)


def drop_censored(time, event):
    """The naive curve: keep only subjects whose outcome is known (event, or watched to the end)."""
    t = np.unique(time[event])
    known = np.sum(event | (time >= END))
    return t, 1 - np.sum(time[event][:, None] <= t, axis=0) / known


def log_rank(a, b):
    """Observed minus expected events in group a, summed over all event times; returns the p-value."""
    (time_a, event_a), (time_b, event_b) = a, b
    t = np.unique(np.r_[time_a[event_a], time_b[event_b]])
    n_a, n_b = np.sum(time_a[:, None] >= t, axis=0), np.sum(time_b[:, None] >= t, axis=0)
    d_a, d_b = np.sum(time_a[event_a][:, None] == t, axis=0), np.sum(time_b[event_b][:, None] == t, axis=0)
    n, d = n_a + n_b, d_a + d_b
    expected = d * n_a / n                                  # if both groups had the same hazard
    variance = d * n_a * n_b * (n - d) / (n**2 * np.maximum(n - 1, 1))
    return chi2.sf(np.sum(d_a - expected)**2 / variance.sum(), df=1)


# --- compute and draw ---------------------------------------------------
groups = {"A": simulate(1.0), "B": simulate(HAZARD_RATIO)}
fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
g = np.linspace(0, END, 300)
median = {}
for (name, (time, event)), hazard, color in zip(groups.items(), [1.0, HAZARD_RATIO], ["C0", "C1"]):
    ax.plot(g, np.exp(-hazard * g**SHAPE), ":", color=color, lw=1.6)
    t, naive = drop_censored(time, event)
    ax.step(np.r_[0, t, END], np.r_[1, naive, naive[-1:]], "--", where="post", color=color, lw=1.3, alpha=0.8)
    t, survival = kaplan_meier(time, event)
    ax.step(np.r_[0, t, END], np.r_[1, survival, survival[-1:]], where="post", color=color, lw=2.5,
            label=f"group {name}: Kaplan–Meier")
    censored = time[~event]
    height = np.r_[1, survival][np.searchsorted(t, censored, side="right")]
    ax.plot(censored, height, "|", color=color, ms=9, mew=1.5)
    below = np.flatnonzero(survival <= 0.5)
    median[name] = f"{t[below[0]]:.2f}" if len(below) else f"> {END:g}"
for style, label in [(":", "true S(t)"), ("--", "naive: censored subjects dropped")]:
    ax.plot([], [], style, color="0.4", label=label)
ax.plot([], [], "|", color="0.4", ms=9, mew=1.5, label="censored subject")
ax.set(title=f"hazard ratio {HAZARD_RATIO:g}, Weibull shape {SHAPE:g}", xlabel="time",
       ylabel="fraction surviving S(t)", xlim=(0, END), ylim=(0, 1.02))
ax.legend(loc="upper right")

true_median = {name: (np.log(2) / h) ** (1 / SHAPE) for name, h in [("A", 1.0), ("B", HAZARD_RATIO)]}
print(f"censored            {np.mean(np.r_[~groups['A'][1], ~groups['B'][1]]):.0%}")
for name in groups:
    print(f"median survival {name}   {median[name]} (true {true_median[name]:.2f})")
print(f"log-rank p-value    {log_rank(groups['A'], groups['B']):.2g}")
plt.show()
