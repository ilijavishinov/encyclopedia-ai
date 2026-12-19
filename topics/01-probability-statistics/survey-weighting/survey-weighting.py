"""Survey weighting: post-stratification and raking.

Simulates a poll in which graduates and older people answer too often, repairs it with five weighting
schemes, and checks over many polls which of them find the true support.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "raking"        # shown in the first plot: no weights, age only, education only, raking, all 6 cells
RAKING_STEPS = 8         # shown in the raking plot (each step fixes one set of totals)
GRADUATES_ANSWER = 2.5   # times as often as others (1 to 5)
OVER55_ANSWER = 2.0      # times as often as under-35s (1 to 5)
OPINION_GAP = 25         # points between graduates and others (0 to 50)
HIDDEN_BIAS = 1.0        # supporters are keener to answer by this factor (1 to 2)
N, POLLS = 1000, 300
SEED = 1

AGES, EDUCATION = ["18–34", "35–54", "55+"], ["no degree", "degree"]
AGE_SHARE = np.array([0.30, 0.34, 0.36])
DEGREE = np.array([0.38, 0.42, 0.28])                    # share of graduates in each age group
POPULATION = np.c_[AGE_SHARE * (1 - DEGREE), AGE_SHARE * DEGREE]      # 3 ages x 2 education levels
EDU_SHARE = POPULATION.sum(axis=0)

gap = OPINION_GAP / 200
support = np.clip(0.47 + np.array([[0.1], [0], [-0.1]]) + np.array([-gap, gap]), 0.02, 0.98)
response = OVER55_ANSWER ** (np.arange(3)[:, None] / 2) * np.array([1, GRADUATES_ANSWER])
response[0, 0] *= 0.7                                    # young people without a degree are hard to reach
truth = np.sum(POPULATION * support)


def poll(rng):
    """N interviews. Returns respondents and supporters per cell."""
    yes = POPULATION * response * support * HIDDEN_BIAS
    no = POPULATION * response * (1 - support)
    p = np.stack([yes, no])
    counts = rng.multinomial(N, (p / p.sum()).ravel()).reshape(p.shape)
    return counts.sum(axis=0), counts[0]


def rake(share, steps):
    """Fix the age totals, then the education totals, then age again, ..."""
    w = np.ones_like(share)
    for step in range(steps):
        if step % 2 == 0:
            w = w * (AGE_SHARE / (w * share).sum(axis=1))[:, None]
        else:
            w = w * EDU_SHARE / (w * share).sum(axis=0)
    return w


METHODS = {              # each takes the sample shares of the six cells and returns a weight per cell
    "no weights": np.ones_like,
    "age only": lambda s: np.ones_like(s) * (AGE_SHARE / s.sum(axis=1))[:, None],
    "education only": lambda s: np.ones_like(s) * EDU_SHARE / s.sum(axis=0),
    "raking": lambda s: rake(s, 40),
    "all 6 cells": lambda s: POPULATION / s,             # post-stratification
}
COLORS = dict(zip(METHODS, ["C7", "C3", "C6", "C0", "C2"]))


def estimate(w, people, supporters):
    return np.sum(w * supporters) / np.sum(w * people)


def effective_n(w, people):
    """Kish: how many equally weighted interviews carry the same information."""
    return np.sum(w * people)**2 / np.sum(w**2 * people)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
people, supporters = poll(rng)
weights = {name: f(people / N) for name, f in METHODS.items()}
many = [poll(rng) for _ in range(POLLS)]
spread = {name: np.array([estimate(f(n / N), n, s) for n, s in many]) for name, f in METHODS.items()}
path = [rake(people / N, k) * people / N for k in range(RAKING_STEPS + 1)]
path = [p / p.sum() for p in path]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["cells", "raking"], ["polls", "polls"]], figsize=(9.5, 7.5),
                             layout="constrained")
a, w = ax["cells"], weights[METHOD]
weighted = w * people / np.sum(w * people)
cells = [f"{age}\n{edu}" for edu in EDUCATION for age in AGES]
at = np.arange(6)
a.bar(at, weighted.T.ravel(), 0.6, color=COLORS[METHOD], alpha=0.6, label=f"poll ({METHOD})")
a.bar(at, POPULATION.T.ravel(), 0.8, facecolor="none", edgecolor="k", lw=1.5, label="population")
for k, value in enumerate(w.T.ravel()):
    a.text(k, 0.004, f"×{value:.2f}", ha="center", fontsize=8.5, weight="bold")
a.set_xticks(at, cells, fontsize=7.5)
a.set(title="share of each group (× = weight per person)",
      ylim=(0, 1.3 * max(weighted.max(), POPULATION.max())))
a.legend()

b = ax["raking"]
for i, age in enumerate(AGES):
    b.plot([p[i].sum() - AGE_SHARE[i] for p in path], "o-", ms=4, color=f"C{i}", label=f"age {age}")
b.plot([p[:, 1].sum() - EDU_SHARE[1] for p in path], "s--", ms=4, color="C6", label="degree")
b.axhline(0, color="k", lw=1)
b.set(title="raking: each step repairs one trait", xlabel="step (odd: age, even: education)",
      ylabel="share minus population share")
b.legend()

c = ax["polls"]
for row, (name, e) in enumerate(spread.items()):
    c.plot(np.quantile(e, [0.025, 0.975]), [-row, -row], color=COLORS[name], lw=8, alpha=0.45)
    c.plot(e.mean(), -row, "o", color=COLORS[name])
    c.plot(estimate(weights[name], people, supporters), -row, "kx", mew=2)
c.axvline(truth, color="k", ls="--", lw=1.2)
c.set(title=f"{POLLS} repeated polls (bar: 95% of them, dot: average, ×: the poll above, dashed: truth)",
      xlabel="estimated support", yticks=range(0, -5, -1), yticklabels=METHODS, ylim=(-4.6, 0.6))
for axis, which in [(a, "y"), (b, "y"), (c, "x")]:
    getattr(axis, which + "axis").set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))

print(f"true support {truth:.1%}\n")
print(f"{'':<16}{'this poll':>10}{'avg error':>11}{'max weight':>12}{'effective n':>13}")
for name, w in weights.items():
    print(f"{name:<16}{estimate(w, people, supporters):>10.1%}{100 * (spread[name].mean() - truth):>+11.1f}"
          f"{w.max():>12.2f}{effective_n(w, people):>13.0f}")
plt.show()
