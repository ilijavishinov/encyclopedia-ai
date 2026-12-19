"""Bayesian network: was it the rain or the sprinkler?

Stores a joint distribution over four yes/no variables as small local tables and answers questions
by summing over all 16 possible worlds. Shows how one cause "explains away" the other.
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EVIDENCE = {"W": 1}         # what we observed, e.g. {} (nothing), {"W": 1, "S": 1}, {"C": 1}, {"R": 0}
P_CLOUDY = 0.5
P_SPRINKLER = {1: 0.1, 0: 0.5}  # P(sprinkler on | cloudy), P(sprinkler on | not cloudy)
P_RAIN = {1: 0.8, 0: 0.2}       # P(rain | cloudy), P(rain | not cloudy)
P_WET = {(1, 1): 0.99, (1, 0): 0.90, (0, 1): 0.90, (0, 0): 0.01}  # P(wet | sprinkler, rain)

NAMES = {"C": "Cloudy", "S": "Sprinkler", "R": "Rain", "W": "Wet grass"}


def bernoulli(p_true, value):
    return p_true if value else 1 - p_true


def joint(world):
    """One table per variable, each looking only at its parents: that is the whole model."""
    c, s, r, w = (world[k] for k in "CSRW")
    return (bernoulli(P_CLOUDY, c) * bernoulli(P_SPRINKLER[c], s) * bernoulli(P_RAIN[c], r)
            * bernoulli(P_WET[s, r], w))


def query(evidence):
    """P(variable = true | evidence) for all four variables, by enumeration."""
    total, true_mass = 0.0, dict.fromkeys(NAMES, 0.0)
    for values in product([0, 1], repeat=4):
        world = dict(zip(NAMES, values))
        if any(world[k] != v for k, v in evidence.items()):
            continue                       # this world contradicts what we observed
        p = joint(world)
        total += p
        for k in NAMES:
            true_mass[k] += p * world[k]
    return {k: mass / total for k, mass in true_mass.items()}


# --- compute ------------------------------------------------------------
prior, posterior = query({}), query(EVIDENCE)
questions = {                              # the "explaining away" experiment
    "nothing\nobserved": {}, "grass\nis wet": {"W": 1}, "wet, and\nsprinkler on": {"W": 1, "S": 1},
    "wet, and\nsprinkler off": {"W": 1, "S": 0},
}
answers = [query(e) for e in questions.values()]

# --- draw ---------------------------------------------------------------
fig, (net, bars) = plt.subplots(1, 2, figsize=(11, 4.8), width_ratios=[1.1, 1], layout="constrained")
where = {"C": (0.5, 0.86), "S": (0.17, 0.52), "R": (0.83, 0.52), "W": (0.5, 0.16)}
for a, b in ["CS", "CR", "SW", "RW"]:
    net.annotate("", where[b], where[a],
                 arrowprops=dict(arrowstyle="-|>", color="0.4", lw=1.8, shrinkA=44, shrinkB=44))
for k, (x, y) in where.items():
    seen = k in EVIDENCE
    label = NAMES[k] + (f" = {bool(EVIDENCE[k])}" if seen else "")
    net.add_patch(plt.Rectangle((x - 0.16, y - 0.1), 0.32, 0.2, facecolor="white", zorder=3,
                                edgecolor="k" if seen else "0.7", lw=2.5 if seen else 1.2))
    net.text(x, y + 0.055, label, ha="center", va="center", weight="bold", zorder=5)
    net.barh(y, 0.28, 0.045, left=x - 0.14, color="0.9", zorder=4)
    net.barh(y, 0.28 * posterior[k], 0.045, left=x - 0.14, color="0.45" if seen else "C0", zorder=4)
    net.plot([x - 0.14 + 0.28 * prior[k]] * 2, [y - 0.035, y + 0.035], color="C1", lw=2.5, zorder=5)
    net.text(x, y - 0.065, f"P(true) = {posterior[k]:.1%}", ha="center", va="center", fontsize=9, zorder=5)
net.set(xlim=(0, 1), ylim=(0.02, 1), title="blue bar = belief now, orange tick = belief before any evidence")
net.axis("off")

x = np.arange(len(questions))
for shift, k, color in [(-0.2, "R", "C0"), (0.2, "S", "C2")]:
    drawn = bars.bar(x + shift, [a[k] for a in answers], 0.38, color=color, label=f"P({NAMES[k].lower()})")
    bars.bar_label(drawn, [f"{a[k]:.0%}" for a in answers], fontsize=9)
bars.set_xticks(x, questions)
bars.set(ylim=(0, 1.15), title="explaining away: knowing about the sprinkler changes P(rain)")
bars.grid(axis="x", visible=False)
bars.legend(loc="upper left")

print("evidence              " + (", ".join(f"{NAMES[k]} = {bool(v)}" for k, v in EVIDENCE.items()) or "none"))
for k in NAMES:
    print(f"P({NAMES[k] + ')':<19} {prior[k]:.1%} -> {posterior[k]:.1%}")
print(f"P(Rain | W=T)         {answers[1]['R']:.1%}")
print(f"P(Rain | W=T, S=T)    {answers[2]['R']:.1%}")
plt.show()
