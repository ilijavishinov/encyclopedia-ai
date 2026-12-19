"""Responsible AI documentation: write a model card from measurements.

A small voice model (yes or no?) is trained on recordings from four groups of speakers.
The script prints its model card and compares the headline with what a given set of users will get.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
USE = "reading app for schools"  # or: smart speaker for families, emergency button for older people
CHILDREN = 0.03                  # share of children in the training and test data
N_TEST = 2000                    # recordings in the test
SEED = 1

GROUPS = ["adults", "adults with an accent", "older people", "children"]
SHIFT = np.array([0, 0.8, -0.8, 3.0])       # moves the sound of both words, built in on purpose
PITCH = np.array([0, 0.2, -1.0, 2.4])       # height of the voice
USERS = {"smart speaker for families": [0.45, 0.15, 0.10, 0.30],
         "reading app for schools": [0.05, 0.05, 0.00, 0.90],
         "emergency button for older people": [0.10, 0.05, 0.85, 0.00]}
DISTANCE, N_TRAIN = 1.6, 4000               # "yes" at +1.6, "no" at -1.6
rng = np.random.default_rng(SEED)
share = np.array([0.72, 0.20, 0.08, 0]) * (1 - CHILDREN) + np.array([0, 0, 0, CHILDREN])


def record(n):
    group = rng.choice(4, size=n, p=share)
    yes = rng.random(n) < 0.5
    sound = SHIFT[group] + np.where(yes, DISTANCE, -DISTANCE) + rng.normal(size=n)
    return np.c_[sound, PITCH[group] + rng.normal(0, 0.7, n)], yes, group


def fit(X, y):
    """Logistic regression with Newton's method."""
    A, w = np.c_[np.ones(len(X)), X], np.zeros(3)
    for _ in range(8):
        p = 1 / (1 + np.exp(-A @ w))
        w += np.linalg.solve((A.T * p * (1 - p)) @ A + 0.1 * np.eye(3), A.T @ (y - p) - 0.1 * w)
    return w


def true_accuracy(w, g):
    """Known only because we made the world."""
    spread = np.hypot(w[1], 0.7 * w[2])
    score = [w[0] + w[1] * (SHIFT[g] + d) + w[2] * PITCH[g] for d in (DISTANCE, -DISTANCE)]
    return (norm.cdf(score[0] / spread) + norm.cdf(-score[1] / spread)) / 2


def wilson(k, n, z=1.96):
    """95% interval for a share; works for small n and for results near 100%."""
    p = k / n
    middle = p + z**2 / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (middle - half) / (1 + z**2 / n), (middle + half) / (1 + z**2 / n)


# --- compute ------------------------------------------------------------
X, y, _ = record(N_TRAIN)
w = fit(X, y)
X, y, group = record(N_TEST)
correct = (w[0] + X @ w[1:] > 0) == y
n = np.bincount(group, minlength=4)
k = np.bincount(group, weights=correct, minlength=4)
truth = np.array([true_accuracy(w, g) for g in range(4)])
mine = np.array(USERS[USE])
tested = all(n[mine > 0] > 0)
computed = sum(q * k[g] / n[g] for g, q in enumerate(mine) if q > 0) if tested else np.nan
headline = correct.mean()

# --- the model card -----------------------------------------------------
print("MODEL CARD: yes or no by voice")
print("Purpose:  understand a spoken yes or no in quiet rooms")
print(f"Data:     {N_TRAIN} recordings for training, {N_TEST} for the test; " +
      ", ".join(f"{g} {s:.0%}" for g, s in zip(GROUPS, share)))
print(f"Results:  everybody {headline:.1%}")
limits = []
for g, name in enumerate(GROUPS):
    if n[g] == 0:
        print(f"          {name:<22} not tested")
    else:
        low, high = wilson(k[g], n[g])
        print(f"          {name:<22} {k[g] / n[g]:.0%} (95% interval {low:.0%} to {high:.0%}, n = {n[g]})")
    if n[g] < 30:
        limits.append(f"{name}: fewer than 30 recordings, no conclusion possible")
    elif high < headline - 0.01:
        limits.append(f"clearly worse for {name}: do not use it for them without a fallback")
print("Limits:   " + ("\n          ".join(limits) or "no group is clearly below the average"))
from_card = f"{computed:.0%}" if tested else "not possible (a group was not tested)"
print(f"\nYou build: {USE}. Promised {headline:.1%}, computed from the card {from_card}, "
      f"true value {truth @ mine:.1%}")

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", width_ratios=[1, 1.5])
for word, color in [(False, "C0"), (True, "C1")]:
    m = y == word
    size = np.where(group[m] == 3, 40, 6)
    left.scatter(*X[m].T, s=size, color=color, alpha=0.6, label="yes" if word else "no")
height = np.array([-3.2, 4.8])
left.plot(-(w[0] + w[2] * height) / w[1], height, "k", label="border of the model")
left.set(xlabel="sound", ylabel="pitch of the voice", xlim=(-5, 7), ylim=height, title="large dots: children")
left.legend(loc="upper left")

right.axvline(headline, color="0.4", ls="--", label="promised for everybody")
for g in range(4):
    if n[g]:
        low, high = wilson(k[g], n[g])
        right.plot([low, high], [g, g], color="C0", lw=6, alpha=0.35)
        right.plot(k[g] / n[g], g, "o", color="C0", ms=8, label="measured, 95% interval" if g == 0 else None)
right.plot(computed, 4, "o", color="C2", ms=9, label="computed for your users")
right.plot([*truth, truth @ mine], range(5), "|", color="C3", ms=20, mew=3, label="truth")
right.set_yticks(range(5), GROUPS + ["your users"])
right.set(xlim=(0.35, 1), xlabel="accuracy", title=USE)
right.invert_yaxis()
right.legend(loc="lower left")
plt.show()
