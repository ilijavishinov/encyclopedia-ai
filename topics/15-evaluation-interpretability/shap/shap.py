"""Shapley values and SHAP.

Explains one house-price prediction by trying every subset of known features
and averaging how much each feature changes the prediction when it joins.
"""
from itertools import combinations
from math import factorial

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "interaction"                  # linear, interaction, threshold
HOUSE = np.array([150, 8, 10, 3.0])    # size 30-200, location 0-10, age 0-90, bedrooms 1-6
SEED = 15

FEATURES = ["size (m²)", "location score", "age (years)", "bedrooms"]
MEAN, SD = np.array([110, 5, 30, 3.0]), np.array([35, 2, 18, 1.0])


def predict(X):
    """House price in thousands of dollars. X has one row per house."""
    size, location, age, bedrooms = X.T
    price = 120 + 2.2 * size + 25 * location + 10 * bedrooms
    if MODEL == "threshold":           # age only matters above 30 years
        return price - 3 * np.maximum(0, age - 30)
    price = price - 1.2 * age
    if MODEL == "interaction":         # a big house is worth more in a good location
        price = price + 0.5 * (size - 110) * (location - 5)
    return price


def value(known, x, background):
    """Average prediction if only the known features are fixed at x; the rest vary as in the background."""
    X = background.copy()
    X[:, list(known)] = x[list(known)]
    return predict(X).mean()


def shapley(x, background):
    n = len(x)
    v = {S: value(S, x, background) for size in range(n + 1) for S in combinations(range(n), size)}
    phi = np.zeros(n)
    for i in range(n):
        for S in v:
            if i in S:
                continue
            # share of all orderings in which exactly the features in S come before i
            weight = factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)
            phi[i] += weight * (v[tuple(sorted(S + (i,)))] - v[S])
    return phi, v[()]


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
background = rng.normal(MEAN, SD, (150, 4))
phi, base = shapley(HOUSE, background)
prediction = predict(HOUSE[None])[0]

# global importance: average size of the Shapley values over 120 other houses
houses = background[rng.integers(0, 150, 120)] + rng.normal(0, 0.3 * SD, (120, 4))
importance = np.mean([abs(shapley(h, background)[0]) for h in houses], axis=0)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6.5), height_ratios=[1.6, 1], layout="constrained")
ends = base + np.cumsum(phi)
starts = ends - phi
rows = np.arange(len(FEATURES))
top.barh(rows, phi, left=starts, height=0.62, color=np.where(phi >= 0, "C1", "C0"))
for row, start, end, p in zip(rows, starts, ends, phi):
    top.annotate(f"{p:+.1f}", (max(start, end), row), (5, 0), textcoords="offset points",
                 va="center", weight="bold", bbox=dict(fc="white", ec="none", pad=0.5))
    top.plot([end, end], [row + 0.31, row + 0.69], color="0.4", lw=1)
top.axvline(base, color="0.6", ls="--", label=f"average prediction {base:.1f}")
top.axvline(prediction, color="k", label=f"this house {prediction:.1f}")
top.set(title=f"one house, {MODEL} model", xlabel="predicted price (thousands of dollars)", yticks=rows,
        yticklabels=[f"{name} = {x:g}" for name, x in zip(FEATURES, HOUSE)], ylim=(3.8, -0.6))
room = 0.15 * np.ptp([base, *ends]) + 5
top.set_xlim(min(base, *ends) - room, max(base, *ends) + room)
top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
bottom.barh(rows, importance, 0.62, color="C3")
bottom.set(title="global importance", xlabel="mean |Shapley value| over 120 houses (thousands of dollars)",
           yticks=rows, yticklabels=FEATURES, ylim=(3.6, -0.6))
for ax in (top, bottom):
    ax.grid(False, axis="y")

print(f"{MODEL} model, {2**4} feature subsets x {len(background)} background houses")
for name, x, p in zip(FEATURES, HOUSE, phi):
    print(f"  {name:<16}{x:>6g}   Shapley value {p:+8.2f}")
print(f"average prediction          {base:.1f}")
print(f"sum of Shapley values       {phi.sum():+.2f}")
print(f"prediction - average        {prediction - base:+.2f}")
plt.show()
