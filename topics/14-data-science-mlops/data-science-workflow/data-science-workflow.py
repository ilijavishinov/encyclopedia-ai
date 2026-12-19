"""The data science workflow: the order of the work decides what a project earns.

A simulated churn project. Five improvements can be made in any order. Every combination is really
trained and scored in money, so that all orders can be compared.
"""
from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PLAN = ["model", "data", "feature", "clean", "question"]  # any order, steps may be left out
RELEASE_EVERY_VERSION = True    # False: only the last version goes live
WEEKS = 26                      # how long we look at the project
CONTACTED = 0.20                # share of the customers who get an offer
SEED = 0
REPEATS = 8                     # repeated projects that are averaged

WORK = {"question": 2, "clean": 3, "data": 4, "feature": 2, "model": 3}   # weeks per step
FIRST_VERSION = 2               # weeks until the first simple version
VALUE, COST = 100, 10           # of a kept customer / of one offer


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# --- the world: usage drop, complaints, price sensitivity ---------------
def leave_without_offer(X):
    return sigmoid(-1.3 + 1.1 * X[:, 0] + 1.5 * X[:, 1])


def leave_with_offer(X):        # the offer works for price-sensitive people, not for angry ones
    return leave_without_offer(X) * (1 - 0.75 * sigmoid(3 * X[:, 2] - 2 * X[:, 1]))


population = np.random.default_rng(SEED).normal(size=(1500, 3))
P0, P1 = leave_without_offer(population), leave_with_offer(population)


def columns(X, steps):
    X = X if "feature" in steps else X[:, :2]
    parts = [np.ones(len(X)), *X.T]
    if "model" in steps:        # squares and products
        parts += [X[:, i] * X[:, j] for i in range(X.shape[1]) for j in range(i, X.shape[1])]
    return np.column_stack(parts)


def logistic_regression(A, y):
    """Newton's method with a little ridge penalty for stability."""
    w = np.zeros(A.shape[1])
    for _ in range(7):
        p = sigmoid(A @ w)
        H = (A.T * (p * (1 - p))) @ A + 0.5 * np.eye(len(w))
        w += np.linalg.solve(H, A.T @ (y - p) - 0.5 * w)
    return w


def train_and_rank(steps, rng):
    """One project: simulate the data, fit, and return the customers ordered by score."""
    n = 1500 if "data" in steps else 300
    X = rng.normal(size=(n, 3))
    offer = (np.arange(n) % 2 == 1) & ("question" in steps)     # a small experiment: half get the offer
    y = (rng.random(n) < np.where(offer, leave_with_offer(X), leave_without_offer(X))).astype(float)
    if "clean" not in steps:
        wrong = rng.random(n) < 0.20
        y[wrong] = 1 - y[wrong]                                 # wrong outcomes
        mixed_up = rng.random(n) < 0.25
        X[mixed_up, 0] = rng.normal(size=mixed_up.sum())        # usage of another customer
    A, everyone = columns(X, steps), columns(population, steps)
    score = sigmoid(everyone @ logistic_regression(A[~offer], y[~offer]))
    if "question" in steps:                                     # how much does the offer lower the risk?
        score -= sigmoid(everyone @ logistic_regression(A[offer], y[offer]))
    return np.argsort(-score)


versions = {}


def evaluate(steps):
    """Profit per week (1,000 customers) and what happens to the offers sent."""
    key = frozenset(steps)
    if key not in versions:
        k, mix = round(CONTACTED * len(P0)), np.zeros(3)
        for r in range(REPEATS):
            top = train_and_rank(key, np.random.default_rng([SEED, r]))[:k]
            mix += np.array([(1 - P0[top]).mean(), (P0 - P1)[top].mean(), P1[top].mean()]) / REPEATS
        versions[key] = 1000 * CONTACTED * (VALUE * mix[1] - COST), mix
    return versions[key]


def weekly_profit(plan):
    """Profit in each week, given which version is live."""
    done = FIRST_VERSION + np.cumsum([0] + [WORK[s] for s in plan])
    profit = np.zeros(WEEKS)
    for i, week in enumerate(done):
        if RELEASE_EVERY_VERSION or i == len(plan):
            profit[week:] = evaluate(plan[:i])[0]
    return profit


# --- compute ------------------------------------------------------------
all_plans = [p for k in range(6) for p in permutations(WORK, k)]
best = max(all_plans, key=lambda p: weekly_profit(p).sum())
mine = weekly_profit(PLAN)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7), layout="constrained")
weeks = np.arange(WEEKS + 1)
top.stairs(mine, weeks, fill=True, color="C0", alpha=0.18)
top.stairs(mine, weeks, color="C0", lw=2.5, label="your plan (area = total value)")
top.stairs(weekly_profit(best), weeks, color="C2", ls="--", lw=2, label="best order: " + " → ".join(best))
top.set(xlabel="week", ylabel="profit per week", title="what the live version earns")
top.legend(loc="upper left")
top.margins(y=0.25)

names = ["first simple version"] + [f"{i}. {s}" for i, s in enumerate(PLAN, 1)]
mixes = np.array([evaluate(PLAN[:i])[1] for i in range(len(names))])
left = np.zeros(len(names))
for part, color, label in zip(mixes.T, ["0.88", "C2", "C7"],
                              ["would have stayed anyway", "kept by the offer", "leaves in spite of the offer"]):
    bottom.barh(names, part, left=left, color=color, label=label)
    left += part
bottom.invert_yaxis()
bottom.set(xlabel="share of the offers sent", xlim=(0, 1))
bottom.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncols=3)

print(f"your plan    {mine.sum():>8,.0f}   {' → '.join(PLAN)}")
print(f"best order   {weekly_profit(best).sum():>8,.0f}   {' → '.join(best)}")
print("profit per week after each step of your plan:")
for name, i in zip(names, range(len(names))):
    print(f"  {name:<22}{evaluate(PLAN[:i])[0]:>7,.0f}")
plt.show()
