"""Interpretable models: scorecard, rule list and EBM.

Trains three models that can be read completely, and a random forest for comparison, on
simulated pneumonia patients. Asthma lowers the risk in these data because of better care.
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PATIENT = (82, 105, 30, 1)   # age, systolic blood pressure, breaths per minute, asthma (0 or 1)
REPAIR = False               # True: delete the asthma curve of the EBM
ROUNDS, STEP = 350, 0.08     # EBM: passes over the features, learning rate
TREES = 30
SEED = 13

FEATURES = ["age", "blood pressure", "breaths", "asthma"]
CUTS = [[50, 65, 80], [100, 130], [20, 30], [0.5]]          # ranges of the scorecard
EDGES = [np.linspace(20, 100, 29), np.linspace(70, 200, 29), np.linspace(10, 45, 29),
         np.array([-0.5, 0.5, 1.5])]
rng = np.random.default_rng(SEED)


def sigmoid(t):
    return 1 / (1 + np.exp(-t))


def patients(n):
    age, pressure = np.clip(rng.normal(64, 17, n), 20, 99), np.clip(rng.normal(132, 24, n), 70, 199)
    breaths, asthma = np.clip(rng.normal(21, 6.5, n), 10, 44), rng.random(n) < 0.15
    logit = -3.6 + 0.045 * np.maximum(0, age - 50) + 1.6 * sigmoid((age - 80) / 2)
    logit += 2.2 * sigmoid((100 - pressure) / 6) + 1.6 * sigmoid((breaths - 29) / 1.5)
    logit -= 1.5 * asthma                        # minus: asthma patients get intensive care
    return np.c_[age, pressure, breaths, asthma], (rng.random(n) < sigmoid(logit)).astype(int)


# --- EBM: one curve per feature, grown in tiny steps ----------------------
def to_bins(X):
    return np.stack([np.clip(np.digitize(X[:, j], e) - 1, 0, len(e) - 2) for j, e in enumerate(EDGES)], 1)


def train_ebm(X, y):
    B, curves = to_bins(X), [np.zeros(len(e) - 1) for e in EDGES]
    start = np.log(y.mean() / (1 - y.mean()))
    logit = np.full(len(y), start)
    for _ in range(ROUNDS):
        for j, curve in enumerate(curves):
            p = sigmoid(logit)
            error = np.bincount(B[:, j], y - p, len(curve))
            weight = np.bincount(B[:, j], p * (1 - p), len(curve))
            left_e, left_w = np.cumsum(error)[:-1], np.cumsum(weight)[:-1]
            right_e, right_w = error.sum() - left_e, weight.sum() - left_w
            gain = left_e**2 / (left_w + 1) + right_e**2 / (right_w + 1)
            gain[(left_w < 4) | (right_w < 4)] = -1
            k = gain.argmax()                                     # best single split of this feature
            change = np.where(np.arange(len(curve)) <= k, left_e[k] / (left_w[k] + 1),
                              right_e[k] / (right_w[k] + 1))
            curve += STEP * change
            logit += STEP * change[B[:, j]]
    for j, curve in enumerate(curves):                            # centre every curve at 0
        middle = curve[B[:, j]].mean()
        curve -= middle
        start += middle
    return curves, start


# --- scorecard: logistic regression on ranges, rounded to whole points ----
def logistic(Z, y):
    w = np.zeros(Z.shape[1])
    for _ in range(8):
        p = sigmoid(Z @ w)
        w -= np.linalg.solve((Z.T * (p * (1 - p))) @ Z + 0.01 * np.eye(len(w)), Z.T @ (p - y) + 0.01 * w)
    return w


def ranges(X):
    return np.stack([np.searchsorted(c, X[:, j], side="right") for j, c in enumerate(CUTS)], 1)


def train_scorecard(X, y):
    R = ranges(X)
    dummies = [R[:, j] == k + 1 for j, c in enumerate(CUTS) for k in range(len(c))]
    w = list(logistic(np.stack([np.ones(len(X)), *dummies], 1).astype(float), y)[1:])
    points = []
    for c in CUTS:
        # one point = 0.5 log-odds
        block = np.round(np.array([0.0, *(w.pop(0) for _ in c)]) / 0.5).astype(int)
        points.append(block - block.min())
    total = sum(p[R[:, j]] for j, p in enumerate(points))
    return points, logistic(np.c_[np.ones(len(X)), total], y)


# --- rule list: greedily pick the rule that separates the remaining patients best
def entropy(k, n):
    p = np.clip(k / n, 1e-12, 1 - 1e-12)
    return -n * (p * np.log(p) + (1 - p) * np.log(1 - p))


def fits(rule, X):
    return np.all([X[:, j] >= t if up else X[:, j] < t for j, up, t in rule] or [np.ones(len(X), bool)],
                  axis=0)


def train_rules(X, y):
    simple = [(0, 1, t) for t in (50, 65, 75, 80, 85)] + [(1, 0, t) for t in (90, 100, 110)]
    simple += [(2, 1, t) for t in (25, 28, 30, 32)] + [(3, 1, 0.5), (0, 0, 50), (0, 0, 65)]
    candidates = [[c] for c in simple] + [[a, b] for a,
                                          b in itertools.combinations(simple, 2) if a[0] != b[0]]
    left, rules = np.ones(len(X), bool), []
    for _ in range(5):
        gains = []
        for rule in candidates:
            hit = fits(rule, X) & left
            n, rest = hit.sum(), left.sum() - hit.sum()
            gains.append(-1 if min(n, rest) < 60 else entropy(y[left].sum(),
                                                              left.sum()) - entropy(y[hit].sum(), n)
                         - entropy(y[left & ~hit].sum(), rest))
        if max(gains) < 3:
            break
        rule = candidates[int(np.argmax(gains))]
        hit = fits(rule, X) & left
        rules.append((rule, y[hit].mean(), hit.sum()))
        left &= ~hit
    return rules + [([], y[left].mean(), left.sum())]


# --- black box for comparison: random forest -------------------------------
def grow(X, y, depth=0, min_leaf=25):
    best = (entropy(y.sum(), len(y)) - 1e-9,)
    for j in rng.permutation(4)[:2] if depth < 9 and len(y) >= 2 * min_leaf else []:
        order = np.argsort(X[:, j])
        xs, ones, n = X[order, j], np.cumsum(y[order]), np.arange(1, len(y) + 1)
        at = np.flatnonzero((xs[:-1] < xs[1:]) & (n[:-1] >= min_leaf) & (len(y) - n[:-1] >= min_leaf))
        if len(at):
            cost = entropy(ones[at], n[at]) + entropy(ones[-1] - ones[at], len(y) - n[at])
            if cost.min() < best[0]:
                k = at[cost.argmin()]
                best = (cost.min(), j, (xs[k] + xs[k + 1]) / 2)
    if len(best) == 1:
        return y.mean()
    _, j, cut = best
    go = X[:, j] <= cut
    return j, cut, grow(X[go], y[go], depth + 1), grow(X[~go], y[~go], depth + 1)


def tree_risk(node, X):
    if not isinstance(node, tuple):
        return np.full(len(X), node)
    go = X[:, node[0]] <= node[1]
    return np.where(go, tree_risk(node[2], X), tree_risk(node[3], X))


# --- compute ------------------------------------------------------------
X, y = patients(1500)
X_test, y_test = patients(1500)
curves, start = train_ebm(X, y)
if REPAIR:
    curves[3][:] = 0
points, (b, a) = train_scorecard(X, y)
rules = train_rules(X, y)
forest = [grow(X[i], y[i]) for i in rng.integers(0, len(X), (TREES, len(X)))]


def rule_risk(Z):
    out = np.full(len(Z), np.nan)
    for rule, risk, _ in rules:
        out[np.isnan(out) & fits(rule, Z)] = risk
    return out


MODELS = {
    "EBM": lambda Z: sigmoid(start + sum(c[to_bins(Z)[:, j]] for j, c in enumerate(curves))),
    "scorecard": lambda Z: sigmoid(b + a * sum(p[ranges(Z)[:, j]] for j, p in enumerate(points))),
    "rule list": rule_risk,
    "random forest": lambda Z: np.mean([tree_risk(t, Z) for t in forest], axis=0),
}


def auc(score, y):
    difference = score[y == 1][:, None] - score[y == 0]
    return np.mean((difference > 0) + 0.5 * (difference == 0))


# --- draw and print -------------------------------------------------------
fig, ax = plt.subplots(2, 4, figsize=(11, 6.5), height_ratios=[1.5, 1], layout="constrained")
patient = np.array([PATIENT], float)
for j, (panel, curve) in enumerate(zip(ax[0], curves)):
    panel.stairs(curve, EDGES[j], color="C1" if j == 3 else "C0", lw=2.5)
    panel.plot(PATIENT[j], curve[to_bins(patient)[0, j]], "o", color="C1", ms=9)
    panel.axhline(0, color="0.6", ls="--")
    panel.set(title=f"EBM: {FEATURES[j]}", ylim=(-2.4, 3.2))
ax[0, 0].set_ylabel("effect on the log-odds")
ax[0, 3].set_xticks([0, 1], ["no", "yes"])
for j, (panel, p) in enumerate(zip(ax[1], points)):
    c = CUTS[j]
    labels = [f"under {c[0]}", *(f"{lo} to {hi}" for lo, hi in zip(c, c[1:])),
              f"from {c[-1]}"] if j < 3 else ["no", "yes"]
    panel.barh(range(len(p)), p, color="C2")
    panel.set(title=f"scorecard: {FEATURES[j]}", yticks=range(len(p)), yticklabels=labels, xlabel="points",
              xlim=(0, max(map(max, points)) + 0.5))
    panel.invert_yaxis()

print("rule list")
for i, (rule, risk, n) in enumerate(rules):
    text = " and ".join(f"{FEATURES[j]} {'>=' if up else '<'} {t}" for j, up, t in rule)
    start_text = "ELSE" if not rule else "IF " if i == 0 else "ELSE IF "
    print(f"  {start_text + text:<42} risk {risk:>4.0%}   ({n} patients)")
print(f"\n{'model':<15} {'test AUC':>8}   {'this patient':>12}   without / with asthma")
flipped = np.repeat(patient, 2, 0)
flipped[:, 3] = 0, 1
for name, model in MODELS.items():
    no, yes = model(flipped)
    print(f"{name:<15} {auc(model(X_test),
                            y_test):>8.3f}   {model(patient)[0]:>12.0%}   {no:>7.0%} / {yes:.0%}")
plt.show()
