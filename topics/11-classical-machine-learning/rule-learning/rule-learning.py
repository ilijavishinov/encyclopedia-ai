"""Rule learning by separate-and-conquer (a small RIPPER).

Grows one IF-THEN rule at a time with the FOIL gain, prunes it on held-back data,
removes the cases it covers and continues with the rest.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRUTH = "two"        # two (boxes), diagonal, disc
LABEL_NOISE = 0.05   # share of wrong labels
MAX_RULES = 20
PRUNE = True
N = 240
SEED = 6
NAMES, UNITS = ["temperature", "vibration"], ["°C", "mm/s"]

rng = np.random.default_rng(SEED)


def truth(X):
    temp, vib = X.T
    if TRUTH == "two":
        return (temp > 68) & (vib > 5) | (temp < 45) & (vib > 3) & (vib < 6.5)
    if TRUTH == "diagonal":
        return (temp - 20) / 80 + vib / 10 > 1.15
    return ((temp - 60) / 26) ** 2 + ((vib - 5) / 3.2) ** 2 < 1


def sample(n):
    X = np.c_[rng.uniform(20, 100, n), rng.uniform(0, 10, n)]
    return X, truth(X) ^ (rng.uniform(size=n) < LABEL_NOISE)


def covers(rule, X):
    """A rule is a list of conditions (feature, '>' or '<=', threshold); all must hold."""
    hit = np.ones(len(X), bool)
    for f, op, t in rule:
        hit &= (X[:, f] > t) if op == ">" else (X[:, f] <= t)
    return hit


def best_condition(rule, X, y):
    """Try every threshold of every feature; return the condition with the highest FOIL gain."""
    inside = covers(rule, X)
    X, y = X[inside], y[inside]
    best_gain, best = 1e-6, None
    for f in range(2):
        order = np.argsort(X[:, f])
        x, positive = X[order, f], y[order]
        p_low = np.cumsum(positive)[:-1]               # positives and negatives at or below each cut
        n_low = np.arange(1, len(x)) - p_low
        for op, p, n in [("<=", p_low, n_low), (">", y.sum() - p_low, (~y).sum() - n_low)]:
            purity = np.maximum(p, 1e-12) / (p + n)
            gain = p * (np.log2(purity) - np.log2(y.mean()))
            k = gain.argmax()
            if gain[k] > best_gain:
                best_gain, best = gain[k], (f, op, round((x[k] + x[k + 1]) / 2, 2))
    return best


def value_when_pruned(rule, X, y):
    hit = y[covers(rule, X)]
    return (hit.sum() - (~hit).sum()) / len(hit) if len(hit) else -1


def learn(X, y):
    rules, X_left, y_left = [], X, y
    while len(rules) < MAX_RULES and y_left.any():
        order = rng.permutation(len(X_left))
        grow, held = np.split(order, [round(len(order) * 2 / 3)]) if PRUNE else (order, order[:0])
        rule = []
        while (~y_left[grow][covers(rule, X_left[grow])]).any():   # some healthy machine is still covered
            condition = best_condition(rule, X_left[grow], y_left[grow])
            if condition is None or condition in rule:
                break
            rule.append(condition)
        if PRUNE and rule:
            values = [value_when_pruned(rule[:k], X_left[held], y_left[held]) for k in range(1, len(rule) + 1)]
            rule = rule[: int(np.argmax(values)) + 1]
            if max(values) <= 0:                                   # wrong at least half of the time: stop
                break
        hit = covers(rule, X_left)
        if not rule or not hit.any():
            break
        rules.append((rule, hit.sum(), y_left[hit].mean()))
        X_left, y_left = X_left[~hit], y_left[~hit]
    return rules


def predict(rules, X):
    return np.any([covers(r, X) for r, *_ in rules], axis=0) if rules else np.zeros(len(X), bool)


def box(rule):
    low, high = np.array([20.0, 0.0]), np.array([100.0, 10.0])
    for f, op, t in rule:
        if op == ">":
            low[f] = max(low[f], t)
        else:
            high[f] = min(high[f], t)
    return low, high


def in_words(rule):
    parts = []
    for f, (lo, hi) in enumerate(zip(*box(rule))):
        above, below = lo > (20, 0)[f], hi < (100, 10)[f]
        if above and below:
            parts.append(f"{lo:g} < {NAMES[f]} <= {hi:g} {UNITS[f]}")
        elif above or below:
            parts.append(f"{NAMES[f]} {'>' if above else '<='} {lo if above else hi:g} {UNITS[f]}")
    return " AND ".join(parts)


X, y = sample(N)
X_test, y_test = sample(20000)
rules = learn(X, y)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.4), width_ratios=[1.5, 1], layout="constrained")
for k, (rule, *_) in enumerate(rules):
    low, high = box(rule)
    color = ["C2", "C6", "C3", "C4", "C5", "C7"][k % 6]
    left.add_patch(plt.Rectangle(low, *(high - low), facecolor=color, alpha=0.2))
    left.add_patch(plt.Rectangle(low, *(high - low), fill=False, edgecolor=color, lw=2))
left.scatter(*X[y].T, s=18, color="C1", edgecolor="white", lw=0.4, label="failed")
left.scatter(*X[~y].T, s=18, color="C0", edgecolor="white", lw=0.4, label="OK")
gx, gy = np.meshgrid(np.linspace(20, 100, 400), np.linspace(0, 10, 400))
left.contour(gx, gy, truth(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape), levels=[0.5], colors="0.3", linestyles="--")
left.set(title="learned rules (boxes) and hidden truth (dashed)", xlabel="temperature (°C)", ylabel="vibration (mm/s)")
left.legend(loc="upper left", framealpha=0.9, frameon=True)
used = range(len(rules) + 1)
for name, A, b, color in [("training", X, y, "C3"), ("new machines", X_test, y_test, "C2")]:
    right.plot(used, [np.mean(predict(rules[:k], A) == b) for k in used], "o-", color=color, ms=4, label=name)
right.axhline(1 - LABEL_NOISE, color="k", ls=":", label="best possible")
right.set(title="accuracy", xlabel="rules used")
right.legend(loc="lower right")

for k, (rule, size, purity) in enumerate(rules[:6]):
    print(f"{'ELSE IF' if k else 'IF'} {in_words(rule)} THEN failure   (covers {size}, {purity:.0%} right)")
print(f"... and {len(rules) - 6} more rules\nELSE OK" if len(rules) > 6 else "ELSE OK")
print(f"\nrules {len(rules)}, conditions {sum(len(r) for r, *_ in rules)}")
print(f"training accuracy {np.mean(predict(rules, X) == y):.1%}")
print(f"accuracy on new machines {np.mean(predict(rules, X_test) == y_test):.1%}")
plt.show()
