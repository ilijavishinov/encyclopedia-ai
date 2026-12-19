"""Learning from a stream: a Hoeffding tree, an online linear model and a drift detector.

Every example is predicted first, then learned once and thrown away. In the middle of the
stream the world changes. Who notices, and who recovers?
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DRIFT = "sudden"          # none, sudden, gradual
DELTA = 1e-6              # Hoeffding bound: allowed risk of a wrong split
RATE = 10**-1.5           # learning rate of the online linear model
SEED = 1
STREAMS = 5               # average over this many streams
LENGTH, NOISE, BINS, WINDOW, FROZEN_AFTER = 12000, 0.1, 16, 400, 2000


def truth(x, y, t):
    """The hidden rule at time t."""
    if DRIFT == "gradual":
        angle = 0.75 * np.pi * min(max((t / LENGTH - 0.25) / 0.5, 0), 1)
        return (x - 0.5) * np.cos(angle) + (y - 0.5) * np.sin(angle) > 0
    if DRIFT == "sudden" and t >= LENGTH / 2:
        return x <= 0.75 and y > 0.45
    return y > 0.3 if x > 0.35 else y > 0.75


def entropy(counts):
    n = counts.sum(-1, keepdims=True)
    p = counts / np.maximum(n, 1)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(-1)


class Leaf:
    """A leaf stores only counts: feature x bin x class. It turns into a split when it is sure."""

    def __init__(self, low, high, guess=0):
        self.low, self.high, self.guess = low, high, guess
        self.counts, self.n, self.feature = np.zeros((2, BINS, 2)), 0, None

    def find(self, x):
        node = self
        while node.feature is not None:
            node = node.left if x[node.feature] < node.cut else node.right
        return node

    def learn(self, x, label):
        leaf = self.find(x)
        for f in (0, 1):
            share = (x[f] - leaf.low[f]) / (leaf.high[f] - leaf.low[f])
            leaf.counts[f, min(int(share * BINS), BINS - 1), label] += 1
        leaf.n += 1
        if leaf.n > 5:
            leaf.guess = int(leaf.counts[0, :, 1].sum() > leaf.n / 2)
        if leaf.n % 50 == 0:
            leaf.try_split()

    def try_split(self):
        total = self.counts[0].sum(0)
        below = self.counts.cumsum(1)[:, :-1]                       # class counts left of every candidate cut
        above = total - below
        gain = entropy(total) - (below.sum(-1) * entropy(below) + above.sum(-1) * entropy(above)) / self.n
        best = gain.max(1)                                          # best cut of each feature
        f = int(best.argmax())
        epsilon = np.sqrt(np.log(1 / DELTA) / (2 * self.n))         # Hoeffding's bound
        if best[f] > 0.01 and (best[f] - best[1 - f] > epsilon or epsilon < 0.05):
            cut = self.low[f] + (self.high[f] - self.low[f]) * (gain[f].argmax() + 1) / BINS
            middle_low, middle_high = list(self.low), list(self.high)
            middle_high[f] = middle_low[f] = cut
            self.left, self.right = Leaf(self.low, middle_high, self.guess), Leaf(middle_low, self.high, self.guess)
            self.feature, self.cut = f, cut


class DriftDetector:
    """DDM: alarm when the error rate is three standard deviations above its best level."""

    def __init__(self):
        self.n, self.errors, self.best = 0, 0, (9, 9)

    def update(self, wrong):
        self.n, self.errors = self.n + 1, self.errors + wrong
        p = self.errors / self.n
        s = np.sqrt(p * (1 - p) / self.n)
        if self.n > 200 and p + s < sum(self.best):
            self.best = p, s
        return self.n > 300 and p + s > self.best[0] + 3 * self.best[1]


def run(seed):
    rng = np.random.default_rng(seed)
    points, flips = rng.random((LENGTH, 2)).tolist(), rng.random(LENGTH) < NOISE
    trees = {name: Leaf([0, 0], [1, 1]) for name in ("frozen", "tree", "tree + detector")}
    weights, detector, alarms = np.zeros(4), DriftDetector(), []
    right = {name: np.zeros(LENGTH) for name in ("frozen", "linear", "tree", "tree + detector")}
    for t, x in enumerate(points):
        label = int(truth(*x, t) != flips[t])
        a, b = 2 * x[0] - 1, 2 * x[1] - 1
        features = np.array([1, a, b, a * b])
        score = weights @ features
        right["linear"][t] = (score > 0) == label                   # first test ...
        weights -= RATE * (1 / (1 + np.exp(-score)) - label) * features   # ... then train
        for name, tree in trees.items():
            right[name][t] = tree.find(x).guess == label
            if name != "frozen" or t < FROZEN_AFTER:
                tree.learn(x, label)
        if detector.update(1 - right["tree + detector"][t]):
            alarms.append(t)
            trees["tree + detector"], detector = Leaf([0, 0], [1, 1]), DriftDetector()
    return right, alarms


# --- compute ------------------------------------------------------------
runs = [run([SEED, s]) for s in range(STREAMS)]
second_half = {name: np.mean([r[name][LENGTH // 2:].mean() for r, _ in runs]) for name in runs[0][0]}

# --- draw ---------------------------------------------------------------
fig, (left, side) = plt.subplots(1, 2, figsize=(10, 4.2), width_ratios=[2, 1], layout="constrained")
right, alarms = runs[0]
colors = {"frozen": "C3", "linear": "C6", "tree": "C9", "tree + detector": "C0"}
for name, hits in right.items():
    recent = np.convolve(hits, np.ones(WINDOW) / WINDOW, "valid")
    left.plot(np.arange(WINDOW, LENGTH + 1), recent, color=colors[name], label=name)
left.axhline(1 - NOISE, color="0.5", ls=":", label="best possible")
if DRIFT == "sudden":
    left.axvline(LENGTH / 2, color="0.5")
for k, t in enumerate(alarms):
    left.plot(t, 0.97, "v", color="C7", ms=9, label="drift alarm" if k == 0 else None)
left.set(title=f"one stream, change: {DRIFT}", xlabel="examples seen", ylabel=f"accuracy on the last {WINDOW}",
         ylim=(None, 1))
left.legend(ncols=2, loc="lower left")
side.barh(list(second_half), list(second_half.values()), color=[colors[n] for n in second_half])
for k, value in enumerate(second_half.values()):
    side.text(value - 0.01, k, f"{value:.0%}", ha="right", va="center", color="white", weight="bold")
side.set(title=f"second half, {STREAMS} streams", xlabel="accuracy", xlim=(0, 1))
side.invert_yaxis()

for name, value in second_half.items():
    print(f"{name:16s} {value:.1%} right in the second half")
print("drift alarms in each stream:", [a for _, a in runs])
plt.show()
