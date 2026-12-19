"""Neuro-symbolic reasoning: learn digits from a rule about pairs of them.

A softmax layer sees points from four clouds (the digits 0 to 3). The only labels are
answers of a rule, such as the sum of two digits. Some rules leave room for shortcuts.
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RULE = "difference"                  # sum, difference, same, parity
TRAINING_PAIRS = 200
DIRECT_LABELS = 0                    # 0 to 4 points with their digit given: first a 0, then a 1, 2, 3
STARTS = 20                          # number of random starts
SEED = 7

RULES = {
    "sum": lambda a, b: a + b,
    "difference": lambda a, b: np.abs(a - b),
    "same": lambda a, b: (a == b).astype(int),
    "parity": lambda a, b: (a + b) % 2,
}
DIGITS, PER_DIGIT, STEPS, RATE = 4, 40, 300, 0.03
rule = RULES[RULE]
rng = np.random.default_rng(SEED)
centers = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
digit = np.repeat(np.arange(DIGITS), PER_DIGIT)
points = centers[digit] + 0.36 * rng.normal(size=(len(digit), 2))
features = np.c_[points, np.ones(len(points))]
answer_of = rule(*np.meshgrid(range(DIGITS), range(DIGITS), indexing="ij"))     # 4 x 4 table of the rule


# --- the method --------------------------------------------------------------
def softmax(z):
    p = np.exp(z - z.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def train(rng):
    """Minimise -log P(answer of the rule) with Adam; the rule hands back a corrected belief."""
    i, j = rng.integers(0, len(digit), (2, TRAINING_PAIRS))
    allowed = answer_of[None] == rule(digit[i], digit[j])[:, None, None]
    labelled = np.arange(DIRECT_LABELS) * PER_DIGIT
    W = 0.3 * rng.normal(size=(3, DIGITS))
    m, v, history = np.zeros_like(W), np.zeros_like(W), []
    for t in range(1, STEPS + 1):
        p = softmax(features @ W)
        joint = p[i][:, :, None] * p[j][:, None, :] * allowed             # combinations that fit the answer
        joint /= np.maximum(joint.sum((1, 2), keepdims=True), 1e-12)
        error = np.zeros_like(p)                                          # belief minus corrected belief
        np.add.at(error, i, (p[i] - joint.sum(2)) / TRAINING_PAIRS)
        np.add.at(error, j, (p[j] - joint.sum(1)) / TRAINING_PAIRS)
        if DIRECT_LABELS:
            error[labelled] += (p[labelled] - np.eye(DIGITS)[digit[labelled]]) / DIRECT_LABELS
        g = features.T @ error + 1e-3 * W
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g * g
        W -= RATE * m / (1 - 0.9 ** t) / (np.sqrt(v / (1 - 0.99 ** t)) + 1e-8)
        history.append(scores(W))
    return W, np.array(history)


test_i, test_j = rng.integers(0, len(digit), (2, 2000))


def scores(W):
    """Share right for the trained rule, for the digits, and for a new rule (a > b) that was never trained."""
    said = (features @ W).argmax(1)
    a, b = said[test_i], said[test_j]
    x, y = digit[test_i], digit[test_j]
    return np.mean(rule(a, b) == rule(x, y)), np.mean(said == digit), np.mean((a > b) == (x > y))


def readings():
    """All maps from true digits to names that no question of this kind can tell apart."""
    maps = (np.array(p) for p in itertools.product(range(DIGITS), repeat=DIGITS))
    return [p for p in maps if (answer_of[np.ix_(p, p)] == answer_of).all()
            and (p[:DIRECT_LABELS] == np.arange(DIRECT_LABELS)).all()]


# --- compute ------------------------------------------------------------
runs = [train(np.random.default_rng([SEED, s])) for s in range(STARTS)]
final = np.array([history[-1] for _, history in runs])
fits = readings()
shown = int(np.argmin(final[:, 1]))                                       # the start with the worst digits

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
W, history = runs[shown]
axis = np.linspace(-2.1, 2.1, 200)
gx, gy = np.meshgrid(axis, axis)
named = (np.stack([gx, gy, np.ones_like(gx)], -1) @ W).argmax(-1)
ax[0].contourf(gx, gy, named, levels=np.arange(DIGITS + 1) - 0.5, colors=["C0", "C1", "C2", "C3"], alpha=0.25)
for (x, y), d in zip(points, digit):
    ax[0].text(x, y, d, color=f"C{d}", ha="center", va="center", fontsize=8, weight="bold")
for d, (x, y) in enumerate(centers):
    said = np.bincount((features[digit == d] @ W).argmax(1)).argmax()
    ax[0].text(x, 1.9 * y, f"called {said}", ha="center", va="center")
ax[0].set(title=f"worst of {STARTS} starts", xlim=(-2.1, 2.1), ylim=(-2.1, 2.1), xticks=[], yticks=[])
curves = [("trained rule", "C2"), ("digits", "C1"), ("new rule: a > b", "C4")]
for k, (name, color) in enumerate(curves):
    ax[1].plot(history[:, k], color=color, label=name)
    place = k + 0.8 * (np.arange(STARTS) / STARTS - 0.5)
    ax[2].bar(place, np.sort(final[:, k]), 0.8 / STARTS, color=color)
ax[1].set(title="training from this start", xlabel="step", ylabel="share right", ylim=(-0.03, 1.05))
ax[1].legend(fontsize=8)
ax[2].set(title="every start, sorted", ylabel="share right", ylim=(0, 1.05))
ax[2].set_xticks(range(3), ["trained rule", "digits", "a > b"])

print(f"label for each pair        {RULE}, {DIRECT_LABELS} direct labels, {TRAINING_PAIRS} pairs")
print(f"readings that fit the rule {len(fits)}:", *("".join(map(str, p)) for p in fits[:6]),
      *["..."] * (len(fits) > 6))
print(f"trained rule right         {final[:, 0].mean():.0%} on average over {STARTS} starts")
print(f"digits right               in {(final[:, 1] > 0.9).sum()} of {STARTS} starts")
print(f"new rule a > b right       {final[:, 2].mean():.0%} on average, "
      f"{final[:, 2].min():.0%} in the worst start")
plt.show()
