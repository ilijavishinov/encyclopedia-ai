"""Implicit regularization: with more weights than data, the optimizer picks the solution.

Sixty weights, 25 examples, three weights that matter. Plain gradient descent and a tiny
two-layer model w = u^2 - v^2 both fit perfectly, and they find very different weights.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
START = 0.316          # starting size alpha of the two-layer model
TRAINING = "gd"        # gd: all examples per step;  sgd: one example;  noise: one example, noisy label
N = 25                 # training examples
SEED = 1

D = 60
SETTINGS = {"gd": (0.02, 3000), "sgd": (0.01, 15000), "noise": (0.01, 15000)}   # learning rate, steps


def problem(n, rng):
    """Random inputs, sparse truth, exact targets."""
    w = np.zeros(D)
    w[[8, 28, 48]] = 2, -1.5, 1
    X = rng.normal(size=(n, D))
    return X, X @ w, w


def train(X, y, alpha, kind, rng):
    """Gradient descent on u and v. The model is linear in x, but not in its weights."""
    lr, steps = SETTINGS[kind]
    u, v = np.full(D, alpha), np.full(D, alpha)
    who = rng.integers(len(y), size=steps)
    noise = rng.choice([-1.0, 1.0], size=steps) * (np.arange(steps) < 0.7 * steps) * (kind == "noise")
    for t in range(steps):
        w = u * u - v * v
        if kind == "gd":
            g = (X @ w - y) @ X / len(y)
        else:
            x = X[who[t]]
            g = (x @ w - y[who[t]] + noise[t]) * x
        u = u - 2 * lr * g * u               # the step is proportional to the weight itself:
        v = v + 2 * lr * g * v               # large weights grow faster, small ones stay small
    return u * u - v * v


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X, y, truth = problem(N, rng)
error = lambda w: np.linalg.norm(w - truth) / np.linalg.norm(truth)

plain = np.zeros(D)                          # plain gradient descent on w, started at 0 ...
for _ in range(20000):
    plain -= 0.1 / N * (X @ plain - y) @ X
shortest = np.linalg.pinv(X) @ y             # ... ends at the shortest of all perfect solutions
two_layer = train(X, y, START, TRAINING, rng)
alphas = np.array([0.01, 0.03, 0.06, 0.13, 0.25, 0.5])
sweep = {k: [error(train(X, y, a, k, np.random.default_rng(SEED + 50))) for a in alphas] for k in SETTINGS}

# the same story with two weights and one equation w1 + 2 w2 = 2
ONE = np.array([1.0, 2.0])


def path(alpha):
    u, v, out = np.full(2, alpha), np.full(2, alpha), [np.zeros(2)]
    for _ in range(4000):
        g = ((u * u - v * v) @ ONE - 2) * ONE
        u, v = u * (1 - 0.02 * g), v * (1 + 0.02 * g)
        out.append(u * u - v * v)
    return np.array(out)


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["two", "err"], ["w", "w"]], figsize=(9, 7), layout="constrained")
ax["two"].plot([-1, 1.6], [1.5, 0.2], "k", lw=2, label="zero loss")
ax["two"].plot([0, 0.4], [0, 0.8], "C1", lw=2.5, marker="o", markevery=[1], label="plain descent")
for a in (0.01, 0.1, 0.3, 0.7):
    ax["two"].plot(*path(a).T, "C0", lw=2, alpha=0.4 + 0.15 * np.log10(0.01 / a) + 0.3)
    ax["two"].plot(*path(a)[-1], "C0o", ms=5)
ax["two"].plot([], [], "C0", label="two-layer, α = 0.01 to 0.7")
ax["two"].plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], "C0:", lw=1)
circle = np.linspace(0, 2 * np.pi, 100)
ax["two"].plot(0.8**0.5 * np.cos(circle), 0.8**0.5 * np.sin(circle), "C1:", lw=1)
ax["two"].set(title="two weights, one equation", xlabel="w₁", ylabel="w₂", xlim=(-1, 1.5), ylim=(-0.5, 1.5))
ax["two"].set_aspect("equal")
ax["two"].legend(fontsize=8, loc="lower right")
ax["err"].axhline(error(shortest), color="C1", lw=2, label="plain descent")
for k, c, name in [("gd", "C0", "two-layer, all examples"), ("sgd", "C6", "two-layer, one example"),
                   ("noise", "C2", "two-layer, noisy labels")]:
    ax["err"].semilogx(alphas, sweep[k], c + "o-", lw=2, ms=4, label=name)
ax["err"].set(title="distance to the true weights", xlabel="start α", ylabel="relative error", ylim=(0, 1))
ax["err"].legend(fontsize=8)
j = np.arange(1, D + 1)
ax["w"].bar(j, truth, color="0.8", width=1.5, label="true weights")
ax["w"].plot(j, plain, "C1o", ms=4, alpha=0.8, label="plain descent")
ax["w"].plot(j, two_layer, "C0o", ms=5, label=f"two-layer, α = {START}, {TRAINING}")
ax["w"].set(xlabel="weight number", ylabel="value", title=f"{N} examples, {D} weights: both fit the data")
ax["w"].legend(fontsize=8)

rms = lambda w: np.sqrt(np.mean((X @ w - y)**2))
print(f"distance between plain descent and the shortest solution: {np.linalg.norm(plain - shortest):.1e}")
print("                 training error   error of w   sum |w|")
for name, w in [("plain descent", plain), ("two-layer", two_layer), ("truth", truth)]:
    print(f"{name:16s} {rms(w):10.4f} {error(w):13.2f} {abs(w).sum():10.1f}")
print("two weights, α = 0.01: ends at", path(0.01)[-1].round(2))
plt.show()
