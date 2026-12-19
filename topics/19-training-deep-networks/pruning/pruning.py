"""Pruning and the lottery ticket test.

Trains a small ReLU network on two spirals, deletes its smallest weights, and
checks how far that goes: without repair, after fine-tuning, and when the
surviving weights are trained again from their original starting values.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SPARSITY = 0.95         # fraction of the weights that is removed, 0 to 0.99 (the page starts at 0)
CRITERION = "magnitude"  # magnitude (remove the smallest |w|), random
DENSE_STEPS = 2500
FINE_TUNE_STEPS = 400
HIDDEN, BATCH, LEARNING_RATE = 40, 32, 0.01
RUNS = 8                # runs of the lottery ticket test
SEED = 1
WEIGHTS = ("W1", "W2", "w3")    # biases are never pruned


def spiral(n, rng):
    """Two spiral arms, one per class."""
    y, t = np.arange(n) % 2, rng.random(n)
    r, angle = 0.1 + 0.8 * t, 3.6 * t + np.pi * y
    return np.c_[r * np.cos(angle), r * np.sin(angle)] + rng.normal(0, 0.05, (n, 2)), y


def new_network(rng):
    H = HIDDEN
    return {"W1": rng.normal(0, 2, (2, H)), "b1": rng.normal(0, 1, H),
            "W2": rng.normal(0, np.sqrt(2 / H), (H, H)), "b2": np.zeros(H),
            "w3": rng.normal(0, 0.3, H), "b3": np.zeros(1)}


def forward(p, X):
    h1 = np.maximum(0, X @ p["W1"] + p["b1"])
    h2 = np.maximum(0, h1 @ p["W2"] + p["b2"])
    return h1, h2, h2 @ p["w3"] + p["b3"]


def accuracy(p):
    return np.mean((forward(p, X_test)[2] > 0) == y_test)


def train(start, mask, steps, rng):
    """Adam on the cross-entropy. Weights outside the mask stay exactly zero."""
    p = {k: start[k] * mask.get(k, 1) for k in start}
    m, v = dict.fromkeys(p, 0), dict.fromkeys(p, 0)
    for step in range(1, steps + 1):
        i = rng.integers(0, len(X), BATCH)
        h1, h2, score = forward(p, X[i])
        d = (1 / (1 + np.exp(-score)) - y[i]) / BATCH
        d2 = np.outer(d, p["w3"]) * (h2 > 0)
        d1 = (d2 @ p["W2"].T) * (h1 > 0)
        g = {"W1": X[i].T @ d1, "b1": d1.sum(0), "W2": h1.T @ d2, "b2": d2.sum(0),
             "w3": h2.T @ d, "b3": d.sum()}
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k]**2
            update = m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
            p[k] = p[k] - LEARNING_RATE * update * mask.get(k, 1)
    return p


def make_mask(p, sparsity, criterion, rng):
    """True = keep. One threshold for all weight matrices together."""
    if criterion == "random":
        return {k: rng.random(p[k].shape) >= sparsity for k in WEIGHTS}
    threshold = np.quantile(np.concatenate([abs(p[k]).ravel() for k in WEIGHTS]), sparsity)
    return {k: abs(p[k]) >= threshold for k in WEIGHTS}


def pruned(p, mask):
    return {k: p[k] * mask.get(k, 1) for k in p}


# --- train the dense network, prune it, repair it -----------------------
rng = np.random.default_rng(SEED)
(X, y), (X_test, y_test) = spiral(300, rng), spiral(300, rng)
start = new_network(rng)
dense = train(start, {}, DENSE_STEPS, rng)
mask = make_mask(dense, SPARSITY, CRITERION, rng)
sparse = pruned(dense, mask)
tuned = train(dense, mask, FINE_TUNE_STEPS, rng)

levels = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
by_size = [make_mask(dense, s, "magnitude", rng) for s in levels]
by_chance = [[make_mask(dense, s, "random", rng) for _ in range(10)] for s in levels]

# lottery ticket test: train with the same mask from the original starting values, or from new random ones
tickets = {}
for name in ("original starting values", "new random values"):
    starts = [start if name.startswith("original") else new_network(rng) for _ in range(RUNS)]
    tickets[name] = [np.array([accuracy(train(p, mask, n, rng)) for p in starts]) for n in (150, 1500)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["cut", "tuned", "weights"], ["sweep"] * 3], figsize=(10, 7),
                             layout="constrained")
g = np.linspace(-1.2, 1.2, 120)
plane = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
for key, p, title in [("cut", sparse, "pruned"), ("tuned", tuned, "pruned + fine-tuned")]:
    region = forward(p, plane)[2].reshape(120, 120) > 0
    ax[key].contourf(g, g, region, levels=[-0.5, 0.5, 1.5], colors=["C0", "C1"], alpha=0.25)
    for c in (0, 1):
        ax[key].scatter(*X_test[y_test == c].T, s=5, color=f"C{c}")
    ax[key].set(title=f"{title}: accuracy {accuracy(p):.0%}", aspect="equal", xticks=[], yticks=[])
size = np.where(mask["W2"], abs(dense["W2"]), np.nan)
ax["weights"].imshow(size, cmap="Greys", vmin=-0.3 * abs(dense["W2"]).max())
ax["weights"].set(title=f"surviving weights of W2 ({HIDDEN}×{HIDDEN})", xticks=[], yticks=[])
ax["sweep"].plot(levels, [accuracy(pruned(dense, m)) for m in by_size], "o-", label="magnitude pruning")
ax["sweep"].plot(levels, [np.mean([accuracy(pruned(dense, m)) for m in masks]) for masks in by_chance], "o-",
                 color="C3", label="random pruning (mean of 10 masks)")
ax["sweep"].plot(levels, [accuracy(train(dense, m, FINE_TUNE_STEPS, rng)) for m in by_size], "s--",
                 color="C2", label=f"magnitude + {FINE_TUNE_STEPS} steps of fine-tuning")
ax["sweep"].axhline(0.5, color="0.6", ls=":", label="guessing")
ax["sweep"].axvline(SPARSITY, color="k", lw=0.8, ls=":")
ax["sweep"].set(xlabel="sparsity (fraction of weights removed)", ylabel="test accuracy", ylim=(0.2, 1.05))
ax["sweep"].legend(loc="lower left")

kept = ", ".join(f"{mask[k].sum()} of {mask[k].size} in {k}" for k in WEIGHTS)
print(f"dense network                    accuracy {accuracy(dense):.1%}")
print(f"{f'{CRITERION} pruning, {SPARSITY:.0%}':<33}accuracy {accuracy(sparse):.1%}")
print(f"weights left: {kept}")
print(f"{f'after {FINE_TUNE_STEPS} steps of fine-tuning':<33}accuracy {accuracy(tuned):.1%}")
print(f"\nsame mask, trained from scratch, median of {RUNS} runs   150 steps   1500 steps   stuck at 50%")
for name, (early, late) in tickets.items():
    print(f"  from {name:<44}{np.median(early):>10.1%}{np.median(late):>13.1%}{np.sum(late < 0.6):>10} runs")
plt.show()
