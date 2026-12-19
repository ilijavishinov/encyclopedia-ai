"""Model compression for deployment: prune, quantize, distill.

A small network learns two spirals. Then it is made smaller in three ways, and every version is
placed in one plot: how many bytes does it need, and how accurate is it on new points?
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WIDTH = 24              # neurons per layer of your network: 24 = the large one; 12, 8, 6, 4 = students
PRUNE = 0.5             # share of the weights set to 0
BITS = 8                # bits per weight (2 to 32)
TRAIN_AFTER = True      # train a little more after pruning
SEED = 1

BIG, STUDENTS = 24, [12, 8, 6, 4]
rng = np.random.default_rng(SEED)


def spirals(n):
    y, t = np.arange(n) % 2, np.sqrt(rng.random(n))
    r, angle = 0.08 + 0.87 * t, 7 * t + np.pi * y
    return np.c_[r * np.cos(angle), r * np.sin(angle)] + rng.normal(0, 0.06, (n, 2)), y.astype(float)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


# --- a network 2 -> w -> w -> 1 with ReLU; P is the list of its weight arrays ---
def new_network(w):
    return [rng.normal(0, 1.2, (2, w)), rng.normal(0, 0.5, w),
            rng.normal(0, np.sqrt(2 / w), (w, w)), np.zeros(w),
            rng.normal(0, np.sqrt(1 / w), w), np.zeros(1)]


def forward(P, X):
    a = np.maximum(X @ P[0] + P[1], 0)
    b = np.maximum(a @ P[2] + P[3], 0)
    return a, b, b @ P[4] + P[5]


def train(P, X, y, steps, rate, masks=None):
    """Adam with batches of 32. The targets y may be probabilities given by a teacher."""
    P = [p.copy() for p in P]
    M, V = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    for s in range(1, steps + 1):
        i = rng.integers(len(X), size=32)
        a, b, out = forward(P, X[i])
        g = (sigmoid(out) - y[i]) / 32
        db = np.outer(g, P[4]) * (b > 0)
        da = db @ P[2].T * (a > 0)
        grads = [X[i].T @ da, da.sum(0), a.T @ db, db.sum(0), b.T @ g, g.sum(keepdims=True)]
        for k, grad in enumerate(grads):
            if masks:
                grad = grad * masks[k]                      # removed weights stay 0
            M[k] = 0.9 * M[k] + 0.1 * grad
            V[k] = 0.999 * V[k] + 0.001 * grad**2
            step = M[k] / (1 - 0.9**s) / (np.sqrt(V[k] / (1 - 0.999**s)) + 1e-8)
            P[k] -= rate * (1 - 0.95 * s / steps) * step
    return P


# --- the two ways to squeeze a trained network --------------------------
def prune(P, share):
    """Set the weights closest to zero to exactly zero."""
    sizes = np.sort(np.abs(np.concatenate([p.ravel() for p in P])))
    k = round(share * len(sizes))
    masks = [np.abs(p) > (sizes[k - 1] if k else -1) for p in P]
    return [p * m for p, m in zip(P, masks)], masks


def quantize(P, bits):
    """Move every weight to the nearest mark of a ruler with 2^bits - 1 marks, one ruler per layer."""
    if bits >= 32:
        return P
    steps = [np.abs(p).max() / (2 ** (bits - 1) - 1) or 1 for p in P]
    return [d * np.round(p / d) for p, d in zip(P, steps)]


def compress(w, share, bits):
    P, masks = prune(networks[w], share)
    if TRAIN_AFTER and share > 0:
        P = train(P, *(labelled if w == BIG else rated), 500, 0.004, masks)
    P = quantize(P, bits)
    n = sum(p.size for p in P)
    size = min(n * bits, n + (1 - share) * n * bits) / 8    # 1 extra bit per weight says "is it zero?"
    return size, np.mean((forward(P, X_test)[2] > 0) == y_test), P


# --- compute ------------------------------------------------------------
labelled, (X_test, y_test) = spirals(400), spirals(2000)
networks = {BIG: train(new_network(BIG), *labelled, 2500, 0.012)}
X_free = rng.uniform(-1.15, 1.15, (6000, 2))                # no labels: the large network rates them
rated = (X_free, sigmoid(forward(networks[BIG], X_free)[2]))
for w in STUDENTS:
    networks[w] = train(new_network(w), *rated, 4000, 0.02)

large, mine = compress(BIG, 0, 32), compress(WIDTH, PRUNE, BITS)
curves = {"only fewer bits": [compress(BIG, 0, b) for b in (32, 16, 8, 7, 6, 5, 4, 3, 2)],
          "only pruning (32 bits)": [compress(BIG, s, 32) for s in (0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8)],
          "smaller students (32 bits)": [large] + [compress(w, 0, 32) for w in STUDENTS]}

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplot_mosaic("ab;cc", figsize=(9, 8), layout="constrained")
ax, line = axes["a"], np.linspace(-1.15, 1.15, 150)
grid = np.stack(np.meshgrid(line, line), -1).reshape(-1, 2)
ax.contourf(line, line, sigmoid(forward(mine[2], grid)[2]).reshape(150, 150), 20, cmap="RdBu_r", alpha=0.5)
ax.contour(line, line, forward(networks[BIG], grid)[2].reshape(150, 150), [0], colors="k", linestyles="--")
ax.scatter(*X_test[:400].T, c=np.where(y_test[:400] > 0, "C1", "C0"), s=6)
ax.set(title="colours: compressed, dashed: large network", aspect="equal", xticks=[], yticks=[])

ax = axes["b"]
bins = np.linspace(-1, 1, 42) * max(np.abs(networks[WIDTH][2]).max(), np.abs(mine[2][2]).max())
ax.hist(networks[WIDTH][2].ravel(), bins, color="0.75", label="before")
kept = mine[2][2].ravel()
ax.hist(kept[kept != 0], bins, color="C2", rwidth=0.5, label="after (zeros not drawn)")
ax.set(title=f"middle layer, {np.mean(kept == 0):.0%} of the weights are 0", xlabel="weight", ylabel="number")
ax.legend()

ax = axes["c"]
for name, points in curves.items():
    ax.plot([p[0] for p in points], [p[1] for p in points], "o-", ms=4, label=name)
ax.plot(*large[:2], "ko", ms=9, label="large network")
ax.plot(*mine[:2], "o", color="C3", ms=11, label="your choice")
ax.set(xscale="log", xlabel="size in bytes", ylabel="accuracy", ylim=(0.6, 1.01))
ax.legend()

print(f"large network: {large[0]:.0f} bytes, accuracy {large[1]:.1%}")
print(f"your choice:   {mine[0]:.0f} bytes, accuracy {mine[1]:.1%}, {large[0] / mine[0]:.1f} times smaller")
for name, points in curves.items():
    print(f"{name + ':':<28}" + ", ".join(f"{size:.0f} B {acc:.1%}" for size, acc, _ in points))
plt.show()
