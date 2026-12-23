"""Tabular foundation models: what a prior-fitted network (TabPFN) learns to output.

Draws small 2-D classification tasks from a synthetic prior and compares the prior's exact posterior predictive
(the target a PFN is trained to imitate) with boosted trees and k-NN. NumPy only, no downloads.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N_TRAIN = 40          # training points, 5 .. 200
NOISE = 0.1           # label noise epsilon, 0 .. 0.3
FAMILY = "smooth"     # "smooth" (quadratic boundaries) or "wiggly" (random cosine features)
SHIFT = "none"        # "none" (task from the prior) or "blocks" (axis-aligned blocks, outside the prior)
SIZES = [10, 20, 40, 100, 200]   # benchmark training sizes
TASKS = 20                      # tasks per size
SEED = 1

S0 = {"smooth": 5.0, "wiggly": 3.0}[FAMILY]                     # prior scale of the weights
FREQ = np.random.default_rng(99).normal(0, 3, (8, 2))           # fixed frequencies of the wiggly family
PHASE = np.random.default_rng(98).uniform(0, 2 * np.pi, 8)


def feats(X):
    a, b = X[:, 0], X[:, 1]
    if FAMILY == "smooth":
        return np.column_stack([np.ones_like(a), a, b, a * a, b * b, a * b])
    return np.column_stack([np.ones_like(a), a, b, np.cos(X @ FREQ.T + PHASE)])


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def make_task(rng):
    """A random true P(y=1|x): a draw from the prior, or a 3x3 grid of blocks with random labels."""
    if SHIFT == "blocks":
        cx, cy = np.sort(rng.uniform(-0.8, 0.8, 2)), np.sort(rng.uniform(-0.8, 0.8, 2))
        lab = rng.integers(0, 2, 9)
        p = lambda X: lab[np.searchsorted(cx, X[:, 0]) + 3 * np.searchsorted(cy, X[:, 1])].astype(float)
    else:
        w = S0 * rng.normal(size=feats(np.zeros((1, 2))).shape[1])
        p = lambda X: sigmoid(feats(X) @ w)
    prob = lambda X: NOISE + (1 - 2 * NOISE) * p(X)
    def draw(m):
        X = rng.uniform(-1, 1, (m, 2))
        return X, (rng.random(m) < prob(X)).astype(float)
    return prob, draw


def posterior_predictive(X, y, rng, S=1000, inflate=1.3):
    """Laplace approximation of the posterior, then importance sampling from an inflated Gaussian around it."""
    Phi, e = feats(X), NOISE
    def logpost(W):                                   # W: (k, d) weight vectors
        q = np.clip(e + (1 - 2 * e) * sigmoid(W @ Phi.T), 1e-12, 1 - 1e-12)
        return (y * np.log(q) + (1 - y) * np.log(1 - q)).sum(1) - (W**2).sum(1) / (2 * S0**2)
    w = np.zeros(Phi.shape[1])
    for _ in range(50):                               # Fisher scoring with step halving
        s = sigmoid(Phi @ w)
        q = np.clip(e + (1 - 2 * e) * s, 1e-9, 1 - 1e-9)
        dq = (1 - 2 * e) * s * (1 - s)
        g = Phi.T @ (dq * (y / q - (1 - y) / (1 - q))) - w / S0**2
        F = (Phi * (dq**2 / (q * (1 - q)))[:, None]).T @ Phi + np.eye(len(w)) / S0**2
        step, t, old = np.linalg.solve(F, g), 1.0, logpost(w[None])[0]
        while logpost((w + t * step)[None])[0] < old - 1e-10 and t > 1e-4:
            t /= 2
        w = w + t * step
        if np.abs(t * step).max() < 1e-7:
            break
    Lc = np.linalg.cholesky(F)
    Z = rng.normal(size=(S, len(w)))
    W = w + inflate * np.linalg.solve(Lc.T, Z.T).T     # covariance inflate^2 * F^-1
    lw = logpost(W) + 0.5 * (Z**2).sum(1)              # target / proposal (constants cancel)
    wt = np.exp(lw - lw.max())
    wt /= wt.sum()
    return lambda Xq: e + (1 - 2 * e) * sigmoid(feats(Xq) @ W.T) @ wt


def boosted_trees(X, y, rounds=100, depth=3, lr=0.1, lam=1.0, min_leaf=2):
    """Gradient boosting for log loss with Newton leaf values (XGBoost-style gain)."""
    def grow(idx, g, h, dep):
        G, H = g[idx].sum(), h[idx].sum()
        best = (1e-9, None, None)
        if dep < depth and len(idx) >= 2 * min_leaf:
            for f in (0, 1):
                o = idx[np.argsort(X[idx, f])]
                gl, hl, xs = np.cumsum(g[o])[:-1], np.cumsum(h[o])[:-1], X[o, f]
                gain = gl**2 / (hl + lam) + (G - gl) ** 2 / (H - hl + lam) - G**2 / (H + lam)
                k = np.arange(1, len(o))
                gain[(k < min_leaf) | (len(o) - k < min_leaf) | (xs[:-1] == xs[1:])] = -np.inf
                j = np.argmax(gain)
                if gain[j] > best[0]:
                    best = (gain[j], f, (xs[j] + xs[j + 1]) / 2)
        if best[1] is None:
            return -G / (H + lam)
        f, t = best[1], best[2]
        return (f, t, grow(idx[X[idx, f] <= t], g, h, dep + 1), grow(idx[X[idx, f] > t], g, h, dep + 1))
    def value(T, Xq):
        if not isinstance(T, tuple):
            return np.full(len(Xq), T)
        f, t, l, r = T
        return np.where(Xq[:, f] <= t, value(l, Xq), value(r, Xq))
    F, trees = np.zeros(len(y)), []
    for _ in range(rounds):
        p = sigmoid(F)
        T = grow(np.arange(len(y)), p - y, np.maximum(p * (1 - p), 1e-6), 0)
        trees.append(T)
        F += lr * value(T, X)
    return lambda Xq: sigmoid(sum(lr * value(T, Xq) for T in trees))


def knn(X, y):
    k = max(3, 2 * int(np.sqrt(len(y)) / 2) + 1)
    return lambda Xq: y[np.argsort(((Xq[:, None] - X[None]) ** 2).sum(2), 1)[:, :k]].mean(1)


def accuracy(f, X, y):
    return np.mean((f(X) > 0.5) == (y == 1))


# one task, four maps
rng = np.random.default_rng(SEED)
prob, draw = make_task(rng)
Xte, yte = draw(2000)
Xtr, ytr = draw(N_TRAIN)
models = {"prior-fitted (PFN target)": posterior_predictive(Xtr, ytr, rng), "boosted trees": boosted_trees(Xtr, ytr),
          "k-NN": knn(Xtr, ytr)}
g = np.linspace(-1, 1, 80)
GX = np.column_stack([np.tile(g, 80), np.repeat(g[::-1], 80)])   # image rows top to bottom, x left to right

fig, axs = plt.subplots(1, 5, figsize=(16, 3.6), layout="constrained")
for ax, (name, f) in zip(axs, [("truth P(y=1|x)", prob)] + list(models.items())):
    ax.imshow(f(GX).reshape(80, 80), extent=(-1, 1, -1, 1), cmap="coolwarm", vmin=0, vmax=1)
    ax.scatter(Xtr[:, 0], Xtr[:, 1], c=np.where(ytr == 1, "C1", "C0"), s=14, edgecolors="w", linewidths=0.6)
    ax.set_title(f"{name}\naccuracy {accuracy(f, Xte, yte):.1%}", fontsize=9.5)
    ax.grid(False)
    print(f"{name:27s} test accuracy {accuracy(f, Xte, yte):.1%}")

# benchmark: average test accuracy over TASKS tasks per size
res = np.zeros((len(SIZES), 4))
for i, n in enumerate(SIZES):
    for t in range(TASKS):
        r = np.random.default_rng(7000 + 131 * t + n)
        prob_t, draw_t = make_task(r)
        Xe, ye = draw_t(500)
        Xt, yt = draw_t(n)
        fs = [posterior_predictive(Xt, yt, r, S=300), boosted_trees(Xt, yt), knn(Xt, yt), prob_t]
        res[i] += [accuracy(f, Xe, ye) / TASKS for f in fs]
for j, (name, c) in enumerate(zip(list(models) + ["best possible"], ["C2", "C6", "C3", "0.4"])):
    axs[4].plot(SIZES, res[:, j], "o-" if j < 3 else "--", color=c, label=name)
axs[4].set(xscale="log", xlabel="training points n", ylabel="average test accuracy", title=f"{TASKS} tasks per size")
axs[4].legend(fontsize=8)
print("benchmark (rows: n; columns: prior-fitted, trees, k-NN, best possible)")
for n, r in zip(SIZES, res):
    print(f"  n = {n:3d}: " + "  ".join(f"{v:.1%}" for v in r))
plt.show()
