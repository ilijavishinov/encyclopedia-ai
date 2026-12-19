"""A tiny GraphAny: train once, classify the nodes of any graph.

Five linear experts are solved in closed form on every new graph. A small attention network
looks only at how the experts agree, so it fits graphs with any number of features and classes.
It is pretrained on four graphs, frozen, and tested on graphs from "neighbours differ" to "alike".
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PRETRAIN = {"both kinds": [0.02, 0.9, 0.1, 0.8], "only alike": [0.9, 0.8, 0.9, 0.8],
            "only different": [0.02, 0.1, 0.02, 0.1]}      # share of links inside a class
SHOWN = "both kinds"                                       # whose trust weights are drawn
CLASSES = 5          # of the new graphs (pretraining: 3)
FEATURES = 24        # of the new graphs (pretraining: 12)
LABELS = 10          # labelled nodes per class in the new graphs
SEED = 1
NODES, HIDDEN, SHARPNESS, STEPS = 300, 16, 10, 600
VIEWS = ["self", "1 hop", "2 hops", "diff 1", "diff 2"]
OTHERS = ~np.eye(5, dtype=bool)


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def make_graph(rng, classes, features, same, labels, noise):
    y = np.arange(NODES) % classes
    X = rng.normal(size=(classes, features))[y] + noise * rng.normal(size=(NODES, features))
    A = np.eye(NODES)
    for i in rng.integers(0, NODES, 3 * NODES):
        j = rng.choice(np.flatnonzero((y == y[i]) == (rng.random() < same)))
        A[i, j] = A[j, i] = 1
    root = np.sqrt(A.sum(1))
    A /= np.outer(root, root)
    diff = X - A @ X
    views = [X, A @ X, A @ A @ X, diff, diff - A @ diff]
    n = classes * labels                                   # the first n nodes are labelled
    experts = np.stack([least_squares(F, np.eye(classes)[y[:n]]) for F in views], axis=1)
    rest = slice(n, None)
    return experts[rest], agreement(experts[rest]), y[rest]


def least_squares(F, Y):
    """Exact solution of F W = Y on the labelled nodes (with a tiny penalty), applied to all nodes."""
    L = F[:len(Y)]
    K = L.T @ L
    return F @ np.linalg.solve(K + 0.1 * np.trace(K) / len(K) * np.eye(len(K)), L.T @ Y)


def agreement(P):
    """20 numbers per node: how close is expert j to expert i? The width is set so that the entropy is 1."""
    D = ((P[:, :, None] - P[:, None]) ** 2).sum(-1)[:, OTHERS].reshape(len(P), 5, 4)
    low, high = np.full((2, len(P), 5, 1), -8.0)
    high += 18
    for _ in range(25):
        middle = (low + high) / 2
        p = softmax(-D * np.exp(middle))
        too_flat = -(p * np.log(p + 1e-12)).sum(-1, keepdims=True) > 1
        low, high = np.where(too_flat, middle, low), np.where(too_flat, high, middle)
    return p.reshape(len(P), 20)


def trust(w, p):
    h = np.maximum(p @ w[0] + w[1], 0)
    return h, softmax(h @ w[2] + w[3])


def pretrain(graphs, rng):
    """Adam on the 421 weights of the attention network. Everything else is a formula."""
    w = [rng.normal(0, 0.22, (20, HIDDEN)), np.zeros(HIDDEN), rng.normal(0, 0.03, (HIDDEN, 5)), np.zeros(5)]
    m, s = [0 * a for a in w], [0 * a for a in w]
    for t in range(1, STEPS + 1):
        P, p, y = graphs[t % len(graphs)]
        pick = rng.integers(0, len(y), 64)
        P, p, y = P[pick], p[pick], y[pick]
        h, a = trust(w, p)
        error = softmax(SHARPNESS * np.einsum("ni,nik->nk", a, P)) - np.eye(P.shape[2])[y]
        g = SHARPNESS * np.einsum("nk,nik->ni", error, P) / len(y)
        g = a * (g - (a * g).sum(1, keepdims=True))
        back = g @ w[2].T * (h > 0)
        for k, grad in enumerate([p.T @ back, back.sum(0), h.T @ g, g.sum(0)]):
            m[k] += 0.1 * (grad - m[k])
            s[k] += 0.001 * (grad**2 - s[k])
            w[k] = w[k] - 0.01 * m[k] / (1 - 0.9**t) / (np.sqrt(s[k] / (1 - 0.999**t)) + 1e-8)
    return w


def accuracy(weights, graph):
    P, _, y = graph
    return np.mean(np.einsum("ni,nik->nk", np.broadcast_to(weights, P.shape[:2]), P).argmax(1) == y)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
same = np.array([0, 0.15, 0.33, 0.5, 0.7, 0.85, 1])
noise = 2.2 * np.sqrt(FEATURES / 24)                  # keeps the difficulty equal for any number of features
new = [[make_graph(rng, CLASSES, FEATURES, s, LABELS, noise) for _ in range(3)] for s in same]
models = {name: pretrain([make_graph(rng, 3, 12, s, 10, 1.5) for s in diet], rng)
          for name, diet in PRETRAIN.items()}
curves = {name: [np.mean([accuracy(trust(w, g[1])[1], g) for g in gs]) for gs in new]
          for name, w in models.items()}
single = np.array([[np.mean([accuracy(np.eye(5)[i], g) for g in gs]) for gs in new] for i in range(5)])
mean = [np.mean([accuracy(np.ones(5), g) for g in gs]) for gs in new]
weights = np.array([np.mean([trust(models[SHOWN], g[1])[1].mean(0) for g in gs], axis=0) for gs in new])

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
for (name, curve), c in zip(curves.items(), ("C0", "C2", "C3")):
    left.plot(same, curve, "o-", color=c, label=f"pretrained on {name}")
left.plot(same, mean, "--", color="0.4", label="plain mean of the experts")
left.set(title=f"new graphs: {FEATURES} features, {CLASSES} classes", xlabel="links inside a class",
         ylabel="accuracy", ylim=(0, 1.02))
left.legend(loc="lower right")
right.stackplot(same, weights.T, labels=VIEWS, alpha=0.85)
right.set(title=f"trust in the five experts ({SHOWN})", xlabel="links inside a class",
          ylabel="weight", xlim=(0, 1), ylim=(0, 1))
right.legend(loc="center right")

print(f"{'links inside a class':<30}" + "".join(f"{s:>7.0%}" for s in same) + "   average")
rows = {f"expert: {v}": single[i] for i, v in enumerate(VIEWS)} | {"plain mean": mean}
for name, row in (rows | {f"pretrained on {k}": v for k, v in curves.items()}).items():
    print(f"{name:<30}" + "".join(f"{v:>7.0%}" for v in row) + f"{np.mean(row):>10.1%}")
plt.show()
