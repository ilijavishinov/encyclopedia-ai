"""Scaling graph neural networks with mini-batches.

Trains the same small GNN on a simulated graph in four ways: on the full graph,
with neighbour sampling, with Cluster-GCN and with GraphSAINT, and counts the work.
"""
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

# --- knobs (same as on the page) ---------------------------------------
LAYERS = 2
BATCH = 45           # target nodes per batch
FANOUT = 4           # neighbours drawn per node
STEPS = 200
SEED = 3
NODES, GROUP, CLASSES, FEATURES, HIDDEN = 2400, 30, 4, 8, 16

rng = np.random.default_rng(SEED)


def make_graph():
    """80 tight groups of 30 nodes; about a quarter of all links go to random other places."""
    group = np.arange(NODES) // GROUP
    v = np.repeat(np.arange(NODES), rng.poisson(3.5, NODES))
    w = np.repeat(np.arange(NODES), rng.poisson(1.0, NODES))
    near, far = rng.integers(0, GROUP, len(v)), rng.integers(0, NODES, len(w))
    i, j = np.r_[v, w], np.r_[group[v] * GROUP + near, far]
    A = sp.coo_array((np.ones(len(i)), (i, j)), (NODES, NODES)).tocsr()
    A = ((A + A.T) > 0).astype(float).tolil()
    A.setdiag(0)
    A = A.tocsr()
    A.eliminate_zeros()
    y = group % CLASSES
    centre = rng.normal(size=(CLASSES, FEATURES))
    centre /= np.linalg.norm(centre, axis=1, keepdims=True)
    return A, y, centre[y] + rng.normal(0, 2, (NODES, FEATURES)), group


def averaging(A):
    """Every node is replaced by the mean of itself and its neighbours."""
    B = sp.csr_array(A + sp.eye_array(A.shape[0]))
    return sp.csr_array(sp.diags_array(1 / B.sum(1)) @ B)


# --- four ways to build a batch: node lists per layer and one matrix per layer ---
def sample_neighbours(targets, layers, fanout):
    nodes, matrices = [targets], []
    for _ in range(layers):
        rows, cols, weights = [], [], []
        for i, v in enumerate(nodes[0]):
            near = A.indices[A.indptr[v]:A.indptr[v + 1]]
            pick = near if len(near) <= fanout else rng.choice(near, fanout, replace=False)
            rows += [i] * (len(pick) + 1)
            cols += [v, *pick]                                  # scale the few up to stand for all
            weights += [1 / (len(near) + 1)] + [len(near) / max(1, len(pick)) / (len(near) + 1)] * len(pick)
        everyone = np.r_[nodes[0], np.setdiff1d(cols, nodes[0])]
        place = np.empty(NODES, int)
        place[everyone] = np.arange(len(everyone))
        matrices.insert(0, sp.csr_array((weights, (rows, place[cols])), (len(nodes[0]), len(everyone))))
        nodes.insert(0, everyone)
    return nodes, matrices


def subgraph(v, layers):
    return [v] * (layers + 1), [averaging(A[v][:, v])] * layers


def some_clusters():
    parts = rng.choice(NODES // GROUP, max(1, round(BATCH / 15)), replace=False)
    return np.flatnonzero(np.isin(group, parts))


def random_walks(steps=4):
    v = rng.integers(0, NODES, round(0.4 * BATCH))
    visited = [v]
    for _ in range(steps):
        v = np.array([rng.choice(A.indices[A.indptr[u]:A.indptr[u + 1]]) if degree[u] else u for u in v])
        visited.append(v)
    return np.unique(visited)


# --- the network --------------------------------------------------------
def forward(W, matrices, H):
    inputs = []
    for layer, (P, w) in enumerate(zip(matrices, W)):
        M = np.c_[P @ H, np.ones(P.shape[0])]                    # average, plus a constant for the bias
        inputs.append(M)
        H = M @ w if layer == len(W) - 1 else np.maximum(M @ w, 0)
    return H, inputs


def gradients(W, matrices, H, labels, weight):
    out, inputs = forward(W, matrices, H)
    p = np.exp(out - out.max(1, keepdims=True))
    delta = p / p.sum(1, keepdims=True)
    delta[np.arange(len(labels)), labels] -= 1
    delta *= weight[:, None]
    grads = []
    for layer in reversed(range(len(W))):
        grads.insert(0, inputs[layer].T @ delta)
        if layer:
            delta = matrices[layer].T @ (delta @ W[layer][:-1].T)
            delta = delta * (inputs[layer - 1] @ W[layer - 1] > 0)
    return grads


def train(method):
    start = np.random.default_rng(SEED)                          # same starting weights for everyone
    sizes = [FEATURES] + [HIDDEN] * (LAYERS - 1) + [CLASSES]
    W = [np.r_[start.normal(0, np.sqrt(2 / (a + b)), (a, b)), np.zeros((1, b))]
         for a, b in zip(sizes, sizes[1:])]
    m, s = [np.zeros_like(w) for w in W], [np.zeros_like(w) for w in W]
    if method == "GraphSAINT":                                   # how often is each node visited?
        visits = np.bincount(np.concatenate([random_walks() for _ in range(100)]), minlength=NODES)
    work, history = 0, []
    for t in range(1, STEPS + 1):
        if method == "full graph":
            nodes, matrices = [np.arange(NODES)] * (LAYERS + 1), [full] * LAYERS
        elif method == "neighbour sampling":
            nodes, matrices = sample_neighbours(rng.choice(train_nodes, BATCH, replace=False), LAYERS, FANOUT)
        else:
            nodes, matrices = subgraph(some_clusters() if method == "Cluster-GCN" else random_walks(), LAYERS)
        target = nodes[-1]
        weight = is_train[target] / (np.maximum(visits[target], 1) if method == "GraphSAINT" else 1)
        grads = gradients(W, matrices, X[nodes[0]], y[target], weight / weight.sum())
        rate = 0.02 * (1 - 0.9 * t / STEPS)
        for w, g, mi, si in zip(W, grads, m, s):                 # Adam
            mi += 0.1 * (g - mi)
            si += 0.001 * (g**2 - si)
            w -= rate * mi / (1 - 0.9**t) / (np.sqrt(si / (1 - 0.999**t)) + 1e-8)
        work += sum(len(v) for v in nodes[1:])
        if t % 5 == 0 or t == 1:
            guess = forward(W, [full] * LAYERS, X)[0].argmax(1)
            history.append((work, np.mean((guess == y)[~is_train])))
    return np.array(history)


# --- compute ------------------------------------------------------------
A, y, X, group = make_graph()
degree = np.diff(A.indptr)
full = averaging(A)
is_train = rng.random(NODES) < 0.5
train_nodes = np.flatnonzero(is_train)
METHODS = {"full graph": "C3", "neighbour sampling": "C0", "Cluster-GCN": "C2", "GraphSAINT": "C6"}
history = {name: train(name) for name in METHODS}

depth = np.arange(6)
targets = rng.choice(train_nodes, BATCH, replace=False)
loaded = {"full graph": [len(sample_neighbours(targets, d, NODES)[0][0]) for d in depth],
          "neighbour sampling": [len(sample_neighbours(targets, d, FANOUT)[0][0]) for d in depth],
          "Cluster-GCN": [len(some_clusters())] * 6, "GraphSAINT": [len(random_walks())] * 6}

# --- draw ---------------------------------------------------------------
place = np.arange(NODES) % GROUP
angle, radius = 2.4 * place + group, 0.075 * np.sqrt(place + 0.6)
P = np.c_[group % 10 + radius * np.cos(angle), group // 10 + radius * np.sin(angle)]
fig, ax = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
sampled = sample_neighbours(targets, LAYERS, FANOUT)[0]
parts = some_clusters()
for a, batch, last, title in [(ax[0, 0], sampled[0], targets, "neighbour sampling"),
                              (ax[0, 1], parts, parts[is_train[parts]], "Cluster-GCN")]:
    a.scatter(*P.T, s=2, color="0.75")
    i, j = sp.coo_array(sp.triu(A[batch][:, batch])).coords
    a.plot(*np.stack([P[batch[i]], P[batch[j]]]).transpose(2, 0, 1), color="0.6", lw=0.4)
    a.scatter(*P[batch].T, s=9, color="C0", zorder=2, label="loaded")
    a.scatter(*P[last].T, s=16, color="C1", zorder=3, label="target nodes")
    a.set_title(f"one batch, {title}: {len(batch)} of {NODES} nodes")
    a.axis("off")
ax[0, 0].legend(loc="upper left", bbox_to_anchor=(0, 0.02), ncols=2)
for name, color in METHODS.items():
    ax[1, 0].plot(depth, loaded[name], color=color, label="all neighbours" if name == "full graph" else name)
    ax[1, 1].plot(*history[name].T, color=color, label=name)
ax[1, 0].axhline(NODES, color="k", ls="--", lw=1)
ax[1, 0].set(title="nodes loaded for one batch", xlabel="layers", yscale="log")
ax[1, 1].set(title="test accuracy during training", xlabel="node vectors computed so far", xscale="log")
ax[1, 0].legend()
ax[1, 1].legend()

print(f"{A.nnz // 2} links, {degree.mean():.1f} neighbours per node on average")
print(f"{LAYERS} layers, batches of {BATCH} targets, {STEPS} steps\n")
print(f"{'method':<20}{'loaded per batch':>17}{'total work':>13}{'test accuracy':>15}")
for name in METHODS:
    nodes = NODES if name == "full graph" else loaded[name][LAYERS]
    print(f"{name:<20}{nodes:>17}{history[name][-1, 0]:>13,.0f}{history[name][-1, 1]:>15.1%}")
plt.show()
