"""Graph convolutional network (GCN).

Classifies the nodes of a noisy three-community graph from a few labels, by
letting every node average the features of its neighbours several times.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

# --- knobs (same as on the page) ---------------------------------------
HOPS = 2             # message-passing steps; 0 = ordinary MLP that ignores the graph
FEATURE_NOISE = 1.4  # noise on the two node features
P_WITHIN = 0.16      # edge probability inside a community (between communities: 0.012)
LABELS = 3           # labeled nodes per class, all other nodes are only used for testing
EPOCHS = 300
SELECTED = 10        # node whose receptive field is drawn
SEED = 24
NODES, CLASSES, HIDDEN = 75, 3, 16

rng = np.random.default_rng(SEED)


def make_graph():
    y = np.arange(NODES) % CLASSES
    p = np.where(y[:, None] == y, P_WITHIN, 0.012)
    A = np.triu(rng.random((NODES, NODES)) < p, k=1)
    A = (A | A.T).astype(float)
    centers = np.array([[1, 0], [-0.5, 0.87], [-0.5, -0.87]])
    X = centers[y] + rng.normal(0, FEATURE_NOISE, (NODES, 2))
    return A, X, y


def normalize(A):
    """D^-1/2 (A + I) D^-1/2: a degree-weighted average over a node and its neighbours."""
    A_loops = A + np.eye(len(A))
    d = A_loops.sum(axis=1)
    return A_loops / np.sqrt(np.outer(d, d))


def forward(X):
    """One hop before the hidden layer, the remaining hops before the output layer."""
    mixed = first_hop @ X
    Z = mixed @ W1 + b1
    H = np.maximum(Z, 0)
    P = later_hops @ H
    logits = P @ W2 + b2
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    return mixed, Z, P, prob / prob.sum(axis=1, keepdims=True)


def gradients(X):
    """Backpropagation. A node passes its error back to everyone it listened to."""
    mixed, Z, P, prob = forward(X)
    d_logits = (prob - np.eye(CLASSES)[y]) * labeled[:, None] / labeled.sum()   # only labeled nodes count
    d_H = later_hops.T @ (d_logits @ W2.T)
    d_Z = d_H * (Z > 0)
    return mixed.T @ d_Z, d_Z.sum(axis=0), P.T @ d_logits, d_logits.sum(axis=0)


# --- train with Adam ----------------------------------------------------
A, X, y = make_graph()
A_hat = normalize(A)
first_hop = np.linalg.matrix_power(A_hat, min(1, HOPS))          # power 0 = identity = no neighbours
later_hops = np.linalg.matrix_power(A_hat, max(0, HOPS - 1))
labeled = np.arange(NODES) < LABELS * CLASSES                    # the classes alternate: 0, 1, 2, 0, ...

W1, b1 = rng.normal(0, 0.7, (2, HIDDEN)), np.zeros(HIDDEN)
W2, b2 = rng.normal(0, 0.3, (HIDDEN, CLASSES)), np.zeros(CLASSES)
params = [W1, b1, W2, b2]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
accuracy = []
for step in range(1, EPOCHS + 1):
    for p, g, mi, vi in zip(params, gradients(X), m, v):
        g = g + 5e-4 * p                                         # weight decay
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= 0.02 * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
    accuracy.append(np.mean(forward(X)[-1].argmax(axis=1)[~labeled] == y[~labeled]))

_, _, P, prob = forward(X)
spread = np.sqrt(P.var(axis=0).mean())       # near 0 = all nodes look the same (over-smoothing)
reached = np.linalg.matrix_power(A_hat, HOPS)[SELECTED] > 0      # nodes within HOPS steps


def layout(A, steps=250):
    """Positions for drawing: all nodes repel each other, edges pull like springs."""
    angle = 2 * np.pi * y / CLASSES
    pos = np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.3, (NODES, 2))
    for _ in range(steps):
        gap = pos[:, None] - pos
        force = 0.004 / ((gap**2).sum(axis=2) + 1e-4) - 0.05 * A
        pos += np.clip((force[:, :, None] * gap).sum(axis=1), -0.05, 0.05) - 0.002 * pos
    return pos


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["nodes", "field"], ["curve", "curve"]], figsize=(9.5, 7),
                             height_ratios=[2, 1], layout="constrained")
pos = layout(A)
edges = np.argwhere(np.triu(A))
class_color = np.array([to_rgb(f"C{c}") for c in range(CLASSES)])
sure = np.clip((prob.max(axis=1) - 1 / CLASSES) * 2.2, 0, 1)[:, None]
color = sure * class_color[prob.argmax(axis=1)] + (1 - sure) * 0.85
size = np.where(labeled, 130, 45)
for a, b in edges:
    ax["nodes"].plot(*pos[[a, b]].T, color="0.85", lw=0.8, zorder=1)
    inside = reached[a] and reached[b]
    ax["field"].plot(*pos[[a, b]].T, color="0.2" if inside else "0.9", lw=1.2 if inside else 0.8, zorder=1)
ax["nodes"].scatter(*pos.T, s=size, c=color, edgecolor=np.where(labeled, "k", "white"), zorder=2)
for c in range(CLASSES):
    ax["nodes"].scatter([], [], color=f"C{c}", label=f"predicted {c + 1}")
ax["nodes"].scatter([], [], s=90, color="white", edgecolor="k", label="labeled")
ax["nodes"].legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=4, columnspacing=1)
ax["nodes"].set_title("predicted community (grey = unsure)")
ax["field"].scatter(*pos.T, s=45, c=np.where(reached, "C0", "0.85"), edgecolor="white", zorder=2)
ax["field"].scatter(*pos[SELECTED], s=170, color="C1", edgecolor="k", zorder=3)
ax["field"].set_title(f"node {SELECTED} hears from {reached.sum() - 1} nodes in {HOPS} hops")
for key in ("nodes", "field"):
    ax[key].set_aspect("equal")
    ax[key].axis("off")
ax["curve"].plot(range(1, EPOCHS + 1), accuracy, "C0")
ax["curve"].axhline(1 / CLASSES, color="0.5", ls="--", label="guessing")
ax["curve"].set(title="accuracy on the unlabeled nodes", xlabel="epoch", ylim=(0, 1.02))
ax["curve"].legend(loc="lower right")

print(f"edges                    {len(edges)}")
print(f"accuracy (unlabeled)     {accuracy[-1]:.1%} after {EPOCHS} epochs, {HOPS} hops")
print(f"feature spread           {spread:.3f}  (across nodes, before the output layer)")
plt.show()
