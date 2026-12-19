"""Graph autoencoders: GAE & VGAE.

Trains a (variational) graph autoencoder by hand: a graph network gives every node two numbers,
the decoder rebuilds the links from them. Hidden links test whether the map has found the pattern.
"""
import numpy as np
import matplotlib.pyplot as plt

# --- knobs (same as on the page) ---
GRAPH = "groups"      # "groups" (three circles of friends), "ring" or "two" (buyers and shops)
DECODER = "same"      # "same": nodes pointing the same way are linked; "opposite": the other way round
ENCODER = "gcn"       # "gcn" (two-layer graph network) or "linear" (one linear step)
BETA = 1.0            # pull towards the standard cloud; 0 = plain GAE
HIDE = 0.2            # share of links hidden for the exam
STEPS = 250
SEED = 4

N, HIDDEN = 60, 16


def make_graph(kind, rng):
    i = np.arange(N)
    gap = np.abs(i[:, None] - i)
    if kind == "groups":
        p = np.where(i[:, None] // 20 == i // 20, 0.35, 0.015)
    elif kind == "ring":
        p = np.where(np.minimum(gap, N - gap) <= 5, 0.8, 0)
    else:
        p = np.where(i[:, None] // 30 != i // 30, 0.2, 0)
    upper = np.triu(rng.uniform(size=(N, N)) < p, 1)
    return (upper | upper.T).astype(float)


def split(a, rng):
    """Hide some links; return the graph without them, the hidden links and as many non-links."""
    pairs = np.stack(np.triu_indices(N, 1), 1)
    linked = a[pairs[:, 0], pairs[:, 1]] > 0
    on, off = rng.permutation(pairs[linked]), rng.permutation(pairs[~linked])
    k = round(HIDE * len(on))
    known = a.copy()
    known[on[:k, 0], on[:k, 1]] = known[on[:k, 1], on[:k, 0]] = 0
    return known, on[:k], off[:k]


def auc(score, good, bad):
    g, b = score[good[:, 0], good[:, 1]], score[bad[:, 0], bad[:, 1]]
    return np.mean((g[:, None] > b) + 0.5 * (g[:, None] == b))


def train(known, good, bad, rng):
    s = known + np.eye(N)
    a = s / np.sqrt(np.outer(s.sum(1), s.sum(1)))                  # scaled adjacency with self-links
    sign, deep = (1 if DECODER == "same" else -1), ENCODER == "gcn"
    width = HIDDEN if deep else N
    params = [rng.normal(0, 0.3, (N, HIDDEN)), rng.normal(0, 0.3, (width, 2)), rng.normal(0, 0.1, (width, 2)), np.zeros(1)]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    missing = N * (N - 1) - known.sum()
    weight = np.where(known > 0, missing / known.sum(), 1) * (1 - np.eye(N)) / (2 * missing)  # links count as much as gaps
    curve = []
    for t in range(1, STEPS + 2):
        w0, w_mu, w_sig, offset = params
        h = np.maximum(a @ w0, 0)
        f = a @ h if deep else a
        mu, log_sig = f @ w_mu, f @ w_sig
        curve.append(auc(sign * mu @ mu.T, good, bad))
        if t > STEPS:
            break
        noise = rng.normal(size=mu.shape) * np.exp(log_sig) * (BETA > 0)
        z = mu + noise                                             # a random point from every cloud
        p = 1 / (1 + np.exp(-(sign * z @ z.T + offset)))
        err = weight * (p - known)                                 # gradient of the copy error
        d_z = 2 * sign * err @ z
        d_mu = d_z + BETA * mu / N**2                              # second part: gradient of the KL term
        d_sig = d_z * noise + BETA * (np.exp(2 * log_sig) - 1) / N**2 * (BETA > 0)
        back = a @ (d_mu @ w_mu.T + d_sig @ w_sig.T) * (h > 0) if deep else np.zeros_like(w0)
        grads = [a @ back, f.T @ d_mu, f.T @ d_sig, np.array([err.sum()])]
        for i, g in enumerate(grads):                              # Adam
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] = params[i] - 0.03 * m[i] / (1 - 0.9**t) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
    prob = 1 / (1 + np.exp(-(sign * mu @ mu.T + offset)))
    return mu, np.exp(log_sig), prob, curve


rng = np.random.default_rng(SEED)
graph = make_graph(GRAPH, rng)
known, good, bad = split(graph, rng)
mu, sigma, prob, curve = train(known, good, bad, rng)
baseline = auc(known @ known, good, bad)
print(f"graph {GRAPH}, decoder {DECODER}, encoder {ENCODER}, beta {BETA}: {len(good)} hidden links")
print(f"  hidden link beats a non-link (AUC): autoencoder {curve[-1]:.0%}, common neighbours {baseline:.0%}")
print(f"  mean distance from the centre {np.linalg.norm(mu, axis=1).mean():.2f}, mean cloud width {sigma.mean():.2f}")

fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
ax = axes[0, 0]
for i, j in good:
    ax.plot(mu[[i, j], 0], mu[[i, j], 1], "C1--", lw=0.8, alpha=0.6)
color = np.arange(N) if GRAPH == "ring" else np.arange(N) // (20 if GRAPH == "groups" else 30)
ax.scatter(*mu.T, c=color, cmap="hsv" if GRAPH == "ring" else "viridis", edgecolor="w", zorder=3)
ax.set(title="The map: one position per node\n(dashed: hidden links)", aspect="equal", xlabel="$z_1$", ylabel="$z_2$")
ax = axes[0, 1]
ax.plot(curve, "C0", lw=2, label="graph autoencoder")
ax.axhline(baseline, color="C3", ls="--", label="common neighbours")
ax.axhline(0.5, color="0.6", ls=":", label="guessing")
ax.set(title="Hidden links found", xlabel="training step", ylabel="AUC", ylim=(0.2, 1.02))
ax.legend(loc="lower right")
axes[1, 0].imshow(graph + (graph - known), cmap="Oranges")
axes[1, 0].set(title="Real links (dark: hidden ones)", xlabel="node", ylabel="node")
im = axes[1, 1].imshow(prob * (1 - np.eye(N)), cmap="Blues", vmin=0, vmax=1)
axes[1, 1].set(title="Links rebuilt from the map", xlabel="node", ylabel="node")
fig.colorbar(im, ax=axes[1, 1], label="predicted probability", shrink=0.8)
for ax in (axes[1, 0], axes[1, 1]):
    ax.grid(False)
plt.show()
