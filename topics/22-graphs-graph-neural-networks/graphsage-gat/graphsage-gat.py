"""GraphSAGE, GAT and GATv2: which neighbours deserve attention?

Trains three one-layer graph networks with hand-written gradients on a sampled
neighbourhood, and tests them on a second graph they have never seen.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WORLD = "noise"      # noise (some neighbours are unreliable) or lookup (find the neighbour with my key)
SAMPLE = None        # neighbours sampled per node, None = all
NOISY_SHARE = 0.6    # share of unreliable nodes in the "noise" world
STEPS = 400
HIDDEN = 12          # hidden units of the GATv2 scoring function
SEED = 1

rng = np.random.default_rng(SEED)
MODELS = {"GraphSAGE mean": "C3", "GAT": "C0", "GATv2": "C2"}


def make_world():
    """Features X, yes/no labels y, edges (receiver, sender) and the nodes that have a label."""
    n = 240 if WORLD == "lookup" else 140
    y, key, value = rng.integers(0, 2, n), rng.integers(0, 4, n), rng.choice([-1, 1], n)
    chance = np.full((n, n), 7 / n) if WORLD == "lookup" else np.where(y[:, None] == y, 12 / n, 2 / n)
    A = np.tril(rng.uniform(size=(n, n)) < chance, -1)
    A = A | A.T
    for i in np.flatnonzero(~A.any(1)):               # nobody stays alone
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = True
    receiver, sender = np.nonzero(A)
    if WORLD == "noise":
        reliable = rng.uniform(size=n) >= NOISY_SHARE
        signal = np.where(reliable, 2 * y - 1 + rng.normal(0, 0.3, n), rng.normal(0, 2, n))
        return np.c_[reliable, signal], y, receiver, sender, np.ones(n, bool)
    votes = np.bincount(receiver, (key[receiver] == key[sender]) * value[sender], n)
    return np.c_[np.eye(4)[key], value], (votes > 0).astype(int), receiver, sender, votes != 0


def sample(receiver):
    """Keep at most SAMPLE random edges per receiver."""
    if SAMPLE is None:
        return np.arange(len(receiver))
    order = np.lexsort((rng.uniform(size=len(receiver)), receiver))
    first = np.searchsorted(receiver[order], receiver[order])     # position where this receiver's edges start
    return order[np.arange(len(order)) - first < SAMPLE]


def leaky(x):
    return np.where(x > 0, x, 0.2 * x)


def slope(x):
    return np.where(x > 0, 1, 0.2)


def new_parameters(model, f):
    p = {"own": rng.normal(0, 0.05, f), "neighbours": rng.normal(0, 0.05, f), "bias": np.zeros(1)}
    if model == "GAT":
        p |= {"a_receiver": rng.normal(0, 0.1, f), "a_sender": rng.normal(0, 0.1, f)}
    if model == "GATv2":
        p |= {"a": rng.normal(0, 0.3, HIDDEN), "w0": rng.normal(0, 0.3, HIDDEN),
              "W_receiver": rng.normal(0, 0.3, (f, HIDDEN)), "W_sender": rng.normal(0, 0.3, (f, HIDDEN))}
    return p


def score(model, p, Xv, Xu):
    """Attention score of every edge, and the value inside the LeakyReLU."""
    if model == "GAT":               # linear first, nonlinearity last: one ranking for everybody
        inside = Xv @ p["a_receiver"] + Xu @ p["a_sender"]
        return leaky(inside), inside
    if model == "GATv2":             # nonlinearity in the middle: a small network sees both nodes
        inside = Xv @ p["W_receiver"] + Xu @ p["W_sender"] + p["w0"]
        return leaky(inside) @ p["a"], inside
    return np.zeros(len(Xv)), None


def forward(model, p, X, receiver, sender):
    e, inside = score(model, p, X[receiver], X[sender])
    n = len(X)
    top = np.full(n, -np.inf)
    np.maximum.at(top, receiver, e)
    weight = np.exp(e - top[receiver])
    weight /= np.bincount(receiver, weight, n)[receiver]           # softmax within each neighbourhood
    mixed = np.stack([np.bincount(receiver, weight * column[sender], n) for column in X.T], 1)
    logit = X @ p["own"] + mixed @ p["neighbours"] + p["bias"]
    return 1 / (1 + np.exp(-logit)), mixed, weight, inside


def gradients(model, p, X, y, use, receiver, sender):
    prob, mixed, weight, inside = forward(model, p, X, receiver, sender)
    error = (prob - y) * use / use.sum()
    g = {"own": X.T @ error, "neighbours": mixed.T @ error, "bias": error.sum(keepdims=True)}
    d_score = error[receiver] * weight * ((X[sender] - mixed[receiver]) @ p["neighbours"])
    if model == "GAT":
        d = d_score * slope(inside)
        g |= {"a_receiver": d @ X[receiver], "a_sender": d @ X[sender]}
    if model == "GATv2":
        d = d_score[:, None] * p["a"] * slope(inside)
        g |= {"a": d_score @ leaky(inside), "w0": d.sum(0),
              "W_receiver": X[receiver].T @ d, "W_sender": X[sender].T @ d}
    return g


def accuracy(model, p, world):
    X, y, receiver, sender, use = world
    keep = sample(receiver)
    return ((forward(model, p, X, receiver[keep], sender[keep])[0] > 0.5) == y)[use].mean()


# --- train with Adam ----------------------------------------------------
training, unseen = make_world(), make_world()
X, y, receiver, sender, use = training
curves, params = {}, {}
for model in MODELS:
    p = params[model] = new_parameters(model, X.shape[1])
    m, v = {k: 0 for k in p}, {k: 0 for k in p}
    curves[model] = []
    for step in range(1, STEPS + 1):
        keep = sample(receiver)
        for k, g in gradients(model, p, X, y, use, receiver[keep], sender[keep]).items():
            g = g + 2e-4 * p[k]
            m[k], v[k] = 0.9 * m[k] + 0.1 * g, 0.999 * v[k] + 0.001 * g**2
            p[k] = p[k] - 0.04 * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
        if step % 10 == 0:
            curves[model].append(accuracy(model, p, unseen))

# --- what did the attention learn? --------------------------------------
if WORLD == "lookup":
    names = ["key A", "key B", "key C", "key D"]
    kinds = np.array([[np.r_[np.eye(4)[k], s] for s in (-1, 1)] for k in range(4)])
else:
    names = ["reliable +", "reliable -", "noisy +", "noisy -"]
    kinds = np.array([[[1, 1]], [[1, -1]], [[0, 1.5]], [[0, -1.5]]], float)

fig, ax = plt.subplot_mosaic([["GAT", "GATv2"], ["curve", "curve"]], figsize=(9, 7), height_ratios=[1.2, 1], layout="constrained")
for model in ("GAT", "GATv2"):
    e = np.array([[np.mean([score(model, params[model], r[None], s[None])[0] for r in row for s in col])
                   for col in kinds] for row in kinds])
    share = np.exp(e - e.max(1, keepdims=True))
    share /= share.sum(1, keepdims=True)
    ax[model].imshow(share, vmin=0, vmax=1)
    for (i, j), s in np.ndenumerate(share):
        ax[model].text(j, i, f"{s:.0%}", ha="center", va="center", color="white" if s > 0.5 else "black")
    ax[model].set_xticks(range(4), names)
    ax[model].set_yticks(range(4), names)
    ax[model].set(title=f"{model}: weight per kind of neighbour", xlabel="neighbour", ylabel="receiver")
    ax[model].grid(False)
for model, color in MODELS.items():
    ax["curve"].plot(np.arange(10, STEPS + 1, 10), curves[model], color=color, label=model)
ax["curve"].set(title="accuracy on a graph that was never seen", xlabel="training step", ylim=(0.4, 1.02))
ax["curve"].legend(loc="lower right")

print(f"world: {WORLD}, neighbours used: {SAMPLE or 'all'} (average degree {len(receiver) / len(X):.1f})")
for model in MODELS:
    print(f"{model:<16}accuracy on the unseen graph {np.mean([accuracy(model, params[model], unseen) for _ in range(5)]):.0%}")
plt.show()
