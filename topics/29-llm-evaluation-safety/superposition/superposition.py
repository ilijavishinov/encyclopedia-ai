"""Superposition & polysemanticity: more ideas than neurons.

Trains the toy model of Elhage et al. (2022): n rare features are squeezed into 2 neurons and read out
again. The rarer the features, the more of them share the same two neurons.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CHANCE = 0.05          # chance that a feature is active, one of CHANCES
FEATURES = 5           # number of features (page: 3 to 8)
IMPORTANCE = 0.9       # each next feature counts this much as the one before
SWITCHED_ON = [0]      # features put in for the reconstruction test (0 = A, 1 = B, ...)
SEED = 1

CHANCES = np.array([1, 0.7, 0.5, 0.35, 0.25, 0.17, 0.12, 0.08, 0.05, 0.03])
STARTS, STEPS, BATCH = 3, 1100, 48
rng = np.random.default_rng(SEED)
weight = IMPORTANCE ** np.arange(FEATURES)


def train_all():
    """Adam on all settings and random starts at once: W has shape settings x starts x features x 2."""
    shape = (len(CHANCES), STARTS)
    W, b = rng.normal(0, 0.4, (*shape, FEATURES, 2)), np.zeros((*shape, 1, FEATURES))
    state = [np.zeros_like(p) for p in (W, W, b, b)]
    late_loss = np.zeros(shape)
    for t in range(1, STEPS + 1):
        x = rng.random((*shape, BATCH, FEATURES))
        x *= rng.random(x.shape) < CHANCES[:, None, None, None]
        h = x @ W                                             # squeeze into two neurons
        z = h @ W.swapaxes(-1, -2) + b                        # read out with the same matrix
        error = np.maximum(z, 0) - x
        d = 2 * weight * error * (z > 0) / BATCH              # d loss / d z
        grads = d.swapaxes(-1, -2) @ h + x.swapaxes(-1, -2) @ (d @ W), d.sum(-2, keepdims=True)
        rate = 0.03 * min(1, 1.5 * (1 - t / STEPS) + 0.02)
        for p, g, m, v in zip((W, b), grads, state[::2], state[1::2]):
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            p -= rate * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        if t > 0.7 * STEPS:
            late_loss += (weight * error**2).sum((-1, -2))
    best = late_loss.argmin(1)                                # keep the best start of every setting
    rows = np.arange(len(CHANCES))
    return W[rows, best], b[rows, best, 0]


W_all, b_all = train_all()
stored = ((W_all**2).sum(-1) > 0.5).sum(1)                    # features with a real direction

# --- the chosen setting ---------------------------------------------------
at = np.abs(CHANCES - CHANCE).argmin()
W, b = W_all[at], b_all[at]
overlap = W @ W.T
size2 = np.diag(overlap)
dimensions = size2 / ((overlap**2).sum(1) / size2)            # D_i: share of a dimension per feature
x = np.zeros(FEATURES)
x[SWITCHED_ON] = 1
read_out = np.maximum(W @ (x @ W) + b, 0)

# --- draw -------------------------------------------------------------------
names = list("ABCDEFGH"[:FEATURES])
colors = [f"C{i}" for i in range(FEATURES)]
place = np.arange(FEATURES)
fig, ax = plt.subplot_mosaic([["arrows", "overlap"], ["test", "test"], ["neurons", "count"]], figsize=(9, 10),
                             height_ratios=[1.6, 0.8, 1], layout="constrained")
for i, (u, v) in enumerate(W):
    if np.hypot(u, v) > 0.1:
        ax["arrows"].annotate("", (u, v), (0, 0), arrowprops=dict(arrowstyle="-|>", color=colors[i], lw=2.5))
        ax["arrows"].text(1.2 * u, 1.2 * v, names[i], color=colors[i], weight="bold", ha="center", va="center")
ax["arrows"].set(title=f"one arrow per feature, active in {CHANCES[at]:.0%}", xlabel="neuron 1", ylabel="neuron 2",
                 xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect="equal")
ax["overlap"].imshow(overlap, cmap="RdBu_r", vmin=-1.3, vmax=1.3)
for (i, j), value in np.ndenumerate(overlap):
    ax["overlap"].text(j, i, f"{value:.1f}", ha="center", va="center", color="w" if abs(value) > 0.8 else "k")
ax["overlap"].set(title="who overlaps with whom?", xticks=place, yticks=place, xticklabels=names, yticklabels=names)
ax["overlap"].grid(False)
ax["test"].bar(place - 0.2, x, 0.36, color="0.6", label="put in")
ax["test"].bar(place + 0.2, read_out, 0.36, color=colors, label="read out")
ax["test"].set(title="squeezed through two neurons and read out again", xticks=place, xticklabels=names)
ax["test"].legend()
for k in (0, 1):
    ax["neurons"].bar(place - 0.2 + 0.4 * k, W[:, k], 0.36, color=["C6", "C3"][k], label=f"neuron {k + 1}")
ax["neurons"].axhline(0, color="k", lw=0.8)
ax["neurons"].set(title="what each neuron answers to", xticks=place, xticklabels=names, ylabel="weight", ylim=(-1.4, 1.9))
ax["neurons"].legend(loc="upper center", ncols=2)
ax["count"].plot(stored, "o-", label="features stored")
ax["count"].axhline(2, color="0.4", ls="--", label="number of neurons")
ax["count"].set(title="how many features get a direction?", xticks=range(len(CHANCES)), ylim=(0, 8.4),
                xticklabels=[f"{c:.0%}" for c in CHANCES], xlabel="chance that a feature is active")
ax["count"].tick_params(axis="x", labelsize=8)
ax["count"].legend()

keep = size2 > 0.5
print("chance active    " + " ".join(f"{c:>5.0%}" for c in CHANCES))
print("features stored  " + " ".join(f"{s:>5d}" for s in stored))
print(f"at {CHANCES[at]:.0%}: {keep.sum()} of {FEATURES} stored, {dimensions[keep].mean():.2f} dimensions per stored feature")
print("put in   " + "  ".join(f"{n} {v:.2f}" for n, v in zip(names, x)))
print("read out " + "  ".join(f"{n} {v:.2f}" for n, v in zip(names, read_out)))
plt.show()
