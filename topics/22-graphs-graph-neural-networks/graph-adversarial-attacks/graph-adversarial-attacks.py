"""Attacking a graph neural network by flipping a few links.

A greedy attacker changes the links of one node at a time until the network is
wrong. Compares no defence, a similarity filter, and an attacker who knows the filter.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BUDGET = 8           # links the attacker may flip per target
THRESHOLD = 0.10     # the filter drops links between nodes less similar than this
ATTACK = "direct"    # direct (links of the target), indirect (links of its neighbours)
SEED = 7
NODES, TOPICS, WORDS = 120, 3, 40

rng = np.random.default_rng(SEED)


def make_graph():
    """Papers on 3 topics; 85% of the links stay within the topic, the words are a weak hint."""
    topic = np.arange(NODES) % TOPICS
    chance = np.where(np.arange(WORDS) % TOPICS == topic[:, None], 0.28, 0.1)
    X = (rng.random((NODES, WORDS)) < chance).astype(float)
    A = np.zeros((NODES, NODES))
    for i in range(NODES):
        for _ in range(1 + rng.poisson(1.1)):
            same = (topic == topic[i]) == (rng.random() < 0.85)
            same[i] = False
            j = rng.choice(np.flatnonzero(same & (A[i] == 0)))
            A[i, j] = A[j, i] = 1
    return A, X, topic


def jaccard(X):
    shared = X @ X.T
    either = X.sum(1)[:, None] + X.sum(1) - shared
    return shared / np.maximum(either, 1)


def smooth(A):
    """The GCN averaging matrix."""
    B = A + np.eye(len(A))
    return B / np.sqrt(np.outer(B.sum(1), B.sum(1)))


def fit(F):
    """Softmax regression by gradient descent with momentum; returns weights and bias."""
    F = np.c_[F, np.ones(len(F))]
    W, speed = np.zeros((F.shape[1], TOPICS)), 0
    for _ in range(150):
        p = np.exp(F[is_train] @ W)
        error = p / p.sum(1, keepdims=True) - np.eye(TOPICS)[topic[is_train]]
        speed = 0.9 * speed + F[is_train].T @ error / is_train.sum() + 0.003 * W
        W = W - 1.5 * speed
    return W[:-1], W[-1]


def margins(model, A, target, i, j):
    """Margin of the target after flipping link (i[c], j[c]), for every candidate c at once."""
    W, bias = model
    c, sign = np.arange(len(i)), 1 - 2 * A[i, j]
    degree = np.tile(A.sum(1) + 1, (len(i), 1))
    degree[c, i] += sign
    degree[c, j] += sign
    S = (X @ W) / np.sqrt(degree)[..., None]
    near = (A + np.eye(NODES)) @ S                       # first averaging, unchanged links
    near[c, i] += sign[:, None] * S[c, j]                # ... corrected for the flipped one
    near[c, j] += sign[:, None] * S[c, i]
    row = np.tile(A[target] + np.eye(NODES)[target], (len(i), 1))
    row[c[i == target], j[i == target]] += sign[i == target]
    z = ((row / degree)[:, None] @ near)[:, 0] / np.sqrt(degree[:, [target]]) + bias
    return z[:, topic[target]] - np.delete(z, topic[target], axis=1).max(1)


def margin(model, A, target):
    z = (smooth(A)[target] @ smooth(A) @ X) @ model[0] + model[1]
    return z[topic[target]] - np.delete(z, topic[target]).max()


def attack(model, A, target, allowed, chance=False):
    """Greedy: always the flip that lowers the margin most. Returns the list of flips."""
    A, flips = A.copy(), []
    starts = [target] if ATTACK == "direct" else np.flatnonzero(original[target])[:6]
    i, j = [k.ravel() for k in np.meshgrid(starts, np.arange(NODES), indexing="ij")]
    keep = (i != j) & allowed[i, j] & ((ATTACK == "direct") | (j != target))
    i, j = i[keep], j[keep]
    now = margin(model, A, target)
    for _ in range(min(BUDGET, len(i))):
        m = margins(model, A, target, i, j)
        best = rng.integers(len(i)) if chance else m.argmin()
        if not chance and m[best] >= now:
            break                                        # nothing helps any more
        now = m[best]
        flips.append((i[best], j[best]))
        A[i[best], j[best]] = A[j[best], i[best]] = 1 - A[i[best], j[best]]
        fresh = (i != i[best]) | (j != j[best])
        i, j = i[fresh], j[fresh]
    return flips


def margin_path(model, A, target, flips, visible):
    """Margin after 0, 1, 2, ... flips; links that the filter drops have no effect."""
    A, path = A.copy(), [margin(model, A, target)]
    for i, j in flips:
        if visible[i, j]:
            A[i, j] = A[j, i] = 1 - A[i, j]
        path.append(margin(model, A, target))
    return np.array(path + [path[-1]] * (BUDGET + 1 - len(path)))


# --- compute ------------------------------------------------------------
original, X, topic = make_graph()
is_train = np.arange(NODES) % 10 < 3
test = np.flatnonzero(~is_train)
everything = np.ones((NODES, NODES), bool)
similar = jaccard(X) >= THRESHOLD
filtered = original * similar
plain = fit(smooth(original) @ smooth(original) @ X)
defended = fit(smooth(filtered) @ smooth(filtered) @ X)
W, bias = fit(X)
words_only = np.mean(((X @ W + bias).argmax(1) == topic)[test])

CASES = {"no defence, random flips": ("0.5", "--"), "no defence": ("C7", "-"),
         "filter, attacker does not know it": ("C2", "-"), "filter, attacker knows it": ("C6", "-")}
paths = {name: [] for name in CASES}
added = []
for t in test:
    flips = attack(plain, original, t, everything)
    added += [original[i, j] == 0 for i, j in flips[:3]]
    for name, model, A, f, visible in [
            ("no defence", plain, original, flips, everything),
            ("no defence, random flips", plain, original,
             attack(plain, original, t, everything, True), everything),
            ("filter, attacker does not know it", defended, filtered, flips, similar),
            ("filter, attacker knows it", defended, filtered,
             attack(defended, filtered, t, similar), similar)]:
        paths[name].append(margin_path(model, A, t, f, visible))
right = {name: (np.array(p) > 0).mean(0) for name, p in paths.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
clean = np.array(paths["no defence"])
victim = np.flatnonzero((clean[:, 2] > 0) & (clean[:, 3] < 0))[0]
for name, (color, style) in CASES.items():
    ax[0].plot(paths[name][victim], style, color=color)
    ax[1].plot(right[name], style, color=color, label=name)
ax[0].axhline(0, color="k", lw=1)
ax[0].axhspan(ax[0].get_ylim()[0], 0, color="C7", alpha=0.08)
ax[0].set(title=f"one target (node {test[victim]}, {original[test[victim]].sum():.0f} links)",
          xlabel="links flipped", ylabel="margin (below 0: misclassified)")
ax[1].axhline(words_only, color="C3", ls=":", label="model that ignores the graph")
ax[1].set(title=f"all {len(test)} test nodes", xlabel="links flipped", ylabel="share still right",
          ylim=(-0.02, 1.02))
ax[1].legend(fontsize=8)

print(f"{original.sum() / 2:.0f} links, the filter drops {1 - filtered.sum() / original.sum():.0%} of them")
print(f"{np.mean(added):.0%} of the first three flips add a link\n")
print(f"{'test nodes still right after':<36}{'0':>6}{'1':>6}{'2':>6}{'3':>6}{'5':>6}  flips")
for name in CASES:
    print(f"{name:<36}" + "".join(f"{right[name][min(b, BUDGET)]:>6.0%}" for b in (0, 1, 2, 3, 5)))
print(f"{'model that ignores the graph':<36}{words_only:>6.0%}")
plt.show()
