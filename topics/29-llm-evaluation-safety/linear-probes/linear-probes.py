"""Linear probes: is the information in there?

Trains a small network on one task, then asks simple classifiers ("probes") what each layer knows.
Random labels show how much a probe only memorises; erasing a property shows if the network needs it.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROBE_HIDDEN = 0       # hidden units of the probe, 0 = linear (page: 0 to 48)
PHRASES = 48           # number of different phrases the probe is trained on
TEST_ON = "same"       # same (new occurrences of these phrases) or fresh (phrases never seen)
SHOW = "sentiment"     # property for the two lower plots: positive, negated, past, sentiment
SHOW_LAYER = 0         # 0 = input, 1 to 3 = after that layer
SEED = 7

DIM, DEPTH, N_PROBE = 16, 3, 400
NAMES = ["positive", "negated", "past", "sentiment", "random labels"]
rng = np.random.default_rng(SEED)
directions = np.linalg.qr(rng.normal(size=(DIM, DIM)))[0][:3]


def make_phrases(n):
    """Three yes/no properties along three directions, plus a random part that belongs to the phrase."""
    bits = rng.integers(0, 2, (n, 3))
    labels = np.c_[bits, bits[:, 0] ^ bits[:, 1], rng.integers(0, 2, n)]   # "not bad" is positive: XOR
    return labels, (2 * bits - 1) @ directions + rng.normal(0, 0.3, (n, DIM))


def occurrences(vectors):
    return vectors + rng.normal(0, 0.15, vectors.shape)


def run(h, start=0):
    """All activations from layer `start` on. The last one is the score for the sentiment."""
    out = [h]
    for i in range(start, DEPTH + 1):
        z = out[-1] @ weights[i] + biases[i]
        out.append(np.maximum(z, 0) if i < DEPTH else z)
    return out


# --- train the network on its own task (sentiment) with Adam --------------
sizes = [DIM] * (DEPTH + 1) + [1]
weights = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
biases = [np.zeros(b) for b in sizes[1:]]
params = weights + biases
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
for step in range(1, 1001):
    y, x = make_phrases(32)
    H = run(occurrences(x))
    delta = (1 / (1 + np.exp(-H[-1])) - y[:, 3:4]) / len(y)
    grads = [None] * len(params)
    for i in reversed(range(DEPTH + 1)):
        grads[i], grads[DEPTH + 1 + i] = H[i].T @ delta + 1e-3 * weights[i], delta.sum(0)
        delta = (delta @ weights[i].T) * (H[i] > 0)
    for p, g, mi, vi in zip(params, grads, m, v):
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= 0.01 * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)


# --- probes ---------------------------------------------------------------
def logistic_regression(F, y, ridge=0.1):
    """Newton's method."""
    w = np.zeros(F.shape[1])
    for _ in range(7):
        p = 1 / (1 + np.exp(-np.clip(F @ w, -30, 30)))
        curvature = (F.T * (p * (1 - p) + 1e-5)) @ F + ridge * np.eye(len(w))
        w += np.linalg.solve(curvature, F.T @ (y - p) - ridge * w)
    return w


def probe_scores(train, labels, test):
    """Standardise, optionally add random tanh units, fit the classifier, score the test set."""
    mean, sd = train.mean(0), train.std(0) + 1e-6
    W = rng.normal(0, 1 / np.sqrt(DIM), (DIM + 1, PROBE_HIDDEN))

    def features(h):
        z = (h - mean) / sd
        if PROBE_HIDDEN:
            z = np.tanh(np.c_[z, np.full(len(z), 2.0)] @ W)
        return np.c_[z, np.ones(len(z))]
    return features(test) @ logistic_regression(features(train), labels)


y_all, x_all = make_phrases(PHRASES)
pick = rng.integers(0, PHRASES, N_PROBE)
y_train, H_train = y_all[pick], run(occurrences(x_all[pick]))
pick = rng.integers(0, PHRASES, N_PROBE)
y_test, x_test = (y_all[pick], x_all[pick]) if TEST_ON == "same" else make_phrases(N_PROBE)
H_test = run(occurrences(x_test))
scores = np.array([[probe_scores(H_train[k], y_train[:, c], H_test[k]) for k in range(DEPTH + 1)] for c in range(5)])
accuracy = np.mean((scores > 0) == y_test.T[:, None, :], axis=2)       # property x layer

# --- erase a property: flatten the line between the two class means ---------
y_big, x_big = make_phrases(1500)
H_big, fit = run(occurrences(x_big)), np.arange(1500) < 1000
own_task = np.mean((H_big[-1][:, 0] > 0) == y_big[:, 3])
combo = y_big[:, :3] @ [1, 2, 4]


def accuracy_after_erasing(c, layer):
    h = H_big[layer]
    cells = {g: h[fit & (combo == g)].mean(0) for g in range(8)}       # every combination counts the same
    has = {g: y_big[combo == g][0, c] for g in range(8)}
    yes, no = [np.mean([cells[g] for g in range(8) if has[g] == side], axis=0) for side in (1, 0)]
    d = yes - no
    erased = h - np.outer((h - (yes + no) / 2) @ d / (d @ d), d)
    return np.mean((run(erased[~fit], layer)[-1][:, 0] > 0) == y_big[~fit, 3])


after = np.array([[accuracy_after_erasing(c, k) for k in range(DEPTH + 1)] for c in range(4)])

# --- draw -------------------------------------------------------------------
layers, ticks = np.arange(DEPTH + 1), ["input", "layer 1", "layer 2", "layer 3"]
colors, show = ["C2", "C1", "C6", "C0", "0.5"], NAMES.index(SHOW)
fig, ax = plt.subplot_mosaic([["probe", "probe"], ["seen", "need"]], figsize=(9, 7.5), layout="constrained")
for c, name in enumerate(NAMES):
    ax["probe"].plot(layers, accuracy[c], "o--" if c == 4 else "o-", color=colors[c],  # thick below thin: lines that coincide
                     lw=[11, 7, 1.5, 3.5, 1.5][c], ms=[14, 10, 6, 7, 6][c], label=name)
ax["probe"].axhline(0.5, color="k", ls=":", lw=1)
ax["probe"].set(title="Can the probe read it?", ylabel="probe accuracy", xticks=layers, xticklabels=ticks)
ax["probe"].legend(loc="lower center", ncols=5, bbox_to_anchor=(0.5, 0.06))

h, s = H_test[SHOW_LAYER] - H_test[SHOW_LAYER].mean(0), scores[show, SHOW_LAYER]
main_axis = h @ np.linalg.svd(h, full_matrices=False)[2][0]
for value, color in [(1, "C0"), (0, "C1")]:
    on = y_test[:, show] == value
    ax["seen"].scatter(s[on], main_axis[on], s=12, alpha=0.6, color=color, label=f"truth: {'yes' if value else 'no'}")
ax["seen"].axvline(0, color="k", ls="--")
ax["seen"].set(title=f"What the probe sees: {SHOW}, {ticks[SHOW_LAYER]}", xlabel="score of the probe", ylabel="main axis")
ax["seen"].legend()

ax["need"].plot(layers, after[show], "o-", color=colors[show], lw=3, label=f"{SHOW} erased here")
ax["need"].axhline(own_task, color="0.4", ls="--", label="nothing erased")
ax["need"].set(title="Does the network need it?", ylabel="network accuracy", ylim=(0.4, 1.03), xticks=layers,
               xticklabels=ticks)
ax["need"].legend(loc="lower left")

print(f"network, its own task: {own_task:.1%}   probe: {PROBE_HIDDEN} hidden units, {PHRASES} phrases, test on {TEST_ON}")
print(f"{'probe accuracy':<24}" + "".join(f"{t:>9}" for t in ticks))
for name, row in zip(NAMES, accuracy):
    print(f"  {name:<22}" + "".join(f"{a:>9.0%}" for a in row))
print("network after erasing")
for name, row in zip(NAMES, after):
    print(f"  {name:<22}" + "".join(f"{a:>9.0%}" for a in row))
plt.show()
