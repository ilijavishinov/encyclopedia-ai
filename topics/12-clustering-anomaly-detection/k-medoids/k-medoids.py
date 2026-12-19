"""k-medoids (PAM) & k-medians: centres that outliers cannot drag away.

Clusters three blobs plus a few outliers with k-means, k-medians and PAM, then
moves the outliers away to see when each method breaks. PAM needs only a distance
matrix, so it can also cluster words.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
OUTLIERS = 4      # 0 to 10
DISTANCE = 8.0    # how far away the outliers are
K = 3
SEED = 11

CENTRES = np.array([[-2, -1], [2, -1], [0, 2]])
WORDS = ("algorithm algorithim algorythm algoritm alogrithm algorthm algorithmn separate seperate separat "
         "seprate separete sepparate necessary neccessary necesary neccesary necessery nessesary").split()
rng = np.random.default_rng(SEED)
blobs = np.repeat(CENTRES, 30, axis=0) + rng.normal(0, 0.5, (90, 2))
jitter = rng.normal(0, 0.4, (10, 2))


def make_data(distance):
    far = np.array([2 + 0.96 * distance, -1 + 0.28 * distance])
    return np.vstack([blobs, far + jitter[:OUTLIERS]])


def pam(D, k, rng):
    """Start from random medoids; make the best (medoid, candidate) swap until none lowers the cost."""
    medoids = rng.choice(len(D), k, replace=False)
    history = [D[medoids].min(0).sum()]
    while True:
        costs = np.empty((k, len(D)))
        for j in range(k):
            others = D[np.delete(medoids, j)].min(0) if k > 1 else np.full(len(D), np.inf)
            # row c: every item goes to candidate c or to the best medoid that stays
            costs[j] = np.minimum(D, others).sum(1)
        j, c = np.unravel_index(costs.argmin(), costs.shape)
        if costs[j, c] > history[-1] - 1e-9:
            return medoids, history
        medoids[j] = c
        history.append(costs[j, c])


def lloyd(X, k, kind, rng, starts=10):
    """k-means (squared distance, mean) or k-medians (absolute distance, median)."""
    def distances(C):
        diff = X[:, None] - C
        return (diff**2).sum(-1) if kind == "k-means" else abs(diff).sum(-1)
    centre = np.mean if kind == "k-means" else np.median
    best = (np.inf, None)
    for _ in range(starts):
        C = X[[rng.integers(len(X))]]
        while len(C) < k:                      # k-means++: far points are likelier to become centres
            w = distances(C).min(1)
            C = np.vstack([C, X[rng.choice(len(X), p=w / w.sum())]])
        for _ in range(50):
            label = distances(C).argmin(1)
            C = np.array([centre(X[label == j], axis=0) if (label == j).any() else C[j] for j in range(k)])
        best = min(best, (distances(C).min(1).sum(), C), key=lambda pair: pair[0])
    return best[1]


def centre_error(C):
    """Average distance from each true blob centre to the closest fitted centre."""
    return np.linalg.norm(CENTRES[:, None] - C, axis=-1).min(1).mean()


def fit_all(X):
    D = np.linalg.norm(X[:, None] - X, axis=-1)
    runs = [pam(D, K, rng) for _ in range(3)]
    medoids, history = min(runs, key=lambda run: run[1][-1])
    fits = {"k-means": lloyd(X, K, "k-means", rng), "k-medians": lloyd(X, K, "k-medians", rng), "k-medoids": X[medoids]}
    return fits, medoids, history, D


def edit_distance(a, b):
    row = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        previous, row = row, np.full(len(b) + 1, i)
        for j, y in enumerate(b, 1):
            row[j] = min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (x != y))
    return row[-1]


# --- compute ------------------------------------------------------------
X = make_data(DISTANCE)
fits, medoids, history, D = fit_all(X)
label = D[medoids].argmin(0)
sweep = np.arange(0, 25)
errors = [{name: centre_error(C) for name, C in fit_all(make_data(d))[0].items()} for d in sweep]

DW = np.array([[edit_distance(a, b) for b in WORDS] for a in WORDS])
word_medoids, word_history = pam(DW, 3, rng)
order = np.argsort(DW[word_medoids].argmin(0), kind="stable")

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["points", "points"], ["sweep", "words"]], figsize=(9, 8), layout="constrained",
                             height_ratios=[1, 1.1])
style = {"k-means": ("C7", "x"), "k-medians": ("C3", "D"), "k-medoids": ("k", "o")}
for j, colour in zip(range(K), ["C0", "C2", "C1", "C6", "C4", "C5"]):
    ax["points"].scatter(*X[label == j].T, s=14, color=colour, alpha=0.8)
for name, C in fits.items():
    colour, marker = style[name]
    size, face, dash = (110, "none", "--") if name == "k-medoids" else (60, colour, "-")
    ax["points"].scatter(*C.T, s=size, marker=marker, color=colour, facecolor=face, lw=2, label=name)
    ax["sweep"].plot(sweep, [e[name] for e in errors], color=colour, ls=dash, label=name)
ax["points"].set(title="clusters found by PAM, and the centres of all three methods", aspect="equal")
ax["points"].legend(ncols=3)
ax["sweep"].axvline(DISTANCE, color="0.6", ls=":")
ax["sweep"].set(title="when does each method break?", xlabel="distance of the outliers", ylabel="mean centre error")
ax["sweep"].legend()
ax["words"].imshow(DW[np.ix_(order, order)], vmax=10)
ax["words"].set_yticks(range(len(WORDS)), [WORDS[i] + (" *" if i in word_medoids else "") for i in order], fontsize=7.5)
ax["words"].set(title="edit distances between words (* = medoid)", xticks=[])
ax["words"].grid(False)

print(f"PAM: total distance {history[0]:.1f} -> {history[-1]:.1f} in {len(history) - 1} swaps")
for name, C in fits.items():
    print(f"centre error {name:<10} {centre_error(C):.2f}")
print("word medoids:", ", ".join(WORDS[i] for i in word_medoids), f"(total {word_history[-1]} edits)")
plt.show()
