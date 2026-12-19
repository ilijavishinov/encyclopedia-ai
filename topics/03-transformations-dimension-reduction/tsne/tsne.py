"""t-SNE: a 2-D map that keeps neighbours together.

Turns distances in 10 dimensions into neighbour probabilities and moves
points on a map by gradient descent until the map has the same neighbours.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "clusters"   # clusters (3, different spreads), hier (3 groups x 2 subclusters), noise
PERPLEXITY = 20        # roughly the number of neighbours each point looks at
LEARNING_RATE = 60
ITERATIONS = 1000
SEED = 23

N, DIM = 150, 10
EXAGGERATION, EARLY = 12, 100   # P is multiplied by 12 during the first 100 iterations
rng = np.random.default_rng(SEED)


def make_data():
    """Points in 10 dimensions, their group (0, 1, 2) and their subcluster (0, 1)."""
    group, sub = np.arange(N) % 3, np.zeros(N, int)
    centers = rng.normal(0, 4, (3, DIM))
    if DATASET == "clusters":
        spread = np.array([0.6, 1.0, 2.6])[group]
        X = centers[group] + rng.normal(size=(N, DIM)) * spread[:, None]
    elif DATASET == "hier":
        sub = np.arange(N) // 3 % 2
        X = centers[group] + rng.normal(0, 0.5, (N, DIM))
        X[np.arange(N), 2 * group + sub] += 3       # the two halves are shifted along different axes
    else:
        X = rng.normal(size=(N, DIM))
    return X, group, sub


def squared_distances(X):
    return ((X[:, None] - X[None])**2).sum(-1)


def neighbour_probabilities(X):
    """p_ij: a Gaussian around every point, its width chosen so that each row has the wanted perplexity."""
    D = squared_distances(X)
    np.fill_diagonal(D, np.inf)                     # a point is not its own neighbour
    D -= D.min(1, keepdims=True)                    # same probabilities, but exp() cannot become 0 everywhere
    low, high = np.full(N, 1e-8), np.full(N, 1e8)   # bracket for beta = 1 / (2 sigma^2)
    for _ in range(60):
        beta = np.sqrt(low * high)
        P = np.exp(-D * beta[:, None])
        P /= P.sum(1, keepdims=True)
        entropy = -(P * np.log(np.maximum(P, 1e-300))).sum(1)
        too_wide = entropy > np.log(PERPLEXITY)     # too many neighbours: make the Gaussian narrower
        low, high = np.where(too_wide, beta, low), np.where(too_wide, high, beta)
    return np.maximum((P + P.T) / (2 * N), 1e-12)


def loss_and_gradient(Y, P, exaggeration):
    """KL(P || Q) and its gradient. Q uses the heavy-tailed Student-t kernel."""
    kernel = 1 / (1 + squared_distances(Y))
    np.fill_diagonal(kernel, 0)
    Q = np.maximum(kernel / kernel.sum(), 1e-12)
    force = (exaggeration * P - Q) * kernel         # > 0: pull together, < 0: push apart
    gradient = 4 * (force.sum(1)[:, None] * Y - force @ Y)
    other = ~np.eye(N, dtype=bool)
    return np.sum(P[other] * np.log(P[other] / Q[other])), gradient


def tsne(X):
    P = neighbour_probabilities(X)
    Y = rng.normal(0, 0.01, (N, 2))
    update, gain = np.zeros_like(Y), np.ones_like(Y)
    losses, snapshots = [], {}
    for i in range(ITERATIONS):
        early = i < EARLY
        loss, g = loss_and_gradient(Y, P, EXAGGERATION if early else 1)
        # every coordinate has its own step size: it grows while the direction stays the same
        gain = np.where(np.sign(g) != np.sign(update), gain + 0.2, np.maximum(0.01, 0.8 * gain))
        update = (0.5 if early else 0.8) * update - LEARNING_RATE * gain * g
        Y = Y + update
        Y -= Y.mean(0)
        losses.append(loss)
        snapshots[i + 1] = Y
    return losses, snapshots


def pca(X):
    Xc = X - X.mean(0)
    return Xc @ np.linalg.eigh(Xc.T @ Xc)[1][:, :-3:-1]


# --- compute ------------------------------------------------------------
X, group, sub = make_data()
losses, snapshots = tsne(X)
Y = snapshots[ITERATIONS]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
half_way = min(EARLY, ITERATIONS)
views = [("PCA projection (linear)", pca(X)),
         (f"t-SNE, iteration {half_way} (end of exaggeration)", snapshots[half_way]),
         (f"t-SNE, iteration {ITERATIONS}", Y)]
for a, (title, Z) in zip(ax.flat, views):
    for c in range(3):
        for s in np.unique(sub):
            here = (group == c) & (sub == s)
            name = ("random label" if DATASET == "noise" else "group") + f" {c + 1}"
            a.scatter(*Z[here].T, s=22, facecolor="none" if s else f"C{c}", edgecolor=f"C{c}",
                      label=None if s else name)
    a.set(title=title, xticks=[], yticks=[], aspect="equal", adjustable="datalim")
ax[0, 0].legend(title="hollow = 2nd subcluster" if DATASET == "hier" else None)
ax[1, 1].plot(np.arange(1, ITERATIONS + 1), losses, color="C0")
ax[1, 1].axvspan(0, EARLY, color="C3", alpha=0.2, label="early exaggeration")
ax[1, 1].set(title="mismatch between the two sets of neighbours", xlabel="iteration", ylabel="KL(P‖Q)",
             ylim=(0, None))
ax[1, 1].legend()

print(f"data             {DATASET}, {N} points x {DIM} dimensions, perplexity {PERPLEXITY}")
print(f"KL(P||Q)         {losses[0]:.3f} at the start, {losses[-1]:.3f} after {ITERATIONS} iterations")
print("spread of each group (root mean squared distance to its centre):")
for name, Z in [("10 dimensions", X), ("t-SNE map", Y)]:
    spread = [np.sqrt(((Z[group == c] - Z[group == c].mean(0))**2).sum(1).mean()) for c in range(3)]
    ratio = max(spread) / min(spread)
    print(f"  {name:<15}" + "".join(f"{s:7.2f}" for s in spread) + f"   largest / smallest = {ratio:.1f}")
plt.show()
