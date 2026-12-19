"""Affinity propagation: exemplars by message passing.

Data points exchange "responsibility" and "availability" messages until some of them
emerge as representatives. The number of clusters follows from the preference.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "blobs"    # blobs, moons, uniform
PREFERENCE = 1.0     # times the median similarity: larger = fewer clusters
DAMPING = 0.8        # share of the old message that is kept, 0 to 0.95
ROUNDS = 200
SEED = 8


def make_data(rng, n=64):
    if DATASET == "blobs":
        centres = np.array([[-0.75, 0.5], [0.55, 0.65], [-0.45, -0.6], [0.75, -0.4]])
        return centres[np.arange(n) % 4] + rng.normal(0, 0.17, (n, 2))
    if DATASET == "moons":
        t, sign = np.pi * rng.uniform(size=n), np.where(np.arange(n) % 2, -1, 1)
        arcs = np.c_[sign * (np.cos(t) - 0.5), sign * (np.sin(t) - 0.25)]
        return 0.85 * arcs + rng.normal(0, 0.05, (n, 2))
    return rng.uniform([-1, -0.9], [1, 0.9], (n, 2))


def affinity_propagation(S, preference, damping, rounds):
    """Returns the exemplars after every round."""
    n = len(S)
    S = S.copy()
    np.fill_diagonal(S, preference)
    R, A, me, history = np.zeros((n, n)), np.zeros((n, n)), np.arange(n), []
    for _ in range(rounds):
        # responsibility: how much better is k than my best other option?
        offer = A + S
        first = offer.argmax(1)
        best = offer[me, first]
        offer[me, first] = -np.inf
        rival = np.repeat(best[:, None], n, axis=1)
        rival[me, first] = offer.max(1)            # the favourite is compared with the runner-up
        R = damping * R + (1 - damping) * (S - rival)

        # availability: how much support has candidate k collected from the others?
        votes = np.maximum(R, 0)
        votes[me, me] = 0
        support = votes.sum(0)
        new = np.minimum(0, R[me, me] + support - votes)
        new[me, me] = support
        A = damping * A + (1 - damping) * new
        history.append(np.flatnonzero((A + R)[me, me] > 0))
    return history


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X = make_data(rng)
S = -((X[:, None] - X) ** 2).sum(-1) - 1e-9 * rng.uniform(size=(len(X), len(X)))    # jitter breaks ties
median = np.median(S[~np.eye(len(X), dtype=bool)])

history = affinity_propagation(S, PREFERENCE * median, DAMPING, ROUNDS)
exemplars = history[-1]
changes = [t for t in range(1, ROUNDS) if not np.array_equal(history[t], history[t - 1])]
settled = changes[-1] + 1 if changes else 1

factors = np.logspace(-1, 2, 31)
clusters = [len(affinity_propagation(S, f * median, 0.8, ROUNDS)[-1]) for f in factors]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["points", "points"], ["rounds", "sweep"]], figsize=(9, 7.5),
                             height_ratios=[1.6, 1], layout="constrained")
if len(exemplars):
    label = S[:, exemplars].argmax(1)
    label[exemplars] = np.arange(len(exemplars))
    for j, e in enumerate(exemplars):
        members = X[label == j]
        ax["points"].plot(*np.stack([members, np.broadcast_to(X[e], members.shape)], 1).T, color=f"C{j % 8}", lw=0.8, alpha=0.5)
        ax["points"].scatter(*members.T, s=20, color=f"C{j % 8}")
        ax["points"].scatter(*X[e], s=150, color=f"C{j % 8}", edgecolor="k", lw=1.5, zorder=3)
    similarity = S[np.arange(len(X)), exemplars[label]]
    net = np.delete(similarity, exemplars).sum() + len(exemplars) * PREFERENCE * median
else:
    ax["points"].scatter(*X.T, s=20, color="0.6")
    net = np.nan
ax["points"].set(title=f"{len(exemplars)} exemplars (large dots) and their followers", aspect="equal")
ax["rounds"].plot(np.arange(1, ROUNDS + 1), [len(h) for h in history])
ax["rounds"].axvline(settled, color="C2", ls="--", label=f"last change: round {settled}")
ax["rounds"].set(title="points that elect themselves", xlabel="round of messages", xlim=(0, min(ROUNDS, settled + 40)))
ax["rounds"].legend()
ax["sweep"].semilogx(factors, clusters, "o-", color="C1", ms=4)
ax["sweep"].axvline(PREFERENCE, color="k", ls="--", lw=1)
ax["sweep"].set(title="clusters for every preference", xlabel="preference (× median similarity)")

print(f"preference {PREFERENCE * median:.2f} ({PREFERENCE} x median similarity)")
print(f"exemplars {len(exemplars)}, net similarity {net:.2f}")
print("stable since round", settled if settled < ROUNDS - 20 else "- (never settled: raise DAMPING)")
print("clusters for preferences x0.1 to x100:", *clusters)
plt.show()
