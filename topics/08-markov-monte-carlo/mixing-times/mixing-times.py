"""Mixing times: how fast a random walk forgets its start.

Builds the transition matrix of a random walk on a graph, follows its distance
to the long-run distribution, and compares it with the eigenvalue bounds.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GRAPH = "ring"        # ring, full (everyone connected), clusters (two clusters), hypercube
STATES = 16           # even; a power of 2 for the hypercube
BRIDGES = 1           # only for "clusters"
LAZINESS = 0.5        # probability of staying put
START = 0             # state in which the walk starts

n = STATES


def adjacency():
    """1 where two states are neighbours."""
    i, j = np.indices((n, n))
    if GRAPH == "ring":
        return ((i - j) % n == 1) | ((j - i) % n == 1)
    if GRAPH == "full":
        return i != j
    if GRAPH == "clusters":
        half = n // 2
        a = (i != j) & ((i < half) == (j < half))
        for b in range(min(BRIDGES, half)):
            a[b, half + b] = a[half + b, b] = True
        return a
    flips = i ^ j                                  # hypercube: neighbours differ in exactly one bit
    return (flips > 0) & (flips & (flips - 1) == 0)


def distance(p):
    """Total variation distance to the stationary distribution, for every row of p."""
    return np.abs(p - stationary).sum(axis=-1) / 2


# --- the chain and its eigenvalues ------------------------------------------
A = adjacency().astype(float)
degree = A.sum(axis=1)
P = LAZINESS * np.eye(n) + (1 - LAZINESS) * A / degree[:, None]
stationary = degree / degree.sum()
root = np.sqrt(degree)
symmetric = P * root[:, None] / root               # same eigenvalues as P, but symmetric
eigenvalues, vectors = np.linalg.eigh(symmetric)   # ascending
slowest = max(abs(eigenvalues[0]), eigenvalues[-2])
gap = 1 - slowest

# --- distance after every step, and the mixing time from the worst start -------
mixes = gap > 1e-9
power, distances, worst = np.eye(n), [], []
while len(worst) < (20000 if mixes else 60):
    d = distance(power)
    distances.append(d[START])
    worst.append(d.max())
    if worst[-1] < 0.02:
        break
    power = power @ P
distances, worst = np.array(distances), np.array(worst)
mixing_time = int(np.argmax(worst <= 0.25)) if (worst <= 0.25).any() else None

# --- conductance of the best cut along the second eigenvector --------------------
order = np.argsort(vectors[:, -2] / root)
if GRAPH == "hypercube":
    order = np.arange(n)                           # eigenvectors not unique: cut along one coordinate
flow = stationary[:, None] * P                     # probability that travels along every edge per step
conductance = np.inf
for size in range(1, n):
    inside = np.isin(np.arange(n), order[:size])
    escape = flow[inside][:, ~inside].sum()
    conductance = min(conductance, escape / min(stationary[inside].sum(), stationary[~inside].sum()))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["spread", "spread"], ["distance", "eigen"]], figsize=(9, 6.5),
                             layout="constrained")
limit = mixing_time or 8
moments = sorted({0, 1, max(1, limit // 8), max(1, limit // 3), limit})
for t, color in zip(moments, ["C0", "C2", "C3", "C1", "C6"]):
    p = np.linalg.matrix_power(P, t)[START]
    ax["spread"].plot(p, "o-", color=color, label=f"after {t} steps (distance {distance(p):.2f})")
ax["spread"].plot(stationary, "k--", label="long-run distribution")
ax["spread"].set(title=f"random walk on {n} states ({GRAPH})", xlabel="state",
                 ylabel="probability (root scale)")
ax["spread"].set_yscale("function", functions=(lambda v: np.sqrt(np.maximum(v, 0)), np.square))
ax["spread"].set_ylim(0, 1.05)
ax["spread"].legend()

t = np.arange(len(distances))
ax["distance"].plot(t, distances, "C0", lw=2.5, label=f"distance from state {START}")
upper = 0.5 * np.sqrt((1 - stationary[START]) / stationary[START]) * slowest**t
ax["distance"].plot(t, upper, "--", color="C3", label="eigenvalue upper bound")
ax["distance"].plot(t, 0.5 * slowest**t, "--", color="C2", label="lower bound (worst start)")
ax["distance"].axhline(0.25, color="k", ls=":", label="¼ threshold")
ax["distance"].set(title="forgetting the start", xlabel="steps t", ylabel="total variation distance",
                   ylim=(0, 1))
ax["distance"].legend()
ax["eigen"].vlines(eigenvalues, 0, 1, color="C0", lw=2)
ax["eigen"].axvspan(slowest, 1, color="C1", alpha=0.35, label=f"spectral gap {gap:.4f}")
ax["eigen"].set(title="eigenvalues of the transition matrix", xlim=(-1.05, 1.05), yticks=[])
ax["eigen"].legend(loc="upper left")

print(f"spectral gap           {max(gap, 0):.4f}")
if mixes:
    low, high = (1 / gap - 1) * np.log(2), np.log(4 / stationary.min()) / gap
    print(f"relaxation time        {1 / gap:.1f} steps")
    print(f"mixing time (worst)    {mixing_time} steps, bounds {low:.1f} to {high:.1f}")
else:
    print("mixing time (worst)    never: the walk alternates between two halves")
print(f"conductance            {conductance:.4f} (best cut found)")
low, high = conductance**2 / 2, 2 * conductance
print(f"Cheeger                {low:.4g} <= {1 - eigenvalues[-2]:.4g} <= {high:.4g}")
plt.show()
