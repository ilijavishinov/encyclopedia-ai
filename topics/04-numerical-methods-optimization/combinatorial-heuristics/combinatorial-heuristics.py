"""Heuristics for combinatorial optimization: local search and tabu search.

Builds a round trip greedily, repairs it with small moves until none helps, and
then uses tabu search to climb out of that local optimum.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CITIES = 40
NEIGHBOURHOOD = "2-opt"  # 2-opt (reverse a segment), swap (exchange two cities)
TENURE = 15              # iterations during which a removed edge may not return (0 to 40)
ITERATIONS = 400
RESTARTS = 40            # random tours that are also improved by local search
SEED = 38

rng = np.random.default_rng(SEED)
xy = rng.uniform(0.03, 0.97, (CITIES, 2))
DIST = np.linalg.norm(xy[:, None] - xy[None], axis=-1)

# every move is a pair of positions i < j in the tour
I, J = np.triu_indices(CITIES, 1)
if NEIGHBOURHOOD == "2-opt":   # the two removed edges must not touch each other
    keep = (J >= I + 2) & ~((I == 0) & (J == CITIES - 1))
    I, J = I[keep], J[keep]


def length(tour):
    return DIST[tour, np.roll(tour, -1)].sum()


def moves(tour):
    """For all moves at once: change in tour length, removed edges and added edges (pairs of cities)."""
    before, here, after = np.roll(tour, 1), tour, np.roll(tour, -1)
    if NEIGHBOURHOOD == "2-opt":
        removed = [(here[I], after[I]), (here[J], after[J])]
        added = [(here[I], here[J]), (after[I], after[J])]
    else:
        removed = [(before[I], here[I]), (here[I], after[I]), (before[J], here[J]), (here[J], after[J])]
        added = [(before[I], here[J]), (here[J], after[I]), (before[J], here[I]), (here[I], after[J])]
    change = sum(DIST[e] for e in added) - sum(DIST[e] for e in removed)   # only a few edges change
    if NEIGHBOURHOOD == "swap":                         # neighbours in the tour: the edge between them stays
        neighbours = (after[I] == here[J]) | (after[J] == here[I])
        change += 2 * DIST[here[I], here[J]] * neighbours
    return change, removed, added


def apply(tour, k):
    i, j = I[k], J[k]
    new = tour.copy()
    if NEIGHBOURHOOD == "2-opt":
        new[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
    else:
        new[[i, j]] = tour[[j, i]]
    return new


def nearest_neighbour():
    """Always drive to the closest city that has not been visited yet."""
    tour, left = [0], set(range(1, CITIES))
    while left:
        tour.append(min(left, key=lambda city: DIST[tour[-1], city]))
        left.remove(tour[-1])
    return np.array(tour)


def local_search(tour):
    """Apply the best improving move until there is none: a local optimum."""
    while True:
        change = moves(tour)[0]
        if change.min() > -1e-10:
            return tour
        tour = apply(tour, change.argmin())


def tabu_search(tour):
    """Always take the best allowed move, even uphill. Removed edges are banned for TENURE iterations."""
    banned_until = np.zeros((CITIES, CITIES))
    best, current = tour, length(tour)
    history = [(current, current)]
    for step in range(ITERATIONS):
        change, removed, added = moves(tour)
        tabu = np.any([banned_until[edge] > step for edge in added], axis=0)
        aspiration = current + change < length(best) - 1e-12      # a new record is always allowed
        change = np.where(tabu & ~aspiration, np.inf, change)
        k = change.argmin()
        if np.isfinite(change[k]):
            for u, v in removed:
                if {u[k], v[k]} != {tour[I[k]], tour[J[k]]}:    # swapped neighbours keep their common edge
                    banned_until[u[k], v[k]] = banned_until[v[k], u[k]] = step + 1 + TENURE
            tour = apply(tour, k)
            current = length(tour)
            if current < length(best) - 1e-12:
                best = tour
        history.append((current, length(best)))
    return best, np.array(history)


# --- compute ------------------------------------------------------------
greedy = nearest_neighbour()
local = local_search(greedy)
restarts = np.array([length(local_search(rng.permutation(CITIES))) for _ in range(RESTARTS)])
best, history = tabu_search(local)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["greedy", "local", "tabu"], ["search", "search", "restarts"]],
                             figsize=(11, 7.4), layout="constrained")
for key, tour, color, name in [("greedy", greedy, "0.5", "nearest neighbour"),
                               ("local", local, "C2", "+ local search"),
                               ("tabu", best, "C0", "best of tabu search")]:
    ax[key].plot(*xy[np.r_[tour, tour[0]]].T, color=color, lw=2)
    ax[key].plot(*xy.T, "ko", ms=4)
    ax[key].set(title=f"{name}: length {length(tour):.2f}", aspect="equal", xlim=(0, 1), ylim=(0, 1),
                xticks=[], yticks=[])
ax["search"].plot(history[:, 0], color="C6", lw=1, label="tabu search: current tour")
ax["search"].plot(history[:, 1], color="C0", lw=2.5, label="tabu search: best so far")
ax["search"].set(title=f"tabu search, {NEIGHBOURHOOD} moves, tenure {TENURE}", xlabel="iteration",
                 ylabel="tour length")
ax["restarts"].hist(restarts, 12, color="C3", alpha=0.8)
ax["restarts"].set(title=f"local search from {RESTARTS} random tours", xlabel="tour length",
                   ylabel="number of tours")
for key, line in [("search", ax["search"].axhline), ("restarts", ax["restarts"].axvline)]:
    line(length(greedy), color="0.5", ls="--", label="nearest neighbour")
    line(length(local), color="C2", ls="--", label="+ local search")
ax["restarts"].axvline(length(best), color="C0", lw=2.5, label="best of tabu search")
low, high = history.min(), max(history.max(), length(greedy))
ax["search"].set_ylim(low - 0.05 * (high - low), high + 0.35 * (high - low))      # room for the legend
ax["search"].legend(loc="upper center", ncols=2)

reference = min(length(best), length(local), restarts.min())
print(f"{CITIES} cities, {NEIGHBOURHOOD} moves; percentages relative to the best tour found here")
for name, value in [("nearest neighbour", length(greedy)), ("+ local search", length(local)),
                    ("random starts: best", restarts.min()), ("random starts: median", np.median(restarts)),
                    ("tabu search: best", length(best))]:
    print(f"{name:<24} {value:.3f} (+{value / reference - 1:.1%})")
print(f"tabu search found its best tour at iteration {np.argmin(history[:, 1])}")
plt.show()
