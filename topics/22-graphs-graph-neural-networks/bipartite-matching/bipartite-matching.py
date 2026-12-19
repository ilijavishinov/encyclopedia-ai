"""Bipartite matching & assignment.

Pairs riders with cars in three ways: greedily, at the lowest total distance (Hungarian
algorithm), and so that no rider and car would rather have each other (stable matching).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CITY = "random"      # random, downtown (riders in the suburbs), trap (greedy fails badly)
N = 10               # riders and cars (the trap uses 8)
MAX_PICKUP = np.inf  # km; pairs farther apart are not allowed
TASTE = 0.0          # personal taste in the rankings of both sides (stable matching)
SEED = 3

rng = np.random.default_rng(SEED)


def make_city():
    if CITY == "trap":                       # repeat a pattern just closer together than its own width
        street = np.array([0.0, 1.0])
        while len(street) < 16:
            street = np.r_[street, street + 1.97 * street[-1]]
        street = np.c_[0.4 + 15.2 * street / street[-1], np.full(16, 4.0)]
        return street[::2], street[1::2]
    if CITY == "downtown":
        angle = rng.uniform(0, 2 * np.pi, N)
        riders = np.c_[8 + 6.6 * np.cos(angle), 5 + 3.9 * np.sin(angle)] + rng.normal(0, 0.45, (N, 2))
        return riders, rng.normal([8, 5], [1.5, 1.1], (N, 2))
    return rng.uniform([0.5, 0.5], [15.5, 9.5], (N, 2)), rng.uniform([0.5, 0.5], [15.5, 9.5], (N, 2))


def greedy(C):
    """Closest pair first, never reconsider."""
    car, taken = np.full(len(C), -1), set()
    for e in np.argsort(C, axis=None):
        i, j = divmod(int(e), C.shape[1])
        if np.isfinite(C[i, j]) and car[i] < 0 and j not in taken:
            car[i] = j
            taken.add(j)
    return car


def hungarian(C):
    """Add riders one at a time, each along the cheapest alternating path to a free car.

    The prices u (riders) and v (cars) always satisfy u[i] + v[j] <= C[i, j].
    """
    n = len(C)
    u, v, rider = np.zeros(n), np.zeros(n + 1), np.full(n + 1, -1)   # index n = a helper "car"
    for i in range(n):
        rider[n], j = i, n                   # the newcomer starts at the helper car
        best, came_from, visited = np.full(n, np.inf), np.full(n, n), np.zeros(n + 1, bool)
        while rider[j] >= 0:                 # until a free car is reached
            visited[j] = True
            slack = C[rider[j]] - u[rider[j]] - v[:n]
            better = ~visited[:n] & (slack < best)
            best[better], came_from[better] = slack[better], j
            j = int(np.where(visited[:n], np.inf, best).argmin())
            step = best[j]
            u[rider[visited]] += step        # raise prices until a new pair becomes tight
            v[visited] -= step
            best[~visited[:n]] -= step
        while j != n:                        # flip the path: everyone moves over by one
            rider[j] = rider[came_from[j]]
            j = came_from[j]
    car = np.empty(n, int)
    car[rider[:n]] = np.arange(n)
    return car, u, v[:n]


def gale_shapley(rank, judge, allowed):
    """Row side makes the offers. Smaller rank or judge value = more attractive."""
    wishes = [[j for j in np.argsort(rank[i]) if allowed[i, j]] for i in range(len(rank))]
    holds, free = {}, list(range(len(rank)))
    while free:
        i = free.pop()
        if not wishes[i]:
            continue                         # refused by everybody
        j = wishes[i].pop(0)
        if j not in holds:
            holds[j] = i
        elif judge[i, j] < judge[holds[j], j]:
            free.append(holds[j])            # the better offer wins, the old partner is free again
            holds[j] = i
        else:
            free.append(i)
    partner = np.full(len(rank), -1)
    for j, i in holds.items():
        partner[i] = j
    return partner


def blocking_pairs(car):
    """Riders and cars that would both rather have each other."""
    rider = {j: i for i, j in enumerate(car) if j >= 0}
    return [(i, j) for i, j in zip(*np.nonzero(allowed)) if car[i] != j
            and (car[i] < 0 or rider_view[i, j] < rider_view[i, car[i]])
            and (j not in rider or car_view[i, j] < car_view[rider[j], j])]


# --- compute ------------------------------------------------------------
riders, cars = make_city()
n = len(riders)
distance = np.linalg.norm(riders[:, None] - cars[None], axis=2)
allowed = distance <= MAX_PICKUP
rider_view = distance + TASTE * rng.normal(size=(n, n))     # how riders rank cars
car_view = distance + TASTE * rng.normal(size=(n, n))       # how cars rank riders

best, u, v = hungarian(np.where(allowed, distance, 1e4))
best[~allowed[np.arange(n), best]] = -1
by_car = gale_shapley(car_view.T, rider_view.T, allowed.T)
cars_offer = np.full(n, -1)
cars_offer[by_car[by_car >= 0]] = np.nonzero(by_car >= 0)[0]
methods = {"greedy": greedy(np.where(allowed, distance, np.inf)), "Hungarian": best,
           "stable, riders offer": gale_shapley(rider_view, car_view, allowed),
           "stable, cars offer": cars_offer}

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
for ax, (name, car) in zip(axes.flat, methods.items()):
    served = np.nonzero(car >= 0)[0]
    km, blocking = distance[served, car[served]], blocking_pairs(car)
    for i in served:
        a, b = riders[i], cars[car[i]]
        bend = np.sign(a[0] - b[0]) * 0.7 if CITY == "trap" else 0   # arcs, as all stand in one street
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-", color="C6", lw=2.2, shrinkA=0, shrinkB=0,
                                              connectionstyle=f"arc3,rad={bend}"))
    for i, j in blocking:
        ax.plot(*np.c_[riders[i], cars[j]], color="C7", lw=1.8, ls=":")
    ax.scatter(*riders.T, s=70, color=np.where(car >= 0, "C0", "C7"), zorder=3,
               label="rider (red = not served)")
    ax.scatter(*cars.T, s=70, marker="s", color="C1", zorder=3, label="car")
    ax.set(title=f"{name}: {km.sum():.1f} km, {len(blocking)} blocking pairs", xlim=(0, 16), ylim=(0, 10),
           aspect="equal", xticks=[], yticks=[])
    longest = km.max() if len(km) else 0
    print(f"{name:<22} {km.sum():5.1f} km, longest {longest:4.1f} km, {len(served)} of {n} served, "
          f"{len(blocking)} blocking pairs")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
if allowed.all():
    print(f"sum of all prices      {u.sum() + v.sum():5.1f} (equal to the Hungarian total: so it is optimal)")
plt.show()
