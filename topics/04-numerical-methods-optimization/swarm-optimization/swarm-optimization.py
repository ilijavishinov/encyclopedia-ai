"""Particle swarm and ant colony optimization.

A swarm of particles searches a bumpy 2-D landscape, and a colony of ants learns
a short tour through 16 cities. Both only ever look at objective values.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FUNCTION = "rastrigin"  # ackley, rastrigin, himmelblau
INERTIA = 0.73          # w: share of the old velocity that is kept (0 to 1.2)
SOCIAL_SHARE = 0.5      # c2 / (c1 + c2), with c1 + c2 = 3
PARTICLES = 20
PSO_STEPS = 150
EVAPORATION = 0.3       # rho
BETA = 2.0              # how strongly ants prefer short hops (0 = not at all)
ANTS = 10               # ants per round
ROUNDS = 80
SEED = 3

FUNCTIONS = {           # name: (function with minimum 0, half-width of the search box)
    "ackley": (lambda x, y: 20 + np.e - 20 * np.exp(-0.2 * np.sqrt((x**2 + y**2) / 2))
               - np.exp((np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y)) / 2), 5),
    "rastrigin": (lambda x, y: 20 + x**2 + y**2 - 10 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y)), 5.12),
    "himmelblau": (lambda x, y: (x**2 + y - 11)**2 + (x + y**2 - 7)**2, 5),
}
CITIES = np.array([     # the page's 16 cities
    [0.523, 0.052], [0.647, 0.232], [0.538, 0.114], [0.054, 0.879], [0.924, 0.239], [0.891, 0.394],
    [0.070, 0.096], [0.458, 0.756], [0.618, 0.483], [0.416, 0.229], [0.939, 0.901], [0.292, 0.900],
    [0.818, 0.936], [0.679, 0.900], [0.916, 0.900], [0.246, 0.547]])
N_CITIES = len(CITIES)
DIST = np.linalg.norm(CITIES[:, None] - CITIES[None], axis=-1)


def particle_swarm(f, box, rng):
    """Returns snapshots of (positions, velocities) and the best value after every step."""
    x = rng.uniform(-box, box, (PARTICLES, 2))
    v = rng.normal(0, 0.3, (PARTICLES, 2))
    own, own_f = x.copy(), f(*x.T)                        # personal bests
    best, best_f = own[own_f.argmin()].copy(), own_f.min()  # global best
    c1, c2 = 3 * (1 - SOCIAL_SHARE), 3 * SOCIAL_SHARE
    frames, history = [(x.copy(), v.copy())], [best_f]
    for _ in range(PSO_STEPS):
        for i in range(PARTICLES):
            r1, r2 = rng.random(2), rng.random(2)         # fresh random weights per coordinate
            v[i] = INERTIA * v[i] + c1 * r1 * (own[i] - x[i]) + c2 * r2 * (best - x[i])
            v[i] = np.clip(v[i], -box, box)
            x[i] += v[i]
            value = f(*x[i]) if abs(x[i]).max() <= 3 * box else np.inf   # ignore far-away finds
            if value < own_f[i]:
                own[i], own_f[i] = x[i], value
                if value < best_f:
                    best, best_f = x[i].copy(), value
        frames.append((x.copy(), v.copy()))
        history.append(best_f)
    return frames, history, best


def tour_length(tour):
    return DIST[tour, np.roll(tour, -1)].sum()            # np.roll: the last city connects back to the first


def nearest_neighbour_tour(start):
    tour = [start]
    while len(tour) < N_CITIES:
        tour.append(min(set(range(N_CITIES)) - set(tour), key=lambda j: DIST[tour[-1], j]))
    return np.array(tour)


def ant_colony(rng):
    """Returns the pheromone matrix, the best tour and its length after every round."""
    pheromone = np.full((N_CITIES, N_CITIES), 1 / (N_CITIES * tour_length(nearest_neighbour_tour(0))))
    closeness = (1 / (DIST + np.eye(N_CITIES)))**BETA
    best, history = None, []

    def walk():
        tour, open_ = [rng.integers(N_CITIES)], np.ones(N_CITIES, bool)
        while len(tour) < N_CITIES:
            open_[tour[-1]] = False
            weight = pheromone[tour[-1]] * closeness[tour[-1]] * open_
            tour.append(rng.choice(N_CITIES, p=weight / weight.sum()))
        return np.array(tour)

    def deposit(tour):
        a, b = tour, np.roll(tour, -1)
        pheromone[a, b] += 1 / tour_length(tour)
        pheromone[b, a] += 1 / tour_length(tour)

    for _ in range(ROUNDS):
        tours = [walk() for _ in range(ANTS)]
        pheromone *= 1 - EVAPORATION
        for tour in tours:
            deposit(tour)
        best = min([*tours] if best is None else [best, *tours], key=tour_length)
        deposit(best)                                     # extra deposit for the best tour so far
        history.append(tour_length(best))
    return pheromone, best, history


def held_karp():
    """Exact shortest tour: cheapest way to visit every set of cities and end at each member."""
    m, d = N_CITIES - 1, DIST[1:, 1:]                     # city 0 is the fixed start
    cost = np.full((1 << m, m), np.inf)
    cost[1 << np.arange(m), np.arange(m)] = DIST[0, 1:]
    for k_set in range(1, 1 << m):
        k = np.flatnonzero(~(k_set >> np.arange(m)) & 1)  # cities not visited yet
        bigger = k_set | (1 << k)
        cost[bigger, k] = np.minimum(cost[bigger, k], (cost[k_set, :, None] + d[:, k]).min(0))
    visited, tour = (1 << m) - 1, [0]
    while visited:                                        # walk back through the table
        last = int(np.argmin(cost[visited] + DIST[1:, tour[-1]]))
        tour.append(last + 1)
        visited ^= 1 << last
    return np.array(tour)


# --- compute ------------------------------------------------------------
f, box = FUNCTIONS[FUNCTION]
frames, best_values, g = particle_swarm(f, box, np.random.default_rng(SEED))
pheromone, colony_tour, lengths = ant_colony(np.random.default_rng(SEED))
optimum = held_karp()
greedy = min(tour_length(nearest_neighbour_tour(s)) for s in range(N_CITIES))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(11, 7.4), layout="constrained")
grid = np.linspace(-box, box, 300)
landscape = np.sqrt(f(*np.meshgrid(grid, grid)))          # square root: shows the shallow dips better
for a, step in zip(ax[0], (0, min(10, PSO_STEPS))):
    x, v = frames[step]
    a.imshow(landscape, origin="lower", extent=(-box, box, -box, box), alpha=0.7)
    a.quiver(*x.T, *(0.6 * v).T, color="C1", angles="xy", scale_units="xy", scale=1, width=0.005)
    a.scatter(*x.T, s=24, color="C1", edgecolor="white", lw=0.5, label="particles and velocity")
    a.plot(*g, "X", color="C7", ms=9, mec="white", label="best point of the whole run")
    a.set(title=f"swarm after {step} steps (pale = low f)", xlabel="$x_1$",
          xlim=(-box, box), ylim=(-box, box))
    a.grid(False)
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper left", ncols=2)
ax[0, 2].semilogy(np.maximum(best_values, 1e-16), color="C1")
ax[0, 2].set(title="best value found by the swarm", xlabel="step", ylabel="f(global best)")

share = pheromone / pheromone.max()
for i, j in zip(*np.triu_indices(N_CITIES, 1)):
    if share[i, j] > 0.04:
        ax[1, 0].plot(*CITIES[[i, j]].T, color="C0", lw=0.5 + 7 * share[i, j], alpha=0.15 + 0.6 * share[i, j])
ax[1, 1].plot(*CITIES[np.r_[colony_tour, colony_tour[0]]].T, color="C1", lw=6, alpha=0.5,
              label="colony's best")
ax[1, 1].plot(*CITIES[np.r_[optimum, 0]].T, color="C2", ls="--", label="exact optimum")
ax[1, 1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=2)
for a, name in zip(ax[1], (f"pheromone after {ROUNDS} rounds (thick = more)", "tours")):
    a.plot(*CITIES.T, "ko", ms=5)
    a.set(title=name, aspect="equal", xlim=(0, 1), ylim=(0, 1))
    a.grid(False)
ax[1, 2].plot(np.arange(1, ROUNDS + 1), lengths, color="C1", label="colony's best tour")
ax[1, 2].axhline(greedy, color="0.6", ls=":", label="greedy nearest neighbour")
ax[1, 2].axhline(tour_length(optimum), color="C2", ls="--", label="exact optimum (Held–Karp)")
ax[1, 2].set(title="tour length", xlabel="round")
ax[1, 2].legend()

last = frames[-1][0]
print(f"PSO best f             {best_values[-1]:.3g} at ({g[0]:.2g}, {g[1]:.2g}) after {PSO_STEPS} steps")
print(f"swarm spread           {np.sqrt(((last - last.mean(0))**2).sum(1).mean()):.3g}")
print(f"exact shortest tour    {tour_length(optimum):.3f}")
print(f"greedy tour            {greedy:.3f} (+{greedy / tour_length(optimum) - 1:.1%})")
print(f"colony's best tour     {lengths[-1]:.3f} (+{abs(lengths[-1] / tour_length(optimum) - 1):.1%}),"
      f" found in round {np.argmin(lengths) + 1}")
plt.show()
