"""Simulated annealing: a short round trip through many cities.

Starts from a random tour, proposes to reverse a random stretch of it, always accepts shorter
tours and sometimes longer ones. The temperature, which controls "sometimes", is slowly lowered.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CITIES = 50
T0 = 0.3           # start temperature, 0 to 1 (0 = greedy: never accept a longer tour)
ALPHA = 0.97       # cooling factor per 100 moves: 0.8 (quench), 0.9, 0.97, 0.99, 0.997 (slow)
SEED = 3

rng = np.random.default_rng(SEED)
cities = rng.random((CITIES, 2))
distance = np.linalg.norm(cities[:, None] - cities[None], axis=-1)
D = distance.tolist()                  # plain lists: faster than NumPy for single look-ups


def tour_length(tour):
    return distance[tour, np.roll(tour, -1)].sum()


def anneal(tour, temperature):
    """Returns the final tour, a history of (move, length, temperature), and the acceptance rate."""
    tour, n = list(tour), len(tour)
    history = [(0, tour_length(tour), temperature)]
    move = accepted = last_gain = 0
    # stop when it is frozen: no shorter tour found among ~3n² proposals (there are ~n²/2 different ones)
    while temperature >= 1e-5 or move - last_gain <= 3 * n**2:
        stretches = np.sort(rng.integers(n, size=(100, 2)), axis=1).tolist()
        for (i, j), u in zip(stretches, rng.random(100).tolist()):
            move += 1
            if i == j or (i == 0 and j == n - 1):
                continue               # reversing one city, or everything, changes nothing
            # reversing tour[i..j] replaces the two edges a-b and c-d by a-c and b-d
            a, b, c, d = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
            change = D[a][c] + D[b][d] - D[a][b] - D[c][d]
            if change <= 0 or (temperature > 1e-9 and u < np.exp(-change / temperature)):
                tour[i:j + 1] = tour[i:j + 1][::-1]
                accepted += 1
                if change < -1e-12:
                    last_gain = move
        temperature *= ALPHA
        history.append((move, tour_length(tour), temperature))
    return tour, np.array(history), accepted / move


def count_crossings(tour):
    """Number of pairs of edges that cross. A crossing can always be removed by one reversal."""
    p, q = cities[tour], cities[np.roll(tour, -1)]
    # > 0 if c lies to the left of the line from a to b, < 0 if it lies to the right
    side = lambda a, b, c: (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    i, j = np.triu_indices(len(tour), 2)
    return np.sum((side(p[i], q[i], p[j]) * side(p[i], q[i], q[j]) < -1e-12)
                  & (side(p[j], q[j], p[i]) * side(p[j], q[j], q[i]) < -1e-12))


# --- run ------------------------------------------------------------------
start = rng.permutation(CITIES)
tour, history, acceptance = anneal(start, T0)
moves, lengths, temperatures = history.T

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["start", "end"], ["curve", "curve"], ["temperature", "temperature"]],
                             figsize=(9, 8.2), height_ratios=[1.7, 0.8, 0.5], layout="constrained")
for key, t, name in [("start", start, "random start"), ("end", tour, "after annealing")]:
    loop = cities[np.append(t, t[0])]
    ax[key].plot(*loop.T, color="C0", lw=1.6)
    ax[key].plot(*cities.T, "o", color="C1", ms=5)
    ax[key].set(title=f"{name}: length {tour_length(t):.2f}, {count_crossings(t)} crossings",
                xticks=[], yticks=[], aspect="equal")
ax["curve"].plot(moves, lengths, color="C0")
ax["curve"].set(ylabel="tour length", title=f"T₀ = {T0:g}, temperature × {ALPHA:g} every 100 moves")
ax["temperature"].plot(moves, temperatures, color="C1")
ax["temperature"].set(xlabel="move", ylabel="temperature", ylim=(0, None if T0 else 1))
ax["curve"].sharex(ax["temperature"])

print(f"moves             {int(moves[-1])}")
print(f"tour length       {lengths[0]:.3f} -> {lengths[-1]:.3f}")
print(f"best so far       {lengths.min():.3f}")
print(f"acceptance rate   {acceptance:.1%}")
print(f"crossings         {count_crossings(start)} -> {count_crossings(tour)}")
plt.show()
