"""Small-world networks: six degrees & navigability.

Rewires a circle of friends (Watts-Strogatz) to show that a few shortcuts make
the world small, then tests whether people can find short paths (Kleinberg).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
P = 0.1               # rewiring probability of the drawn network
K = 4                 # links per person (even)
SHORTCUT_R = 0.0      # shortcut lengths ~ distance^-r in the drawn network (0 = anywhere)
PEOPLE = 1_000_000    # size of the circle in the message experiment
LETTERS = 14          # letters per exponent (at least)
SEED = 5

P_GRID = np.array([0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1])
R_GRID = np.arange(0, 2.01, 0.25)
rng = np.random.default_rng(SEED)


def shortcut_length(longest, r):
    """Random length between 1 and `longest` with probability ~ length^-r (inverse distribution function)."""
    u, m = rng.random(), longest + 1
    x = m**u if abs(r - 1) < 1e-6 else (1 + u * (m ** (1 - r) - 1)) ** (1 / (1 - r))
    return min(longest, int(x))


def watts_strogatz(n, k, p, r=0.0):
    friends = [set() for _ in range(n)]
    for i in range(n):
        for d in range(1, k // 2 + 1):
            friends[i].add((i + d) % n)
            friends[(i + d) % n].add(i)
    for d in range(1, k // 2 + 1):
        for i in range(n):
            j = (i + d) % n
            if rng.random() >= p or j not in friends[i]:
                continue
            new = i
            while new == i or new in friends[i]:         # avoid loops and double links
                new = (i + rng.choice([-1, 1]) * shortcut_length(n // 2, r)) % n
            friends[i].remove(j), friends[j].remove(i)
            friends[i].add(new), friends[new].add(i)
    return friends


def distances(friends, start):
    dist, queue = {start: 0}, [start]
    for v in queue:
        for w in friends[v]:
            if w not in dist:
                dist[w] = dist[v] + 1
                queue.append(w)
    return dist


def path_length(friends):
    return np.mean([d for i in range(len(friends)) for d in distances(friends, i).values() if d > 0])


def clustering(friends):
    """Share of pairs of my friends who are friends themselves, averaged over all people."""
    known = [sum(len(friends[a] & f) for a in f) for f in friends]     # every pair counts twice
    return np.mean([k / max(1, len(f) * (len(f) - 1)) for k, f in zip(known, friends)])


def on_circle(a, b, n):
    return min(abs(a - b), n - abs(a - b))


def greedy_path(friends, s, t):
    """Always pass on to the friend nearest to the target; stop if nobody is nearer than the holder."""
    n, path = len(friends), [s]
    while path[-1] != t:
        best = min(friends[path[-1]], key=lambda w: on_circle(w, t, n))
        if on_circle(best, t, n) >= on_circle(path[-1], t, n):
            break
        path.append(best)
    return path


def shortest_path(friends, s, t):
    dist, path = distances(friends, t), [s]
    while path[-1] != t:
        path.append(next(w for w in friends[path[-1]] if dist[w] == dist[path[-1]] - 1))
    return path


def hand_overs(n, r):
    """Kleinberg's model: two neighbours and one shortcut each, drawn when the letter arrives."""
    left, steps = int(rng.integers(1, n // 2 + 1)), 0    # distance left to the target
    while left > 0:
        jump = shortcut_length(n // 2, r)
        landed = abs(left - jump) if rng.random() < 0.5 else min(left + jump, abs(n - left - jump))
        left, steps = min(left - 1, landed), steps + 1
    return steps


# --- compute ------------------------------------------------------------
drawn = watts_strogatz(48, K, P, SHORTCUT_R)
sender, target = 0, 24
short, greedy = shortest_path(drawn, sender, target), greedy_path(drawn, sender, target)
worlds = [[watts_strogatz(200, K, p) for _ in range(2)] for p in P_GRID]
L = np.array([np.mean([path_length(w) for w in pair]) for pair in worlds])
C = np.array([np.mean([clustering(w) for w in pair]) for pair in worlds])


def average_time(r, budget=25_000):
    times = []
    while len(times) < LETTERS or (sum(times) < budget and len(times) < 400):
        times.append(hand_overs(PEOPLE, r))
    return np.mean(times)


T = np.array([average_time(r) for r in R_GRID])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["ring", "curves"], ["ring", "time"]], figsize=(10, 5.6),
                             width_ratios=[1.2, 1], layout="constrained")
angle = 2 * np.pi * np.arange(48) / 48
XY = np.c_[np.sin(angle), np.cos(angle)]
for i, f in enumerate(drawn):
    for j in f:
        if i < j:
            far = on_circle(i, j, 48) > K / 2
            ax["ring"].plot(*XY[[i, j]].T, color="C2" if far else "0.6", lw=1.1, alpha=0.7)
ax["ring"].plot(*XY[short].T, color="C0", lw=6, alpha=0.45, label=f"shortest path: {len(short) - 1} steps")
arrived = f"{len(greedy) - 1} steps" if greedy[-1] == target else "gets stuck"
ax["ring"].plot(*XY[greedy].T, color="C1", lw=2.4, label=f"greedy path: {arrived}")
ax["ring"].plot(*XY.T, "o", color="0.4", ms=4)
ax["ring"].plot(*XY[[sender, target]].T, "ko", ms=8)
ax["ring"].text(0, 1.06, "sender", ha="center"), ax["ring"].text(0, -1.12, "target", ha="center")
ax["ring"].set_aspect("equal"), ax["ring"].axis("off")
ax["ring"].legend(loc="lower center", bbox_to_anchor=(0.5, -0.1), ncols=2)
x = np.where(P_GRID > 0, P_GRID, 4e-4)                   # p = 0 does not exist on a log axis
ax["curves"].semilogx(x, C / C[0], "o-", color="C2", ms=4, label="clustering C(p) / C(0)")
ax["curves"].semilogx(x, L / L[0], "o-", color="C0", ms=4, label="path length L(p) / L(0)")
ax["curves"].axvline(max(P, 4e-4), color="k", ls=":")
ax["curves"].set(xlabel="rewiring probability p (leftmost point: p = 0)", ylim=(0, 1.05),
                 title="200 people: short paths come first")
ax["curves"].legend(loc="lower left")
ax["time"].semilogy(R_GRID, T, "o-", color="C6", ms=4)
ax["time"].axvline(1, color="0.5", ls="--")
ax["time"].set(xlabel="shortcut exponent r", ylabel="hand-overs", title=f"finding the target among {PEOPLE:,} people")

at = np.argmin(abs(P_GRID - 0.02))
print(f"drawn network      shortest path {len(short) - 1}, greedy path {arrived}")
print(f"200 people, p = 0  path length {L[0]:.1f}, clustering {C[0]:.2f}")
print(f"200 people, p = 2% path length {L[at] / L[0]:.0%} and clustering {C[at] / C[0]:.0%} of that")
print(f"hand-overs         {T[0]:.0f} at r = 0, {T.min():.0f} at the best r = {R_GRID[T.argmin()]:.2f}, {T[-1]:.0f} at r = 2")
plt.show()
