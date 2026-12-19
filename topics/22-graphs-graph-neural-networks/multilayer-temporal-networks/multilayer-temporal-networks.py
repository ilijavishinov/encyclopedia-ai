"""Multilayer & temporal networks.

1. People who meet on certain days: whom can news reach if it has to respect the order of time?
2. Bus, tram and metro: the fastest route when every change costs extra minutes.
Both use the same trick, one large graph whose nodes are "node in layer" pairs.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra

# --- knobs (same as on the page) ---------------------------------------
ORDER = "as it happened"     # as it happened, backwards, shuffled
START_DAY = 1                # the news starts on this sheet
SEVERAL_A_DAY = False        # can the news pass on several times on the same day?
CHANGE_MINUTES = 3           # minutes lost per change (omega)
CLOSED = None                # None, "bus", "tram" or "metro"
SEED = 6                     # other meetings

PEOPLE, DAYS, MEETINGS = 14, 6, 6
STOPS = ("Airport Harbour Market University Stadium OldTown Centre Station Park Hill Museum Hospital Lake").split()
LINES = {                    # kind: (minutes per link, links)
    "bus": (6, [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 9), (9, 10), (10, 11), (11, 12), (8, 12), (4, 8), (2, 6), (3, 7)]),
    "tram": (3, [(5, 6), (6, 7), (7, 8), (10, 6), (2, 6)]),
    "metro": (2, [(0, 2), (2, 7), (7, 12)]),
}
FROM, TO = "Harbour", "Park"


# --- part 1: time -------------------------------------------------------
def make_days(rng):
    """One adjacency matrix per day; most meetings happen inside one of two groups."""
    days = np.zeros((DAYS, PEOPLE, PEOPLE), int)
    for A in days:
        while A.sum() < 2 * MEETINGS:
            a, b = rng.choice(PEOPLE, 2, replace=False)
            if (a < 7) == (b < 7) or rng.random() < 0.25:
                A[a, b] = A[b, a] = 1
    return days


def reached_per_day(days, several):
    """R[i, j] = 1 if news from i has arrived at j. Every day: wait (identity) or pass it on (meeting)."""
    R, history = np.eye(PEOPLE, dtype=int), []
    for A in days:
        step = np.eye(PEOPLE, dtype=int) + A
        if several:
            step = np.linalg.matrix_power(step, PEOPLE)   # any number of meetings on one day
        R = (R @ step > 0).astype(int)
        history.append(R)
    return history


def share(R):
    """Share of all ordered pairs that are joined."""
    return (R.sum() - PEOPLE) / (PEOPLE * (PEOPLE - 1))


def flattened(days):
    group = connected_components(days.sum(0))[1]
    return (group[:, None] == group).astype(int)


rng = np.random.default_rng(SEED)
days = make_days(rng)
orders = {"as it happened": days, "backwards": days[::-1], "shuffled": days[rng.permutation(DAYS)]}
history = {name: reached_per_day(d[START_DAY - 1:], SEVERAL_A_DAY) for name, d in orders.items()}
real, flat = history[ORDER][-1], flattened(orders[ORDER][START_DAY - 1:])
person = int(np.argmin(real.sum(1) - flat.sum(1)))        # the person for whom the flat picture is most wrong


# --- part 2: kinds of links ---------------------------------------------
def supra_matrix(omega):
    """Minutes between all (stop, kind) pairs: links inside a kind, changes between kinds."""
    n = len(STOPS)
    W = np.full((3 * n, 3 * n), np.inf)
    for layer, (kind, (minutes, links)) in enumerate(LINES.items()):
        for a, b in links if kind != CLOSED else []:
            W[layer * n + a, layer * n + b] = W[layer * n + b, layer * n + a] = minutes
    served = np.isfinite(W).any(1)
    for a in range(3 * n):
        for b in range(a % n, 3 * n, n):
            if a != b and served[a] and served[b]:
                W[a, b] = omega + 1e-6                    # the tiny extra keeps "free" changes visible and breaks ties
    return W


def fastest(omega):
    """Minutes, number of changes and route between all stops, over all kinds at both ends."""
    n, W = len(STOPS), supra_matrix(omega)
    D, before = dijkstra(np.where(np.isfinite(W), W, 0), return_predecessors=True)

    def route(a, b):
        ends = [(D[a + i * n, b + j * n], a + i * n, b + j * n) for i in range(3) for j in range(3)]
        minutes, start, node = min(ends)
        if not np.isfinite(minutes):
            return None, 0, []
        path = [node]
        while path[-1] != start:
            path.append(int(before[start, path[-1]]))
        path = [(STOPS[p % n], list(LINES)[p // n]) for p in path[::-1]]
        return round(minutes), sum(p[1] != q[1] for p, q in zip(path, path[1:])), path
    return route


a, b = STOPS.index(FROM), STOPS.index(TO)
omegas = np.arange(16)
curve = [fastest(w)(a, b)[:2] for w in omegas]
route = fastest(CHANGE_MINUTES)
minutes, changes, path = route(a, b)
everyone = [route(i, j)[:2] for i in range(len(STOPS)) for j in range(len(STOPS)) if i != j]
joined = [r for r in everyone if r[0] is not None]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
sheets = orders[ORDER]
size = PEOPLE * DAYS
supra = np.zeros((size, size))
for k in range(DAYS):
    here, tomorrow = slice(k * PEOPLE, (k + 1) * PEOPLE), slice((k + 1) * PEOPLE, (k + 2) * PEOPLE)
    if k < DAYS - 1:
        supra[here, tomorrow] = 2 * np.eye(PEOPLE) + (0 if SEVERAL_A_DAY else sheets[k])
    if SEVERAL_A_DAY:
        supra[here, here] = sheets[k]
for value, color, label in [(1, "C1", "meeting"), (2, "C0", "wait until tomorrow")]:
    rows, columns = np.nonzero(supra == value)
    ax[0, 0].plot(columns, rows, "s", ms=2.5, color=color, label=label)
ax[0, 0].set(title="supra-adjacency matrix of the days", xlabel="to (person in day)", ylabel="from (person in day)",
             xticks=np.arange(DAYS + 1) * PEOPLE - 0.5, yticks=np.arange(DAYS + 1) * PEOPLE - 0.5,
             xticklabels=[], yticklabels=[], xlim=(-0.5, size - 0.5), ylim=(size - 0.5, -0.5), aspect="equal")
ax[0, 0].legend(loc="lower left")

for name, h in history.items():
    ax[0, 1].plot(range(START_DAY - 1, DAYS + 1), [1] + [R[person].sum() for R in h], "o-", label=name)
ax[0, 1].axhline(flat[person].sum(), color="0.5", ls="--", label="flattened network")
ax[0, 1].set(title=f"news that starts with person {chr(65 + person)}", xlabel="days passed", ylabel="people reached", ylim=0)
ax[0, 1].legend()

late = range(1, DAYS + 1)
ax[1, 0].plot(late, [share(reached_per_day(sheets[d - 1:], SEVERAL_A_DAY)[-1]) for d in late], "o-", label="in time order")
ax[1, 0].plot(late, [share(flattened(sheets[d - 1:])) for d in late], "o--", color="0.5", label="flattened network")
ax[1, 0].set(title="pairs of people joined by a path", xlabel="the news starts on day", ylabel="share of pairs", ylim=(0, 1.05))
ax[1, 0].legend()

if minutes is not None:
    ax[1, 1].plot(omegas, [c[0] for c in curve], "o-", color="C1", label="fastest route")
    for w, (total, number) in zip(omegas, curve):
        ax[1, 1].text(w, total + 1, number, ha="center")
    ax[1, 1].axhline(curve[0][0], color="0.5", ls="--", label="flattened network")
ax[1, 1].set(title=f"{FROM} to {TO} (numbers: changes)", xlabel="minutes lost per change", ylabel="minutes in total",
             ylim=(0, 1.15 * max([c[0] or 1 for c in curve])))
ax[1, 1].legend()

print(f"person {chr(65 + person)}: reaches {real[person].sum()} of {PEOPLE} in time order, "
      f"{flat[person].sum()} in the flattened network")
print("all pairs joined: " + ", ".join(f"{name} {share(h[-1]):.0%}" for name, h in history.items())
      + f", flattened {share(flat):.0%}")
if minutes is None:
    print(f"{FROM} to {TO}: no route")
else:
    print(f"{FROM} to {TO}: {minutes} minutes, changes: {changes}; flattened network promises {curve[0][0]}")
    print("route: " + ", ".join(f"{stop} ({kind})" for stop, kind in path))
print(f"all routes: {len(joined) / len(everyone):.0%} of the pairs joined, on average "
      f"{np.mean([r[0] for r in joined]):.1f} minutes and {np.mean([r[1] for r in joined]):.1f} changes")
plt.show()
