"""Dynamic time warping.

Aligns two series by stretching time locally, with the classic dynamic programming
table, and compares the result with the ordinary point-by-point distance.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUERY = "A"         # the query is a warped copy of shape A (two bumps), B (bump, dip) or C (plateau)
REFERENCE = "A"     # shape to align it with
DISTORTION = 0.7    # -1 to 1: how unevenly time runs in the query
NOISE = 0.06
BAND = 25           # largest allowed time shift in steps (Sakoe-Chiba band)
SEED = 3

N = 80


def bump(u, centre, width):
    return np.exp(-((u - centre) / width) ** 2)


def step(u, centre):
    return 1 / (1 + np.exp(-40 * (u - centre)))


SHAPES = {
    "A": lambda u: bump(u, 0.3, 0.07) + 0.6 * bump(u, 0.65, 0.07),
    "B": lambda u: bump(u, 0.35, 0.08) - 0.8 * bump(u, 0.65, 0.08),
    "C": lambda u: step(u, 0.32) - step(u, 0.72),
}


def standardise(a):
    return (a - a.mean()) / a.std()


def dtw(a, b, band):
    """Table of cheapest cumulative costs, and the cheapest path from corner to corner."""
    table = np.full((len(a) + 1, len(b) + 1), np.inf)       # row 0 and column 0 are a border
    table[0, 0] = 0
    for i in range(1, len(a) + 1):
        for j in range(max(1, i - band), min(len(b), i + band) + 1):
            cheapest_way_here = min(table[i - 1, j - 1], table[i - 1, j], table[i, j - 1])
            table[i, j] = (a[i - 1] - b[j - 1]) ** 2 + cheapest_way_here
    i, j = len(a), len(b)
    path = [(i - 1, j - 1)]
    while (i, j) != (1, 1):                                 # walk back along the cheapest predecessors
        i, j = min([(i - 1, j - 1), (i - 1, j), (i, j - 1)], key=lambda cell: table[cell])
        path.append((i - 1, j - 1))
    return table[1:, 1:], np.array(path[::-1])


def lower_bound(a, b, band):
    """LB_Keogh: only count the parts of a that leave the envelope around b."""
    total = 0
    for i, value in enumerate(a):
        window = b[max(0, i - band):i + band + 1]
        total += max(0, value - window.max(), window.min() - value) ** 2
    return np.sqrt(total)


# --- compute ------------------------------------------------------------
u = np.linspace(0, 1, N)
warped = u + DISTORTION * 0.16 * np.sin(np.pi * u) * (1 + 0.5 * np.sin(2 * np.pi * u))
query = standardise(SHAPES[QUERY](warped) + NOISE * np.random.default_rng(SEED).normal(size=N))
references = {name: standardise(shape(u)) for name, shape in SHAPES.items()}
reference = references[REFERENCE]
table, path = dtw(query, reference, BAND)

euclid = {name: np.linalg.norm(query - r) for name, r in references.items()}
warp = {name: np.sqrt(dtw(query, r, BAND)[0][-1, -1]) for name, r in references.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["pair", "pair"], ["table", "bars"]], figsize=(9, 7.5), height_ratios=[1, 1.3],
                             layout="constrained")
shift = 5.2
for i, j in path[::2]:
    ax["pair"].plot([i, j], [query[i] + shift, reference[j]], color="0.6", lw=0.7)
ax["pair"].plot(query + shift, lw=2.4, label=f"query (warped {QUERY}, shifted up)")
ax["pair"].plot(reference, lw=2.4, label=f"reference {REFERENCE}")
ax["pair"].set(title="which moments are matched", xlabel="time step", yticks=[], ylim=(None, query.max() + shift + 2))
ax["pair"].legend(loc="upper right", ncols=2)
ax["table"].imshow(np.log1p(table), origin="lower")
ax["table"].plot(path[:, 1], path[:, 0], "C1", lw=2.5)
ax["table"].plot([0, N - 1], [0, N - 1], "--", color="0.5", lw=1)
ax["table"].set(title="cumulative cost and cheapest path", xlabel="reference time", ylabel="query time")
ax["table"].grid(False)
x = np.arange(3)
ax["bars"].bar(x - 0.2, euclid.values(), 0.38, color="C6", label="Euclidean")
ax["bars"].bar(x + 0.2, warp.values(), 0.38, color="C2", label="DTW")
ax["bars"].set_xticks(x, ["A: two bumps", "B: bump, dip", "C: plateau"])
ax["bars"].set(title="distance from the query to each shape", ylim=(0, 1.2 * max(euclid.values())))
ax["bars"].legend(ncols=2)

print(f"Euclidean distance      {euclid[REFERENCE]:.2f}")
print(f"DTW distance            {warp[REFERENCE]:.2f}   (lower bound {lower_bound(query, reference, BAND):.2f})")
print(f"largest time shift      {abs(path[:, 0] - path[:, 1]).max()} steps")
print(f"cells computed          {np.isfinite(table).sum()} of {N * N}")
print(f"nearest shape           Euclidean: {min(euclid, key=euclid.get)}, DTW: {min(warp, key=warp.get)}, truth: {QUERY}")
plt.show()
