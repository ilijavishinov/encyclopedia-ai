"""PageRank.

Ranks eight linked pages by power iteration, checks the result with a random surfer who
clicks links and sometimes jumps to a random page, and shows how fast the iteration converges.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DAMPING = 0.85          # probability of following a link; otherwise jump to a random page
LINKS = "AB BC CA DA EA ED FE GF GA HG BH CD FC"   # "AB" = page A links to page B; edit freely
ITERATIONS = 200
SURFER_STEPS = 3000
SEED = 1

PAGES = "ABCDEFGH"
n = len(PAGES)


def link_matrix():
    """M[i, j] = share of page j's rank that goes to page i. A page without links passes rank to everyone."""
    M = np.zeros((n, n))
    for j, page in enumerate(PAGES):
        targets = [PAGES.index(link[1]) for link in set(LINKS.split()) if link[0] == page]
        M[targets or slice(None), j] = 1 / (len(targets) or n)
    return M


def power_iteration(M, steps):
    """PR(i) = (1 - d) / n + d * (rank flowing in), repeated from equal ranks."""
    r = np.full(n, 1 / n)
    history = [r]
    for _ in range(steps):
        r = (1 - DAMPING) / n + DAMPING * M @ r
        history.append(r)
    return np.array(history)


def surf(M, steps, rng):
    """Share of time a random surfer spends on each page."""
    page, visits = 0, np.zeros(n)
    for _ in range(steps):
        page = rng.choice(n, p=M[:, page]) if rng.random() < DAMPING else rng.integers(n)
        visits[page] += 1
    return visits / steps


# --- compute ------------------------------------------------------------
M = link_matrix()
history = power_iteration(M, ITERATIONS)
rank = history[-1]
# the fixed point solves a linear system: r = (1 - d) / n + d M r
fixed_point = np.linalg.solve(np.eye(n) - DAMPING * M, np.full(n, (1 - DAMPING) / n))
distance = np.abs(history - fixed_point).sum(1)
visits = surf(M, SURFER_STEPS, np.random.default_rng(SEED))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["graph", "ranks"], ["graph", "speed"]], figsize=(9.5, 5.2),
                             width_ratios=[1.2, 1], layout="constrained")
angle = 2 * np.pi * np.arange(n) / n + 0.3
places = 0.8 * np.c_[np.cos(angle), np.sin(angle)]
radius = 0.05 + 0.16 * np.sqrt(rank / rank.max())
for link in set(LINKS.split()):
    j, i = PAGES.index(link[0]), PAGES.index(link[1])
    way = (places[i] - places[j]) / np.linalg.norm(places[i] - places[j])
    two_way = link[::-1] in LINKS.split()
    side = 0.04 * two_way * np.array([-way[1], way[0]])
    ax["graph"].annotate("", places[i] - radius[i] * way + side, places[j] + radius[j] * way + side,
                         arrowprops=dict(arrowstyle="-|>", color="0.5", lw=1.3, shrinkA=0, shrinkB=0))
for i, page in enumerate(PAGES):
    ax["graph"].add_patch(plt.Circle(places[i], radius[i], color="C0"))
    ax["graph"].text(*places[i], page, ha="center", va="center", color="white", weight="bold")
ax["graph"].set(title="area of a page grows with its PageRank", aspect="equal",
                xlim=(-1.1, 1.1), ylim=(-1.1, 1.1))
ax["graph"].axis("off")

ax["ranks"].bar(list(PAGES), rank, 0.65, label="PageRank")
ax["ranks"].plot(list(PAGES), visits, "D", color="C3", label=f"random surfer, {SURFER_STEPS} steps")
ax["ranks"].set(title="rank = share of the surfer's time", ylim=(0, 1.3 * max(*rank, *visits)))
ax["ranks"].legend(loc="upper right")

k = np.arange(min(ITERATIONS, 60) + 1)
ax["speed"].semilogy(k, np.maximum(distance[k], 1e-16), lw=2, label="distance to the fixed point")
if DAMPING > 0:
    ax["speed"].semilogy(k, distance[0] * DAMPING**k, "k--", lw=1, label="guaranteed rate dᵏ")
ax["speed"].set(title="power iteration", xlabel="iteration k", ylim=(1e-12, 1e4))
ax["speed"].legend(loc="upper right")

order = np.argsort(-rank)
print(f"damping d = {DAMPING}, {ITERATIONS} iterations, {SURFER_STEPS} surfer steps")
print("page   PageRank   surfer")
for i in order:
    print(f"{PAGES[i]}      {rank[i]:.4f}     {visits[i]:.4f}")
early = min(10, ITERATIONS)
print(f"L1 distance to the fixed point: {distance[early]:.5f} after {early} iterations, "
      f"{distance[-1]:.5f} at the end")
plt.show()
