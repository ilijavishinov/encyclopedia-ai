"""HITS & personalized PageRank.

Ranks the pages of a tiny invented web about two meanings of "jaguar": by hub
and authority scores, and from the point of view of one starting page.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SEEDS = ["big-cat wiki"]  # where the personalized surfer restarts
RESTART = 0.15            # probability of going back to a seed
ROUNDS = 40               # HITS rounds
FAKE_PAGES = 0            # spam: pages that list well-known car pages plus the spam shop
SURFER_STEPS = 5000
SEED = 7

WEB = {  # page: pages it links to
    "car links": ["car maker", "car museum", "racing team", "car tests"],
    "fan club": ["car maker", "car museum", "racing team"],
    "dealer list": ["car maker", "car tests", "car museum"],
    "motor blog": ["car maker", "racing team", "car tests", "fan club"],
    "car maker": ["racing team"],
    "car museum": ["car maker"],
    "racing team": ["car maker", "fan club"],
    "car tests": ["car maker", "motor blog"],
    "word page": ["car maker", "big-cat wiki"],
    "news site": ["word page", "car tests", "jaguar fund"],
    "spam shop": [],
    "big-cat wiki": ["jaguar fund", "rainforest park", "word page"],
    "jaguar fund": ["big-cat wiki"],
    "rainforest park": ["jaguar fund", "zoo links"],
    "zoo links": ["big-cat wiki", "rainforest park"],
    "wildlife list": ["big-cat wiki", "jaguar fund", "rainforest park"],
    "cat blog": ["big-cat wiki", "jaguar fund", "zoo links"],
}
REAL = len(WEB)
for i in range(FAKE_PAGES):
    WEB[f"fake {i + 1}"] = ["car maker", "racing team", "car tests", "spam shop"]
pages = list(WEB)
n = len(pages)
A = np.array([[float(target in WEB[page]) for target in pages] for page in pages])


def unit(v):
    return v / np.linalg.norm(v)


def hits(A, rounds):
    """Authorities collect from hubs, hubs collect from authorities."""
    hub = authority = unit(np.ones(len(A)))
    for _ in range(rounds):
        authority = unit(A.T @ hub)
        hub = unit(A @ authority)
    return hub, authority


def pagerank(A, restart_at, alpha, tol=1e-12):
    """Follow a random link, or restart with probability alpha (always at a dead end)."""
    out = A.sum(1)
    P = A / np.maximum(out, 1)[:, None]
    p = restart_at.copy()
    while True:
        follow = (1 - alpha) * p
        new = P.T @ follow + (alpha + follow[out == 0].sum()) * restart_at
        if abs(new - p).sum() < tol:
            return new
        p = new


def surf(A, seeds, alpha, steps, rng):
    """The same thing as a simulation: one surfer, counting visits."""
    visits, at = np.zeros(len(A)), seeds[0]
    for _ in range(steps):
        visits[at] += 1
        targets = np.flatnonzero(A[at])
        at = rng.choice(seeds) if len(targets) == 0 or rng.random() < alpha else rng.choice(targets)
    return visits / steps


# --- compute ------------------------------------------------------------
hub, authority = hits(A, ROUNDS)
U, S, Vt = np.linalg.svd(A)                           # HITS = singular vectors of A
sign = np.sign(Vt[1][np.argmax(abs(Vt[1]))])
hub2, authority2 = sign * U[:, 1], sign * Vt[1]       # second pair: the other group of pages

seeds = [pages.index(s) for s in SEEDS]
at_seeds = np.isin(np.arange(n), seeds) / len(seeds)
personal = pagerank(A, at_seeds, RESTART)
ordinary = pagerank(A, np.full(n, 1 / n), RESTART)
visits = surf(A, seeds, RESTART, SURFER_STEPS, np.random.default_rng(SEED))

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(10.5, 6), sharey=True, layout="constrained")
y = np.arange(REAL)
for ax, h, a, title in [(axes[0], hub, authority, "HITS, first pair"),
                        (axes[1], hub2, authority2, "HITS, second pair")]:
    ax.barh(y - 0.2, h[:REAL] / abs(h).max(), 0.38, color="C1", label="hub score")
    ax.barh(y + 0.2, a[:REAL] / abs(a).max(), 0.38, color="C0", label="authority score")
    ax.set(title=title, xlabel="score (largest = 1)")
    ax.axvline(0, color="0.5", lw=0.8)
axes[0].legend(loc="lower right")
axes[2].barh(y - 0.2, personal[:REAL], 0.38, color="C6", label="personalized")
axes[2].barh(y + 0.2, ordinary[:REAL], 0.38, color="C5", label="ordinary")
axes[2].plot(visits[:REAL], y - 0.2, "k.", ms=6, label=f"surfer, {SURFER_STEPS} steps")
axes[2].set(title=f"PageRank, restart at {', '.join(SEEDS)}", xlabel="share of the surfer's time")
axes[2].legend(loc="upper right")
axes[0].set_yticks(y, pages[:REAL])
axes[0].invert_yaxis()

car, spam, cat = slice(0, 8), pages.index("spam shop"), pages.index("big-cat wiki")
print(f"top authority / hub        {pages[authority.argmax()]} / {pages[hub.argmax()]}")
print(f"big-cat wiki's authority   {authority[cat] / authority.max():.2f} (top = 1)")
print(f"spam shop's authority      {authority[spam] / authority.max():.2f} (top = 1)")
print(f"top authority, 2nd pair    {pages[authority2.argmax()]}")
print(f"personalized: seeds        {personal[seeds].sum():.1%}, car pages {personal[car].sum():.1%}")
print(f"spam shop: personalized    {personal[spam]:.1%}, ordinary PageRank {ordinary[spam]:.1%}")
print(f"surfer vs exact            largest gap {abs(visits - personal).max():.3f}")
plt.show()
