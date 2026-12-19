"""Stochastic block models: generate a network with groups, then find them again.

Fits the groups by maximum likelihood, uses the description length to choose how many
there are, and shows the limit below which nobody can find them (belief propagation).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NETWORK = "two communities"  # any key of PATTERNS, or "karate club"
STRENGTH = 0.8               # 0 = no structure, 1 = pure pattern
DEGREE = 8                   # average number of links per node
K = 2                        # groups shown in the two upper panels (1 to 5)
DEGREE_CORRECTED = False
SEED = 1

NODES, K_MAX, RESTARTS = 90, 5, 16
PATTERNS = {                 # group shares, link rates between groups relative to the average
    "two communities": ([1/2, 1/2], [[2, 0], [0, 2]]),
    "opposites attract": ([1/2, 1/2], [[0, 2], [2, 0]]),
    "core and periphery": ([1/4, 3/4], [[6.4, 1.6], [1.6, 0]]),
    "mixed": ([1/3, 1/3, 1/3], [[3, 0, 0], [0, 0, 3], [0, 3, 0]]),
    "no groups": ([1], [[1]]),
}
KARATE = {                   # real data: member -> friends with a higher number
    1: [2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 18, 20, 22, 32], 2: [3, 4, 8, 14, 18, 20, 22, 31],
    3: [4, 8, 9, 10, 14, 28, 29, 33], 4: [8, 13, 14], 5: [7, 11], 6: [7, 11, 17], 7: [17], 9: [31, 33, 34],
    10: [34], 14: [34], 15: [33, 34], 16: [33, 34], 19: [33, 34], 20: [34], 21: [33, 34], 23: [33, 34],
    24: [26, 28, 30, 33, 34], 25: [26, 28, 32], 26: [32], 27: [30, 34], 28: [34], 29: [32, 34],
    30: [33, 34], 31: [33, 34], 32: [33, 34], 33: [34]}
rng = np.random.default_rng(SEED)


def make_network():
    """The recipe: look up the two groups in the table, flip a coin."""
    if NETWORK == "karate club":
        A = np.zeros((34, 34), int)
        for i, friends in KARATE.items():
            A[i - 1, np.array(friends) - 1] = 1
        club = np.isin(np.arange(34), [*range(9), 10, 11, 12, 13, 16, 17, 19, 21])
        return A + A.T, np.where(club, 0, 1)
    share, rate = PATTERNS[NETWORK]
    group = np.searchsorted(np.cumsum(share), (np.arange(NODES) + 0.5) / NODES)
    table = DEGREE / NODES * (1 + STRENGTH * (np.array(rate) - 1))
    A = np.triu(rng.random((NODES, NODES)) < table[np.ix_(group, group)], 1).astype(int)
    return A + A.T, group


def xlogx(x):
    return x * np.log(np.maximum(x, 1))


def score(e, size):
    """Twice the log-likelihood of a division, up to a constant."""
    kappa = e.sum(1)
    return xlogx(e).sum() - 2 * np.sum(xlogx(kappa) if DEGREE_CORRECTED else kappa * np.log(np.maximum(size, 1)))


def search(A, k):
    """Random groups, then move single nodes to their best group until nothing improves."""
    degree, one = A.sum(1), np.eye(k, dtype=int)
    g = rng.permutation(np.arange(len(A)) % k)
    while True:
        moved = False
        for i in rng.permutation(len(A)):
            e, size = one[g].T @ A @ one[g], np.bincount(g, minlength=k)
            if size[g[i]] == 1:
                continue
            links = one[g].T @ A[i]                       # links of i into every group
            e[g[i]] -= links                              # take node i out ...
            e[:, g[i]] -= links
            size[g[i]] -= 1
            options = np.repeat(e[None], k, 0)            # ... and try it in every group
            r = np.arange(k)
            options[r, r] += links
            options[r, :, r] += links
            gain = [score(options[s], size + one[s]) for s in r]
            best = int(np.argmax(gain))
            if gain[best] > gain[g[i]] + 1e-9:
                g[i], moved = best, True
        if not moved:
            return score(one[g].T @ A @ one[g], np.bincount(g, minlength=k)), g


def bits_saved(total, k, A):
    """Shorter message than with one group: what the groups explain minus what they cost (Peixoto 2013)."""
    n, m = len(A), A.sum() / 2
    h = lambda x: (1 + x) * np.log(1 + x) - x * np.log(x)
    cost = m * (h(k * (k + 1) / (2 * m)) - h(1 / m)) + n * np.log(k)
    return ((total - score(np.array([[2 * m]]), np.array([n]))) / 2 - cost) / np.log(2)


def belief_propagation(c, s, n=4000):
    """Two equal groups, true table known. Returns how much better than guessing the result is."""
    s = min(s, 0.995)
    a = rng.integers(0, n, round(n * c / 2))
    same = rng.random(len(a)) < (1 + s) / 2
    b = 2 * rng.integers(0, n // 2, len(a)) + np.where(same, a % 2, 1 - a % 2)
    src, dst = np.r_[a, b], np.r_[b, a]                   # every link carries one message in each direction
    back = np.r_[np.arange(len(a)) + len(a), np.arange(len(a))]
    opinion = rng.normal(0, 0.5, len(src)) + (s > 0.9) * (1 - 2 * (src % 2))
    for _ in range(80):
        message = 2 * np.arctanh(s * np.tanh(opinion / 2))
        belief = np.bincount(dst, message, n)
        balance = -c * s * np.tanh(belief / 2).mean()     # the groups must stay equally large
        opinion = belief[src] - message[back] + balance
    return abs(2 * np.mean((belief > 0) == (np.arange(n) % 2 == 0)) - 1)


def spring_layout(A, steps=300):
    X = np.random.default_rng(4).normal(0, 0.5, (len(A), 2))
    k = 1.1 / np.sqrt(len(A))
    for t in range(steps):
        d = X[:, None] - X[None]
        r2 = (d**2).sum(-1) + 1e-6
        force = (d * (k**2 / r2 - 0.35 * A * np.sqrt(r2) / k)[..., None]).sum(1) - 0.12 * X
        length = np.linalg.norm(force, axis=1, keepdims=True) + 1e-12
        X += force / length * np.minimum(length, 0.1 * (1 - t / steps) + 0.002)
    return X


# --- compute ------------------------------------------------------------
A, truth = make_network()
fits = [max((search(A, k) for _ in range(RESTARTS if k > 1 else 1)), key=lambda f: f[0]) for k in range(1, K_MAX + 1)]
saved = [bits_saved(total, k, A) for k, (total, _) in enumerate(fits, 1)]
g = fits[K - 1][1]
g = np.argsort(np.argsort([truth[g == r].mean() for r in range(K)]))[g]   # number the groups like the planted ones
strengths = np.linspace(0, 1, 21)
found = [belief_propagation(DEGREE, s) for s in strengths]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9, 8), height_ratios=[1.5, 1], layout="constrained")
X = spring_layout(A)
for i, j in np.argwhere(np.triu(A)):
    ax[0, 0].plot(*X[[i, j]].T, color=f"C{g[i]}" if g[i] == g[j] else "0.6", lw=0.8, alpha=0.4, zorder=1)
ax[0, 0].scatter(*X.T, s=8 + 5 * A.sum(1), c=[f"C{r}" for r in g], edgecolor="white", lw=0.5, zorder=2)
ax[0, 0].set_title(f"{len(A)} nodes, coloured by inferred group")
ax[0, 0].axis("off")

order = np.lexsort((-A.sum(1), g))
one = np.eye(K, dtype=int)[g]
density = (one.T @ A @ one) / np.maximum(np.outer(one.sum(0), one.sum(0)) - np.diag(one.sum(0)), 1)
ax[0, 1].imshow(density[np.ix_(g[order], g[order])], vmin=0, vmax=2 * density.max())
ax[0, 1].plot(*np.argwhere(A[np.ix_(order, order)]).T, "ks", ms=1.6)
for edge in np.cumsum(one.sum(0))[:-1] - 0.5:
    ax[0, 1].axhline(edge, color="k", lw=0.8)
    ax[0, 1].axvline(edge, color="k", lw=0.8)
ax[0, 1].set(title="links, sorted by group (shading = density)", xticks=[], yticks=[])
ax[0, 1].grid(False)

bars = ax[1, 0].bar(range(1, K_MAX + 1), saved, color=["C0" if k == K else "#a9cbf2" for k in range(1, K_MAX + 1)])
ax[1, 0].bar_label(bars, fmt="%.0f", fontsize=8.5)
ax[1, 0].axhline(0, color="k", lw=0.8)
ax[1, 0].margins(y=0.15)
ax[1, 0].set(title="bits saved compared with no groups", xlabel="number of groups K")

limit = 1 / np.sqrt(DEGREE)
ax[1, 1].axvspan(0, limit, color="C3", alpha=0.2, label="cannot be found")
ax[1, 1].plot(strengths, found, "C2.-", label="4,000 nodes, two groups")
ax[1, 1].set(title=f"detectability limit at average degree {DEGREE}", xlabel="pattern strength s",
             ylabel="correct, beyond guessing")
ax[1, 1].legend(loc="lower right")

pairs = lambda x: (np.bincount(x) * (np.bincount(x) - 1.0)).sum() / 2
both, a, b = pairs(g * 10 + truth), pairs(g), pairs(truth)
chance = a * b / (len(A) * (len(A) - 1) / 2)
print(f"network            {NETWORK}: {len(A)} nodes, {A.sum() // 2} links")
print(f"model              {'degree-corrected' if DEGREE_CORRECTED else 'plain'}")
print("bits saved         " + ", ".join(f"K={k}: {v:.0f}" for k, v in enumerate(saved, 1)))
print(f"best K             {np.argmax(saved) + 1}")
print(f"K = {K}              group sizes {np.bincount(g, minlength=K)}, "
      f"agreement with the real groups (ARI) {(both - chance) / max((a + b) / 2 - chance, 1e-9):.2f}")
print(f"detectable above   s = {limit:.2f}")
plt.show()
