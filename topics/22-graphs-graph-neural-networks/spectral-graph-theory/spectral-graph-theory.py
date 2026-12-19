"""Spectral graph theory: the vibration patterns of a network.

Computes the Laplacian's eigenvalues and eigenvectors, cuts the graph along the Fiedler
vector, lets heat spread over it and takes a signal apart into slow and fast patterns.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GRAPH = "two clusters"  # two clusters, path, ring, grid, tree, star
PATTERN = 2             # eigenvector to draw; also the number of patterns kept in the signal
EXTRA_LINKS = 0         # random links added to the graph
SEED = 4


def make_graph():
    """Positions and links."""
    if GRAPH == "two clusters":
        i = np.arange(12)
        r, a = 0.72 * np.sqrt((i + 0.5) / 12), 2.4 * i
        one = np.c_[r * np.cos(a), r * np.sin(a)]
        X = np.r_[one - [0.85, 0], -one + [0.85, 0]]
        D = np.linalg.norm(X[:, None] - X[None], axis=2)
        same = (np.arange(24)[:, None] < 12) == (np.arange(24) < 12)
        near = same & ((D < 0.4) | (np.random.default_rng(SEED).random((24, 24)) < 0.07))
        bridge = np.unravel_index(np.argmin(np.where(same, 9, D)), D.shape)   # shortest gap between the clusters
        return X, [(i, j) for i, j in np.argwhere(np.triu(near, 1))] + [bridge]
    if GRAPH == "path":
        t = np.linspace(0, 1, 24)
        return np.c_[3.2 * t - 1.6, 0.35 * np.sin(2 * np.pi * t)], [(i, i + 1) for i in range(23)]
    if GRAPH == "ring":
        a = 2 * np.pi * np.arange(24) / 24
        return np.c_[np.cos(a), np.sin(a)], [(i, (i + 1) % 24) for i in range(24)]
    if GRAPH == "grid":
        X = np.array([(0.4 * x, -0.4 * y) for y in range(4) for x in range(8)])
        return X, [(i, i + 1) for i in range(32) if i % 8 < 7] + [(i, i + 8) for i in range(24)]
    if GRAPH == "tree":
        depth = [int(np.log2(i + 1)) for i in range(31)]
        X = np.array([((i + 1.5 - 2**d) / 2**d * 3.2 - 1.6, -0.4 * d) for i, d in enumerate(depth)])
        return X, [((i - 1) // 2, i) for i in range(1, 31)]
    a = 2 * np.pi * np.arange(19) / 19
    return np.r_[[[0, 0]], np.c_[np.cos(a), np.sin(a)]], [(0, i) for i in range(1, 20)]


def laplacian(n, links):
    L = np.zeros((n, n))
    for i, j in links:
        L[i, j] = L[j, i] = -1
    return L - np.diag(L.sum(1))          # degrees on the diagonal: every row sums to zero


# --- compute ------------------------------------------------------------
X, links = make_graph()
n, rng = len(X), np.random.default_rng(SEED)
known = {tuple(sorted(map(int, e))) for e in links}
while len(known) < len(links) + EXTRA_LINKS:
    known.add(tuple(sorted(rng.choice(n, 2, replace=False).tolist())))
links = sorted(known)
L = laplacian(n, links)
lam, U = np.linalg.eigh(L)                # eigenvalues in rising order, eigenvectors in the columns
lam = np.where(lam < 1e-9, 0, lam)
k = min(PATTERN, n) - 1
u = U[:, k] * np.sign(U[np.argmax(abs(U[:, k])), k])

# cut after every position along the Fiedler order
order = np.argsort(U[:, 1])
rank = np.argsort(order)
cuts = np.array([sum((rank[i] < t) != (rank[j] < t) for i, j in links) for t in range(1, n)])
cut_value = cuts / np.minimum(np.arange(1, n), n - np.arange(1, n))
best = int(np.argmin(cut_value))
cheeger = lam[1] / 2, np.sqrt(2 * L.diagonal().max() * lam[1])

# heat that starts at one node: every pattern fades at its own speed
start = np.zeros(n)
start[np.argmin(X[:, 0] + 1e-3 * np.arange(n))] = 1
amount = U.T @ start
times = np.linspace(0, min(400, 5 / max(lam[1], 1e-9)), 120)
uneven = np.sqrt(((amount[1:] * np.exp(-np.outer(times, lam[1:]))) ** 2).sum(1))
slowest = np.sqrt((amount[1:][lam[1:] < lam[1] + 1e-6] ** 2).sum()) * np.exp(-lam[1] * times)

# a signal = trend + noise, and what is missing when only the first patterns are kept
x = X[:, 0] - X[:, 0].mean()
signal = 0.8 * np.tanh(2.5 * x / abs(x).max()) + 0.35 * rng.normal(size=n)
spectrum = U.T @ signal                   # the graph Fourier transform
missing = np.sqrt(np.append(np.cumsum(spectrum[::-1] ** 2)[::-1][1:], 0) / (spectrum @ spectrum))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["graph", "graph"], ["eig", "cut"], ["heat", "signal"]], figsize=(9, 9.5),
                             height_ratios=[1.6, 1, 1], layout="constrained")
for i, j in links:
    flips = u[i] * u[j] < -1e-12
    ax["graph"].plot(*X[[i, j]].T, color="C3" if flips else "0.6", lw=2.5 if flips else 1.2, zorder=1)
ax["graph"].scatter(*X.T, s=130, c=u, cmap="RdBu_r", vmin=-abs(u).max(), vmax=abs(u).max(), edgecolor="0.4", zorder=2)
ax["graph"].set_title(f"pattern {k + 1}, eigenvalue {lam[k]:.3f} (yellow: the sign changes along the link)")
ax["graph"].axis("equal")
ax["graph"].axis("off")

ax["eig"].bar(range(1, n + 1), lam, color=["C0" if i == k else "#a9cbf2" for i in range(n)])
ax["eig"].set(title="all eigenvalues, slow to fast", xlabel="k")
ax["cut"].axhspan(*cheeger, color="C2", alpha=0.15, label="Cheeger band")
ax["cut"].plot(range(1, n), cut_value, ".-")
ax["cut"].plot(best + 1, cut_value[best], "ko", ms=9, fillstyle="none", label=f"best: {cuts[best]} link(s) cut")
ax["cut"].set(title="cuts along the Fiedler vector", xlabel="nodes on the first side", ylabel="links cut / smaller side")
ax["cut"].legend()
ax["heat"].semilogy(times, uneven, label="distance from even temperature")
ax["heat"].semilogy(times, slowest, "C3--", label="slowest pattern alone")
ax["heat"].set(title="heat spreading from one node", xlabel="time")
ax["heat"].legend()
ax["signal"].bar(range(1, n + 1), abs(spectrum), color=["C0" if i <= k else "#a9cbf2" for i in range(n)])
ax["signal"].set(title=f"amount of each pattern in a noisy trend\n(first {k + 1} kept: {missing[k]:.0%} missing)", xlabel="k")

print(f"graph                    {GRAPH}: {n} nodes, {len(links)} links")
print(f"algebraic connectivity   {lam[1]:.4f}")
print(f"zero eigenvalues         {np.sum(lam == 0)} = number of separate pieces")
print(f"best cut found           {cuts[best]} links, sides {best + 1} and {n - best - 1}: {cut_value[best]:.3f}")
print(f"Cheeger band             {cheeger[0]:.3f} to {cheeger[1]:.2f}")
print(f"slowest pattern halves   every {np.log(2) / max(lam[1], 1e-9):.1f} time units")
print(f"sign changes, pattern {k + 1:<2} {sum(u[i] * u[j] < -1e-12 for i, j in links)} of {len(links)} links")
plt.show()
