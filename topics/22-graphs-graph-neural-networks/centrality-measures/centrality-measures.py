"""Centrality measures: who matters in a network?

Computes degree, closeness, betweenness (Brandes' algorithm), eigenvector and
Katz centrality from scratch and shows how differently they rank the nodes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NETWORK = "florence"     # florence (real marriages), kite (artificial), karate (real)
MEASURE = "betweenness"  # degree, closeness, betweenness, eigenvector, Katz
KATZ_SHARE = 0.5         # discount alpha as a share of its limit 1/lambda

FAMILIES = ("Acciaiuoli Albizzi Barbadori Bischeri Castellani Ginori Guadagni Lamberteschi Medici "
            "Pazzi Peruzzi Ridolfi Salviati Strozzi Tornabuoni").split()
MARRIAGES = "0-8 4-10 4-13 4-2 8-2 8-11 8-14 8-1 8-12 12-9 10-13 10-3 13-11 13-3 11-14 14-6 1-5 1-6 3-6 6-7"
KITE_NAMES = "Andre Beverley Carol Diane Ed Fernando Garth Heather Ike Jane".split()
KITE = "0-1 0-2 0-3 0-5 1-3 1-4 1-6 2-3 2-5 3-4 3-5 3-6 4-6 5-6 5-7 6-7 7-8 8-9"
KARATE = """1-0 2-0 2-1 3-0 3-1 3-2 4-0 5-0 6-0 6-4 6-5 7-0 7-1 7-2 7-3 8-0 8-2 9-2 10-0 10-4 10-5 11-0 12-0
12-3 13-0 13-1 13-2 13-3 16-5 16-6 17-0 17-1 19-0 19-1 21-0 21-1 25-23 25-24 27-2 27-23 27-24 28-2 29-23
29-26 30-1 30-8 31-0 31-24 31-25 31-28 32-2 32-8 32-14 32-15 32-18 32-20 32-22 32-23 32-29 32-30 32-31
33-8 33-9 33-13 33-14 33-15 33-18 33-19 33-20 33-22 33-23 33-26 33-27 33-28 33-29 33-30 33-31 33-32"""
NETWORKS = {"florence": (FAMILIES, MARRIAGES), "kite": (KITE_NAMES, KITE),
            "karate": ([str(i + 1) for i in range(34)], KARATE)}


def shortest_paths(A, s):
    """Breadth-first search: distance, number of shortest paths, and the visiting order."""
    dist, paths, order = np.full(len(A), -1), np.zeros(len(A)), [s]
    dist[s], paths[s] = 0, 1
    for v in order:                       # the list grows while we walk along it
        for w in np.flatnonzero(A[v]):
            if dist[w] < 0:
                dist[w] = dist[v] + 1
                order.append(w)
            if dist[w] == dist[v] + 1:
                paths[w] += paths[v]
    return dist, paths, order


def closeness_and_betweenness(A):
    n = len(A)
    close, between = np.zeros(n), np.zeros(n)
    for s in range(n):
        dist, paths, order = shortest_paths(A, s)
        reached = len(order) - 1
        close[s] = reached / (n - 1) * reached / dist[dist > 0].sum()
        credit = np.zeros(n)              # Brandes: hand the credit back from the far end
        for w in order[:0:-1]:
            for v in np.flatnonzero(A[w]):
                if dist[v] == dist[w] - 1:
                    credit[v] += paths[v] / paths[w] * (1 + credit[w])
            between[w] += credit[w] / 2   # every pair is seen from both ends
    return close, between / ((n - 1) * (n - 2) / 2)


def eigenvector(A, rounds=3000):
    x = np.ones(len(A))
    for _ in range(rounds):
        y = x + A @ x                     # adding x itself avoids flip-flopping
        x, growth = y / y.max(), y.max()
    return x, growth - 1


def spring_layout(A, steps=400, seed=4):
    """Fruchterman-Reingold: all nodes push each other away, links pull."""
    n = len(A)
    k, X = 1.5 / np.sqrt(n), np.random.default_rng(seed).normal(size=(n, 2))
    for t in range(steps):
        d = X[:, None] - X[None]
        r2 = (d**2).sum(-1) + 1e-6
        force = (d * (k**2 / r2 - A * np.sqrt(r2) / k)[..., None]).sum(1) - 0.25 * k * X
        size = np.linalg.norm(force, axis=1, keepdims=True) + 1e-12
        X += force / size * np.minimum(size, 0.12 * (1 - t / steps) + 0.001)
    X -= X.mean(0)
    return X @ np.linalg.svd(X, full_matrices=False)[2].T   # long side horizontal


# --- compute ------------------------------------------------------------
names, text = NETWORKS[NETWORK]
links = np.array([e.split("-") for e in text.split()], dtype=int)
n = len(names)
A = np.zeros((n, n))
A[links[:, 0], links[:, 1]] = A[links[:, 1], links[:, 0]] = 1

closeness, betweenness = closeness_and_betweenness(A)
eig, lam = eigenvector(A)
katz = np.linalg.solve(np.eye(n) - KATZ_SHARE / lam * A, np.ones(n))
scores = {"degree": A.sum(1) / (n - 1), "closeness": closeness, "betweenness": betweenness,
          "eigenvector": eig, "Katz": katz}
ranks = {m: 1 + (s[None] > s[:, None] + 1e-9).sum(1) for m, s in scores.items()}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), height_ratios=[2.2, 1], layout="constrained")
chosen = scores[MEASURE]
rel = (chosen - chosen.min() * (MEASURE == "Katz")) / chosen.max()
X = spring_layout(A)
for i, j in links:
    top.plot(*X[[i, j]].T, color="0.75", lw=1.3, zorder=1)
top.scatter(*X.T, s=60 + 900 * rel, c=rel, cmap="Blues", vmin=-0.4, vmax=1.1, edgecolor="0.3", zorder=2)
for i, name in enumerate(names):
    top.annotate(name, X[i], (0, -9 - 14 * np.sqrt(rel[i])), textcoords="offset points",
                 ha="center", va="top", fontsize=8.5)
top.set(title=f"size and colour = {MEASURE} centrality")
top.axis("off")

order = np.argsort(-chosen, kind="stable")
table = np.array([(s - s.min()) / np.ptp(s) for s in scores.values()])[:, order]
bottom.imshow(table, aspect="auto", vmin=-0.05, vmax=1.1)
for r, m in enumerate(scores):
    for c, i in enumerate(order):
        bottom.text(c, r, ranks[m][i], ha="center", va="center", fontsize=8 if n < 20 else 6.5,
                    color="white" if table[r, c] > 0.55 else "black")
bottom.set_xticks(range(n), [names[i] for i in order], rotation=90)
bottom.set_yticks(range(5), list(scores))
bottom.set_title("ranking by each measure (1 = winner)")
bottom.grid(False)


def rank_agreement(a, b):
    middle = [(s[None] > s[:, None] + 1e-9).sum(1) + (abs(s[None] - s[:, None]) < 1e-9).sum(1) / 2 for s in (a, b)]
    return np.corrcoef(*middle)[0, 1]


for m, s in scores.items():
    best = [names[i] for i in np.argsort(-s, kind="stable") if s[i] > s.max() - 1e-9]
    print(f"{m:<12} winner {', '.join(best):<18} score {s.max():.3f}")
print(f"Katz ranking agrees with degree {rank_agreement(katz, scores['degree']):.2f}, "
      f"with eigenvector {rank_agreement(katz, eig):.2f}")
plt.show()
