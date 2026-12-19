"""LightGCN: recommendations by averaging over the user-item graph.

Simulates a shop, trains the same embedding model with 0, 1, 2, ... averaging steps
and measures how many hidden choices appear among each user's top 10.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STEPS = [0, 1, 2, 3, 4, 6, 8]   # averaging steps K to compare; 0 is matrix factorization
SHOWN = 3                       # K of the learning curve in the left plot
CHOICES = 8                     # known choices per user, on average (2 to 20)
EPOCHS = 200
SEED = 2
USERS, ITEMS, GENRES, SIZE, TOP = 120, 160, 8, 16, 10

rng = np.random.default_rng(SEED)


def make_shop():
    """Every user loves one or two genres; some items are popular with everybody."""
    genre = np.arange(ITEMS) % GENRES
    popular = np.exp(rng.normal(0, 0.7, ITEMS))
    known, hidden = np.zeros((2, USERS, ITEMS))
    for u in range(USERS):
        taste = popular * (rng.gamma(0.12, 1, GENRES)[genre] + 1e-9)
        p = 0.9 * taste / taste.sum() + 0.1 * popular / popular.sum()
        chosen = rng.choice(ITEMS, max(2, rng.poisson(CHOICES)) + 3, replace=False, p=p)
        hide = 3 if len(chosen) > 5 else 1
        hidden[u, chosen[:hide]] = 1
        known[u, chosen[hide:]] = 1
    return known, hidden, genre


def averaging_matrix(steps):
    """Mean of 0, 1, ..., K steps over the graph. Popular items and busy users count less."""
    A = np.block([[np.zeros((USERS, USERS)), known], [known.T, np.zeros((ITEMS, ITEMS))]])
    degree = np.maximum(A.sum(1), 1)
    A /= np.sqrt(np.outer(degree, degree))
    step = total = np.eye(USERS + ITEMS)
    for _ in range(steps):
        step = step @ A
        total = total + step
    return total / (steps + 1)


def recommend(scores):
    return np.argsort(-np.where(known > 0, -np.inf, scores), axis=1, kind="stable")[:, :TOP]


def recall(scores):
    """Share of the hidden choices that appear in the top 10, averaged over users."""
    found = np.take_along_axis(hidden, recommend(scores), axis=1).sum(1)
    return np.mean(found / hidden.sum(1))


def train(steps):
    """BPR: a chosen item must score higher than a random item. Only the start vectors E are trained."""
    draw = np.random.default_rng(SEED)
    P = averaging_matrix(steps)
    E = draw.normal(0, 0.1, (USERS + ITEMS, SIZE))
    m, s = np.zeros_like(E), np.zeros_like(E)
    user, good = np.nonzero(known)
    curve = []
    for t in range(1, EPOCHS + 1):
        bad = draw.integers(0, ITEMS, len(user))
        while (wrong := known[user, bad] > 0).any():
            bad[wrong] = draw.integers(0, ITEMS, wrong.sum())
        Z = P @ E
        ahead = Z[USERS + good] - Z[USERS + bad]
        push = -USERS / len(user) / (1 + np.exp((Z[user] * ahead).sum(1)))[:, None]
        G = np.zeros_like(Z)
        np.add.at(G, user, push * ahead)
        np.add.at(G, USERS + good, push * Z[user])
        np.add.at(G, USERS + bad, -push * Z[user])
        G = P @ G + 0.01 * E                 # P is symmetric: the gradient flows back the same way
        m += 0.1 * (G - m)
        s += 0.001 * (G**2 - s)
        E -= 0.02 * m / (1 - 0.9**t) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
        if t % 10 == 0:
            Z = P @ E
            curve.append(recall(Z[:USERS] @ Z[USERS:].T))
    return curve, Z[:USERS] @ Z[USERS:].T


# --- compute ------------------------------------------------------------
known, hidden, genre = make_shop()
runs = {K: train(K) for K in dict.fromkeys([0, SHOWN, *STEPS])}
bestsellers = recall(np.tile(known.sum(0), (USERS, 1)))
has_genre = np.stack([known[:, genre == g].any(1) for g in range(GENRES)], axis=1)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
epochs = np.arange(10, EPOCHS + 1, 10)
left.plot(epochs, runs[SHOWN][0], color="C0", label=f"LightGCN, K = {SHOWN}")
left.plot(epochs, runs[0][0], color="C1", label="K = 0: matrix factorization")
left.axhline(bestsellers, color="0.4", ls="--", label="bestsellers for everybody")
left.set(title="training", xlabel="epochs", ylabel="recall@10", ylim=(0, None))
left.legend(loc="lower right")
final = [runs[K][0][-1] for K in STEPS]
bars = right.bar([str(K) for K in STEPS], final, color=["C1" if K == 0 else "C0" for K in STEPS])
right.bar_label(bars, [f"{v:.0%}" for v in final])
right.axhline(bestsellers, color="0.4", ls="--")
right.set(title=f"after {EPOCHS} epochs", xlabel="averaging steps K", ylabel="recall@10")

print(f"{USERS} users, {ITEMS} items, {known.sum():.0f} known choices")
print(f"bestsellers for everybody: recall@10 = {bestsellers:.1%}\n")
print(f"{'K':>3}{'recall@10':>12}{'suggestions from a known genre':>33}")
for K in STEPS:
    items = recommend(runs[K][1])
    share = np.take_along_axis(has_genre, genre[items], axis=1).mean()
    print(f"{K:>3}{runs[K][0][-1]:>12.1%}{share:>33.0%}")
plt.show()
