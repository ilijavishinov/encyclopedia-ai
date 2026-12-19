"""Metrics for recommendation lists.

Ranks 60 candidate films for one user, optionally re-ranks them for variety
with MMR, and computes precision, recall, AP, NDCG and diversity from scratch.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 10              # cut-off: how many items count
MMR_WEIGHT = 1.0    # 1 = relevance only, 0 = variety only
MODEL_NOISE = 1.0   # errors of the model's scores
SEED = 4
GENRES, COLORS = ["action", "romance", "sci-fi", "comedy", "docu"], ["C7", "C4", "C6", "C3", "C2"]
ITEMS, SLOTS, CROWD = 60, 10, 80


def make_user(seed):
    """A user who loves two genres. Grades 0 to 3 are the hidden truth, scores are what the model thinks."""
    rng = np.random.default_rng(seed)
    love = np.full(5, -0.4)
    love[rng.permutation(5)[:2]] = 1.5, 0.8
    genre = rng.integers(0, 5, ITEMS)
    appeal = love[genre] + rng.normal(0, 0.9, ITEMS)
    angle = genre * 2 * np.pi / 5
    content = np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.3, (ITEMS, 2))
    distance2 = ((content[:, None] - content)**2).sum(-1)
    return {"genre": genre, "grade": np.digitize(appeal, [0.9, 1.6, 2.4]),
            "score": appeal + MODEL_NOISE * rng.normal(size=ITEMS), "similarity": np.exp(-1.5 * distance2)}


def mmr(user, weight):
    """Fill the list slot by slot: good score, but not too similar to what is already in it."""
    score = user["score"]
    relevance = (score - score.min()) / np.ptp(score)
    chosen, nearest = [], np.zeros(ITEMS)
    for _ in range(SLOTS):
        value = weight * relevance - (1 - weight) * nearest + 1e-6 * relevance
        value[chosen] = -np.inf
        chosen.append(int(value.argmax()))
        nearest = np.maximum(nearest, user["similarity"][chosen[-1]])
    return np.array(chosen)


def gain(grade):
    return 2.0**grade - 1


def discount(k):
    return np.log2(np.arange(1, k + 1) + 1)


def metrics(ranking, user, k):
    grade = user["grade"][ranking[:k]]
    hit = grade > 0
    relevant = max(1, (user["grade"] > 0).sum())
    precision_at = np.cumsum(hit) / np.arange(1, k + 1)
    ideal = np.sort(user["grade"])[::-1][:k]
    pairs = np.triu_indices(k, 1)
    s = user["similarity"][np.ix_(ranking[:k], ranking[:k])]
    return {"precision": hit.mean(), "recall": hit.sum() / relevant,
            "AP": (precision_at * hit).sum() / min(k, relevant),
            "reciprocal rank": 1 / (1 + hit.argmax()) if hit.any() else 0.0,
            "NDCG": (gain(grade) / discount(k)).sum() / max(1e-12, (gain(ideal) / discount(k)).sum()),
            "diversity": (1 - s[pairs]).mean() if k > 1 else 0.0}


# --- compute ------------------------------------------------------------
user = make_user(SEED)
ranking = mmr(user, MMR_WEIGHT)
at_k = [metrics(ranking, user, k) for k in range(1, SLOTS + 1)]
now = at_k[K - 1]

moved = np.append(ranking[1:], ranking[0])        # the first item dropped to the last slot
weights = np.linspace(0, 1, 11)
crowd = [make_user(1000 + i) for i in range(CROWD)]
table = [[metrics(mmr(u, w), u, K) for u in crowd] for w in weights]
ndcg, diversity = [np.array([np.mean([m[name] for m in row]) for row in table])
                   for name in ("NDCG", "diversity")]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["list", "list"], ["curves", "trade"]], figsize=(9.5, 7), layout="constrained")
grade = user["grade"][ranking]
x = np.arange(1, SLOTS + 1)
ax["list"].bar(x, gain(grade) / discount(SLOTS), 0.7, alpha=0.85,
               color=[COLORS[g] for g in user["genre"][ranking]])
for i, item in enumerate(ranking):
    ax["list"].text(i + 1, gain(grade[i]) / discount(SLOTS)[i] + 0.1, f"grade {grade[i]}", ha="center")
ax["list"].set_xticks(x, [f"#{i + 1}\n{GENRES[user['genre'][item]]}" for i, item in enumerate(ranking)])
ax["list"].axvline(K + 0.5, color="k", ls="--", lw=1)
ax["list"].set(title="the recommended list: what each slot adds to DCG (gain / discount)", ylim=(0, 8))
for name, color in zip(["precision", "recall", "AP", "NDCG"], ["C1", "C2", "C3", "C0"]):
    ax["curves"].plot(x, [m[name] for m in at_k], "o-", ms=3, color=color, label=f"{name}@k")
ax["curves"].axvline(K, color="0.6", ls=":")
ax["curves"].set(title="metrics against the list length", xlabel="k", ylim=(0, 1.04))
ax["curves"].legend()
ax["trade"].plot(diversity, ndcg, "o-", color="C6", ms=4)
current = [np.interp(MMR_WEIGHT, weights, values) for values in (diversity, ndcg)]
ax["trade"].plot(*current, "o", color="C7", ms=10)
for i, side in [(0, "right"), (10, "left")]:
    ax["trade"].annotate(f"λ = {weights[i]:.0f}", (diversity[i], ndcg[i]), xytext=(-8 if i == 0 else 8, 3),
                         textcoords="offset points", ha=side)
ax["trade"].set(title=f"relevance against variety, mean of {CROWD} users", xlabel="diversity (ILD)",
                ylabel=f"NDCG@{K}")

print("grades of the list     ", " ".join(map(str, grade)))
for name, value in now.items():
    print(f"{name + ('' if name == 'diversity' else f'@{K}'):<24}{value:.3f}")
after = metrics(moved, user, SLOTS)
print(f"first item moved to the end: precision@10 {at_k[-1]['precision']:.2f} -> {after['precision']:.2f}, "
      f"NDCG@10 {at_k[-1]['NDCG']:.2f} -> {after['NDCG']:.2f}")
print(f"crowd, λ = 1.0: NDCG {ndcg[10]:.2f}, diversity {diversity[10]:.2f}")
print(f"crowd, λ = 0.8: NDCG {ndcg[8]:.2f}, diversity {diversity[8]:.2f}")
plt.show()
