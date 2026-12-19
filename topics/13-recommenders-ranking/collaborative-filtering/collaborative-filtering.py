"""Collaborative filtering with user and item nearest neighbours.

Hides most cells of a small ratings table and predicts each hidden cell from
the most similar users (or the most similar items), with no training at all.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# --- knobs (same as on the page) ---------------------------------------
MODE = "user"           # user: people like you;  item: things like this
SIMILARITY = "pearson"  # pearson (subtract each user's mean first), cosine (raw stars)
K = 8                   # number of neighbours that vote
OBSERVED = 0.35         # fraction of the table that is filled in
SHRINK = 5              # distrust similarities based on few common ratings
TARGET = (22, 13)       # (user, item): the cell explained in detail
SEED = 3
USERS, ITEMS, GENRES = 60, 30, 4

rng = np.random.default_rng(SEED)

# --- a toy world: taste for 4 genres, generous and grumpy users ----------
taste = rng.normal(size=(USERS, GENRES))
genre = np.full((ITEMS, GENRES), 0.1) + 0.9 * np.eye(GENRES)[np.arange(ITEMS) * GENRES // ITEMS]
user_bias = rng.normal(0, 0.7, USERS)
item_bias = rng.normal(0, 0.35, ITEMS)
score = 3.2 + user_bias[:, None] + item_bias + 0.9 * taste @ genre.T + rng.normal(0, 0.4, (USERS, ITEMS))
truth = np.clip(np.round(score), 1, 5)
seen = rng.random((USERS, ITEMS)) < OBSERVED
seen[TARGET] = False

rows = lambda table: np.where(seen, table, 0).sum(1) / np.maximum(1, seen.sum(1))
global_mean = truth[seen].mean()
user_mean = np.where(seen.any(1), rows(truth), global_mean)
centred = np.where(seen, truth - user_mean[:, None], 0)


def similarity(A, M):
    """Similarity between all pairs of rows, using only the columns both rows have filled in."""
    M = M.astype(float)
    norm2 = A**2 @ M.T                        # squared length of row a over the columns b also has
    common = M @ M.T
    s = A @ A.T / np.sqrt(np.maximum(norm2 * norm2.T, 1e-12))
    s *= common / np.maximum(common + SHRINK, 1)   # few common ratings: pull towards 0
    np.fill_diagonal(s, -np.inf)              # never your own neighbour
    return s


def predict_all_k(mode):
    """Predictions for every cell and every k = 1, 2, ...: result[k-1, user, item]."""
    raw = np.where(seen, truth, 0)
    values = centred if SIMILARITY == "pearson" else raw
    if mode == "item":
        sim, V, M = similarity(values.T, seen.T), values.T, seen.T
    else:
        sim, V, M = similarity(values, seen), values, seen
    n, m = V.shape
    out = np.zeros((n - 1, n, m))
    for a in range(n):                         # a = the row that needs a prediction
        order = np.argsort(-sim[a])[:n - 1]    # most similar rows first
        w = np.maximum(sim[a, order], 0)[:, None] * M[order]   # only those who rated it can vote
        votes = np.cumsum(M[order] & (w > 0), 0)
        total, weight = np.cumsum(w * V[order], 0), np.cumsum(w, 0)
        for k in range(1, n):                  # stop at the k-th voter in every column
            last = np.minimum((votes < k).sum(0), n - 2)
            t, s = total[last, np.arange(m)], weight[last, np.arange(m)]
            out[k - 1, a] = np.divide(t, s, out=np.full(m, np.nan), where=s > 0)
    if mode == "item":
        out = out.transpose(0, 2, 1)
    if SIMILARITY == "pearson":
        out = out + user_mean[:, None]
    fallback = np.broadcast_to(user_mean[:, None], out.shape[1:])
    return np.clip(np.where(np.isnan(out), fallback, out), 1, 5), sim


rmse = lambda p: np.sqrt(np.mean((p - truth)[~seen]**2))
pred, sims, curves = {}, {}, {}
for mode in ("user", "item"):
    pred[mode], sims[mode] = predict_all_k(mode)
    curves[mode] = [rmse(p) for p in pred[mode]]
mean_rmse = rmse(np.broadcast_to(user_mean[:, None], truth.shape))
k_index = min(K, len(pred[MODE])) - 1
estimate = pred[MODE][k_index]

# the voters behind the target cell
u, i = TARGET
row, has_vote = (sims["user"][u], seen[:, i]) if MODE == "user" else (sims["item"][i], seen[u])
voters = [v for v in np.argsort(-row) if has_vote[v] and row[v] > 0][:K]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["table", "filled"], ["votes", "curve"]], figsize=(9, 9),
                             height_ratios=[1.7, 1], layout="constrained")
for key, table, title in [("table", np.where(seen, truth, np.nan), "known ratings (white = unknown)"),
                          ("filled", estimate, f"{MODE}-kNN predictions, k = {K}")]:
    image = ax[key].imshow(table, vmin=1, vmax=5, aspect="auto")
    ax[key].add_patch(Rectangle((i - 0.5, u - 0.5), 1, 1, fill=False, ec="C7", lw=2.5))
    ax[key].set(title=title, xlabel="item", ylabel="user")
    ax[key].grid(False)
for v in voters:
    box = ((-0.5, v - 0.5), ITEMS, 1) if MODE == "user" else ((v - 0.5, -0.5), 1, USERS)
    ax["table"].add_patch(Rectangle(*box, fill=False, ec="C1", lw=1))
fig.colorbar(image, ax=ax["filled"], label="stars", ticks=range(1, 6))

ax["votes"].bar(range(len(voters)), row[voters], color="C1")
for x, v in enumerate(voters):
    stars = truth[v, i] if MODE == "user" else truth[u, v]
    ax["votes"].text(x, row[v], f"{stars:.0f}★", ha="center", va="bottom", fontfamily="DejaVu Sans")
ax["votes"].set_xticks(range(len(voters)), [f"{MODE[0]}{v}" for v in voters])
ax["votes"].set(title=f"who votes for cell (user {u}, item {i})", ylabel="similarity", ylim=(0, 1.1))

for mode, color in [("user", "C0"), ("item", "C2")]:
    k = np.arange(1, len(curves[mode]) + 1)
    ax["curve"].plot(k, curves[mode], color=color, lw=2, label=f"{mode}-based kNN")
ax["curve"].axhline(mean_rmse, color="0.5", ls="--", label="user's own mean")
ax["curve"].plot(K, curves[MODE][k_index], "o", color="C7", ms=8)
ax["curve"].set(title="error on the hidden cells", xlabel="neighbours k", ylabel="RMSE (stars)", xlim=(0, 40))
ax["curve"].legend()

print(f"known ratings         {seen.sum()} of {seen.size}")
print(f"RMSE user mean only   {mean_rmse:.3f}")
for mode in curves:
    print(f"RMSE {mode}-based kNN   {curves[mode][min(K, len(curves[mode])) - 1]:.3f} at k = {K}"
          f"   (best {min(curves[mode]):.3f} at k = {1 + int(np.argmin(curves[mode]))})")
print(f"cell (u{u}, i{i})        predicted {estimate[u, i]:.2f}, true rating {truth[u, i]:.0f}")
plt.show()
