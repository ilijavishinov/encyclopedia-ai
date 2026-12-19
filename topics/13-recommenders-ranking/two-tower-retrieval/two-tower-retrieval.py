"""Two-tower retrieval.

Trains a user network and an item network with in-batch softmax so that a dot
product of their outputs predicts clicks, then searches the item vectors with
a small inverted-file (IVF) index instead of scoring the whole catalogue.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TASTE = 75          # the user's taste: an angle in degrees, in steps of 5
CELLS_SEARCHED = 3  # how many of the CELLS index cells are searched
BATCH_SIZE = 64
CORRECTION = True   # subtract log Q for items that are often used as negatives
STEPS = 300
SEED = 4
ITEMS, USERS, CELLS, TOP, HIDDEN = 400, 72, 20, 10, 16
GENRES = ["sport", "news", "music", "comedy", "science"]

rng = np.random.default_rng(SEED)

# --- a toy world: genres around a circle, popularity independent of genre ---
genre = np.arange(ITEMS) % 5
angle = genre * 2 * np.pi / 5 + rng.normal(0, 0.3, ITEMS)
log_popularity = rng.normal(size=ITEMS)
taste = np.arange(USERS) * 2 * np.pi / USERS                 # 72 kinds of users
P = np.exp(4 * np.cos(taste[:, None] - angle) + log_popularity)
P /= P.sum(1, keepdims=True)                                 # true click probabilities
Q = P.mean(0)                                                # how often an item appears in a batch
user_features = np.c_[np.cos(taste), np.sin(taste)]
item_features = np.c_[np.cos(angle), np.sin(angle), log_popularity]


class Tower:
    """A network with one hidden layer, trained with Adam."""

    def __init__(self, inputs):
        self.p = [rng.normal(0, inputs**-0.5, (inputs, HIDDEN)), np.zeros(HIDDEN),
                  rng.normal(0, HIDDEN**-0.5, (HIDDEN, 2)), np.zeros(2)]
        self.m, self.v, self.t = [0 * p for p in self.p], [0 * p for p in self.p], 0

    def forward(self, x):
        self.x, self.h = x, np.tanh(x @ self.p[0] + self.p[1])
        return self.h @ self.p[2] + self.p[3]

    def update(self, d_out, lr=0.01):
        d_hidden = d_out @ self.p[2].T * (1 - self.h**2)
        grads = [self.x.T @ d_hidden, d_hidden.sum(0), self.h.T @ d_out, d_out.sum(0)]
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            p -= lr * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def top(scores, k=TOP):
    return np.argsort(-scores, axis=-1)[..., :k]


def hit_rate(chosen):
    """Probability that the next click is among the chosen items, averaged over users."""
    return np.take_along_axis(P, chosen, 1).sum(1).mean()


# --- train --------------------------------------------------------------
user_tower, item_tower = Tower(2), Tower(3)
cumulative, history = P.cumsum(1), []
for step in range(STEPS + 1):
    if step % 10 == 0:
        scores = user_tower.forward(user_features) @ item_tower.forward(item_features).T
        history.append((step, hit_rate(top(scores))))
    u = rng.integers(0, USERS, BATCH_SIZE)
    clicked = np.minimum((cumulative[u] < rng.random((BATCH_SIZE, 1))).sum(1), ITEMS - 1)
    U, V = user_tower.forward(user_features[u]), item_tower.forward(item_features[clicked])
    logits = U @ V.T - (np.log(Q[clicked]) if CORRECTION else 0)
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    error = (prob - np.eye(BATCH_SIZE)) / BATCH_SIZE         # the right answer is the diagonal
    user_tower.update(error @ V)
    item_tower.update(error.T @ U)
U, V = user_tower.forward(user_features), item_tower.forward(item_features)
scores = U @ V.T
exact = top(scores)

# --- IVF index: k-means cells, search only the cells whose centre scores best ---
centres = V[rng.permutation(ITEMS)[:CELLS]].copy()
for _ in range(12):
    cell = ((V[:, None] - centres)**2).sum(-1).argmin(1)
    for c in range(CELLS):
        if (cell == c).any():
            centres[c] = V[cell == c].mean(0)
cell_rank = np.argsort(np.argsort(-U @ centres.T, axis=1), axis=1)   # 0 = the first cell this user searches
item_rank = cell_rank[:, cell]                                       # when each item would be looked at
scored = [(item_rank < n).mean() for n in range(1, CELLS + 1)]
recall = [(np.take_along_axis(item_rank, exact, 1) < n).mean() for n in range(1, CELLS + 1)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["space", "space"], ["train", "index"]], figsize=(8.5, 9), height_ratios=[2, 1],
                             layout="constrained")
me = round(TASTE / 5) % USERS
open_cell = item_rank[me] < CELLS_SEARCHED
size = np.clip(12 * np.exp(0.9 * log_popularity), 3, 150)
for g, name in enumerate(GENRES):
    color = f"C{[0, 1, 2, 3, 6][g]}"
    for searched in (False, True):
        pick = (genre == g) & (open_cell == searched)
        ax["space"].scatter(*V[pick].T, s=size[pick], color=color, alpha=0.95 if searched else 0.2, lw=0)
    ax["space"].scatter([], [], color=color, label=name)
found = open_cell[exact[me]]
for part, color, label in [(found, "k", "exact top 10, found"), (~found, "C7", "missed by the index")]:
    ax["space"].scatter(*V[exact[me]][part].T, s=170, facecolor="none", edgecolor=color, lw=1.5, label=label)
direction = U[me] / np.linalg.norm(U[me])
across = np.array([-direction[1], direction[0]])
edge = V[exact[me][-1]] @ direction * direction              # the 10th best item sits on this line
ax["space"].axline(edge, edge + across, color="k", ls="--", lw=1)
ax["space"].annotate("", 1.5 * direction, (0, 0), arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": "k"})
ax["space"].text(*(0.6 * direction + 0.2 * across), "user", weight="bold", ha="center", va="center")
ax["space"].set(title="item vectors (size = popularity, pale = cell not searched)", aspect="equal",
                adjustable="datalim")
ax["space"].legend(loc="center left", bbox_to_anchor=(1, 0.5))

popular = hit_rate(np.tile(top(Q), (USERS, 1)))
ax["train"].plot(*np.array(history).T, label="two-tower model")
ax["train"].axhline(hit_rate(top(P)), color="0.5", ls="--", label="best possible")
ax["train"].axhline(popular, color="C3", label="10 most popular")
ax["train"].set(title="hit rate@10", xlabel="training step", ylim=(0, None))
ax["train"].legend()
ax["index"].plot(scored, recall, "o-", color="C2", ms=3)
ax["index"].plot(scored[CELLS_SEARCHED - 1], recall[CELLS_SEARCHED - 1], "o", color="C7", ms=9)
ax["index"].set(title="IVF index: work against quality", xlabel="share of items scored",
                ylabel="share of top 10 found", ylim=(0, 1.05))

print(f"hit rate@10, trained model   {history[-1][1]:.1%}")
print(f"  best possible              {hit_rate(top(P)):.1%}")
print(f"  10 most popular items      {popular:.1%}")
print(f"popularity of retrieved items {Q[exact].mean() * ITEMS:.1f}x the mean item")
print(f"index, {CELLS_SEARCHED} of {CELLS} cells        "
      f"scores {scored[CELLS_SEARCHED - 1]:.0%} of the items, finds {recall[CELLS_SEARCHED - 1]:.0%} of the top")
plt.show()
