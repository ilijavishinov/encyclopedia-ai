"""Factorization machines.

Predicts ratings from one-hot user, item and time-of-day features. Compares a
linear model, a model with one weight per pair of features (Poly2) and an FM,
whose pair weights are dot products, on pairs that never occurred in training.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PAIRS_SEEN = 0.4   # fraction of user-item pairs that occur in the training data
EXAMPLES = 800
K = 2              # length of the FM vectors
PENALTY = 0.001    # L2 penalty on the vectors
EPOCHS = 60
SEED = 2
USERS, ITEMS, TIMES, BATCH = 20, 20, 3, 40

rng = np.random.default_rng(SEED)
n = USERS + ITEMS + TIMES                  # number of one-hot features
PAIRS = [(0, 1), (0, 2), (1, 2)]           # the pairs of active features: user-item, user-time, item-time

# --- a toy world: main effects + two hidden taste dimensions -------------
user, item, time = [rng.normal(0, s, m) for s, m in [(0.5, USERS), (0.5, ITEMS), (0.3, TIMES)]]
P, Q, Z = rng.normal(size=(USERS, 2)), rng.normal(size=(ITEMS, 2)), rng.normal(0, 0.6, (TIMES, 2))
truth = (1 + user[:, None, None] + item[:, None] + time
         + (P @ Q.T)[:, :, None] + (Q @ Z.T)[None])        # every (user, item, time) score

seen = rng.random((USERS, ITEMS)) < PAIRS_SEEN
pairs = np.argwhere(seen)[rng.integers(0, seen.sum(), EXAMPLES)]
t = rng.integers(0, TIMES, EXAMPLES)
offset = np.array([0, USERS, USERS + ITEMS])
X = np.c_[pairs, t] + offset               # indices of the three features that are 1
y = truth[pairs[:, 0], pairs[:, 1], t] + rng.normal(0, 0.4, EXAMPLES)
everything = np.stack(np.meshgrid(*map(np.arange, truth.shape), indexing="ij"), -1).reshape(-1, 3) + offset


def predict(p, X, kind):
    out = p["w0"] + p["w"][X].sum(1)
    if kind == "Poly2":
        out = out + sum(p["pair"][X[:, a], X[:, b]] for a, b in PAIRS)
    if kind == "FM":                       # all pairs at once: (square of sum - sum of squares) / 2
        v = p["v"][X]
        out = out + 0.5 * (v.sum(1)**2 - (v**2).sum(1)).sum(1)
    return out


def gradients(p, X, y, kind):
    """Gradient of the mean squared error / 2, plus the L2 penalty."""
    error = (predict(p, X, kind) - y) / len(y)
    g = {name: np.zeros_like(value) for name, value in p.items()}
    g["w0"] += error.sum()
    np.add.at(g["w"], X, error[:, None])
    g["w"] += 0.1 * PENALTY * p["w"]
    if kind == "Poly2":
        for a, b in PAIRS:
            np.add.at(g["pair"], (X[:, a], X[:, b]), error)
        g["pair"] += PENALTY * p["pair"]
    if kind == "FM":                       # a vector is pulled by the sum of its partners' vectors
        v = p["v"][X]
        np.add.at(g["v"], X, (v.sum(1, keepdims=True) - v) * error[:, None, None])
        g["v"] += PENALTY * p["v"]
    return g


def train(kind):
    r = np.random.default_rng(0)
    p = {"w0": np.zeros(1), "w": np.zeros(n)}
    if kind == "Poly2":
        p["pair"] = np.zeros((n, n))
    if kind == "FM":
        p["v"] = r.normal(0, 0.1, (n, K))
    m, s = [{name: np.zeros_like(value) for name, value in p.items()} for _ in range(2)]
    step, history = 0, []
    for epoch in range(EPOCHS + 1):
        wrong = (predict(p, everything, kind).reshape(truth.shape) - truth)**2
        history.append([np.sqrt(wrong[seen].mean()), np.sqrt(wrong[~seen].mean())])
        if epoch == EPOCHS:
            break
        for rows in np.split(r.permutation(EXAMPLES), range(BATCH, EXAMPLES, BATCH)):
            step += 1
            for name, g in gradients(p, X[rows], y[rows], kind).items():      # Adam
                m[name] += 0.1 * (g - m[name])
                s[name] += 0.001 * (g**2 - s[name])
                p[name] -= 0.03 * (m[name] / (1 - 0.9**step)) / (np.sqrt(s[name] / (1 - 0.999**step)) + 1e-8)
    return p, np.array(history)


# --- compute ------------------------------------------------------------
models = {kind: train(kind) for kind in ("linear", "Poly2", "FM")}
table = {"truth": truth.mean(2)}
for kind in ("Poly2", "FM"):
    table[kind] = predict(models[kind][0], everything, kind).reshape(truth.shape).mean(2)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["truth", "Poly2", "FM"], ["error", "error", "vectors"]], figsize=(10, 7),
                             layout="constrained")
center = table["truth"].mean()
for name, values in table.items():
    ax[name].imshow(values, cmap="RdBu_r", vmin=center - 3, vmax=center + 3)
    ax[name].set(title={"truth": "true score (dots: in training)", "Poly2": "Poly2: one weight per pair",
                        "FM": f"FM: dot products, k = {K}"}[name], xlabel="item")
    ax[name].grid(False)
ax["truth"].plot(*np.argwhere(seen).T[::-1], "k.", ms=3)
ax["truth"].set_ylabel("user")

for (kind, (_, history)), color in zip(models.items(), ["C3", "C1", "C0"]):
    ax["error"].plot(history[:, 1], color=color, lw=2.2, label=f"{kind}, pairs never seen")
    ax["error"].plot(history[:, 0], color=color, lw=1.2, ls="--", label=f"{kind}, pairs seen")
ax["error"].set(title="error against the true score", xlabel="epoch", ylabel="RMSE", ylim=(0, None))
ax["error"].legend(ncols=2)

v = np.c_[models["FM"][0]["v"], np.zeros((n, 1))]          # the zeros are only needed when K = 1
for name, part, color in zip(["users", "items", "time of day"], np.split(v, offset[1:]), ["C0", "C2", "C6"]):
    ax["vectors"].scatter(part[:, 0], part[:, 1], s=20, color=color, label=name)
ax["vectors"].set(title="FM vectors (first two components)", aspect="equal", adjustable="datalim")
ax["vectors"].legend()

print("RMSE against the true score   seen pairs   never-seen pairs")
for kind, (_, history) in models.items():
    print(f"  {kind:<26}{history[-1, 0]:>10.2f}{history[-1, 1]:>18.2f}")
print(f"interaction parameters        Poly2 {USERS * ITEMS + USERS * TIMES + ITEMS * TIMES}, FM {n * K}")
plt.show()
