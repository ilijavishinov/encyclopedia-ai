"""Homophily and heterophily: when is the average of the neighbours useful?

Draws nodes whose neighbours belong to their own class with a chosen
probability, and compares three classifiers: without the graph, with one
average over self and neighbours, and with self and neighbours kept apart.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
HOMOPHILY = 0.8    # share of links that stay within the class
OTHERS = "any"     # where the other links go: any (other class) or partner (always the same class)
NEIGHBOURS = 10    # per node
NOISE = 1.2        # noise on the two features
SEED = 5

K = 4
CENTRES = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) / np.sqrt(2)
PARTNER = np.array([1, 0, 3, 2])


def link_table(h):
    """Row k: how likely a neighbour of a class-k node belongs to each class."""
    if OTHERS == "partner":
        table = (1 - h) * np.eye(K)[PARTNER]
    else:
        table = np.full((K, K), (1 - h) / (K - 1))
    np.fill_diagonal(table, h)
    return table


def label_informativeness(h):
    """Mutual information between the classes at both ends of a link, divided by the entropy of a class."""
    joint = link_table(h) / K
    ratio = np.where(joint > 0, joint * K * K, 1)
    return np.sum(joint * np.log(ratio)) / np.log(K)


def sample(h, n, rng):
    """Own features, average of the neighbours' features, class."""
    y = np.arange(n) % K
    u = rng.uniform(size=(n, NEIGHBOURS, 1))
    neighbour = np.minimum((u > link_table(h).cumsum(1)[y][:, None]).sum(2), K - 1)
    own = CENTRES[y] + rng.normal(0, NOISE, (n, 2))
    around = (CENTRES[neighbour] + rng.normal(0, NOISE, (n, NEIGHBOURS, 2))).mean(1)
    return own, around, y


def test_accuracy(F, y, n_train):
    """Linear discriminant analysis: nearest class mean, measured in units of the common spread."""
    train, test = slice(0, n_train), slice(n_train, None)
    mean = np.array([F[train][y[train] == k].mean(0) for k in range(K)])
    rest = F[train] - mean[y[train]]
    W = np.linalg.solve(rest.T @ rest / n_train + 1e-6 * np.eye(F.shape[1]), mean.T)
    guess = (F[test] @ W - 0.5 * np.sum(mean.T * W, 0)).argmax(1)
    return np.mean(guess == y[test])


def averaged(own, around):
    return (own + NEIGHBOURS * around) / (NEIGHBOURS + 1)


def compare(h, n=8000, n_train=3000):
    own, around, y = sample(h, n, np.random.default_rng(SEED))
    return [test_accuracy(F, y, n_train) for F in (own, averaged(own, around), np.c_[own, around])]


levels = np.linspace(0, 1, 26)
curves = np.array([compare(h) for h in levels])
now = compare(HOMOPHILY)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["own", "avg"], ["acc", "acc"]], figsize=(9, 8), layout="constrained")
own, around, y = sample(HOMOPHILY, 600, np.random.default_rng(SEED))
for key, F, title in [("own", own, "own features"), ("avg", averaged(own, around), "after averaging with the neighbours")]:
    for k, color in enumerate(["C0", "C1", "C2", "C6"]):
        ax[key].scatter(*F[y == k].T, s=12, alpha=0.5, color=color, label=f"class {k + 1}")
        ax[key].plot(*F[y == k].mean(0), "o", ms=11, color=color, mec="k", mew=1.5)
    ax[key].set(title=title, xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), aspect="equal")
ax["own"].legend(ncols=2, loc="upper left", frameon=True)
a = ax["acc"]
a.axhline(curves[:, 0].mean(), color="k", ls="--", label="own features only (no graph)")
a.plot(levels, curves[:, 1], color="C1", lw=2.5, label="average of self and neighbours (GCN-like)")
a.plot(levels, curves[:, 2], color="C2", lw=2.5, label="self and neighbours kept apart")
a.plot(levels, [label_informativeness(h) for h in levels], ":", color="C3", label="label informativeness")
a.axvline(HOMOPHILY, color="0.6", lw=1)
a.axhline(1 / K, color="0.6", lw=1)
a.set(xlabel="homophily: share of links within the class", ylabel="test accuracy", ylim=(0, 1.02))
a.legend()

cancel = 1 / K - (K - 1) / (K * NEIGHBOURS) if OTHERS == "any" else 0.5 - 0.5 / NEIGHBOURS
print(f"homophily {HOMOPHILY:.0%}, other links go to: {OTHERS}")
print(f"adjusted homophily        {(HOMOPHILY - 1 / K) / (1 - 1 / K):.2f}")
print(f"label informativeness     {label_informativeness(HOMOPHILY):.2f}")
print(f"accuracy: no graph {now[0]:.1%}, averaged {now[1]:.1%}, kept apart {now[2]:.1%}")
print(f"worst homophily for averaging: {levels[curves[:, 1].argmin()]:.0%} (formula: {cancel:.1%})")
print(f"at 0% homophily: averaged {curves[0, 1]:.1%}, kept apart {curves[0, 2]:.1%}")
plt.show()
