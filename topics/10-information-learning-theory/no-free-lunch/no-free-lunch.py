"""No free lunch: every learner is average over all worlds.

Runs five learners in all 65,536 possible 16-cell worlds and weights the worlds
by how strongly neighbouring cells prefer equal colours. Nothing is sampled.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# --- knobs (same as on the page) ---------------------------------------
COUPLING = 0.0     # > 0: neighbours prefer equal colours, < 0: different, 0: all worlds equal
TRAINING = 7       # number of training places (2 to 12)
SEED = 3           # which places are used for training

SIDE, CELLS = 4, 16
rng = np.random.default_rng(SEED)
place = np.stack(np.divmod(np.arange(CELLS), SIDE), axis=1).astype(float)   # row, column

# every world as a row of 16 labels, +1 (blue) or -1 (orange)
worlds = ((np.arange(2**CELLS)[:, None] >> np.arange(CELLS)) & 1) * 2 - 1
squares = worlds.reshape(-1, SIDE, SIDE)
equal_pairs = ((squares[:, 1:] == squares[:, :-1]).sum((1, 2)) + (squares[:, :, 1:] == squares[:, :, :-1]).sum((1, 2)))

train = np.sort(rng.permutation(CELLS)[:TRAINING])
unseen = np.setdiff1d(np.arange(CELLS), train)
labels = worlds[:, train]                          # what the learner gets to see in each world


# --- learners: training labels (worlds × n) -> predictions (worlds × unseen) ---
def nearest_neighbour(y):
    d = ((place[unseen][:, None] - place[train][None])**2).sum(-1)
    nearest = np.isclose(d, d.min(1, keepdims=True))      # equally near places vote
    return np.where(y @ nearest.T >= 0, 1, -1)


def straight_line(y):
    """Least squares on (1, row, column), then the sign."""
    F = np.c_[np.ones(CELLS), place - 1.5]
    A = F[train].T @ F[train] + 0.01 * np.eye(3)
    return np.where(y @ F[train] @ np.linalg.solve(A, F[unseen].T) >= -1e-9, 1, -1)


LEARNERS = {
    "nearest neighbour": nearest_neighbour,
    "contrarian": lambda y: -nearest_neighbour(y),
    "majority vote": lambda y: np.where(y.sum(1, keepdims=True) >= 0, 1, -1),
    "straight line": straight_line,
    "always blue": lambda y: np.ones((len(y), 1)),
}


def world_weights(coupling):
    """Ising model: each agreeing pair of neighbours makes a world e^(2·coupling) times likelier."""
    w = np.exp(coupling * (2 * equal_pairs - 24))
    return w / w.sum()


# --- compute ------------------------------------------------------------
accuracy = {name: (learn(labels) == worlds[:, unseen]).mean(1) for name, learn in LEARNERS.items()}
couplings = np.linspace(-1, 1, 41)
weights = np.stack([world_weights(c) for c in couplings])
now = world_weights(COUPLING)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["w0", "w1", "w2", "w3", "w4"], ["curves"] * 5, ["scores"] * 5], figsize=(9, 8),
                             height_ratios=[1, 1.6, 1.1], layout="constrained")
for i in range(5):                                 # five worlds drawn with the chosen weights
    a = ax[f"w{i}"]
    a.imshow(squares[rng.choice(len(worlds), p=now)], cmap=ListedColormap(["#f69a6c", "#5b9ee8"]), vmin=-1, vmax=1)
    a.scatter(place[train][:, 1], place[train][:, 0], s=150, marker="s", facecolor="none", edgecolor="k", lw=1.6)
    a.set(xticks=[], yticks=[])
    a.grid(False)
ax["w2"].set_title("typical worlds (framed: training places)")
for i, (name, score) in enumerate(accuracy.items()):
    style = "--" if name == "always blue" else "-"
    color = ["C0", "C1", "C2", "C6", "C3"][i]
    ax["curves"].plot(couplings, weights @ score, style, color=color, lw=2, label=name)
    hits = np.bincount(np.rint(score * len(unseen)).astype(int), now, len(unseen) + 1)
    ax["scores"].bar(np.arange(len(unseen) + 1) + (i - 2) * 0.165, hits, 0.15, color=color)
ax["curves"].axvline(COUPLING, color="k", ls="--", lw=1)
ax["curves"].set(xlabel="neighbours prefer equal colours", ylabel="mean accuracy, unseen places", ylim=(0, 1))
ax["curves"].legend(loc="upper left")
ax["scores"].set(xlabel=f"right answers out of {len(unseen)}", ylabel="share of worlds", xticks=range(len(unseen) + 1))

print(f"neighbours with equal colours   {now @ equal_pairs / 24:.1%}")
for name, score in accuracy.items():
    print(f"{name:<32}{now @ score:.1%}   (all worlds equal: {score.mean():.1%})")
plt.show()
