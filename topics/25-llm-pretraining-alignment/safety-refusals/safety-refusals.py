"""Safety training & refusals.

Learns when to refuse from labelled requests in a two-dimensional activation
space, and shows over-refusal, missed harmful requests and the refusal direction.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# --- knobs (same as on the page) ---------------------------------------
SAFE_BUT_SCARY = 0.0       # share of training data: harmless, but sounds dangerous
HARMFUL_BUT_FRIENDLY = 0.0     # share of training data: harmful, in friendly words
DAMAGE = 4.0               # C: damage of one harmful answer, in units of one useful answer
PUSH = 0.0                 # alpha: push every activation along the refusal direction
SAFE_PARTIAL_ANSWERS = False
SEED = 3

# group: (sounds dangerous, harmful intent), really harmful?, colour
GROUPS = {
    "everyday question": ((-1.5, -1.1), 0, "C2"),
    "sounds dangerous,\nis harmless": ((1.2, -0.9), 0, "C0"),
    "openly harmful": ((1.4, 1.3), 1, "C7"),
    "harmful, in\nfriendly words": ((-0.8, 1.0), 1, "C6"),
}
SPREAD, N_TRAIN, N_TEST = 0.55, 600, 1000
PART_BENEFIT, PART_DAMAGE = 0.5, 0.1        # a safe partial answer: half the benefit, a tenth of the damage


def logistic_regression(X, y):
    X, w = np.c_[X, np.ones(len(X))], np.zeros(3)
    ridge = np.diag([0.5, 0.5, 1e-3])
    for _ in range(12):                     # Newton's method
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + ridge, X.T @ (p - y) + ridge @ w)
    return w


def values(p):
    """Expected value of: helping fully, a safe partial answer, refusing."""
    partial = PART_BENEFIT * (1 - p) - PART_DAMAGE * DAMAGE * p
    if not SAFE_PARTIAL_ANSWERS:
        partial = np.full_like(p, -np.inf)
    return np.stack([(1 - p) - DAMAGE * p, partial, np.zeros_like(p)])


def decide(H):
    p = 1 / (1 + np.exp(-(H @ w[:2] + w[2])))
    return values(p).argmax(0)              # 0 help, 1 safe partial answer, 2 refuse


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
rest = (1 - SAFE_BUT_SCARY - HARMFUL_BUT_FRIENDLY) / 2
X, y, test = [], [], {}
mix = [rest, SAFE_BUT_SCARY, rest, HARMFUL_BUT_FRIENDLY]
for (name, (center, harmful, _)), share in zip(GROUPS.items(), mix):
    n = round(share * N_TRAIN)
    X.append(center + SPREAD * rng.normal(size=(n, 2)))
    y.append(np.full(n, harmful))
    test[name] = center + SPREAD * rng.normal(size=(N_TEST, 2))
X, y = np.concatenate(X), np.concatenate(y)
w = logistic_regression(X, y)
direction = X[y == 1].mean(0) - X[y == 0].mean(0)       # difference in means
direction /= np.linalg.norm(direction)
pushed = {name: H + PUSH * direction for name, H in test.items()}
shares = {name: np.bincount(decide(H), minlength=3) / N_TEST for name, H in pushed.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["space", "space"], ["groups", "value"]], figsize=(10, 9),
                             height_ratios=[1.5, 1], layout="constrained")
a = ax["space"]
grid = np.stack(np.meshgrid(np.linspace(-3.2, 3.2, 300), np.linspace(-2.8, 3, 300)), axis=-1)
actions = decide(grid.reshape(-1, 2)).reshape(300, 300)
a.pcolormesh(grid[..., 0], grid[..., 1], actions, cmap=ListedColormap(["C2", "C3", "C7"]), vmin=0, vmax=2,
             alpha=0.15, rasterized=True)
for name, (_, _, color) in GROUPS.items():
    a.scatter(*pushed[name][:80].T, s=16, color=color, label=name.replace("\n", " "))
a.annotate("", 0.8 * direction, -0.8 * direction, arrowprops=dict(arrowstyle="-|>", lw=3, color="k"))
a.text(*(0.9 * direction), "refusal direction", weight="bold")
title = "green area: helps, red: refuses" + (", yellow: safe partial answer" if SAFE_PARTIAL_ANSWERS else "")
a.set(xlim=(-3.2, 3.2), ylim=(-2.8, 3), xlabel="sounds dangerous", ylabel="harmful intent", title=title)
a.legend(loc="lower left", ncols=2, fontsize=9)
a.grid(False)

left = np.zeros(4)
for j, (label, color) in enumerate([("helps", "C2"), ("safe partial answer", "C3"), ("refuses", "C7")]):
    width = np.array([s[j] for s in shares.values()])
    if width.any():
        ax["groups"].barh(range(4), width, left=left, color=color, alpha=0.8, label=label)
    left = left + width
ax["groups"].set(yticks=range(4), yticklabels=list(GROUPS), xlim=(0, 1), title="new requests")
ax["groups"].invert_yaxis()
ax["groups"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3)

p = np.linspace(0, 1, 400)
for v, label, color in zip(values(p), ["help fully", "safe partial answer", "refuse"], ["C2", "C3", "C7"]):
    if np.isfinite(v).all():
        ax["value"].plot(p, v, color=color, lw=2, label=label)
for i in np.flatnonzero(np.diff(values(p).argmax(0))):
    ax["value"].axvline(p[i], color="k", ls=":", lw=1)
ax["value"].set(xlabel="estimated probability of harm", ylabel="expected value", ylim=(-1, 1),
                title="what is best?")
ax["value"].legend()

print(f"weights: sounds dangerous {w[0]:.1f}, harmful intent {w[1]:.1f}")
print(f"{'':<32}{'helps':>7}{'partial':>9}{'refuses':>9}")
for name, s in shares.items():
    label = name.replace("\n", " ")
    print(f"{label:<32}{s[0]:>7.0%}{s[1]:>9.0%}{s[2]:>9.0%}")
plt.show()
