"""Hypergraph neural networks: people -> groups -> people.

Everybody belongs to small trios and one big club. Sends messages through the
groups and shows how much a big group may speak before it drowns the small ones.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
VOICE = 0.0       # weight of a group = size ** VOICE. 0: one vote per group (HGNN), 1: one vote per pair
CLUB_SIZE = 18    # members of a club, 3 to 24
CLUB_ALIKE = 0.0  # how often a club member matches the theme of the club (0 = random crowd)
SEED = 1

KINDS, PEOPLE, N_TRAIN, NOISE, POPULATIONS = 3, 900, 300, 1.2, 5
angle = 2 * np.pi * np.arange(KINDS) / KINDS
CENTRES = np.c_[np.cos(angle), np.sin(angle)]


def make_groups(y, size, alike, count, rng):
    """Every group has a theme. A member matches it with probability `alike`, otherwise anybody joins."""
    groups = []
    for _ in range(count):
        fitting = np.flatnonzero(y == rng.integers(0, KINDS))
        members = set()
        while len(members) < size:
            members.add(int(rng.choice(fitting) if rng.uniform() < alike else rng.integers(0, len(y))))
        groups.append(sorted(members))
    return groups


def membership(groups, n):
    """The table H: one row per person, one column per group."""
    H = np.zeros((n, len(groups)))
    for e, members in enumerate(groups):
        H[members, e] = 1
    return H


def send_messages(X, H, voice):
    size = H.sum(0)
    group_mean = H.T @ X / size[:, None]          # step 1: every group averages its members
    weight = H * size**voice                      # step 2: everybody averages the own groups
    total = weight.sum(1, keepdims=True)
    return np.where(total > 0, weight @ group_mean / np.maximum(total, 1e-12), X)


def test_accuracy(F, y):
    """Linear discriminant analysis, trained on the first N_TRAIN people."""
    train, test = slice(0, N_TRAIN), slice(N_TRAIN, None)
    mean = np.array([F[train][y[train] == k].mean(0) for k in range(KINDS)])
    rest = F[train] - mean[y[train]]
    W = np.linalg.solve(rest.T @ rest / N_TRAIN + 1e-6 * np.eye(2), mean.T)
    return np.mean((F[test] @ W - 0.5 * np.sum(mean.T * W, 0)).argmax(1) == y[test])


voices = np.linspace(-2, 2, 17)
curve, own, here, shortcut_gap = np.zeros(len(voices)), 0, 0, 0
for population in range(POPULATIONS):
    rng = np.random.default_rng([SEED, population])
    y = rng.integers(0, KINDS, PEOPLE)
    X = CENTRES[y] + rng.normal(0, NOISE, (PEOPLE, 2))
    groups = make_groups(y, 3, 0.8, 2 * PEOPLE // 3, rng) + make_groups(y, CLUB_SIZE, CLUB_ALIKE, PEOPLE // CLUB_SIZE, rng)
    H = membership(groups, PEOPLE)
    own += test_accuracy(X, y) / POPULATIONS
    here += test_accuracy(send_messages(X, H, VOICE), y) / POPULATIONS
    curve += np.array([test_accuracy(send_messages(X, H, v), y) for v in voices]) / POPULATIONS
    # check: voice 1 is the same as an ordinary graph in which everybody in a group is linked in pairs
    A, in_group = H @ H.T, H.sum(1) > 0
    pairs = A[in_group] @ X / A[in_group].sum(1, keepdims=True)
    shortcut_gap = max(shortcut_gap, abs(pairs - send_messages(X, H, 1)[in_group]).max())

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(11.5, 4), width_ratios=[1, 1, 1.3], layout="constrained")
turn = 2 * np.pi * (np.arange(8) + 0.5) / 8       # a small example: 8 trios on a ring and one club
spin = turn[:, None] + angle
P = np.stack([np.cos(turn)[:, None] + 0.16 * np.cos(spin), np.sin(turn)[:, None] + 0.16 * np.sin(spin)], -1).reshape(-1, 2)
trios = [[3 * t, 3 * t + 1, 3 * t + 2] for t in range(8)]
club = [3 * (i % 8) + i // 8 for i in range(CLUB_SIZE)]
kind = np.arange(24) // 3 % KINDS
for trio in trios:
    ax[0].plot(*P[trio].mean(0), "o", ms=44, color="0.88")
for i in club:
    ax[0].plot([0, P[i, 0]], [0, P[i, 1]], color="C6", lw=1, alpha=0.6)
ax[0].plot(0, 0, "s", ms=20, color="C6")
for members, color in [(club, "C6")] + [(trio, "0.4") for trio in trios]:
    for a, i in enumerate(members):
        for j in members[a + 1:]:
            ax[1].plot(*P[[i, j]].T, color=color, lw=0.8, alpha=0.35 if color == "C6" else 1)
for a, title in zip(ax, ["groups kept as groups", f"all pairs: the club makes {CLUB_SIZE * (CLUB_SIZE - 1) // 2} links"]):
    a.scatter(*P.T, s=60, c=[f"C{k}" for k in kind], edgecolor="white", zorder=3)
    a.set(title=title, aspect="equal", xlim=(-1.4, 1.4), ylim=(-1.4, 1.4))
    a.axis("off")
ax[2].plot(voices, curve, "o-", ms=4, label="after sending messages")
ax[2].axhline(own, color="k", ls="--", label="own features only")
for v, name in [(0, "one vote\nper group"), (1, "one vote\nper pair")]:
    ax[2].axvline(v, color="0.6", ls=":")
    ax[2].text(v, curve.max() + 0.012, name, ha="center", fontsize=8.5)
ax[2].plot(VOICE, here, "o", ms=9, mec="k", color="C0")
ax[2].set(title="how loud may big groups be?", xlabel="voice of big groups p", ylabel="test accuracy",
          ylim=(min(curve.min(), own) - 0.02, curve.max() + 0.05))
ax[2].legend(loc="lower left")

share = CLUB_SIZE**VOICE / (CLUB_SIZE**VOICE + 2 * 3**VOICE)
print(f"voice {VOICE:g}: accuracy {here:.1%} (own features only {own:.1%})")
print(f"one vote per group {curve[8]:.1%}, one vote per pair {curve[12]:.1%}")
print(f"best p {voices[curve.argmax()]:g} with {curve.max():.1%}")
print(f"influence of the club on a member who also has 2 trios: {share:.0%}")
print(f"voice 1 against the graph with all pairs, largest difference: {shortcut_gap:.1e}")
plt.show()
