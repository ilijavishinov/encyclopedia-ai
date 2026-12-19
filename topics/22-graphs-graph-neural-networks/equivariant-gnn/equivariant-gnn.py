"""Equivariant graph networks: SchNet, EGNN & molecules in space.

Learns the forces in toy molecules with two models. The equivariant one only sees distances and pushes
along the line between two atoms. The ordinary one sees the raw arrow between two atoms.
Trained on molecules that all lie flat, only the first still works when the molecule is turned.
"""
import numpy as np
import matplotlib.pyplot as plt

# --- knobs (same as on the page) ---
ANGLE = 50        # turn the drawn molecule by so many degrees
N_TRAIN = 20      # training molecules, all lying flat
TURNS = 0         # 0 = flat molecules only; 4 or 12 = so many random turns of each (ordinary network only)
SEED = 4

CENTRES = np.linspace(0.2, 5, 16)                       # SchNet-style distance detectors
grid = np.arange(-3.5, 3.51, 0.5)
SPOTS = np.array([[x, y] for x in grid for y in grid if x * x + y * y <= 3.5**2])  # detectors for whole arrows


def molecule(rng):
    """Zigzag chain of six atoms, slightly shaken, no two atoms closer than 0.65."""
    while True:
        i = np.arange(6)
        pos = np.stack([(i - 2.5) * 0.85, np.where(i % 2, 0.28, -0.28)], 1) + rng.normal(0, 0.14, (6, 2))
        if pair_arrows(pos)[1][~np.eye(6, dtype=bool)].min() > 0.65:
            return pos


def pair_arrows(pos):
    arrows = pos[..., :, None, :] - pos[..., None, :, :]
    return arrows, np.linalg.norm(arrows, axis=-1)


def true_forces(pos):
    """Push below distance 1, pull above it, always along the line between the atoms."""
    arrows, d = pair_arrows(pos)
    d = d + np.eye(6)                                   # avoid 0/0 for an atom with itself
    q = np.exp(-1.2 * (d - 1))
    return ((2 * (q * q - q) / d)[..., None] * arrows).sum(-2)


def turn(x, angle):
    c, s = np.cos(angle), np.sin(angle)
    return x @ np.array([[c, s], [-s, c]])


def equivariant_features(pos):
    """For each atom and detector k: sum over the others of (unit arrow) * e_k(distance)."""
    arrows, d = pair_arrows(pos)
    e = np.exp(-(d[..., None] - CENTRES)**2 / (2 * 0.35**2)) * (1 - np.eye(6))[..., None]
    return np.einsum("...ijc,...ijk->...ick", arrows / (d + np.eye(6))[..., None], e)


def ordinary_features(pos):
    """For each atom and spot b: how many of its arrows point near spot b of the plane."""
    arrows, _ = pair_arrows(pos)
    g = np.exp(-((arrows[..., None, :] - SPOTS)**2).sum(-1) / (2 * 0.45**2))
    return (g * (1 - np.eye(6))[..., None]).sum(-2)


def ridge(features, target, penalty):
    return np.linalg.solve(features.T @ features + penalty * np.eye(features.shape[1]), features.T @ target)


def fit(pos, forces, turns, rng):
    w = ridge(equivariant_features(pos).reshape(-1, 16), forces.ravel(), 0.01)
    if turns:
        angles = rng.uniform(0, 2 * np.pi, (len(pos), turns))
        pos, forces = [np.stack([turn(x, a) for x, row in zip(v, angles) for a in row]) for v in (pos, forces)]
    v = ridge(ordinary_features(pos).reshape(-1, len(SPOTS)), forces.reshape(-1, 2), 0.1)
    return (lambda p: equivariant_features(p) @ w), (lambda p: ordinary_features(p) @ v)


def error(model, pos, forces):
    return np.sqrt(np.mean((model(pos) - forces)**2) / np.mean(forces**2))


rng = np.random.default_rng(SEED)
train = np.stack([molecule(rng) for _ in range(40)])
measured = true_forces(train) + rng.normal(0, 0.1, train.shape)
test = np.stack([molecule(rng) for _ in range(40)])
angles = rng.uniform(0, 2 * np.pi, 40)
turned = np.stack([turn(p, a) for p, a in zip(test, angles)])

equi, plain = fit(train[:N_TRAIN], measured[:N_TRAIN], TURNS, rng)
degrees = np.arange(0, 361, 15)
by_angle = np.array([[error(m, turn(test, np.deg2rad(a)), true_forces(turn(test, np.deg2rad(a)))) for m in (equi, plain)]
                     for a in degrees])
sizes = [3, 5, 10, 20, 40]
by_size = np.array([[error(m, turned, true_forces(turned)) for m in fit(train[:n], measured[:n], TURNS, rng)]
                    for n in sizes])
print(f"{N_TRAIN} flat training molecules, {TURNS} random turns of each")
print("error as a share of a typical force      equivariant   ordinary")
for name, row in [("lying flat (0 degrees)", by_angle[0]), ("turned by 60 degrees", by_angle[4]),
                  ("turned at random", [error(m, turned, true_forces(turned)) for m in (equi, plain)])]:
    print(f"  {name:38s} {row[0]:8.0%} {row[1]:10.0%}")

fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
ax = axes[0, 0]
pos = turn(test[0], np.deg2rad(ANGLE))
ax.plot(*pos.T, "-o", color="0.7", lw=4, ms=18, zorder=1)
for f, color, width, name in [(true_forces(pos), "k", 0.014, "true force"), (equi(pos), "C0", 0.007, "equivariant"),
                              (plain(pos), "C1", 0.007, "ordinary")]:
    ax.quiver(*pos.T, *f.T, color=color, width=width, angles="xy", scale_units="xy", scale=1.2, label=name, zorder=2)
ax.set(title=f"Molecule turned by {ANGLE}°", xlim=(-3, 3), ylim=(-3, 3), aspect="equal", xticks=[], yticks=[])
ax.legend()
# what the ordinary network learned: strength of push (+) or pull (-) for every possible arrow
ax = axes[0, 1]
t = np.linspace(-3.1, 3.1, 120)
xy = np.stack(np.meshgrid(t, t), -1)
r = np.linalg.norm(xy, axis=-1)
v = ridge(ordinary_features(train[:N_TRAIN]).reshape(-1, len(SPOTS)), measured[:N_TRAIN].reshape(-1, 2), 0.1)
push = ((np.exp(-((xy[:, :, None] - SPOTS)**2).sum(-1) / (2 * 0.45**2)) @ v) * xy).sum(-1) / r
im = ax.imshow(np.where((r < 3.1) & (r > 0.3), push, np.nan), extent=(-3.1, 3.1) * 2, origin="lower",
               cmap="RdBu_r", vmin=-0.7, vmax=0.7)
arrows = pair_arrows(train[:N_TRAIN])[0].reshape(-1, 2)
ax.plot(*arrows[np.abs(arrows).sum(1) > 0].T, "k.", ms=2)
ax.set(title="Ordinary network, flat training only\n(the truth would be rings)", xlabel="arrow between two atoms, x",
       ylabel="y", xlim=(-3.1, 3.1), ylim=(-3.1, 3.1))
ax.grid(False)
fig.colorbar(im, ax=ax, label="push (+) or pull (−)", shrink=0.8)
for ax, x, y, title, label in [(axes[1, 0], degrees, by_angle, "Error by angle", "molecule turned by (degrees)"),
                               (axes[1, 1], sizes, by_size, "Error on randomly turned molecules", "training molecules")]:
    ax.plot(x, y[:, 0], "C0o-", ms=4, label="equivariant")
    ax.plot(x, y[:, 1], "C1o-", ms=4, label="ordinary")
    ax.axhline(1, color="0.6", ls="--", label="always answering zero")
    ax.set(title=title, xlabel=label, ylabel="error / typical force", ylim=(0, None))
    ax.legend()
plt.show()
