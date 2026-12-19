"""StyleGAN's ideas with drawn faces: untangled codes, truncation, style mixing, GAN losses.

Faces have two large features (hair length, beard) and two fine ones (skin, hair colour).
Long hair with a full beard is missing from the training set, so the map from bell-curve
noise z to the features has to bend; a walk in the untangled code w does not.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Polygon
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
MISSING = 0.7          # share of beards that never occur together with long hair
PSI = 0.7              # truncation: 0 = average face, 1 = no truncation
DISTANCE = 4.0         # distance between fakes and real data for the loss comparison
A, B = (0.12, 0.90), (0.95, 0.22)      # hair length and beard of two faces (0 to 1)
COLOURS_A, COLOURS_B = (0.1, 0.9), (0.8, 0.2)        # skin and hair colour (0 to 1)
SEED = 1

rng = np.random.default_rng(SEED)


# --- the training set and the exact map from noise to features ----------------
def limit(hair):
    """Longest beard that occurs with this hair length."""
    s = np.clip((hair - 0.35) / 0.3, 0, 1)
    return 1 - MISSING * s * s * (3 - 2 * s)


grid = np.linspace(0, 1, 401)
share = np.concatenate([[0], np.cumsum(limit((grid[1:] + grid[:-1]) / 2))])
share /= share[-1]                                  # distribution function of the hair length
turn = np.array([[np.cos(0.6), -np.sin(0.6)], [np.sin(0.6), np.cos(0.6)]])     # the axes of z mean nothing


def to_w(z):
    u = norm.cdf(z @ turn.T)
    hair = np.interp(u[..., 0], share, grid)
    return np.stack([hair, u[..., 1] * limit(hair)], -1)


def to_z(w):
    w = np.asarray(w, float)
    u = np.stack([np.interp(w[..., 0], grid, share), w[..., 1] / limit(w[..., 0])], -1)
    return norm.ppf(np.clip(u, 0.002, 0.998)) @ turn


def walk(a, b, t):
    return np.asarray(a) + np.asarray(t)[..., None] * (np.asarray(b) - np.asarray(a))


def outside(w):
    hair, beard = w.T
    return (hair < 0) | (hair > 1) | (beard < 0) | (beard > limit(hair))


# --- the drawing program ------------------------------------------------------
def face(ax, x, y, w, colours):
    hair, beard = np.clip(w, 0, 1.3)
    skin = walk([0.99, 0.88, 0.77], [0.47, 0.29, 0.18], np.clip(colours[0], 0, 1))
    tone = walk([0.15, 0.10, 0.09], [0.89, 0.70, 0.33], np.clip(colours[1], 0, 1))
    arc = np.linspace(0, np.pi, 30)
    low = y + 0.25 - 1.45 * hair
    top = np.column_stack([x + 0.93 * np.cos(arc), y + 0.2 + 0.93 * np.sin(arc)])
    ax.add_patch(Polygon(np.vstack([top, [x - 0.93, low], [x + 0.93, low]]), color=tone))
    head = ax.add_patch(Ellipse((x, y), 1.4, 1.84, color=skin, lw=0))
    u = np.linspace(-1, 1, 20)
    chin = y - 0.95 + 0.8 * beard - 0.2 * (1 - u ** 2)
    parts = [Ellipse((x, y + 1.02), 1.7, 1.0, color=tone, lw=0)]
    if beard > 0.04:
        parts.append(Polygon(np.column_stack([np.r_[x + u, x + 1, x - 1], np.r_[chin, y - 1, y - 1]]), color=tone))
    for part in parts:
        ax.add_patch(part)
        part.set_clip_path(head)
    for side in (-0.27, 0.27):
        ax.add_patch(Ellipse((x + side, y + 0.12), 0.26, 0.17, color="white"))
        ax.add_patch(Ellipse((x + side, y + 0.12), 0.12, 0.12, color="0.1"))
    ax.plot(x + 0.2 * np.cos(-arc), y - 0.33 + 0.12 * np.sin(-arc), color="#a33b3b", lw=1.5)


# --- compute ------------------------------------------------------------
t = np.linspace(0, 1, 61)
in_z, in_w = to_w(walk(to_z(A), to_z(B), t)), walk(A, B, t)
pace = {"walk in z": in_z, "walk in w": in_w}
pace = {name: np.linalg.norm(np.diff(path, axis=0), axis=1) * 60 for name, path in pace.items()}
start, end = rng.normal(size=(2, 4000, 2))          # average path length over random pairs of faces
paths = to_w(walk(start, end, t[:, None]))
length_z = (np.diff(paths, axis=0) ** 2).sum(-1).sum(0).mean() * 60
length_w = ((to_w(end) - to_w(start)) ** 2).sum(-1).mean()
crowd = to_w(rng.normal(size=(5000, 2)))
truncated = crowd.mean(0) + PSI * (crowd - crowd.mean(0))


def pulls(x):
    """Force on the fakes for two bell curves at distance x: GAN, non-saturating, Wasserstein."""
    belief = 1 / (1 + np.exp(x * x / 2))            # best discriminator at the centre of the fakes
    return belief * x, (1 - belief) * x, np.ones_like(x)


# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 7.6), layout="constrained")
axes = fig.subplot_mosaic("FFF;FFF;WPL", height_ratios=[1, 1, 1.1])
ax = axes["F"]
for k, s in enumerate(np.linspace(0, 1, 8)):
    for row, path in ((5.6, in_z), (2.9, in_w)):
        face(ax, 2.4 * k, row, path[round(60 * s)], walk(COLOURS_A, COLOURS_B, s))
mixed = [(A, COLOURS_A, "A"), (B, COLOURS_B, "B"), (A, COLOURS_B, "A recoloured"), (B, COLOURS_A, "B recoloured")]
mixed += [(w, rng.random(2) * PSI + (1 - PSI) / 2, f"ψ = {PSI}") for w in truncated[:4]]
for k, (w, colours, name) in enumerate(mixed):
    face(ax, 2.4 * k, 0.1, w, colours)
    ax.text(2.4 * k, -1.6, name, ha="center", fontsize=9)
for y, name in ((5.6, "walk in z"), (2.9, "walk in w"), (0.1, "mixing,\ntruncation")):
    ax.text(-1.3, y, name, ha="right", va="center")
ax.set(xlim=(-3.5, 18), ylim=(-1.9, 6.9), aspect="equal")
ax.set_axis_off()
axes["W"].plot(*crowd[:500].T, ".", ms=2, color="C2")
axes["W"].fill_between(grid, limit(grid), 1, color="0.85")
axes["W"].plot(*in_z.T, color="C1", label="walk in z")
axes["W"].plot(*in_w.T, color="C0", label="walk in w")
axes["W"].set(title="features (grey: missing)", xlabel="hair length", ylabel="beard")
axes["W"].legend(loc="lower left", fontsize=8)
for (name, speed), colour in zip(pace.items(), ("C1", "C0")):
    axes["P"].plot((t[1:] + t[:-1]) / 2, speed, color=colour, label=name)
axes["P"].set(title="rate of change", xlabel="position from A to B", ylim=0)
axes["P"].legend(fontsize=8)
x = np.linspace(0, 6, 200)
for force, name in zip(pulls(x), ("original GAN", "non-saturating", "Wasserstein")):
    axes["L"].plot(x, force, label=name)
axes["L"].axvline(DISTANCE, color="k", ls=":")
axes["L"].set(title="pull on the fakes", xlabel="distance from real data", ylim=(0, 3.5))
axes["L"].legend(fontsize=8)

print(f"missing {MISSING:.0%}: walk in z changes at rates from {pace['walk in z'].min():.2f} "
      f"to {pace['walk in z'].max():.2f}, walk in w at {pace['walk in w'].mean():.2f}")
print(f"average path length over 4000 pairs, z compared with w: {length_z / length_w:.2f}x")
print(f"walk in w: {outside(in_w).mean():.0%} of the way is outside the training set")
print("faces outside the training set by truncation: " + ", ".join(
    f"ψ={p}: {outside(crowd.mean(0) + p * (crowd - crowd.mean(0))).mean():.0%}" for p in (0.5, PSI, 1.2, 1.3, 1.6)))
gan, better, wasserstein = pulls(np.array(DISTANCE))
print(f"distance {DISTANCE}: pull {gan:.4f} (original GAN), {better:.2f} (non-saturating), {wasserstein:.0f} (Wasserstein)")
plt.show()
