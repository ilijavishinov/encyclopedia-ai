"""Markov random fields & factor graphs.

Part 1 computes exact probabilities in a six-node graph by listing all
configurations. Part 2 cleans a noisy picture with one node per pixel.
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
COUPLING = 0.7                 # J: how strongly neighbours like to agree
FACTORS = "pairwise"           # pairwise, triangles (one parity factor per triangle)
OBSERVED = {"A": +1}           # known values, e.g. {"A": 1, "C": -1}
NOISE = 0.15                   # share of flipped pixels
SWEEPS = 110                   # Gibbs sweeps, the first 10 are thrown away
SEED = 31

NODES = {"A": (-2.6, 0.75), "B": (-2.6, -0.75), "C": (-1.1, 0), "D": (1.1, 0), "E": (2.6, 0.75), "F": (2.6, -0.75)}
LINES = ["AB", "AC", "BC", "CD", "DE", "DF", "EF"]
GROUPS = {"pairwise": LINES, "triangles": ["ABC", "CD", "DEF"]}[FACTORS]


def marginals(observed):
    """P(node = +1) and Z: multiply the factors for every configuration, then normalise."""
    Z, plus = 0.0, dict.fromkeys(NODES, 0.0)
    for values in product([-1, 1], repeat=len(NODES)):
        x = dict(zip(NODES, values))
        if any(x[k] != v for k, v in observed.items()):
            continue
        score = np.prod([np.exp(COUPLING * np.prod([x[k] for k in group])) for group in GROUPS])
        Z += score
        for k in NODES:
            plus[k] += score * (x[k] > 0)
    return {k: v / Z for k, v in plus.items()}, Z


def influence(a, b):
    """How much does learning a change the probability of b?"""
    rest = {k: v for k, v in OBSERVED.items() if k not in (a, b)}
    return marginals(rest | {a: 1})[0][b] - marginals(rest | {a: -1})[0][b]


def picture(n=48):
    """A smiley of +1 (ink) and -1 (paper)."""
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    r = np.hypot(x, y)
    eyes = (np.hypot(x + 7, y + 6) < 3.2) | (np.hypot(x - 7, y + 6) < 3.2)
    return np.where(((r > 17) & (r < 21)) | eyes | ((r > 9) & (r < 12.5) & (y > 3)), 1, -1)


def prob_ink(x, y, J, trust):
    """P(pixel = ink | its four neighbours and its noisy observation)."""
    p = np.pad(x, 1)
    votes = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    return 1 / (1 + np.exp(-2 * (J * votes + trust * y)))


def restore(y, J, sweeps, rng, greedy=False, burn=10):
    """Gibbs sampling (or greedy ICM). Pixels of one checkerboard colour do not touch, so update them together."""
    trust = 0.5 * np.log((1 - NOISE) / NOISE)
    colour = np.indices(y.shape).sum(0) % 2
    x, total = y.copy(), np.zeros(y.shape)
    for sweep in range(sweeps):
        for c in (0, 1):
            p = prob_ink(x, y, J, trust)
            new = np.where(p > 0.5, 1, -1) if greedy else np.where(rng.random(y.shape) < p, 1, -1)
            x = np.where(colour == c, new, x)
        if sweep >= burn:
            total += prob_ink(x, y, J, trust)
    return x if greedy else total / (sweeps - burn)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
belief, Z = marginals(OBSERVED)
truth = picture()
noisy = truth * np.where(rng.random(truth.shape) < NOISE, -1, 1)
ink = restore(noisy, COUPLING, SWEEPS, rng)
wrong = lambda image: np.mean(np.where(image > 0.5, 1, -1) != truth)
couplings = np.linspace(0, 2, 21)
gibbs_error = [wrong(restore(noisy, J, 60, rng)) for J in couplings]
icm_error = [wrong(restore(noisy, J, 12, rng, greedy=True)) for J in couplings]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["graph"] * 3, ["noisy", "prob", "clean"], ["curve"] * 3], figsize=(9, 9),
                             height_ratios=[1.1, 1.3, 1], layout="constrained")
g = ax["graph"]
for group in GROUPS:                                   # factor graph: squares joined to their variables
    points = np.array([NODES[k] for k in group])
    centre = points.mean(0)
    for p in points:
        g.plot(*zip(centre, p), color="0.6", lw=1 + 2 * COUPLING, zorder=1)
    g.plot(*centre, "s", color="C2", ms=10, zorder=2)
for k, (x, y) in NODES.items():
    g.scatter(x, y, s=1300, c=[belief[k]], cmap="RdBu", vmin=0, vmax=1, edgecolor="k",
              lw=3 if k in OBSERVED else 1, zorder=3)
    g.text(x, y, f"{k}\n{belief[k]:.0%}", ha="center", va="center", fontsize=9, zorder=4,
           color="w" if abs(belief[k] - 0.5) > 0.35 else "k")
g.set(title=f"factor graph ({FACTORS}): probability of +1, thick ring = observed", aspect="equal",
      xlim=(-3.3, 3.3), ylim=(-1.4, 1.4))
g.axis("off")
for key, image, title in [("noisy", noisy > 0, f"noisy: {wrong(noisy):.1%} wrong"), ("prob", ink, "probability of ink"),
                          ("clean", ink > 0.5, f"restored: {wrong(ink):.1%} wrong")]:
    ax[key].imshow(image, cmap="gray_r", vmin=0, vmax=1)
    ax[key].set_title(title)
    ax[key].axis("off")
ax["curve"].plot(couplings, icm_error, color="C3", label="ICM (greedy)")
ax["curve"].plot(couplings, gibbs_error, color="C6", label="Gibbs, averaged")
ax["curve"].axvline(COUPLING, color="0.5", ls=":")
ax["curve"].set(title="too little coupling keeps the noise, too much freezes it", xlabel="coupling J",
                ylabel="wrong pixels", ylim=(0, None))
ax["curve"].legend()

print(f"partition function Z      {Z:.1f} (sum over {2 ** (len(NODES) - len(OBSERVED))} configurations)")
print("P(node = +1)              " + ", ".join(f"{k} {v:.1%}" for k, v in belief.items()))
print(f"what A tells you about F  {round(100 * influence('A', 'F'), 1) + 0.0:+.1f} percentage points")
print(f"wrong pixels              {wrong(noisy):.1%} before, {wrong(ink):.1%} after Gibbs sampling")
plt.show()
