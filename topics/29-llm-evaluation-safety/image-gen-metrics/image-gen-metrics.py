"""Image generation metrics: FID, Inception Score, precision and recall.

Images are replaced by 2-D points (8 clusters on a ring). A toy generator copies them,
with a truncation knob, and every metric is computed from its definition.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle

# --- knobs (same as on the page) ---------------------------------------
GENERATOR = "faithful"  # faithful, alternating (drops 4 modes), contiguous (drops 4 modes), one mode
PSI = 1.0               # truncation: spread of the generated samples (0.3-1.6)
SAMPLES = 600           # images per set (100-1000)
SHOW_BALLS = False      # draw the k-nearest-neighbour balls of the real points
SEED = 1
NEIGHBOURS = 3          # k for precision and recall
FEATURES = 24           # size of the stand-in for the Inception network

MODES = {"faithful": range(8), "alternating": [0, 2, 4, 6], "contiguous": [0, 1, 2, 3], "one mode": [0]}
angles = 2 * np.pi * np.arange(8) / 8
centres = np.c_[np.cos(angles), np.sin(angles)]
SPREAD = 0.15           # sd of each real cluster

rng = np.random.default_rng(SEED)
real = centres[rng.integers(0, 8, SAMPLES)] + SPREAD * rng.normal(size=(SAMPLES, 2))
fresh_real = centres[rng.integers(0, 8, SAMPLES)] + SPREAD * rng.normal(size=(SAMPLES, 2))
which_mode = rng.choice(list(MODES[GENERATOR]), SAMPLES)
noise = rng.normal(size=(SAMPLES, 2))
network = rng.normal(0, 1 / 0.4, (2, FEATURES)), rng.uniform(0, 2 * np.pi, FEATURES)


def generate(psi):
    return centres[which_mode] + psi * SPREAD * noise


def embed(points):
    """Fixed random non-linear features: our "pretrained network"."""
    weights, phases = network
    return np.cos(points @ weights + phases)


def fid(a, b):
    """Frechet distance between two Gaussians fitted to the feature clouds a and b."""
    cov_a, cov_b = np.cov(a.T), np.cov(b.T)
    # the trace of (cov_a cov_b)^(1/2) is the sum of the square roots of the eigenvalues of the product
    eigenvalues = np.linalg.eigvals(cov_a @ cov_b).real
    root_trace = np.sqrt(np.maximum(eigenvalues, 0)).sum()
    return np.sum((a.mean(0) - b.mean(0)) ** 2) + np.trace(cov_a) + np.trace(cov_b) - 2 * root_trace


def distances(a, b):
    return np.linalg.norm(a[:, None] - b[None], axis=2)


def ball_radii(points):
    """Distance of every point to its k-th nearest neighbour (column 0 is the point itself)."""
    return np.sort(distances(points, points), axis=1)[:, NEIGHBOURS]


def covered(queries, points):
    """Share of the queries that lie inside at least one ball around the points."""
    return np.mean(np.any(distances(queries, points) <= ball_radii(points), axis=1))


def inception_score(points):
    """exp(mean KL(p(y|x) || p(y))). The "classifier" knows the 8 real clusters."""
    logits = -distances(points, centres) ** 2 / (2 * SPREAD**2)
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    ratio = np.log(np.maximum(p, 1e-300) / p.mean(axis=0))
    return np.exp(np.sum(p * ratio, axis=1).mean())


# --- compute ------------------------------------------------------------
fake = generate(PSI)
precision, recall, fid_now = covered(fake, real), covered(real, fake), fid(embed(real), embed(fake))
psis = np.linspace(0.3, 1.6, 14)
sweep = [generate(psi) for psi in psis]
precisions = [covered(g, real) for g in sweep]
recalls = [covered(real, g) for g in sweep]
fids = [fid(embed(real), embed(g)) for g in sweep]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["cloud", "pr"], ["cloud", "fid"]], figsize=(11, 5.8), width_ratios=[1.15, 1],
                             layout="constrained")
if SHOW_BALLS:
    balls = [Circle(c, r) for c, r in zip(real, ball_radii(real))]
    ax["cloud"].add_collection(PatchCollection(balls, facecolor="k", alpha=0.08, edgecolor="none"))
ax["cloud"].scatter(*fake.T, s=16, color="C0", alpha=0.6, label="generated images")
ax["cloud"].scatter(*real.T, s=5, color="k", alpha=0.7, label="real images")
ax["cloud"].set(title=f"generator: {GENERATOR}, ψ = {PSI:g}", xlabel="feature 1", ylabel="feature 2",
                xlim=(-1.7, 1.7), ylim=(-1.7, 1.7), aspect="equal")
ax["cloud"].legend(loc="upper right", ncols=2)

ax["pr"].plot(psis, precisions, "C2", lw=2, label="precision (fidelity)")
ax["pr"].plot(psis, recalls, "C4", lw=2, label="recall (diversity)")
ax["pr"].plot([PSI] * 2, [precision, recall], "ko", ms=5)
ax["pr"].set(title="two ways to fail, two numbers", xlabel="truncation ψ", ylabel="score", ylim=(0, 1.04))
ax["fid"].plot(psis, fids, "C1", lw=2, label=f"FID on {FEATURES} non-linear features")
ax["fid"].axhline(fid_now, color="C1", ls="--", lw=1, label="same FID as yours")
ax["fid"].plot(PSI, fid_now, "ko", ms=5)
ax["fid"].set(title="one number", xlabel="truncation ψ", ylabel="FID (lower is better)",
              ylim=(0, 1.1 * max(fids)))
for key in ("pr", "fid"):
    ax[key].axvline(PSI, color="0.5", ls=":", label="your ψ")
    ax[key].legend()

print(f"precision                      {precision:.3f}")
print(f"recall                         {recall:.3f}")
print(f"FID on the features            {fid_now:.3f}")
print(f"FID on raw 2-D coordinates     {fid(real, fake):.3f}")
print(f"Inception Score (max 8)        {inception_score(fake):.2f}")
print(f"FID floor: real vs fresh real  {fid(embed(real), embed(fresh_real)):.3f}")
plt.show()
