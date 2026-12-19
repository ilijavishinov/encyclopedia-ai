"""Dirichlet distribution: random probability vectors.

Samples loaded three-sided dice with the gamma construction, then rolls one hidden die and updates
the belief about it by adding the counts to the pseudo-counts.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
ALPHA = [1.0, 1.0, 1.0]         # prior pseudo-counts of the three categories (0.1 to 31.6)
TRUE_DIE = [0.15, 0.70, 0.15]   # the hidden die (the star); must sum to 1
ROLLS = 30                      # rolls observed before the second picture
SAMPLES = 4000
SEED = 5

HEIGHT = np.sqrt(3) / 2         # of the triangle with corners (0, 0), (1, 0), (1/2, HEIGHT)


def sample(alpha, n, rng):
    """One gamma draw per category, divided by their sum, is one Dirichlet vector."""
    g = rng.gamma(alpha, size=(n, len(alpha)))
    return g / g.sum(1, keepdims=True)


def log_density(p, alpha):
    """log of Gamma(a0) / prod Gamma(a_k) * prod p_k^(a_k - 1); p has one category per last axis."""
    return gammaln(np.sum(alpha)) - gammaln(alpha).sum() + ((alpha - 1) * np.log(p)).sum(-1)


def to_xy(p):
    """Corner k of the triangle means 'category k only'."""
    p = np.asarray(p)
    return p[..., 1] + p[..., 2] / 2, HEIGHT * p[..., 2]


def draw_triangle(ax, alpha, samples, title):
    x, y = np.meshgrid(np.linspace(0, 1, 301), np.linspace(0, HEIGHT, 261))
    p3 = y / HEIGHT
    p2 = x - p3 / 2
    p = np.stack([1 - p2 - p3, p2, p3], -1)
    inside = p.min(-1) > 1e-9
    logs = log_density(p[inside], alpha)
    cap = max(np.log(8), np.quantile(logs, 0.97))        # the density may be infinite at the edges: cap it
    shade = np.full(x.shape, np.nan)
    shade[inside] = np.sqrt(np.exp(np.minimum(0, logs - cap)))
    ax.imshow(shade, origin="lower", extent=(0, 1, 0, HEIGHT), cmap="Blues", vmin=0, vmax=1)
    ax.plot([0, 1, 0.5, 0], [0, 0, HEIGHT, 0], color="0.4", lw=1.2)
    ax.plot(*to_xy(samples[:500]), ".", color="C1", ms=3, alpha=0.75, label="500 samples")
    ax.plot(*to_xy(alpha / alpha.sum()), "kx", ms=9, mew=2, label="mean α/α₀")
    ax.plot(*to_xy(TRUE_DIE), "*", color="C7", ms=15, label="hidden die")
    for k, (cx, cy) in enumerate([(0, -0.06), (1, -0.06), (0.5, HEIGHT + 0.02)], 1):
        ax.text(cx, cy, f"p{k} = 1", ha="center", fontsize=9)
    ax.set(title=title, xlim=(-0.08, 1.08), ylim=(-0.1, 0.97))
    ax.axis("off")


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
prior = np.array(ALPHA)
counts = rng.multinomial(ROLLS, TRUE_DIE)
posterior = prior + counts                               # conjugate update: just add the counts

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["prior", "posterior"], ["marginal", "marginal"]], figsize=(9.5, 7.5),
                             height_ratios=[1.5, 1], layout="constrained")
top = 1.0
for key, alpha, color, name in [("prior", prior, "C0", "prior"),
                                ("posterior", posterior, "C2", f"after {ROLLS} rolls")]:
    p = sample(alpha, SAMPLES, rng)
    a0 = alpha.sum()
    draw_triangle(ax[key], alpha, p, f"{name}: Dirichlet({', '.join(f'{a:.4g}' for a in alpha)})")
    heights, edges, _ = ax["marginal"].hist(p[:, 0], 40, (0, 1), density=True, color=color, alpha=0.35)
    # lumping categories 2 and 3 together leaves a two-category Dirichlet, which is a Beta
    x = np.linspace(0.002, 0.998, 300)
    beta = np.exp(log_density(np.c_[x, 1 - x], np.array([alpha[0], a0 - alpha[0]])))
    ax["marginal"].plot(x, beta, color=color, lw=2.2,
                        label=f"{name}: Beta({alpha[0]:.4g}, {a0 - alpha[0]:.4g})")
    top = max(top, heights.max())

    sd = np.sqrt(alpha[0] * (a0 - alpha[0]) / (a0**2 * (a0 + 1)))
    print(f"{name}: alpha = {alpha.round(2)}")
    print(f"  mean                       {(alpha / a0).round(3)}")
    print(f"  sd of p1                   {sd:.3f}   (samples {p[:, 0].std():.3f})")
    print(f"  samples with a share < 1%  {np.mean(p.min(1) < 0.01):.1%}")
ax["prior"].legend(loc="upper left", bbox_to_anchor=(-0.05, 1))
ax["marginal"].set(title="share of category 1 alone (bars: samples, lines: theory)", xlabel="p₁",
                   ylabel="density", xlim=(0, 1), ylim=(0, 1.12 * top))
ax["marginal"].legend()
print(f"rolls of the hidden die      {counts}")
plt.show()
