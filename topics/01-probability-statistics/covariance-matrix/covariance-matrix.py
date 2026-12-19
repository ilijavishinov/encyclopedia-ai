"""Covariance & correlation matrices: how well can you estimate one?

Draws a sample from eight correlated variables, estimates the covariance matrix with and
without Ledoit-Wolf shrinkage, and compares matrices, eigenvalues and one pair of variables.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STRUCTURE = "factor"  # factor, blocks, chain, scales
STRENGTH = 0.6        # strength of dependence, 0 to 1
N = 20                # sample size
SHOW = "correlation"  # correlation, covariance
SHRINK = False        # use the Ledoit-Wolf estimate instead of the plain sample covariance
PAIR = (1, 2)         # the two variables in the scatter plot
SEED = 4
D = 8                 # number of variables


def true_covariance(structure, t):
    i, j = np.indices((D, D))
    shared = (1.5 * t)**2            # variance that comes from the common factor
    if structure == "factor":        # every variable = common factor + own noise of variance 1
        return shared + np.eye(D)
    if structure == "blocks":        # two groups of four, weakly linked
        return shared * np.where((i < 4) == (j < 4), 1, 0.3) + np.eye(D)
    if structure == "chain":         # correlation fades with the distance between the variables
        return (0.95 * t)**abs(i - j)
    correlation = np.where(i == j, 1, shared / (shared + 1))
    return (i + 1) * (j + 1) * correlation   # "scales": variable 8 has 64 times the variance of 1


def to_correlation(S):
    sd = np.sqrt(np.diag(S))
    return S / np.outer(sd, sd)


def sample_covariance(X):
    centred = X - X.mean(axis=0)
    return centred.T @ centred / (len(X) - 1)


def ledoit_wolf(X):
    """Blend the sample covariance with a sphere. The weight alpha is estimated from the data:
    sampling noise of the matrix divided by its distance from the sphere."""
    n = len(X)
    centred = X - X.mean(axis=0)
    S = centred.T @ centred / n
    sphere = np.trace(S) / D * np.eye(D)
    distance = ((S - sphere)**2).sum()
    products = centred[:, :, None] * centred[:, None, :]     # one D x D matrix per sample
    noise = ((products - S)**2).sum() / n**2
    alpha = min(noise / distance, 1)
    return (1 - alpha) * S + alpha * sphere, alpha


def eigenvalues(S):
    return np.linalg.eigvalsh(S)[::-1]


def condition_number(S):
    e = eigenvalues(S)
    return e[0] / e[-1] if e[-1] > 1e-9 * e[0] else np.inf


def ellipse(centre, S):
    """All points two standard deviations from the centre."""
    angle = np.linspace(0, 2 * np.pi, 200)
    values, vectors = np.linalg.eigh(S)
    circle = np.c_[np.cos(angle), np.sin(angle)]
    return (centre + 2 * circle * np.sqrt(np.maximum(values, 0)) @ vectors.T).T


# --- compute ------------------------------------------------------------
true = true_covariance(STRUCTURE, STRENGTH)
noise = np.random.default_rng(SEED).normal(size=(N, D))
X = noise @ np.linalg.cholesky(true).T       # independent noise -> variables with covariance `true`
sample = sample_covariance(X)
shrunk, alpha = ledoit_wolf(X)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["true", "estimate"], ["eig", "pair"]], figsize=(9, 8.6),
                             height_ratios=[1.15, 1], layout="constrained")
view = to_correlation if SHOW == "correlation" else np.asarray
limit = 1 if SHOW == "correlation" else true.max()
name = "Ledoit–Wolf estimate" if SHRINK else "sample estimate"
for key, S, title in [("true", true, f"true {SHOW}"),
                      ("estimate", shrunk if SHRINK else sample, f"{name} (n = {N})")]:
    M = view(S)
    ax[key].imshow(M, cmap="RdBu_r", vmin=-limit, vmax=limit)
    for (r, c), v in np.ndenumerate(M):
        text = f"{v:.2f}" if SHOW == "correlation" else f"{v:.3g}" if abs(v) < 10 else f"{v:.0f}"
        ax[key].text(c, r, text, ha="center", va="center", fontsize=7.5,
                     color="white" if abs(v) > 0.6 * limit else "k")
    ax[key].set_xticks(range(D), range(1, D + 1))
    ax[key].set_yticks(range(D), range(1, D + 1))
    ax[key].set_title(title)
    ax[key].grid(False)

rank = np.arange(1, D + 1)
series = [("true", true, "0.75"), ("sample", sample, "C1")] + [("Ledoit–Wolf", shrunk, "C2")] * SHRINK
width = 0.8 / len(series)
for i, (label, S, color) in enumerate(series):
    heights = np.maximum(eigenvalues(S), 10**-2.5)           # zero has no place on a log scale
    ax["eig"].bar(rank + (i - (len(series) - 1) / 2) * width, heights, width, color=color, label=label)
ax["eig"].set(title="eigenvalues (a missing bar means 0)", xlabel="rank", xticks=rank,
              yscale="log", ylim=(10**-2.5, 5 * max(eigenvalues(true)[0], eigenvalues(sample)[0])))
ax["eig"].legend(loc="upper right", ncols=3)

pair = [v - 1 for v in PAIR]
block = np.ix_(pair, pair)
ax["pair"].scatter(*X[:, pair].T, s=14, alpha=0.6, color="C0", label="samples")
ax["pair"].plot(*ellipse([0, 0], true[block]), "k--", label="true 2-sd ellipse")
ax["pair"].plot(*ellipse(X[:, pair].mean(axis=0), sample[block]), "C1", label="sample ellipse")
if SHRINK:
    ax["pair"].plot(*ellipse(X[:, pair].mean(axis=0), shrunk[block]), "C2", label="Ledoit–Wolf ellipse")
edge = 3.3 * np.sqrt(np.diag(true)[pair].max())
ax["pair"].set(xlabel=f"variable {PAIR[0]}", ylabel=f"variable {PAIR[1]}", xlim=(-edge, edge), ylim=(-edge, edge))
ax["pair"].legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.8)

print(f"structure '{STRUCTURE}', strength {STRENGTH}, n = {N}, Ledoit-Wolf alpha = {alpha:.3f}\n")
print(f"{'':<13}{f'corr{PAIR}':>13}{'condition number':>19}{'relative error':>17}")
for label, S in [("true", true), ("sample", sample), ("Ledoit-Wolf", shrunk)]:
    error = np.linalg.norm(S - true) / np.linalg.norm(true)
    print(f"{label:<13}{to_correlation(S)[block][0, 1]:13.3f}{condition_number(S):19.1f}{error:17.3f}")
plt.show()
