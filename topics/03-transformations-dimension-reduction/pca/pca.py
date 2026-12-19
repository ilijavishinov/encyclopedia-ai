"""Principal component analysis (PCA).

Finds the directions in which a 2-D cloud spreads most, from its covariance
matrix, and compares them with a trial direction that you choose.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SIGMA_1 = 1.6        # spread along the main axis of the cloud
SIGMA_2 = 0.5        # spread across it
ROTATION = 30        # degrees
SCALE_X = 1.0        # stretch the x-axis, e.g. metres -> feet
PHI = 100            # trial direction in degrees
N = 120
STANDARDIZE = False  # divide every feature by its standard deviation first
SEED = 0


def unit(degrees):
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])


def principal_components(X):
    """Eigenvectors of the covariance matrix, largest variance first. X must be centred."""
    cov = X.T @ X / len(X)
    variances, directions = np.linalg.eigh(cov)      # ascending order
    directions = directions * np.where(directions[0] < 0, -1, 1)   # v and -v are the same axis: point right
    return cov, variances[::-1], directions[:, ::-1]


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
rotate = np.array([unit(ROTATION), unit(ROTATION + 90)])          # rows: the two axes of the cloud
X = rng.normal(size=(N, 2)) * [SIGMA_1, SIGMA_2] @ rotate * [SCALE_X, 1]
X = X - X.mean(0)
if STANDARDIZE:
    X = X / X.std(0)
cov, variances, directions = principal_components(X)
pc1_angle = np.degrees(np.arctan2(directions[1, 0], directions[0, 0])) % 180

w = unit(PHI)
coordinate = X @ w                          # position of every point along the trial direction
projected = np.outer(coordinate, w)         # the same points back in 2-D, now all on the line
captured = w @ cov @ w                      # equals coordinate.var()
residual = ((X - projected)**2).sum(1).mean()

angles = np.arange(181)
variance_at = np.array([unit(a) @ cov @ unit(a) for a in angles])
total = variances.sum()

# --- draw ---------------------------------------------------------------
fig, (ax, curve) = plt.subplots(2, 1, figsize=(8, 8.5), height_ratios=[2.3, 1], layout="constrained")
for point, shadow in zip(X, projected):
    ax.plot(*np.c_[point, shadow], color="C1", lw=0.8, alpha=0.6)
ax.axline((0, 0), w, color="C1", lw=2, label=f"trial direction φ = {PHI}° and projections")
ax.scatter(*projected.T, s=8, color="C1")
ax.scatter(*X.T, s=18, color="C0", alpha=0.85, label="data (centred)")
for k, color in enumerate(["C2", "C6"]):
    tip = 2 * np.sqrt(max(variances[k], 0)) * directions[:, k]
    ax.annotate("", tip, (0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=3.5, shrinkA=0, shrinkB=0))
    ax.plot([], [], color=color, lw=3.5, label=f"PC{k + 1}, length 2√λ = {np.linalg.norm(tip):.2f}")
half = 1.1 * abs(X).max()
ax.set(xlim=(-1.3 * half, 1.3 * half), ylim=(-half, half), aspect="equal",
       xlabel="feature 1", ylabel="feature 2")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncols=2)

curve.plot(angles, variance_at, color="C1", lw=2.5, label="captured: variance along φ")
curve.plot(angles, total - variance_at, color="0.5", ls="--", label="lost: mean squared distance to the line")
curve.axvline(pc1_angle, color="C2", ls="--", label=f"PC1 at {pc1_angle:.1f}°")
curve.plot(PHI, captured, "o", color="C1", ms=8)
curve.set(xlabel="direction φ (degrees)", ylabel="variance", xlim=(0, 180), ylim=(0, None),
          xticks=[0, 45, 90, 135, 180])
curve.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)

print(f"lambda 1, lambda 2     {variances[0]:.3f}, {variances[1]:.3f}")
print(f"PC1 explains           {variances[0] / total:.1%} of the variance")
print(f"PC1 angle              {pc1_angle:.1f} degrees")
print(f"variance along phi     {captured:.3f}")
print(f"mean squared residual  {residual:.3f}")
print(f"sum of these two       {captured + residual:.3f}   (always lambda 1 + lambda 2)")
s = np.linalg.svd(X, compute_uv=False)
print(f"same from the SVD      {s[0]**2 / N:.3f}, {s[1]**2 / N:.3f}   (singular values squared / n)")
plt.show()
