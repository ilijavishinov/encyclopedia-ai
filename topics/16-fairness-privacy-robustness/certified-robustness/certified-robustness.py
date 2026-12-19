"""Certified robustness: randomized smoothing.

A wiggly classifier votes on noisy copies of an input. The size of the majority proves how far
an attacker may move the input without changing the winner (Cohen, Rosenfeld & Kolter, 2019).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta, norm

# --- knobs (same as on the page) ---------------------------------------
SIGMA = 0.25             # size of the noise
VOTES = 1000             # noisy copies per prediction
SMOOTHNESS = 0.14        # kernel width of the original classifier: small = wiggly
POINT = (-0.88, 0.66)    # the input to certify
ALPHA = 0.001            # accepted risk that a certificate is wrong
SEED = 2

rng = np.random.default_rng(SEED)


def moons(n):
    """Two interleaved half circles, centred, with some noise."""
    y = np.arange(n) % 2
    t = rng.uniform(0, np.pi, n)
    X = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return 0.98 * (X - [0.5, 0.25]) + rng.normal(0, 0.14, (n, 2)), y


X, y = moons(140)
X_test, y_test = moons(240)
labels = np.where(rng.random(140) < 0.08, 1 - y, y) * 2 - 1      # 8% of the training labels are wrong


def kernel(A, B):
    return np.exp(-((A[:, None, :] - B[None, :, :])**2).sum(-1) / (2 * SMOOTHNESS**2))


alpha = np.linalg.solve(kernel(X, X) + 0.02 * np.eye(140), labels)


def original(P):
    """The original classifier f: 0 or 1. Far from all training points it copies the nearest one."""
    score = kernel(P, X) @ alpha
    nearest = ((P[:, None, :] - X[None, :, :])**2).sum(-1).argmin(axis=1)
    return np.where(abs(score) < 1e-3, y[nearest], score > 0).astype(int)


def certify(p, sigma, votes):
    """Winner of the vote and the radius inside which it cannot change (0 = no certificate)."""
    ones = original(p + rng.normal(0, sigma, (votes, 2))).sum()
    winner = int(ones * 2 >= votes)
    k = ones if winner else votes - ones
    p_low = beta.ppf(ALPHA, k, votes - k + 1)                     # Clopper-Pearson lower bound
    return winner, k / votes, max(0.0, sigma * norm.ppf(p_low))


# --- one point ------------------------------------------------------------
point = np.array(POINT)
winner, share, R = certify(point, SIGMA, VOTES)

# the true smoothed classifier, for comparison: average f over a fixed, very large cloud of noise
axis = np.linspace(-3.4, 3.4, 171)
step = axis[1] - axis[0]
grid = np.stack(np.meshgrid(axis, axis), -1)
f_map = original(grid.reshape(-1, 2)).reshape(171, 171)
bell = np.exp(-(axis[:, None] - axis[None, :])**2 / (2 * SIGMA**2))
bell /= bell.sum(axis=1, keepdims=True)
g_map = bell @ f_map @ bell.T                                     # share of class 1 around every grid point


def smallest_step(change):
    """Distance from the point to the nearest grid point where the answer is different."""
    return np.linalg.norm(grid[change] - point, axis=1).min()


# --- certified accuracy for several amounts of noise ------------------------
radii = np.linspace(0, 1, 60)
curves, votes = {}, min(VOTES, 1000)
for sigma in sorted({0.1, 0.25, 0.5, SIGMA}):
    results = [certify(p, sigma, votes) for p in X_test]
    safe = np.array([r if c == t else -1 for (c, _, r), t in zip(results, y_test)])
    curves[sigma] = [(safe > r).mean() for r in radii]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2), width_ratios=[1.35, 1], layout="constrained")
left.contourf(axis, axis, f_map, levels=[-0.5, 0.5, 1.5], colors=["C0", "C1"], alpha=0.22)
left.contour(axis, axis, g_map, levels=[0.5], colors="k", linewidths=2)
cloud = point + rng.normal(0, SIGMA, (400, 2))
left.scatter(*cloud.T, s=5, c=np.where(original(cloud) == 1, "C1", "C0"))
left.add_patch(plt.Circle(point, R, fill=False, color="C5", lw=3))
left.plot(*point, "o", color=f"C{winner}", mec="k", ms=10)
left.set(title="black: border of the smoothed classifier, green: certified circle", aspect="equal",
         xlim=(-2, 2), ylim=(-1.35, 1.35))
left.grid(False)
for (sigma, curve), color in zip(curves.items(), ["C3", "C2", "C6", "C0"]):
    right.plot(radii, curve, color=color, lw=3 if sigma == SIGMA else 1.6, label=f"σ = {sigma:g}")
right.axvline(R, color="C5", lw=1.5, label="radius of the point on the left")
right.set(title=f"test points proved right ({votes} votes each)",
          xlabel="size of the attack", ylabel="certified accuracy")
right.legend()

plain = np.mean(original(X_test) == y_test)
print(f"votes for the winner                  {share:.1%} of {VOTES}")
print(f"certified radius                      {R:.3f}")
print(f"true distance to the smoothed border  {smallest_step((g_map > 0.5) != winner):.3f}")
print(f"smallest step that fools the original {smallest_step(f_map != original(point[None])[0]):.3f}")
print(f"accuracy of the original              {plain:.1%}")
for sigma, curve in curves.items():
    print(f"σ = {sigma:<5g} proved right at size 0 / 0.1 / 0.3:  "
          + " / ".join(f"{np.interp(r, radii, curve):.0%}" for r in (0, 0.1, 0.3)))
plt.show()
