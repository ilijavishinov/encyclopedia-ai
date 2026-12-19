"""Support vector machine, trained with sequential minimal optimization (SMO).

Finds the widest street between two classes. Only the points on or inside the street, the support
vectors, matter. A kernel lets the street curve.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KERNEL = "linear"    # linear, rbf, poly (degree 3)
LOG10_C = 0.5        # price of a margin violation, C = 10^this, -2 to 3
GAMMA = 3.0          # only for rbf: large = each point acts very locally, 0.1 to 50
DATASET = "gauss"    # gauss, moons, circles, xor
SEED = 46
TOLERANCE = 1e-3


def make_data(rng):
    """The page's toy datasets. Labels are -1 and +1."""
    n = 70 if DATASET == "gauss" else 90
    c, u = np.arange(n) % 2, rng.uniform(size=n)
    if DATASET == "gauss":
        X, noise = np.repeat(0.38 * (2 * c - 1)[:, None], 2, axis=1), 0.22
    elif DATASET == "moons":
        t, side = np.pi * u, 1 - 2 * c
        X, noise = 0.85 * np.c_[c + side * np.cos(t) - 0.5, 0.5 * c + side * np.sin(t) - 0.25], 0.1
    elif DATASET == "circles":
        radius, angle = np.where(c == 0, 0.8, 0.3), 2 * np.pi * u
        X, noise = np.c_[radius * np.cos(angle), radius * np.sin(angle)], 0.07
    else:
        X = rng.uniform(-0.9, 0.9, (n, 2))
        c, noise = (X[:, 0] * X[:, 1] < 0).astype(int), 0.03
        X = X + 0.05 * np.sign(X)
    return X + rng.normal(0, noise, X.shape), 2 * c - 1


def kernel(A, B):
    """Similarity of every row of A to every row of B."""
    if KERNEL == "linear":
        return A @ B.T
    if KERNEL == "poly":
        return (A @ B.T + 1) ** 3
    return np.exp(-GAMMA * ((A[:, None] - B[None]) ** 2).sum(axis=2))


def train(X, y, C, max_steps=200_000):
    """Solve the dual problem: find alpha with 0 <= alpha <= C and sum(alpha * y) = 0.

    Changing one alpha alone would break the sum, so every step moves two of them.
    """
    K = kernel(X, X)
    alpha = np.zeros(len(y))
    need = y.astype(float)                     # the b that each point asks for: y_i - sum_j alpha_j y_j K_ij
    for _ in range(max_steps):
        can_rise = np.where(y > 0, alpha < C, alpha > 0)      # points whose alpha * y may still go up
        can_fall = np.where(y > 0, alpha > 0, alpha < C)
        i = np.where(can_rise, need, -np.inf).argmax()        # the pair that disagrees most about b
        j = np.where(can_fall, need, np.inf).argmin()
        if need[i] - need[j] < TOLERANCE:
            break
        step = (need[i] - need[j]) / (K[i, i] + K[j, j] - 2 * K[i, j])          # best step without the limits
        step = min(step, C - alpha[i] if y[i] > 0 else alpha[i], alpha[j] if y[j] > 0 else C - alpha[j])
        alpha[i] += y[i] * step
        alpha[j] -= y[j] * step
        alpha[C - alpha < 1e-12 * C] = C       # exactly on the limit, despite rounding
        need -= step * (K[i] - K[j])
    return alpha, (need[i] + need[j]) / 2


def decision(x_new, alpha, b):
    """f(x): a weighted sum of similarities to the support vectors, plus the offset."""
    sv = alpha > 1e-6
    return kernel(x_new, X[sv]) @ (alpha[sv] * y[sv]) + b


# --- compute ------------------------------------------------------------
X, y = make_data(np.random.default_rng(SEED))
penalties = [10 ** (LOG10_C + shift) for shift in (-1, 0, 1)]     # for comparison: C / 10, C and 10 C
models = [train(X, y, C) for C in penalties]

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True, layout="constrained")
axis = np.linspace(-1.3, 1.3, 120)
plane = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
print(f"{DATASET}, {KERNEL} kernel, {len(y)} points")
for ax, C, (alpha, b) in zip(axes, penalties, models):
    f = decision(plane, alpha, b).reshape(120, 120)
    sv = alpha > 1e-6
    accuracy = np.mean(np.sign(decision(X, alpha, b)) == y)
    ax.imshow(np.clip(f, -2, 2), origin="lower", extent=(-1.3, 1.3) * 2, cmap="RdBu_r", vmin=-4, vmax=4,
              alpha=0.7)
    ax.contour(axis, axis, f, levels=[-1, 0, 1], colors="k", linewidths=[1.3, 2.4, 1.3],
               linestyles=["dashed", "solid", "dashed"])
    ax.scatter(*X[y > 0].T, s=24, color="C1", edgecolor="white", lw=0.5, zorder=3, label="class +1")
    ax.scatter(*X[y < 0].T, s=24, color="C0", edgecolor="white", lw=0.5, zorder=3, label="class −1")
    ax.scatter(*X[sv].T, s=85, facecolor="none", edgecolor="k", lw=1.2, zorder=3, label="support vectors")
    ax.grid(False)
    ax.set_title(f"C = {C:.3g}: {sv.sum()} support vectors")
    width = ""
    if KERNEL == "linear":
        w = X.T @ (alpha * y)                  # only a linear kernel has a weight vector in the plane
        width = f", margin width 2/|w| = {2 / np.linalg.norm(w):.3f}"
    print(f"C = {C:<7.3g} {sv.sum():>2} support vectors, training accuracy {accuracy:.1%}{width}")
ax.plot([], [], "k", lw=2.4, label="boundary f(x) = 0")
ax.plot([], [], "k--", lw=1.3, label="margins f(x) = ±1")
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=5)
plt.show()
