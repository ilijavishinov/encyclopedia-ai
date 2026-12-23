"""MMD & kernel two-sample tests (with HSIC).

Two 2-D samples are compared by the distance between their average kernel bumps (the MMD), with a permutation
null, the witness function and the power over repeated samples. The "hsic" setting tests independence instead.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SCENARIO = "spread"   # "same", "mean", "spread", "shape" (a ring), "hsic" (y depends on x without correlation)
SIZE = 0.5            # size of the difference, 0 .. 1
N = 100               # points per sample
BANDWIDTH = 1.0       # sigma as a multiple of the median distance (the page goes from 1/16 to 16)
KERNEL = "rbf"        # "rbf" (Gaussian) or "linear" (compares means only)
SHUFFLES = 300        # permutations for the shown test
REPEATS = 100         # new samples for the power estimate (100 shuffles each)
SEED = 1


def sample(rng):
    if SCENARIO == "hsic":                       # pairs (x, y): a noisy parabola, zero correlation
        x = rng.normal(size=(N, 1))
        return x, SIZE * (x**2 - 1) / np.sqrt(2) + np.sqrt(1 - SIZE**2) * rng.normal(size=(N, 1))
    X, Y = rng.normal(size=(N, 2)), rng.normal(size=(N, 2))
    if SCENARIO == "mean":
        Y[:, 0] += SIZE
    elif SCENARIO == "spread":
        Y *= 1 + SIZE
    elif SCENARIO == "shape":                    # part of the points on a ring: mean 0, covariance I
        t = rng.uniform(0, 2 * np.pi, N)
        Y = SIZE * np.sqrt(2) * np.column_stack([np.cos(t), np.sin(t)]) + np.sqrt(1 - SIZE**2) * Y
    return X, Y


def gram(A, B, sigma):
    if KERNEL == "linear":
        return A @ B.T
    return np.exp(-((A[:, None] - B[None]) ** 2).sum(-1) / (2 * sigma**2))


def median_dist(Z):
    d = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))
    return np.median(d[np.triu_indices(len(Z), 1)])


def mmd2(K, groups):
    """Unbiased MMD² for each row of 0/1 group labels (1 = first sample); K has a zero diagonal."""
    a, b = groups, 1 - groups
    m, n = a.sum(1), b.sum(1)
    within_1 = np.einsum("bi,ij,bj->b", a, K, a) / (m * (m - 1))
    within_2 = np.einsum("bi,ij,bj->b", b, K, b) / (n * (n - 1))
    across = np.einsum("bi,ij,bj->b", a, K, b) / (m * n)
    return within_1 + within_2 - 2 * across


def test(X, Y, rng, shuffles):
    """Observed statistic, permutation null and p-value."""
    if SCENARIO == "hsic":
        sx, sy = BANDWIDTH * median_dist(X), BANDWIDTH * median_dist(Y)
        H = np.eye(N) - 1 / N
        Kc, Lm = H @ gram(X, X, sx) @ H, gram(Y, Y, sy)
        stat = lambda p: (Kc * Lm[np.ix_(p, p)]).sum() / N**2          # shuffle the partners of x
        obs, null = stat(np.arange(N)), np.array([stat(rng.permutation(N)) for _ in range(shuffles)])
        sigma = (sx, sy)
    else:
        Z = np.vstack([X, Y])
        sigma = BANDWIDTH * median_dist(Z)
        K = gram(Z, Z, sigma)
        np.fill_diagonal(K, 0)                    # leave out each point's similarity with itself
        labels = np.r_[np.ones(N), np.zeros(N)]
        obs = mmd2(K, labels[None])[0]
        null = mmd2(K, np.array([rng.permutation(labels) for _ in range(shuffles)]))
    return obs, null, (1 + (null >= obs).sum()) / (1 + shuffles), sigma


rng = np.random.default_rng(SEED)
X, Y = sample(rng)
obs, null, p, sigma = test(X, Y, rng, SHUFFLES)
power = np.mean([test(*sample(rng), rng, 100)[2] <= 0.05 for _ in range(REPEATS)])

# witness function on a grid: where the second sample (or the observed pairs) is denser
gx, gy = np.meshgrid(np.linspace(-5, 5, 160), np.linspace(-3.8, 3.8, 120))
if SCENARIO == "hsic":
    gx, gy = np.meshgrid(np.linspace(-3.5, 3.5, 140), np.linspace(-2.8, 3.8, 130))
    kx, ky = gram(gx.reshape(-1, 1), X, sigma[0]), gram(gy.reshape(-1, 1), Y, sigma[1])
    w = (kx * ky).mean(1) - kx.mean(1) * ky.mean(1)       # joint minus product of the marginals
else:
    G = np.column_stack([gx.ravel(), gy.ravel()])
    w = gram(G, Y, sigma).mean(1) - gram(G, X, sigma).mean(1)
w = w.reshape(gx.shape)

# --- draw ---------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.3, 1], layout="constrained")
lim = np.abs(w).max()
ax.contourf(gx, gy, w, levels=np.linspace(-lim, lim, 21), cmap="RdBu_r")
if SCENARIO == "hsic":
    ax.scatter(X[:, 0], Y[:, 0], s=12, color="k", label="observed pairs (x, y)")
    ax.set(xlabel="x", ylabel="y", title="witness: red = more pairs than independence predicts")
else:
    ax.scatter(*X.T, s=12, color="C0", edgecolor="w", lw=0.4, label="sample 1")
    ax.scatter(*Y.T, s=12, color="C1", edgecolor="w", lw=0.4, label="sample 2")
    ax.set(xlabel="feature 1", ylabel="feature 2", title="witness: red = sample 2 denser, blue = sample 1")
ax.set(xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()))
ax.set_aspect("equal")
ax.grid(False)
ax.legend(loc="upper right")

name = "HSIC" if SCENARIO == "hsic" else "MMD²"
bx.hist(null, bins=36, color="0.6", label=f"{SHUFFLES} label shuffles")
bx.axvline(obs, color="C3", lw=2.5, label=f"observed, p = {p:.3f}")
bx.set(xlabel=name, ylabel="count", title=f"permutation null; power over {REPEATS} repeats = {power:.0%}")
bx.legend()

print(f"setting        {SCENARIO}, size {SIZE}, n {N}, kernel {KERNEL}, bandwidth x{BANDWIDTH}")
print(f"{name:<15}{obs:.4f}")
print(f"p-value        {p:.3f}")
print(f"power          {power:.0%} (alpha = 0.05, {REPEATS} repeats)")
plt.show()
