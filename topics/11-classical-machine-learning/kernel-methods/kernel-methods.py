"""Kernel methods & the kernel trick.

Fits a linear classifier in a feature space that is never computed, only through
the table of similarities between examples, and then looks inside that space.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "circles"  # circles, xor, moons
KERNEL = "quad"      # lin: a·b, quad: (a·b)^2, cub: (a·b + 1)^3, rbf: exp(-GAMMA |a - b|^2)
GAMMA = 3.2          # width parameter of the RBF kernel
PENALTY = 0.01       # ridge penalty lambda
N = 90
A, B = np.array([0.45, 0.35]), np.array([0.20, 0.75])  # the two probe points
SEED = 4

rng = np.random.default_rng(SEED)


def make_data(n):
    y = np.arange(n) % 2
    if DATASET == "circles":
        angle, r = rng.uniform(0, 2 * np.pi, n), np.where(y == 0, 0.8, 0.3)
        X = np.c_[r * np.cos(angle), r * np.sin(angle)] + rng.normal(0, 0.06, (n, 2))
    elif DATASET == "moons":
        t = rng.uniform(0, np.pi, n)
        x1 = np.where(y == 0, np.cos(t), 1 - np.cos(t))
        x2 = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
        X = 0.85 * np.c_[x1 - 0.5, x2 - 0.25] + rng.normal(0, 0.1, (n, 2))
    else:
        corner = rng.uniform(-0.9, 0.9, (n, 2))
        X = corner + 0.05 * np.sign(corner) + rng.normal(0, 0.03, (n, 2))
        y = (corner.prod(axis=1) <= 0).astype(int)
    order = np.argsort(y, kind="stable")   # sort by class, so the Gram matrix shows blocks
    return X[order], y[order]


def kernel(P, Q):
    """Similarity of every row of P with every row of Q, straight from the raw inputs."""
    dots = P @ Q.T
    if KERNEL == "lin":
        return dots
    if KERNEL == "quad":
        return dots**2
    if KERNEL == "cub":
        return (dots + 1) ** 3
    return np.exp(-GAMMA * ((P**2).sum(1)[:, None] + (Q**2).sum(1) - 2 * dots))


def features(x):
    """The long way round: the explicit features whose dot product equals the kernel."""
    x1, x2 = x
    if KERNEL == "lin":
        return x
    if KERNEL == "quad":
        return np.array([x1**2, np.sqrt(2) * x1 * x2, x2**2])
    fact = np.cumprod([1, *range(1, 9)]).astype(float)
    top = 3 if KERNEL == "cub" else 8      # the RBF kernel has infinitely many: stop at degree 8
    powers = [(i, j) for i in range(top + 1) for j in range(top + 1 - i)]
    if KERNEL == "cub":
        return np.array([np.sqrt(6 / (fact[i] * fact[j] * fact[3 - i - j])) * x1**i * x2**j for i, j in powers])
    return np.exp(-GAMMA * x @ x) * np.array(
        [np.sqrt((2 * GAMMA) ** (i + j) / (fact[i] * fact[j])) * x1**i * x2**j for i, j in powers])


# --- fit: kernel ridge classifier on labels -1 and +1 -------------------
X, y = make_data(N)
X_test, y_test = make_data(2000)
K = kernel(X, X)
alpha = np.linalg.solve(K + 1 + PENALTY * np.eye(N), 2 * y - 1)  # "+ 1" is a constant feature: the offset


def decide(points):
    return (kernel(points, X) + 1) @ alpha


# the best 3-D view of feature space comes from the top eigenvectors of K
values, vectors = np.linalg.eigh(K)
values, vectors = np.maximum(values[::-1], 0), vectors[:, ::-1]
usable = values[:3] > 1e-9 * values[0]


def embed(points):
    return np.where(usable, kernel(points, X) @ vectors[:, :3] / np.sqrt(np.where(usable, values[:3], 1)), 0)


# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8), layout="constrained")
plane, space = fig.add_subplot(2, 2, 1), fig.add_subplot(2, 2, 2, projection="3d")
gram, spectrum = fig.add_subplot(2, 2, 3), fig.add_subplot(2, 2, 4)

g = np.linspace(-1.2, 1.2, 150)
score = decide(np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)).reshape(150, 150)
plane.imshow(score, origin="lower", extent=(-1.2, 1.2, -1.2, 1.2), cmap="RdBu_r", vmin=-2, vmax=2, alpha=0.5)
plane.contour(g, g, score, levels=[0], colors="k", linewidths=2)
for c in (0, 1):
    plane.scatter(*X[y == c].T, s=22, color=f"C{c}", edgecolor="white", lw=0.5, label=f"class {c}")
for name, p in (("A", A), ("B", B)):
    plane.plot(*p, "ko", ms=9, mfc="none", mew=2)
    plane.annotate(name, p, xytext=(8, 6), textcoords="offset points", weight="bold")
plane.set_title("input space: curved boundary")
plane.grid(False)
plane.legend(loc="lower right")

line = np.linspace(-0.85, 0.85, 25)
for c in np.linspace(-0.85, 0.85, 9):     # the flat grid of inputs, lifted into feature space
    for P in (np.c_[np.full(25, c), line], np.c_[line, np.full(25, c)]):
        space.plot(*embed(P)[:, [1, 2, 0]].T, color="0.6", lw=0.6)
Z = embed(X)
for c in (0, 1):
    space.scatter(*Z[y == c][:, [1, 2, 0]].T, s=18, color=f"C{c}")
space.set_title("feature space (best 3-D view)")
space.view_init(18, -60)
space.set(xticklabels=[], yticklabels=[], zticklabels=[])

limit = abs(K).max()
gram.imshow(K, cmap="PiYG", vmin=-limit, vmax=limit)
gram.set_title("Gram matrix, sorted by class")
gram.grid(False)
shown = values[:14] > 1e-6
spectrum.bar(np.arange(1, 15)[shown], values[:14][shown], color="C2")
spectrum.set(title="eigenvalues of the Gram matrix", xlabel="number", yscale="log", xlim=(0.3, 14.7), ylim=(1e-3, None))

accuracy = [np.mean((decide(P) > 0) == t) for P, t in ((X, y), (X_test, y_test))]
print(f"k(A, B) directly        {kernel(A[None], B[None])[0, 0]:.4f}")
print(f"phi(A)·phi(B)           {features(A) @ features(B):.4f}  using {len(features(A))} features")
print(f"non-zero eigenvalues    {(values > 1e-9 * values[0]).sum()} of {N}")
print(f"training accuracy       {accuracy[0]:.1%}")
print(f"test accuracy           {accuracy[1]:.1%}")
plt.show()
