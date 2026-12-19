"""One-class SVM & SVDD: a boundary around normal data.

Solves the dual problem with a small SMO optimiser, draws the fence around a banana-shaped
cloud, and checks the nu-property: share outside <= nu <= share of support vectors.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "banana"     # banana, two, blob
KERNEL = "rbf"         # rbf (one-class SVM = SVDD) or ball (SVDD without a kernel)
NU = 0.1               # share of training points that may stay outside
GAMMA = 4.0            # kernel width: larger = tighter fence
ANOMALIES = 6          # hidden in the training data
SEED = 3


def make_data(rng, n=100):
    if DATASET == "banana":
        t = np.pi * rng.uniform(0.05, 0.95, n)
        X = np.c_[0.85 * np.cos(t), 1.1 * np.sin(t) - 0.65] + rng.normal(0, 0.07, (n, 2))
    elif DATASET == "two":
        X = rng.choice([-1, 1], n)[:, None] * [0.55, 0.3] + rng.normal(0, 0.14, (n, 2))
    else:
        X = rng.normal(0, 0.28, (n, 2))
    bad = []
    while len(bad) < ANOMALIES:
        p = rng.uniform([-1.2, -1], [1.2, 1])
        if ((X - p) ** 2).sum(1).min() > 0.07:
            bad.append(p)
    return np.vstack([X, np.reshape(bad, (-1, 2))]), np.arange(n + ANOMALIES) >= n


def kernel(A, B):
    return np.exp(-GAMMA * ((A[:, None] - B) ** 2).sum(-1)) if KERNEL == "rbf" else A @ B.T


def solve(Q, nu, tol=1e-5):
    """Minimise a'Qa/2 - diag(Q)'a/2 with 0 <= a <= 1/(nu n), sum(a) = 1.

    SMO: repeatedly move weight between the two points that violate optimality most.
    (For the RBF kernel the linear term is constant, so this is also the one-class SVM.)
    """
    n = len(Q)
    cap = 1 / (nu * n)
    a = np.clip(1 - cap * np.arange(n), 0, cap)          # start: fill the first nu*n points
    grad = Q @ a - np.diag(Q) / 2
    for _ in range(20000):
        i = np.where(a < cap - 1e-12, grad, np.inf).argmin()      # should get more weight
        j = np.where(a > 1e-12, grad, -np.inf).argmax()           # should give weight away
        if grad[j] - grad[i] < tol:
            break
        step = (grad[j] - grad[i]) / max(Q[i, i] + Q[j, j] - 2 * Q[i, j], 1e-12)
        step = min(step, cap - a[i], a[j])
        a[i] += step
        a[j] -= step
        grad += step * (Q[i] - Q[j])
    on_fence = (a > 1e-8) & (a < cap - 1e-8)
    if on_fence.any():
        rho = grad[on_fence].mean()
    else:
        rho = (grad[a >= cap - 1e-8].max() + grad[a <= 1e-8].min()) / 2
    outside = (a >= cap - 1e-8) & (grad < rho - 1e-4)
    return a, rho, outside


# --- compute ------------------------------------------------------------
X, bad = make_data(np.random.default_rng(SEED))
Q = kernel(X, X)
a, rho, outside = solve(Q, NU)
support = a > 1e-8
nus = np.linspace(0.02, 0.6, 20)
fits = [solve(Q, v) for v in nus]

g = np.linspace(-1.35, 1.35, 180), np.linspace(-1.15, 1.15, 150)
grid = np.stack(np.meshgrid(*g), -1).reshape(-1, 2)
self_term = np.ones(len(grid)) if KERNEL == "rbf" else (grid**2).sum(1)
score = (kernel(grid, X[support]) @ a[support] - self_term / 2 - rho).reshape(150, 180)     # >= 0: normal

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.8), width_ratios=[1.35, 1], layout="constrained")
left.contourf(*g, score, levels=[0, np.inf], colors=["#dcebfb"])
left.contour(*g, score, levels=[0], colors="k", linewidths=1.8)
fence = support & ~outside
for mask, colour, size, name in [(~support, "C0", 12, "inside"), (fence, "C3", 30, "support vector on the fence"),
                                 (outside, "C7", 30, "left outside")]:
    left.scatter(*X[mask].T, s=size, color=colour, label=name)
left.scatter(*X[bad].T, s=110, facecolor="none", edgecolor="k", label="real anomaly")
left.set(title=f"{KERNEL}, nu = {NU}" + (f", gamma = {GAMMA}" if KERNEL == "rbf" else ""), aspect="equal")
left.legend(loc="lower center", ncols=2)
right.plot(nus, [(f[0] > 1e-8).mean() for f in fits], color="C3", label="support vectors")
right.plot(nus, nus, color="0.5", ls="--", label="nu itself")
right.plot(nus, [f[2].mean() for f in fits], color="C7", label="left outside")
right.axvline(NU, color="k", ls=":", lw=1)
right.set(title="the nu-property", xlabel="nu", ylabel="share of training points", ylim=(0, None))
right.legend()

print(f"left outside {outside.mean():.1%}  <=  nu {NU:.0%}  <=  support vectors {support.mean():.1%}")
print(f"anomalies caught: {(outside & bad).sum()} of {bad.sum()}")
print(f"normal points rejected: {(outside & ~bad).sum()} of {(~bad).sum()}")
assert all(f[2].mean() <= v <= (f[0] > 1e-8).mean() + 1e-9 for f, v in zip(fits, nus))     # holds for every nu
plt.show()
