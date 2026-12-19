"""Bayesian neural networks.

Fits a small tanh network to data with a gap, in five ways: sampling the
weights (HMC, the reference), mean-field variational inference, MC dropout,
a deep ensemble and a Laplace approximation, and compares their uncertainty.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "HMC"         # method in the upper plot: HMC, variational, MC dropout, ensemble, Laplace
N = 24                 # training points
NOISE = 0.1            # noise standard deviation
DROPOUT = 0.1          # share of hidden units switched off (MC dropout)
SEED = 9

HIDDEN, HIDDEN_DROPOUT = 12, 50


def truth(x):
    return 0.9 * np.sin(3 * x) + 0.3 * x


def forward(theta, x, mask=1.0):
    """Outputs of S networks (rows of theta) at all x. Every parameter has a standard normal prior."""
    h = (theta.shape[1] - 1) // 3
    w, b, v = (theta[:, i * h:(i + 1) * h, None] for i in range(3))
    tanh = np.tanh(3 * (w * x + b))
    return 2 / np.sqrt(h) * (v * mask * tanh).sum(1) + theta[:, -1:], tanh, v


def gradient(theta, x, dout, mask=1.0):
    """Chain rule: turns d loss / d output (S x points) into d loss / d theta."""
    h = (theta.shape[1] - 1) // 3
    _, tanh, v = forward(theta, x, mask)
    back = dout[:, None, :] * mask * 2 / np.sqrt(h)
    db = 3 * back * v * (1 - tanh ** 2)
    return np.concatenate([(db * x).sum(2), db.sum(2), (back * tanh).sum(2), dout.sum(1)[:, None]], 1)


def energy(theta, mask=1.0):
    """Minus log posterior (up to a constant) and its gradient: squared error plus weight decay."""
    error = forward(theta, X, mask)[0] - Y
    value = 0.5 * (theta ** 2).sum(1) + 0.5 * (error ** 2).sum(1) / NOISE ** 2
    return value, theta + gradient(theta, X, error / NOISE ** 2, mask)


def adam(theta, grad_fn, steps, lr):
    m, s = np.zeros_like(theta), np.zeros_like(theta)
    for t in range(1, steps + 1):
        g = grad_fn(theta)
        m, s = 0.9 * m + 0.1 * g, 0.999 * s + 0.001 * g ** 2
        rate = lr * max(0.05, 1 - t / steps)
        theta = theta - rate * (m / (1 - 0.9 ** t)) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)
    return theta


def hmc(chains=16, warmup=300, draws=300):
    theta, step, kept = 0.5 * rng.normal(size=(chains, P)), 0.01, []
    u, g = energy(theta)
    for it in range(warmup + draws):
        p = rng.normal(size=theta.shape)
        q, gq, total = theta, g, u + 0.5 * (p ** 2).sum(1)
        for _ in range(rng.integers(15, 35)):              # leapfrog steps: roll along the energy surface
            p = p - 0.5 * step * gq
            q = q + step * p
            uq, gq = energy(q)
            p = p - 0.5 * step * gq
        accept = np.exp(np.minimum(0, total - uq - 0.5 * (p ** 2).sum(1)))
        take = rng.random(chains) < accept
        theta, u, g = np.where(take[:, None], q, theta), np.where(take, uq, u), np.where(take[:, None], gq, g)
        if it < warmup:
            step *= np.exp(0.1 * (accept.mean() - 0.8))    # tune the step size
        else:
            kept.append(theta)
    return forward(np.concatenate(kept), GRID)[0]


def variational():
    def grad(params):                                      # gradient of the negative ELBO, 4 samples
        mu, rho = params
        eps = rng.normal(size=(4, P))
        g = energy(mu + np.exp(rho) * eps)[1] - (mu + np.exp(rho) * eps)
        return np.stack([g.mean(0) + mu, (g * eps).mean(0) * np.exp(rho) + np.exp(2 * rho) - 1])
    mu, rho = adam(np.stack([0.5 * rng.normal(size=P), np.full(P, np.log(0.1))]), grad, 6000, 0.01)
    return forward(mu + np.exp(rho) * rng.normal(size=(300, P)), GRID)[0]


def mc_dropout():
    def mask(*shape):
        return (rng.random(shape) >= DROPOUT) / (1 - DROPOUT)
    start = 0.7 * rng.normal(size=(1, 3 * HIDDEN_DROPOUT + 1))
    theta = adam(start, lambda th: energy(th, mask(1, HIDDEN_DROPOUT, N))[1], 6000, 0.01)
    return forward(np.repeat(theta, 300, 0), GRID, mask(300, HIDDEN_DROPOUT, 1))[0]


def ensemble():
    return forward(adam(rng.normal(size=(8, P)), lambda th: energy(th)[1], 3000, 0.02), GRID)[0]


def laplace():
    best = adam(rng.normal(size=(1, P)), lambda th: energy(th)[1], 3000, 0.02)
    jac = [np.concatenate([gradient(best, x[None], np.ones((1, 1))) for x in xs]) for xs in (X, GRID)]
    cov = np.linalg.inv(np.eye(P) + jac[0].T @ jac[0] / NOISE ** 2)   # curvature at the best weights
    return forward(best, GRID)[0] + rng.multivariate_normal(np.zeros(P), cov, 2000) @ jac[1].T


# --- compute -----------------------------------------------------------
rng = np.random.default_rng(SEED)
P = 3 * HIDDEN + 1
GRID = np.linspace(-1.6, 1.6, 81)
X = np.where(np.arange(N) % 2, rng.uniform(-1.15, -0.4, N), rng.uniform(0.5, 1.1, N))
Y = truth(X) + NOISE * rng.normal(size=N)
METHODS = {"HMC": hmc, "variational": variational, "MC dropout": mc_dropout, "ensemble": ensemble, "Laplace": laplace}
curves = {name: fit() for name, fit in METHODS.items()}
print("epistemic sd     at the data   in the gap   outside")
for name, c in curves.items():
    sd = [c[:, np.abs(GRID - x).argmin()].std() for x in (-0.7, 0.08, 1.5)]
    print(f"{name:15s}{sd[0]:12.3f}{sd[1]:13.3f}{sd[2]:10.3f}")

# --- draw --------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), height_ratios=[1.6, 1], layout="constrained")
c = curves[METHOD]
mean, sd = c.mean(0), c.std(0)
total = np.hypot(sd, NOISE)
top.fill_between(GRID, mean - 2 * total, mean + 2 * total, color="C0", alpha=0.12, label="with noise (±2 sd)")
top.fill_between(GRID, mean - 2 * sd, mean + 2 * sd, color="C0", alpha=0.25, label="epistemic (±2 sd)")
top.plot(GRID, c[:: max(1, len(c) // 8)].T, color="C0", lw=0.7, alpha=0.6)
top.plot(GRID, mean, color="C0", lw=2.5, label=f"{METHOD}: mean")
top.plot(GRID, truth(GRID), "k:", lw=1.3, label="true function")
top.plot(X, Y, "ko", ms=4)
top.set(title=f"{METHOD}: the networks disagree where there are no data", ylim=(-2.6, 2.6), ylabel="y")
top.legend(loc="upper left", ncols=2)
for name, c in curves.items():
    bottom.plot(GRID, c.std(0), lw=2.5 if name == METHOD else 1.6, label=name)
bottom.plot(X, np.zeros(N), "k|", ms=10)
bottom.set(title="epistemic uncertainty of the five methods", xlabel="x", ylabel="sd",
           ylim=(-0.05, 1.3 * max(c.std(0).max() for c in curves.values())))
bottom.legend(ncols=5, loc="upper center", fontsize=9)
plt.show()
