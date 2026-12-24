"""Edge of stability: gradient descent drives the sharpness up to 2 / learning rate.

Trains a small tanh network on 16 points of sin(3x) with full-batch gradient descent and measures the
sharpness (the largest Hessian eigenvalue) by power iteration with finite-difference Hessian-vector products.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LR = 0.1          # 0.02, 0.05, 0.1, 0.2, 0.3, 0.5 or 0.8
STEPS = 3000      # 1000, 3000 or 6000
SGD = False       # True: 4 random points per step instead of all 16
WARMUP = False    # True: learning rate rises linearly over the first 1000 steps
SEED = 3
SIZES = [1, 8, 8, 8, 1]
EVERY = 10        # measure the sharpness every 10 steps

rng = np.random.default_rng(SEED)
X = np.linspace(-1, 1, 16)[:, None]
Y = np.sin(3 * X[:, 0])
shapes = [(a, b) for a, b in zip(SIZES[:-1], SIZES[1:])]
theta = np.concatenate([np.r_[rng.normal(0, 1 / np.sqrt(a), a * b), np.zeros(b)] for a, b in shapes])


def unpack(th):
    out, i = [], 0
    for a, b in shapes:
        out.append((th[i:i + a * b].reshape(a, b), th[i + a * b:i + a * b + b]))
        i += a * b + b
    return out


def loss_grad(th, idx):
    """Half the mean squared error on the points idx, and its gradient (backpropagation)."""
    layers, acts = unpack(th), [X[idx]]
    for k, (W, b) in enumerate(layers):
        z = acts[-1] @ W + b
        acts.append(np.tanh(z) if k < len(layers) - 1 else z)
    r = acts[-1][:, 0] - Y[idx]
    d, grads = (r / len(idx))[:, None], []
    for k in reversed(range(len(layers))):
        W, _ = layers[k]
        grads.append(np.r_[(acts[k].T @ d).ravel(), d.sum(axis=0)])
        d = (d @ W.T) * (1 - acts[k] ** 2)
    return 0.5 * np.mean(r ** 2), np.concatenate(grads[::-1])


def sharpness(th, u, iters, eps=1e-4):
    """Power iteration: u <- H u / |H u|, with H u = (grad(th + eps u) - grad(th - eps u)) / (2 eps)."""
    lam = 0.0
    for _ in range(iters):
        hu = (loss_grad(th + eps * u, ALL)[1] - loss_grad(th - eps * u, ALL)[1]) / (2 * eps)
        lam = u @ hu
        u = hu / np.linalg.norm(hu)
    return lam, u


def unit(v): return v / np.linalg.norm(v)


ALL = np.arange(16)
lr_at = lambda t: LR * (min(1.0, (t + 1) / 1000) if WARMUP else 1.0)
u = unit(rng.normal(size=theta.size))
lam, u = sharpness(theta, u, 40)
losses, sharp = [loss_grad(theta, ALL)[0]], [(0, lam)]
for t in range(1, STEPS + 1):
    idx = rng.choice(16, 4, replace=False) if SGD else ALL
    theta = theta - lr_at(t - 1) * loss_grad(theta, idx)[1]
    loss = loss_grad(theta, ALL)[0]
    if not np.isfinite(loss) or loss > 1e6:
        print(f"diverged at step {t}")
        break
    losses.append(loss)
    if t % EVERY == 0:
        lam, u = sharpness(theta, u, 10)
        if t % 50 == 0:                          # fresh start: the warm start can stick to the 2nd eigenvalue
            lam2, v = sharpness(theta, unit(rng.normal(size=theta.size)), 30)
            if lam2 > lam:
                lam, u = lam2, v
        sharp.append((t, lam))

ts, ss = np.array(sharp).T
threshold = 2 / np.array([lr_at(t) for t in ts])
crossed = ts[np.argmax(ss >= threshold)] if np.any(ss >= threshold) else None

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
axes[0].semilogy(losses, color="C0", lw=1)
axes[0].set(xlabel="step", ylabel="training loss", title="loss: falls, but not monotonically")
axes[1].plot(ts, ss, color="C1", lw=1.8, label="sharpness (top Hessian eigenvalue)")
axes[1].plot(ts, threshold, color="C7", ls="--", label="2 / learning rate")
axes[1].set_ylim(0, min(3 * 2 / LR, 1.1 * max(ss.max(), 2 / LR)))
axes[1].set(xlabel="step", ylabel="sharpness", title="progressive sharpening, then the edge")
axes[1].legend(loc="lower right")
grid = np.linspace(-1.1, 1.1, 200)[:, None]
h = grid
for k, (W, b) in enumerate(unpack(theta)):
    h = h @ W + b
    h = np.tanh(h) if k < len(SIZES) - 2 else h
axes[2].plot(grid, np.sin(3 * grid), color="0.6", ls=":", label="sin 3x")
axes[2].plot(grid, h, color="C2", lw=2, label="network")
axes[2].scatter(X, Y, color="k", s=14, zorder=3, label="16 training points")
axes[2].set(xlabel="input x", ylabel="output", title="the fit")
axes[2].legend(loc="upper left")

print(f"2/eta = {2 / LR:.2f}; sharpness at the start {ss[0]:.2f}")
print(f"sharpness first reaches 2/eta at step {crossed}; largest value {ss.max():.2f}")
tail = ss[ts >= ts[-1] - 1000]
print(f"last 1000 steps: sharpness {tail.min():.2f} .. {tail.max():.2f}; final loss {losses[-1]:.2e}")
plt.show()
