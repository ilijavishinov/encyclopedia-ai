"""Hyper-connections & mHC: how the product of stream-mixing matrices behaves over depth.

Each layer mixes n residual streams with an n x n matrix H_res. Unconstrained (plain hyper-connections) the product
of 60 such matrices drifts far from gain 1; projected onto doubly stochastic matrices with Sinkhorn (mHC) it stays at 1.
NumPy draws different random weights from the page, so the exact gains differ from the lab's; the drift and the bound do not.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N_STREAMS = 4     # streams n, 1 .. 8
DEPTH = 60        # layers L, 1 .. 120
SIGMA = 0.15      # mixing strength: raw weights are I + SIGMA * Gaussian noise, 0 .. 0.5
CONSTRAINT = "none"   # "none" (hyper-connections) or "sk" (Sinkhorn, mHC); both are plotted
ITERS = 20        # Sinkhorn iterations t, 1 .. 30
SHARP = 4         # toy choice: Sinkhorn sees exp(4 * raw), close to the identity at the start
SEED = 1


def sinkhorn(a, t):
    """Exponentiate, then alternately divide rows and columns by their sums."""
    m = np.exp(a)
    for _ in range(t):
        m = m / m.sum(axis=1, keepdims=True)
        m = m / m.sum(axis=0, keepdims=True)
    return m


def mixing_matrices(con, rng):
    raw = np.eye(N_STREAMS) + SIGMA * rng.standard_normal((DEPTH, N_STREAMS, N_STREAMS))
    return np.array([sinkhorn(SHARP * r, ITERS) for r in raw]) if con == "sk" else raw


def path(hs):
    """Forward gain (max abs row sum) and backward gain (max abs column sum) of the running product."""
    p, fwd, bwd = np.eye(N_STREAMS), [], []
    for h in hs:
        p = h @ p
        fwd.append(np.abs(p).sum(axis=1).max())
        bwd.append(np.abs(p).sum(axis=0).max())
    return p, np.array(fwd), np.array(bwd)


runs = {}
for con in ("none", "sk"):
    hs = mixing_matrices(con, np.random.default_rng(SEED))   # same raw weights for both
    runs[con] = (hs, *path(hs))

layers = np.arange(1, DEPTH + 1)
fig = plt.figure(figsize=(11, 4.6), layout="constrained")
gs = fig.add_gridspec(2, 3)
ax = fig.add_subplot(gs[:, :2])
for con, col, name in (("none", "C7", "none (hyper-connections)"), ("sk", "C2", "Sinkhorn (mHC)")):
    _, _, fwd, bwd = runs[con]
    ax.semilogy(layers, fwd, color=col, lw=2.2, label=f"forward gain, {name}")
    ax.semilogy(layers, bwd, color=col, lw=1.6, ls="--", label=f"backward gain, {name}")
ax.axhline(1, color="0.6", lw=1)
ax.set(xlabel="layer", ylabel="gain of the product (log scale)", title=f"{N_STREAMS} streams, mixing strength {SIGMA}")
ax.legend(fontsize=8)

hs, p, fwd, bwd = runs[CONSTRAINT]
for k, (m, title) in enumerate(((hs[-1], f"H_res of layer {DEPTH}"), (p, f"product of all {DEPTH}"))):
    a = fig.add_subplot(gs[k, 2])
    lim = np.abs(m).max()
    a.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim)
    if N_STREAMS <= 5:
        for (i, j), v in np.ndenumerate(m):
            a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    a.set(title=f"{title} ({CONSTRAINT})", xticks=[], yticks=[])
    a.grid(False)

for con in ("none", "sk"):
    hs_c, p_c, f_c, b_c = runs[con]
    s = np.linalg.svd(p_c, compute_uv=False)
    print(f"{con:4s}: forward gain at layer {DEPTH} = {f_c[-1]:.3f} (max {f_c.max():.3f}), backward = {b_c[-1]:.3f}, "
          f"singular values of the product {s.max():.3g} .. {s.min():.3g}")
row_err = np.abs(runs["sk"][0].sum(axis=2) - 1).max()
print(f"Sinkhorn with {ITERS} iterations: worst row-sum error of one layer = {row_err:.3g} (columns are exact)")
plt.show()
