"""Representation similarity: CKA, CCA, SVCCA and Procrustes on the same inputs.

Representation B is A after a chosen change (and a random rotation of the neurons); six scores say how similar they
are. Then two small networks are trained on the same spiral from different random starts and compared layer by layer.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CHANGE = "rot"     # "rot" rotation + rescaling, "stretch", "warp" (tanh), "noise", "unrel" (different inputs)
STRENGTH = 0.5     # 0 ... 1
N = 200            # number of inputs (12 ... 400)
HEATMAP = "lcka"   # metric for the layer heatmap: "lcka", "rcka", "cca", "proc", "neuron"
SEED = 11          # numpy draws differ from the page's, so exact scores differ a little

P, SCALES = 10, np.array([3, 2, 1, 0.5])
rng = np.random.default_rng(SEED)


def center(X):
    return X - X.mean(0)


def lin_cka(X, Y):
    X, Y = center(X), center(Y)
    return np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y))


def rbf_cka(X, Y):
    """CKA of RBF kernels (bandwidth 0.8 x median distance): HSIC(K, L) / sqrt(HSIC(K, K) HSIC(L, L))."""
    def kernel(X):
        D = ((X[:, None] - X[None]) ** 2).sum(-1)
        s2 = 0.8 ** 2 * np.median(D[D > 0])
        K = np.exp(-D / (2 * s2))
        return K - K.mean(0) - K.mean(1)[:, None] + K.mean()          # H K H
    K, Lm = kernel(X), kernel(Y)
    return (K * Lm).sum() / np.sqrt((K * K).sum() * (Lm * Lm).sum())


def inv_sqrt(C):
    w, V = np.linalg.eigh(C)
    return V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-10 * w.max()))) @ V.T


def cca(X, Y):
    """Canonical correlations: singular values of Cxx^-1/2 Cxy Cyy^-1/2."""
    X, Y = center(X), center(Y)
    rho = np.linalg.svd(inv_sqrt(X.T @ X) @ X.T @ Y @ inv_sqrt(Y.T @ Y), compute_uv=False)
    return np.minimum(rho[:min(X.shape[1], Y.shape[1])], 1)


def top_pcs(X, frac=0.99):
    X = center(X)
    w, V = np.linalg.eigh(X.T @ X)
    w, V = w[::-1], V[:, ::-1]
    k = np.searchsorted(np.cumsum(np.maximum(w, 0)) / np.maximum(w, 0).sum(), frac) + 1
    return X @ V[:, :k]


def procrustes(X, Y):
    """Nuclear norm of X^T Y after centring and scaling both to unit Frobenius norm (1 = same up to rotation)."""
    X, Y = center(X), center(Y)
    return np.linalg.svd((X / np.linalg.norm(X)).T @ (Y / np.linalg.norm(Y)), compute_uv=False).sum()


def neuron_r(X, Y):
    p = min(X.shape[1], Y.shape[1])
    X, Y = center(X)[:, :p], center(Y)[:, :p]
    den = np.sqrt((X ** 2).sum(0) * (Y ** 2).sum(0))
    return np.mean(np.where(den > 0, (X * Y).sum(0) / np.where(den > 0, den, 1), 0))


METRICS = {"neuron-by-neuron r": neuron_r, "linear CKA": lin_cka, "RBF CKA": rbf_cka,
           "mean CCA": lambda X, Y: cca(X, Y).mean(), "SVCCA": lambda X, Y: cca(top_pcs(X), top_pcs(Y)).mean(),
           "Procrustes": procrustes}

# --- A: 4 latent factors spread over 10 neurons; B = a change of A, then a random rotation -----------
Z = rng.normal(size=(N, 4)) * SCALES
A = Z @ rng.normal(size=(4, P)) + rng.normal(0, 0.05, (N, P))
Q, _ = np.linalg.qr(rng.normal(size=(P, P)))
sd = np.sqrt(np.mean(center(A) ** 2))
s = STRENGTH
B = {"rot": lambda: (1 + 4 * s) * A @ Q,
     "stretch": lambda: (A @ Q) * (1 + 19 * s) ** np.linspace(-1, 1, P),
     "warp": lambda: np.tanh((0.2 + 2.8 * s) * A / sd) @ Q,
     "noise": lambda: A @ Q + 3 * s * sd * rng.normal(size=(N, P)),
     "unrel": lambda: A[rng.permutation(N)] @ Q}[CHANGE]()
scores = {name: f(A, B) for name, f in METRICS.items()}

# --- two tanh networks (2-16-16-16-16-3) trained with Adam on the same spiral, different starts -----------
def spiral(n, noise=0.05, k=3, rng=np.random.default_rng(5)):
    c, t = np.arange(n) % k, rng.random(n)
    r, a = 0.1 + 0.8 * t, 3.6 * t + 2 * np.pi * c / k
    return np.c_[r * np.cos(a), r * np.sin(a)] + rng.normal(0, noise, (n, 2)), c


Xs, ys = spiral(300)


def train(seed, steps=1000, lr=0.01):
    r = np.random.default_rng(seed)
    sizes = [2, 16, 16, 16, 16, 3]
    Ws = [r.normal(0, 1 / np.sqrt(a), (a, b)) for a, b in zip(sizes, sizes[1:])]
    bs = [np.zeros(b) for b in sizes[1:]]
    params = Ws + bs
    m, v = [np.zeros_like(q) for q in params], [np.zeros_like(q) for q in params]
    for t in range(1, steps + 1):
        idx = r.integers(0, len(Xs), 32)
        acts = [Xs[idx]]
        for l, (W, b) in enumerate(zip(Ws, bs)):
            z = acts[-1] @ W + b
            acts.append(z if l == len(Ws) - 1 else np.tanh(z))
        p = np.exp(acts[-1] - acts[-1].max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        d = (p - np.eye(3)[ys[idx]]) / len(idx)                     # softmax cross-entropy gradient
        gW, gb = [None] * len(Ws), [None] * len(Ws)
        for l in range(len(Ws) - 1, -1, -1):
            gW[l], gb[l] = acts[l].T @ d, d.sum(0)
            if l:
                d = (d @ Ws[l].T) * (1 - acts[l] ** 2)
        for q, g, mq, vq in zip(params, gW + gb, m, v):                # Adam
            mq[:] = 0.9 * mq + 0.1 * g; vq[:] = 0.999 * vq + 0.001 * g * g
            q -= lr * (mq / (1 - 0.9 ** t)) / (np.sqrt(vq / (1 - 0.999 ** t)) + 1e-8)
    acts = [Xs[:150]]
    for l, (W, b) in enumerate(zip(Ws, bs)):
        z = acts[-1] @ W + b
        acts.append(z if l == len(Ws) - 1 else np.tanh(z))
    out = Xs @ Ws[0] + bs[0]
    for W, b in zip(Ws[1:], bs[1:]):
        out = np.tanh(out) @ W + b
    return acts, np.mean(out.argmax(1) == ys)


(a1, acc1), (a2, acc2) = train(1), train(2)
f = {"lcka": lin_cka, "rcka": rbf_cka, "cca": lambda X, Y: cca(X, Y).mean(), "proc": procrustes, "neuron": neuron_r}[HEATMAP]
H = np.array([[f(x, y) for y in a2] for x in a1])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
ax1.bar(range(len(scores)), list(scores.values()), color=["C7", "C0", "C6", "C1", "C3", "C2"])
for i, val in enumerate(scores.values()):
    ax1.text(i, max(val, 0) + 0.02, f"{val:.2f}", ha="center", fontsize=9)
ax1.set_xticks(range(len(scores)), list(scores), rotation=20, fontsize=8)
ax1.axhline(0, color="k", lw=0.8)
ax1.set(ylim=(min(0, *scores.values()) - 0.08, 1.1), ylabel="similarity",
        title=f"A vs B after '{CHANGE}' (strength {STRENGTH}, n = {N})")
layers = ["input", "hidden 1", "hidden 2", "hidden 3", "hidden 4", "output"]
im = ax2.imshow(H, cmap="Blues", vmin=0, vmax=1)
for i in range(6):
    for j in range(6):
        ax2.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if H[i, j] > 0.55 else "k")
ax2.set_xticks(range(6), layers, rotation=30, fontsize=8); ax2.set_yticks(range(6), layers, fontsize=8)
ax2.set(xlabel="network 2", ylabel="network 1", title=f"layer by layer ({HEATMAP})"); ax2.grid(False)
fig.colorbar(im, ax=ax2, shrink=0.8)

for name, val in scores.items():
    print(f"{name:>20}: {val:.3f}")
off = H[~np.eye(6, dtype=bool)].mean()
print(f"networks: accuracy {acc1:.0%} / {acc2:.0%}; heatmap same layer {np.diag(H).mean():.2f}, other layers {off:.2f}")
plt.show()
