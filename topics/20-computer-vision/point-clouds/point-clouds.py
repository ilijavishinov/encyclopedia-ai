"""PointNet on 2-D point sets: a shared per-point MLP, symmetric pooling and the critical points.

Four outline shapes (circle, triangle, square, cross), randomly rotated, scaled and shifted. The network applies
the same small MLP to every point, pools with max, sum or mean (or flattens the list), and classifies the result.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
POOL = "max"       # "max" (PointNet), "sum" (Deep Sets), "mean" or "flat" (MLP on the flattened list)
N = 32             # points per shape
NOISE = 0.02       # sd of the point jitter
DROP = 0.0         # share of test points removed (not for "flat")
EPOCHS, LR, BS = 30, 0.003, 32
SEED = 1

K, NAMES = 4, ["circle", "triangle", "square", "cross"]
TRI = np.array([[np.cos(a), np.sin(a)] for a in np.pi / 2 + 2 * np.pi * np.arange(3) / 3])
OUTLINES = {1: (TRI, [(0, 1), (1, 2), (2, 0)]),
            2: (0.75 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]), [(0, 1), (1, 2), (2, 3), (3, 0)]),
            3: (np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]), [(0, 1), (2, 3)])}


def shape(c, rng):
    """N points uniform on the outline, then a random rotation, scale (0.6-1), shift (+-0.15) and jitter."""
    th, sc, shift = rng.random() * 2 * np.pi, 0.6 + 0.4 * rng.random(), rng.uniform(-0.15, 0.15, 2)
    if c == 0:
        a = 2 * np.pi * rng.random(N); P = np.c_[np.cos(a), np.sin(a)]
    else:
        V, E = OUTLINES[c]; e = np.array(E)[rng.integers(len(E), size=N)]; s = rng.random(N)[:, None]
        P = V[e[:, 0]] + (V[e[:, 1]] - V[e[:, 0]]) * s
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return P @ rot.T * sc + shift + NOISE * rng.standard_normal((N, 2))


def dataset(n, rng):
    y = np.arange(n) % K
    return np.stack([shape(c, rng) for c in y]), y


class SetNet:
    """phi: per-point layers 2 -> 32 -> 64 (ReLU), pooling, rho: 64 -> 32 -> 4. "flat": phi sees all 2N numbers at once."""
    def __init__(self, rng):
        dims = [2 * N if POOL == "flat" else 2, 32, 64, 32, K]
        self.W = [rng.standard_normal((a, b)) * np.sqrt(2 / a) for a, b in zip(dims[:-1], dims[1:])]
        self.b = [np.zeros(b) for b in dims[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]; self.v = [np.zeros_like(p) for p in self.W + self.b]; self.t = 0

    def forward(self, X):                                          # X: sets x points x 2
        A = [X.reshape(len(X), 1, -1) if POOL == "flat" else X]
        for i in range(2):
            A.append(np.maximum(A[-1] @ self.W[i] + self.b[i], 0))
        F = A[-1]
        g = F.max(1) if POOL == "max" else F.mean(1) if POOL == "mean" else F.sum(1)   # the symmetric pooling
        h = np.maximum(g @ self.W[2] + self.b[2], 0)
        self.cache = (A, g, h)
        return h @ self.W[3] + self.b[3]

    def train_step(self, X, y):
        z = self.forward(X); A, g, h = self.cache
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        d = p.copy(); d[np.arange(len(y)), y] -= 1; d /= len(y)
        gW, gb = [None] * 4, [None] * 4
        gW[3], gb[3] = h.T @ d, d.sum(0); dh = (d @ self.W[3].T) * (h > 0)
        gW[2], gb[2] = g.T @ dh, dh.sum(0); dg = dh @ self.W[2].T
        F = A[-1]
        if POOL == "max":                                          # the gradient goes only to each feature's winner
            dF = (F == F.max(1, keepdims=True)) * dg[:, None, :]
        else:
            dF = np.repeat(dg[:, None, :], F.shape[1], 1) / (F.shape[1] if POOL == "mean" else 1)
        for i in (1, 0):
            dF = dF * (A[i + 1] > 0)
            gW[i], gb[i] = np.einsum("bni,bnj->ij", A[i], dF), dF.sum((0, 1)); dF = dF @ self.W[i].T
        self.t += 1
        for k, (P, G) in enumerate(zip(self.W + self.b, gW + gb)):   # Adam
            self.m[k] = 0.9 * self.m[k] + 0.1 * G; self.v[k] = 0.999 * self.v[k] + 0.001 * G * G
            P -= LR * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)

    def predict(self, X):
        return self.forward(X).argmax(1)


def critical(net, P):
    """Indices of the points that win at least one feature's maximum (max pooling only)."""
    net.forward(P[None]); F = net.cache[0][-1][0]
    return np.unique(F.argmax(0)[F.max(0) > 0])


rng = np.random.default_rng(SEED)
Xtr, ytr = dataset(600, rng); Xte, yte = dataset(200, rng)
shuffled = np.stack([x[rng.permutation(N)] for x in Xte])
net, curve = SetNet(rng), []
for ep in range(EPOCHS):
    order = rng.permutation(len(Xtr))
    for i in range(0, len(order), BS):
        net.train_step(Xtr[order[i:i + BS]], ytr[order[i:i + BS]])
    curve.append([(net.predict(Xte) == yte).mean(), (net.predict(shuffled) == yte).mean()])
curve = np.array(curve)


def removed(X, f):                                                 # keep a random subset of the points of every set
    k = max(1, round(N * (1 - f)))
    return np.stack([x[np.sort(rng.permutation(N)[:k])] for x in X])


fracs = np.linspace(0, 0.9, 10) if POOL != "flat" else np.array([0.0])
acc_removed = [(net.predict(removed(Xte, f)) == yte).mean() for f in fracs]
Xshow = removed(Xte, DROP) if POOL != "flat" else Xte

fig = plt.figure(figsize=(11, 6.4), layout="constrained")
sub = fig.subfigures(2, 1, height_ratios=[1.25, 1])
axs = sub[0].subplots(2, 4)
pred = net.predict(Xshow)
for k, ax in enumerate(axs.flat):
    P = Xshow[k]; ax.scatter(*P.T, s=9, color="C0")
    if POOL == "max":
        c = critical(net, P); ax.scatter(*P[c].T, s=28, color="C1", label="critical point")
    ax.set_title(f"{NAMES[yte[k]]} -> {NAMES[pred[k]]}", fontsize=9, color="C2" if pred[k] == yte[k] else "C3")
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
a1, a2 = sub[1].subplots(1, 2)
a1.plot(np.arange(1, EPOCHS + 1), curve[:, 0], color="C0", lw=2, label="test accuracy")
a1.plot(np.arange(1, EPOCHS + 1), curve[:, 1], "--", color="C1", label="points shuffled")
a1.axhline(0.25, color="0.6", ls=":", label="chance"); a1.set(xlabel="epoch", ylabel="accuracy", ylim=(0, 1.02)); a1.legend()
a2.plot(fracs * 100, acc_removed, "o-", color="C0"); a2.axhline(0.25, color="0.6", ls=":")
a2.set(xlabel="test points removed (%)", ylabel="accuracy", ylim=(0, 1.02), title=f"pooling: {POOL}, N = {N}")

changed = (net.predict(Xte) != net.predict(shuffled)).sum()
print(f"pooling {POOL}, N = {N}: test accuracy {curve[-1, 0]:.3f}, with shuffled points {curve[-1, 1]:.3f}")
print(f"predictions changed by shuffling: {changed} of {len(Xte)}")
for f, a in zip(fracs, acc_removed):
    if f in (0.0, 0.5) or np.isclose(f, 0.5):
        print(f"accuracy with {f:.0%} of the test points removed: {a:.3f}")
if POOL == "max":
    crit_n = np.mean([len(critical(net, x)) for x in Xte])
    same = np.mean([net.predict(x[critical(net, x)][None])[0] == net.predict(x[None])[0] for x in Xte])
    print(f"critical points per shape: {crit_n:.1f} of {N}; prediction unchanged on critical points only: {same:.0%}")
plt.show()
