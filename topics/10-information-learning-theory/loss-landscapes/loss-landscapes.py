"""Loss landscapes: two trained networks, the wall between them and two ways around it.

Trains two small ReLU networks, walks between them in a straight line, reorders the neurons of
the second one, trains a low-loss curve, and shows why raw sharpness is misleading.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

# --- knobs (same as on the page) ---------------------------------------
PATH = "line"          # line, perm (reorder B's neurons first), curve: the way shown in the slice
T = 0.5                # position on the way
HIDDEN = 8
RESCALE = 10           # second flatness test: incoming weights of A times c, outgoing ones divided by c
SEED = 1


def moons(n, rng):
    y, u = np.arange(n) % 2, np.pi * rng.random(n)
    x = np.where(y[:, None] == 0, np.c_[np.cos(u), np.sin(u)], np.c_[1 - np.cos(u), 0.5 - np.sin(u)])
    return 1.3 * (x - [0.5, 0.25] + 0.12 * rng.normal(size=x.shape)), y


X, y = moons(160, np.random.default_rng(7))
X1 = np.c_[X, np.ones(len(X))]


def output(P, X1):
    """A network is one flat vector: [w1, w2, bias, a] for every neuron, then a constant."""
    N = P[:-1].reshape(-1, 4)
    return np.maximum(X1 @ N[:, :3].T, 0) @ N[:, 3] + P[-1]


def loss(P):
    o = output(P, X1)
    return np.mean(np.logaddexp(0, o) - y * o)


def gradient(P):
    N = P[:-1].reshape(-1, 4)
    h = np.maximum(X1 @ N[:, :3].T, 0)
    e = (1 / (1 + np.exp(-(h @ N[:, 3] + P[-1]))) - y) / len(y)
    g = np.c_[((h > 0) * e[:, None] * N[:, 3]).T @ X1, h.T @ e]
    return np.r_[g.ravel(), e.sum()]


def adam(P, steps, grad, lr=0.03):
    m, v = 0 * P, 0 * P
    for t in range(1, steps + 1):
        g = grad(P)
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g * g
        P = P - lr * m / (1 - 0.9**t) / (np.sqrt(v / (1 - 0.99**t)) + 1e-8)
    return P


def train(rng):
    N = rng.normal(size=(HIDDEN, 4)) * [1, 1, 0.5, 1 / np.sqrt(HIDDEN)]
    return adam(np.r_[N.ravel(), 0], 1200, lambda P: gradient(P) + 1e-3 * P)


def reorder(A, B):
    """Give every neuron of A its most similar partner in B (Hungarian algorithm)."""
    Na, Nb = A[:-1].reshape(-1, 4), B[:-1].reshape(-1, 4)
    partner = linear_sum_assignment(-Na @ Nb.T)[1]
    return np.r_[Nb[partner].ravel(), B[-1]]


def bend(A, B, rng):
    """Move the middle point of a curve until the loss is low all along the way."""
    def grad(C):
        ts = [rng.random() / 2, 0.5 + rng.random() / 2]
        return sum(t * (1 - t) * gradient((1 - t)**2 * A + 2 * t * (1 - t) * C + t * t * B) for t in ts)
    return adam((A + B) / 2, 500, grad)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
A, B = train(rng), train(rng)
B2, C = reorder(A, B), bend(A, B, rng)
ways = {"line": lambda t: (1 - t) * A + t * B, "perm": lambda t: (1 - t) * A + t * B2,
        "curve": lambda t: (1 - t)**2 * A + 2 * t * (1 - t) * C + t * t * B}
ts = np.linspace(0, 1, 41)
profile = {k: np.array([loss(w(t)) for t in ts]) for k, w in ways.items()}
barrier = {k: np.max(p - (1 - ts) * p[0] - ts * p[-1]) for k, p in profile.items()}

third = B2 if PATH == "perm" else C              # the slice: the plane through A, B and a third point
e1 = B - A
size = np.linalg.norm(e1)
e2 = third - A - (third - A) @ e1 / size**2 * e1
e2 *= size / np.linalg.norm(e2)
place = lambda P: ((P - A) @ e1 / size**2, (P - A) @ e2 / size**2)
cx, cy = place(third)
gx, gy = np.linspace(min(0, cx) - 0.25, max(1, cx) + 0.25, 50), np.linspace(-0.3, cy + 0.25, 40)
slice_ = np.array([[loss(A + u * e1 + v * e2) for u in gx] for v in gy])


def flatness(c, radii):
    """Mean loss around the rescaled network: steps of a fixed length, and steps scaled to the weights."""
    N = A[:-1].reshape(-1, 4) * [c, c, c, 1 / c]
    P, r = np.r_[N.ravel(), A[-1]], np.random.default_rng(5)
    fixed, scaled = np.zeros(len(radii)), np.zeros(len(radii))
    for _ in range(8):
        g = r.normal(size=P.shape)
        G = g[:-1].reshape(-1, 4)
        S = np.c_[G[:, :3] * (np.linalg.norm(N[:, :3], axis=1) / np.linalg.norm(G[:, :3], axis=1))[:, None],
                  np.sign(G[:, 3]) * abs(N[:, 3])]
        fixed += [loss(P + q * 3 * g / np.linalg.norm(g)) / 8 for q in radii]
        scaled += [loss(P + 0.5 * q * np.r_[S.ravel(), 0]) / 8 for q in radii]
    return fixed, scaled


radii = np.linspace(-1, 1, 41)
around = {c: flatness(c, radii) for c in (1, RESCALE)}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["slice", "net"], ["way", "way"], ["flat", "flat"]], figsize=(9, 10),
                             height_ratios=[1.4, 1, 1], layout="constrained")
names = {"line": ("C1", "straight from A to B"), "perm": ("C0", "B's neurons reordered"),
         "curve": ("C2", "trained curve")}
ax["slice"].contourf(gx, gy, np.log10(slice_), levels=np.linspace(-2.6, 1, 25), cmap="Blues", extend="both")
ax["slice"].contour(gx, gy, slice_, levels=[0.03, 0.1, 0.3, 1], colors="k", linewidths=0.6)
for k in ("line", "perm" if PATH == "perm" else "curve"):
    ax["slice"].plot(*np.array([place(ways[k](t)) for t in ts]).T, names[k][0], lw=3)
ax["slice"].plot(*place(ways[PATH](T)), "o", color=names[PATH][0], ms=11, mec="w")
for label, P in [("A", A), ("B", B)] + ([("B reordered", B2)] if PATH == "perm" else []):
    ax["slice"].plot(*place(P), "ko")
    ax["slice"].annotate(label, place(P), (5, -14), textcoords="offset points", weight="bold")
ax["slice"].set(title=f"a slice through {len(A)} dimensions", xticks=[], yticks=[])
u, v = np.meshgrid(np.linspace(-2.3, 2.3, 150), np.linspace(-1.7, 1.7, 110))
now = ways[PATH](T)
o = output(now, np.c_[u.ravel(), v.ravel(), np.ones(u.size)]).reshape(u.shape)
ax["net"].contourf(u, v, o, levels=[-1e9, 0, 1e9], colors=["C0", "C1"], alpha=0.25)
ax["net"].scatter(*X.T, c=np.where(y == 1, "C1", "C0"), s=12)
right = np.mean((output(now, X1) > 0) == y)
ax["net"].set(title=f"the network at t = {T}: {right:.1%} right", xticks=[], yticks=[])
for k, (c, label) in names.items():
    ax["way"].plot(ts, profile[k], c, lw=3 if k == PATH else 1.8, label=label)
ax["way"].set(xlabel="position t", ylabel="training loss")
ax["way"].legend(fontsize=8)
for c, style in zip(around, ("-", "--")):
    ax["flat"].plot(radii, around[c][0], "C7" + style, lw=2, label=f"fixed length, A rescaled × {c}")
    ax["flat"].plot(radii, around[c][1], "C6" + style, lw=2, label=f"scaled to each neuron, A rescaled × {c}")
ax["flat"].set(xlabel="step in a random direction (mean of 8)", ylabel="loss near A")
ax["flat"].legend(fontsize=8)

print(f"loss at A {loss(A):.3f}, at B {loss(B):.3f}, at B reordered {loss(B2):.3f}")
for k, (_, label) in names.items():
    print(f"barrier, {label:24s} {barrier[k]:.3f}")
print(f"distance from A: B {size:.1f}, B reordered {np.linalg.norm(B2 - A):.1f}")
for c, (fixed, scaled) in around.items():
    print(f"A rescaled x {c:<4} loss one step away: fixed {fixed[-1]:.2f}, scaled {scaled[-1]:.2f}")
plt.show()
