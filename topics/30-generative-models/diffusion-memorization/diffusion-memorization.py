"""Memorization vs generalization in a 2-D diffusion model.

The exact optimal denoiser of N training points (a softmax-weighted average of them) only reproduces training
points. A small MLP denoiser trained for a limited time makes new samples; trained longer on few points it copies.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N = 8              # training points: 4, 8, 16, 32, 64, 128 or 256
H = 32             # network width: 16, 32 or 64
STEPS = 20000      # training steps: 5000, 20000 or 40000
CURVE_NS = (8, 16, 32)   # training-set sizes compared in the right panel
SEED = 1

SMIN, SMAX, SD, KS, NS, BS, LR, CK = 0.002, 4.0, 1.0, 40, 300, 64, 3e-3, 1000
CEN, BSD = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]), 0.35
SIG = SMAX * (SMIN / SMAX) ** (np.arange(KS) / (KS - 1))       # the sampler's noise levels, 4 -> 0.002


def blobs(n, rng):
    return CEN[rng.integers(4, size=n)] + BSD * rng.standard_normal((n, 2))


rng = np.random.default_rng(SEED)
ALL, FRESH = blobs(256, rng), blobs(NS, rng)                    # training points are the first N of ALL
Z0 = SMAX * rng.standard_normal((NS, 2))                        # the same starting noise for every sampler


def exact_denoiser(X):
    def D(x, s):                                                # posterior mean of the clean point
        logits = -((x[:, None, :] - X[None]) ** 2).sum(-1) / (2 * s ** 2)
        w = np.exp(logits - logits.max(1, keepdims=True))
        return (w / w.sum(1, keepdims=True)) @ X
    return D


def sample(D):
    x = Z0.copy()                                               # Euler steps of the probability-flow ODE
    for k in range(KS - 1):
        x = x + (SIG[k + 1] - SIG[k]) * (x - D(x, SIG[k])) / SIG[k]
    return x


def copies(S, X):
    """Share of samples more than 3 times closer to their nearest training point than to the second nearest."""
    d = np.sort(np.sqrt(((S[:, None, :] - X[None]) ** 2).sum(-1)), 1)
    return (d[:, 0] / d[:, 1] < 1 / 3), d[:, 0]


def coef(s):                                                    # skip / output / input scalings of the denoiser
    q = s ** 2 + SD ** 2
    return SD ** 2 / q, s * SD / np.sqrt(q), 1 / np.sqrt(q)


class Denoiser:
    def __init__(self, rng):
        self.P = [rng.standard_normal((3, H)) / np.sqrt(3), np.zeros(H), rng.standard_normal((H, H)) / np.sqrt(H),
                  np.zeros(H), 0.1 * rng.standard_normal((H, 2)) / np.sqrt(H), np.zeros(2)]
        self.m = [np.zeros_like(p) for p in self.P]; self.v = [np.zeros_like(p) for p in self.P]; self.t = 0

    def F(self, x, s):
        cs, co, ci = coef(s)
        inp = np.c_[x * ci[:, None], np.log(s) / 4]
        W1, b1, W2, b2, W3, b3 = self.P
        h1 = np.tanh(inp @ W1 + b1); h2 = np.tanh(h1 @ W2 + b2)
        self.cache = (inp, h1, h2)
        return h2 @ W3 + b3

    def D(self, x, s):
        s = np.full(len(x), s) if np.isscalar(s) else s
        cs, co, _ = coef(s)
        return cs[:, None] * x + co[:, None] * self.F(x, s)

    def train_step(self, X, rng):
        x0 = X[rng.integers(len(X), size=BS)]
        s = np.exp(rng.uniform(np.log(SMIN), np.log(SMAX), BS))  # log-uniform noise levels
        x = x0 + s[:, None] * rng.standard_normal((BS, 2))
        cs, co, _ = coef(s)
        target = (x0 - cs[:, None] * x) / co[:, None]            # what F must output so that D(x) = x0
        d = 2 * (self.F(x, s) - target) / BS
        inp, h1, h2 = self.cache; W1, b1, W2, b2, W3, b3 = self.P
        dh2 = (d @ W3.T) * (1 - h2 ** 2); dh1 = (dh2 @ W2.T) * (1 - h1 ** 2)
        grads = [inp.T @ dh1, dh1.sum(0), h1.T @ dh2, dh2.sum(0), h2.T @ d, d.sum(0)]
        self.t += 1
        for k, g in enumerate(grads):                           # Adam
            self.m[k] = 0.9 * self.m[k] + 0.1 * g; self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            self.P[k] -= LR * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)


def run(n):
    X, net, r = ALL[:n], Denoiser(np.random.default_rng(SEED + 3)), np.random.default_rng(SEED + 4)
    curve = []
    for t in range(1, STEPS + 1):
        net.train_step(X, r)
        if t % CK == 0:
            curve.append((t, copies(sample(net.D), X)[0].mean()))
    return net, np.array(curve)


net, curve = run(N)
X = ALL[:N]
S_ex, S_net = sample(exact_denoiser(X)), sample(net.D)
(m_ex, d_ex), (m_net, d_net), (m_fr, d_fr) = copies(S_ex, X), copies(S_net, X), copies(FRESH, X)
curves = {n: (curve if n == N else run(n)[1]) for n in CURVE_NS}

fig, ax = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
for a, S, m, title in [(ax[0], S_ex, m_ex, f"exact optimal denoiser: {m_ex.mean():.0%} copies"),
                       (ax[1], S_net, m_net, f"network after {STEPS:,} steps: {m_net.mean():.0%} copies")]:
    for c in CEN:
        a.add_patch(plt.Circle(c, 2 * BSD, fill=False, ls="--", color="0.6"))
    a.scatter(*S[~m].T, s=7, color="C0", label="new sample")
    a.scatter(*S[m].T, s=7, color="C1", label="copy (ratio < 1/3)")
    a.scatter(*X.T, s=40, facecolors="none", edgecolors="k", linewidths=1.5, label="training point")
    a.set(xlim=(-2.6, 2.6), ylim=(-2.6, 2.6), aspect="equal", title=title); a.set_xticks([]); a.set_yticks([])
ax[0].legend(loc="lower left", fontsize=8)
for k, (n, c) in enumerate(curves.items()):
    ax[2].plot(c[:, 0], c[:, 1], color=f"C{k}", lw=2, label=f"N = {n}")
ax[2].axhline(m_fr.mean(), color="0.6", ls=":", label=f"chance level for N = {N}")
ax[2].set(xlabel="training step", ylabel="share of samples that copy", ylim=(0, 1.02), title=f"width {H}")
ax[2].legend()

print(f"N = {N}, width {H}, {STEPS:,} steps")
print(f"copies: exact denoiser {m_ex.mean():.0%}, network {m_net.mean():.0%}, fresh true samples {m_fr.mean():.0%}")
print(f"median distance to the nearest training point: exact {np.median(d_ex):.3f}, network {np.median(d_net):.3f},"
      f" fresh {np.median(d_fr):.3f}")
for n, c in curves.items():
    print(f"N = {n:3d}: copies after " + ", ".join(f"{int(t):,} steps {f:.0%}" for t, f in c if t in (1000, 5000, STEPS)))
plt.show()
