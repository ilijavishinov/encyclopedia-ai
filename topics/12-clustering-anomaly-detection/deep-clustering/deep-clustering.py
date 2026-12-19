"""Deep clustering: DEC and SwAV-style training.

Three signal patterns appear at random positions. DEC sharpens the clusters in an
autoencoder's code; the SwAV-style network learns that two shifted views are the same thing.
"""
from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SHIFT = 2           # random position of the pattern, 0 to 8
NOISE = 0.4
BALANCED = True     # False: two views without balanced codes (collapse)
SEED = 3
D, K, N = 16, 3, 180
TAU, EPS = 0.2, 0.1     # softmax temperature; softness of the balanced codes


def make_data(rng):
    def bump(c, w):
        return np.exp(-((np.arange(D) - c) ** 2) / (2 * w * w))
    patterns = np.array([bump(8, 2.6), bump(4, 1) + bump(12, 1), bump(6, 1.2) - bump(10, 1.2)])
    patterns -= patterns.mean(1, keepdims=True)
    patterns /= patterns.std(1, keepdims=True)
    y, shifts = np.arange(N) % K, np.round(rng.uniform(-SHIFT, SHIFT, N)).astype(int)
    X = np.array([np.roll(patterns[c], s) for c, s in zip(y, shifts)])
    return X * rng.uniform(0.8, 1.2, (N, 1)) + rng.normal(0, NOISE, (N, D)), y


def accuracy(label, y):
    """Best matching between cluster numbers and true patterns."""
    return max((np.array(p)[label] == y).mean() for p in permutations(range(K)))


def k_means(P, rng):
    best = (np.inf, None, None)
    for _ in range(10):
        C = P[[rng.integers(len(P))]]
        while len(C) < K:
            d = ((P[:, None] - C) ** 2).sum(-1).min(1)
            C = np.vstack([C, P[rng.choice(len(P), p=d / d.sum())]])
        for _ in range(30):
            label = ((P[:, None] - C) ** 2).sum(-1).argmin(1)
            C = np.array([P[label == j].mean(0) if (label == j).any() else C[j] for j in range(K)])
        best = min(best, (((P - C[label]) ** 2).sum(), label, C), key=lambda run: run[0])
    return best[1], best[2]


class Adam:
    def __init__(self, params):
        self.params, self.t = params, 0
        self.m, self.v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]

    def step(self, grads, rate):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            p -= rate * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


class Net:
    """One hidden layer: x -> act(x W1 + b1) W2 + b2."""
    def __init__(self, a, h, b, act, rng):
        scale = 2 if act == "relu" else 1
        self.act, self.params = act, [rng.normal(0, np.sqrt(scale / a), (a, h)), np.zeros(h),
                                      rng.normal(0, np.sqrt(1 / h), (h, b)), np.zeros(b)]

    def forward(self, x):
        W1, b1, W2, b2 = self.params
        self.x, z = x, x @ W1 + b1
        self.h = np.maximum(z, 0) if self.act == "relu" else np.tanh(z)
        return self.h @ W2 + b2

    def backward(self, d):
        """Gradients of the parameters, and of the input, for d = d loss / d output."""
        dh = (d @ self.params[2].T) * ((self.h > 0) if self.act == "relu" else 1 - self.h**2)
        return [self.x.T @ dh, dh.sum(0), self.h.T @ d, d.sum(0)], dh @ self.params[0].T


def train_dec(X, rng):
    encoder, decoder = Net(D, 24, 2, "tanh", rng), Net(2, 24, D, "tanh", rng)
    optimizer = Adam(encoder.params + decoder.params)
    for _ in range(120):                                       # phase 1: autoencoder
        for batch in np.array_split(rng.permutation(N), N // 20):
            error = decoder.forward(encoder.forward(X[batch])) - X[batch]
            g_dec, d = decoder.backward(8 * error / D / len(batch))
            optimizer.step(encoder.backward(d)[0] + g_dec, 0.008)
    label, centres = k_means(encoder.forward(X), rng)
    history, code_before = [accuracy(label, y)], encoder.forward(X)
    adam_net, adam_centres = Adam(encoder.params), Adam([centres])
    for _ in range(100):                                       # phase 2: sharpen the assignments
        Z = encoder.forward(X)
        diff = Z[:, None] - centres
        kernel = 1 / (1 + (diff**2).sum(-1))
        Q = kernel / kernel.sum(1, keepdims=True)
        P = Q**2 / Q.sum(0)
        P /= P.sum(1, keepdims=True)
        pull = 2 * ((P - Q) * kernel)[..., None] * diff        # gradient of KL(P || Q)
        adam_net.step(encoder.backward(pull.sum(1) / N)[0], 0.004)
        adam_centres.step([-pull.sum(0) / N], 0.02)
        history.append(accuracy(Q.argmax(1), y))
    return code_before, encoder.forward(X), centres, history


def softmax(S, t):
    e = np.exp((S - S.max(1, keepdims=True)) / t)
    return e / e.sum(1, keepdims=True)


def balanced_codes(S):
    """Sinkhorn: every prototype gets the same share of the batch."""
    Q = np.exp((S - S.max()) / EPS)
    for _ in range(3):
        Q /= Q.sum(0)
        Q /= Q.sum(1, keepdims=True)
    return Q


def unit(V):
    length = np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    return V / length, length


def train_swav(X, rng, steps=400, batch=48):
    encoder, prototypes, history = Net(D, 24, 8, "relu", rng), rng.normal(size=(K, 8)), []
    adam_net, adam_prototypes = Adam(encoder.params), Adam([prototypes])
    for step in range(steps):
        items = rng.integers(N, size=batch)
        views = [np.array([np.roll(X[i], rng.integers(D)) for i in items]) + rng.normal(0, 0.2, (batch, D))
                 for _ in range(2)]
        C, C_len = unit(prototypes)
        scores = [unit(encoder.forward(v))[0] @ C.T for v in views]
        codes = [balanced_codes(s) if BALANCED else softmax(s, EPS) for s in scores]
        g_net, g_proto = [0, 0, 0, 0], 0
        for view, score, target in zip(views, scores, codes[::-1]):        # predict the OTHER view's code
            Z, Z_len = unit(encoder.forward(view))
            d = (softmax(score, TAU) - target) / TAU / 2 / batch
            dZ, dC = d @ C, d.T @ Z
            g, _ = encoder.backward((dZ - Z * (Z * dZ).sum(1, keepdims=True)) / Z_len)
            g_net = [a + b for a, b in zip(g_net, g)]
            g_proto = g_proto + (dC - C * (C * dC).sum(1, keepdims=True)) / C_len
        adam_net.step(g_net, 0.01)
        adam_prototypes.step([g_proto], 0.01)
        if step % 10 == 9:
            P = softmax(unit(encoder.forward(X))[0] @ unit(prototypes)[0].T, TAU)
            history.append(accuracy(P.argmax(1), y))
    return P, history


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X, y = make_data(rng)
raw = accuracy(k_means(X, rng)[0], y)
before, after, centres, dec_history = train_dec(X, rng)
P, swav_history = train_swav(X, rng)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(10.5, 6.8), layout="constrained")
colours = np.array(["C0", "C1", "C2"])
for c in range(K):
    ax[0, 0].plot(X[y == c][:6].T + 5 * (1 - c), color=colours[c], lw=1.2, alpha=0.7)
ax[0, 0].set(title=f"three patterns at random positions (±{SHIFT})", yticks=[])
for a, Z, name in [(ax[0, 1], before, "autoencoder code"), (ax[0, 2], after, "after DEC sharpening")]:
    a.scatter(*Z.T, s=12, c=colours[y])
    a.set_title(name)
ax[0, 2].plot(*centres.T, "ko", ms=9, label="cluster centres")
ax[0, 2].legend()
corners = np.array([[0, 1], [-1, -0.7], [1, -0.7]])
ax[1, 0].fill(*corners.T, fill=False, ec="0.6")
ax[1, 0].scatter(*(P @ corners + rng.normal(0, 0.03, (N, 2))).T, s=12, c=colours[y])
ax[1, 0].set(title="two views: assignment (corner = 100%)", xticks=[], yticks=[])
ax[1, 1].plot(dec_history, color="C6")
ax[1, 1].set_title("DEC: accuracy while sharpening")
ax[1, 2].plot(10 * np.arange(1, 41), swav_history, color="C6")
ax[1, 2].set_title("two views: accuracy while training")
for a in ax[1, 1:]:
    a.axhline(raw, color="0.5", ls="--", label="k-means on raw signals")
    a.set(xlabel="step", ylim=(0.25, 1.03))
    a.legend(loc="lower right")

print(f"k-means on the raw signals  {raw:.0%}")
print(f"autoencoder + k-means       {dec_history[0]:.0%}")
print(f"DEC                         {dec_history[-1]:.0%}")
share = np.bincount(P.argmax(1), minlength=K).max() / N
print(f"two views, {'balanced' if BALANCED else 'unbalanced':<16} {swav_history[-1]:.0%}, largest cluster holds {share:.0%}")
plt.show()
