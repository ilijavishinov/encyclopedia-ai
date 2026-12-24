"""Positive-unlabeled learning: Elkan-Noto rescaling and the non-negative PU risk.

Only a fraction c of the positives carry a label. A logistic regression of labelled vs. unlabelled gives
g(x) = c * P(positive | x) under random labelling; dividing by an estimate of c recovers the classifier.
nnPU instead trains on a corrected risk. All models use quadratic features.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PI = 0.4          # class prior: share of positives
C = 0.3           # labelling rate: share of positives that carry a label
MECH = "scar"     # "scar" (random positives get labels) or "sar" (mostly the clear positives)
SEED = 1
N, NTEST = 800, 4000
MUP, MUN = np.array([0.6, 0.35]), np.array([[-0.55, 0.6], [-0.15, -0.75]])
rng = np.random.default_rng(SEED)


def sample(n):
    y = (rng.random(n) < PI).astype(int)
    centre = np.where(y[:, None] == 1, MUP, MUN[rng.integers(2, size=n)])
    return centre + np.where(y == 1, 0.5, 0.42)[:, None] * rng.standard_normal((n, 2)), y


def feat(X):
    return np.c_[np.ones(len(X)), X, X**2, X[:, 0] * X[:, 1]]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def logistic(Phi, t, l2=1e-3):                   # Newton's method (IRLS) with a small ridge penalty
    w = np.zeros(Phi.shape[1])
    for _ in range(30):
        p = sigmoid(Phi @ w)
        H = Phi.T @ (Phi * (p * (1 - p))[:, None]) + l2 * len(t) * np.eye(len(w))
        w -= np.linalg.solve(H, Phi.T @ (p - t) + l2 * len(t) * w)
    return w


def nnpu(Phi, s, pi, iters=400, lr=0.05):        # non-negative PU risk, logistic loss, Adam
    P, U = Phi[s == 1], Phi                       # U = all points: a sample of the marginal distribution
    w, m, v = np.zeros(Phi.shape[1]), 0.0, 0.0
    for it in range(1, iters + 1):
        zp, zu = P @ w, U @ w
        neg = np.mean(np.logaddexp(0, zu)) - pi * np.mean(np.logaddexp(0, zp))   # risk on the negatives
        g_pos = pi * P.T @ (-sigmoid(-zp)) / len(P)
        g_neg = U.T @ sigmoid(zu) / len(U) - pi * P.T @ sigmoid(zp) / len(P)
        grad = g_pos + g_neg if neg >= 0 else -g_neg      # below zero: push the negative part back up
        m, v = 0.9 * m + 0.1 * grad, 0.999 * v + 0.001 * grad**2
        w -= lr * (m / (1 - 0.9**it)) / (np.sqrt(v / (1 - 0.999**it)) + 1e-8)
    return w


X, y = sample(N)
if MECH == "scar":
    e = np.full(N, C)
else:                                             # propensity rising with x1, scaled to average C over positives
    lo, hi = -20.0, 20.0
    for _ in range(60):
        b = (lo + hi) / 2
        lo, hi = (b, hi) if sigmoid(3 * (X[y == 1, 0] - MUP[0]) + b).mean() < C else (lo, b)
    e = sigmoid(3 * (X[:, 0] - MUP[0]) + b)
s = ((y == 1) & (rng.random(N) < e)).astype(int)

ntr = round(0.7 * N)                              # 70% to fit g, 30% to estimate c
w_naive = logistic(feat(X[:ntr]), s[:ntr])
g = lambda Z: sigmoid(feat(Z) @ w_naive)
c_hat = g(X[ntr:][s[ntr:] == 1]).mean()
pi_hat = s.mean() / c_hat
w_nn, w_or = nnpu(feat(X), s, PI), logistic(feat(X), y)

Xt, yt = sample(NTEST)
rules = {"naive (g > 0.5)": g(Xt) >= 0.5, "Elkan-Noto (g > c/2)": g(Xt) >= c_hat / 2,
         "nnPU (true prior)": feat(Xt) @ w_nn >= 0, "all labels known": feat(Xt) @ w_or >= 0}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
ax1.scatter(*X[(s == 0) & (y == 0)].T, s=5, color="0.6", label="unlabelled negative")
ax1.scatter(*X[(s == 0) & (y == 1)].T, s=5, color="C1", label="unlabelled positive (hidden)")
ax1.scatter(*X[s == 1].T, s=12, color="C0", label="labelled positive")
gx, gy = np.meshgrid(np.linspace(-2, 2.2, 200), np.linspace(-2, 2, 200))
G = np.c_[gx.ravel(), gy.ravel()]
for f, col, ls in [(g(G) - c_hat / 2, "C2", "-"), (feat(G) @ w_nn, "C4", ":"), (feat(G) @ w_or, "k", "--")]:
    ax1.contour(gx, gy, f.reshape(gx.shape), [0], colors=col, linestyles=ls)
ax1.set(xlabel="x1", ylabel="x2", xlim=(-2, 2.2), ylim=(-2, 2),
        title="Boundaries: Elkan-Noto (green), nnPU (dotted), all labels (dashed)")
ax1.legend(fontsize=8, loc="lower left")
ax1.grid(False)
va, sv, yv = X[ntr:], s[ntr:], y[ntr:]
bins = np.linspace(0, 1, 21)
for mask, col, name in [(sv == 1, "C0", "labelled positives"), ((yv == 1) & (sv == 0), "C1", "hidden positives"),
                        (yv == 0, "0.4", "negatives")]:
    ax2.hist(g(va[mask]), bins=bins, histtype="step", lw=2, color=col, label=name, density=True)
ax2.axvline(0.5, color="C3", ls="--", label="naive cut 0.5")
ax2.axvline(c_hat / 2, color="C2", ls="--", label="corrected cut c/2")
ax2.set(xlabel="naive output g(x) on the held-out 30%", ylabel="density", title="g(x) is squeezed into [0, c]")
ax2.legend(fontsize=8)

print(f"labelled {s.sum()} of {N}; c true {e[y == 1].mean():.2f}, estimated {c_hat:.2f}; "
      f"prior true {PI:.2f}, estimated {pi_hat:.2f}")
for name, pred in rules.items():
    tp, fp, fn = np.sum(pred & (yt == 1)), np.sum(pred & (yt == 0)), np.sum(~pred & (yt == 1))
    print(f"{name:22s} accuracy {np.mean(pred == (yt == 1)):.1%}   F1 {2 * tp / (2 * tp + fp + fn):.2f}")
plt.show()
