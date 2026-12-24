"""Neural collapse in the unconstrained features model.

Treats the last-layer features of a classifier as free parameters, trains them together with the class
weights by gradient descent on cross-entropy with weight decay, and measures the four signs of collapse.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 3                # number of classes, 2 .. 6
D = 2                # feature dimension: 2 or 3
WEIGHT_DECAY = 0.02  # 0, 0.001, 0.005, 0.02, 0.1, 0.5 or 1
RATIO = 1            # class imbalance: 1, 3, 10 or 30 (the last half of the classes is the minority)
STEPS = 4000         # 300, 1000, 4000 or 10000
SEED = 1
LR, N_MAJOR = 0.1, 20

rng = np.random.default_rng(SEED)
sizes = [N_MAJOR if k < (K + 1) // 2 else max(1, round(N_MAJOR / RATIO)) for k in range(K)]
y = np.repeat(np.arange(K), sizes)
N = len(y)
H = rng.normal(0, 0.5, (N, D))       # features: free parameters
W = rng.normal(0, 0.5, (K, D))       # classifier weights (no bias)
Y = np.eye(K)[y]


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def metrics(H, W, P):
    mu = np.array([H[y == k].mean(axis=0) for k in range(K)])
    M = mu - mu.mean(axis=0)                                 # centred class means
    Sb = M.T @ M / K
    Sw = (H - mu[y]).T @ (H - mu[y]) / N
    nc1 = np.trace(Sw @ np.linalg.pinv(Sb, rcond=1e-9)) / K   # within- vs between-class spread
    Mn = M / np.linalg.norm(M, axis=1, keepdims=True)
    cos = (Mn @ Mn.T)[~np.eye(K, dtype=bool)]
    nc2 = np.abs(cos + 1 / (K - 1)).mean()                   # distance from simplex angles
    nc3 = np.sum((W / np.linalg.norm(W) - M / np.linalg.norm(M)) ** 2)
    nearest = np.argmin(((H[:, None, :] - mu[None]) ** 2).sum(axis=2), axis=1)
    nc4 = np.mean(nearest != P.argmax(axis=1))               # classifier vs nearest class mean
    loss = -np.log(P[np.arange(N), y]).mean()
    return dict(nc1=nc1, nc2=nc2, nc3=nc3, nc4=nc4, loss=loss, err=np.mean(P.argmax(axis=1) != y), cos=cos)


# --- train: full-batch gradient descent on features and weights ---------
log_steps = np.unique(np.round(np.geomspace(1, STEPS + 1, 120)).astype(int) - 1)
history = []
for t in range(STEPS + 1):
    P = softmax(H @ W.T)
    if t in log_steps:
        history.append((t, metrics(H, W, P)))
    if t == STEPS:
        break
    G = P - Y                                   # d cross-entropy / d scores
    grad_W = G.T @ H / N + WEIGHT_DECAY * W
    grad_H = G @ W + WEIGHT_DECAY * H           # each feature: toward its class weight, away from the others
    W -= LR * grad_W
    H -= LR * grad_H

final = history[-1][1]
first_zero = next((t for t, m in history if m["err"] == 0), None)

# --- draw ---------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
view = H[:, :2] if D == 2 else H @ np.linalg.svd(H - H.mean(0))[2][:2].T   # 3-D: the two main directions
mu = np.array([view[y == k].mean(axis=0) for k in range(K)])
Wv = W[:, :2] if D == 2 else W @ np.linalg.svd(H - H.mean(0))[2][:2].T
Wv = Wv * np.linalg.norm(mu, axis=1).mean() / np.linalg.norm(Wv, axis=1).mean()
for k in range(K):
    ax1.scatter(*view[y == k].T, s=14, color=f"C{k}", alpha=0.7)
    ax1.annotate("", Wv[k], (0, 0), arrowprops=dict(arrowstyle="->", color=f"C{k}", lw=1.8, ls="--"))
    ax1.scatter(*mu[k], s=110, facecolor="none", edgecolor="k", lw=1.5)
if K >= 3:
    for k in range(K):
        for j in range(k + 1, K):
            ax1.plot(*np.c_[mu[k], mu[j]], color="0.6", lw=0.8)
ax1.set_aspect("equal")
ax1.set_title(f"features after {STEPS} steps (rings: class means, arrows: weights)")
ax1.set_xlabel("feature 1" if D == 2 else "main direction 1")
ax1.set_ylabel("feature 2" if D == 2 else "main direction 2")

ts = np.array([t for t, _ in history]) + 1
for name, label in [("nc1", "NC1 within-class spread"), ("nc2", "NC2 distance from simplex angles"),
                    ("nc3", "NC3 weights vs means"), ("nc4", "NC4 disagreement with nearest mean")]:
    ax2.plot(ts, np.maximum([m[name] for _, m in history], 1e-16), label=label)
if first_zero is not None:
    ax2.axvline(first_zero + 1, color="0.6", ls=":", label="training error reaches 0")
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_ylim(1e-16, 1e3)
ax2.set_xlabel("training step + 1")
ax2.set_ylabel("metric")
ax2.set_title("the four signs of neural collapse")
ax2.legend(loc="lower left", bbox_to_anchor=(0.34, 0.06))

print(f"training error first 0 at step {first_zero}")
print(f"step {STEPS}: loss {final['loss']:.4f}, NC1 {final['nc1']:.1e}, NC2 {final['nc2']:.1e}, "
      f"NC3 {final['nc3']:.1e}, NC4 {final['nc4']:.0%}")
print(f"cosines between class means: {final['cos'].min():.3f} .. {final['cos'].max():.3f} "
      f"(simplex: {-1 / (K - 1):.3f})")
if K >= 4:
    w = W / np.linalg.norm(W, axis=1, keepdims=True)
    print(f"cosine between the last two classes' weights: {w[-2] @ w[-1]:.3f}")
plt.show()
