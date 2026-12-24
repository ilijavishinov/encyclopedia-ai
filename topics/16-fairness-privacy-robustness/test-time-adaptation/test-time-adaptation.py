"""Test-time adaptation: batch-norm statistics from the test batch, and TENT (entropy minimisation on gamma, beta).

A small network (2 -> 12 hidden channels -> batch norm -> ReLU -> 3 classes) is trained on clean 2-D blobs,
then meets a stream of 50 corrupted, unlabelled test batches. Compares no adaptation, test-time BN and TENT.
TENT's gain over test-time BN is small and depends on the stream: with SEED = 1 it drifts towards collapse late in
the stream (try SEED = 2, 6 or 7, or a smaller LR).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CORR = 0.7        # corruption level (rotation, stretch, shift, noise)
LSHIFT = 0.0      # label shift: share of the stream moved to class 1
BATCH = 32        # test batch size: 4, 8, 16, 32, 64, 128
LR = 5.0          # TENT step size on the batch-norm scale and shift
SEED = 1
H, NSRC, NB = 12, 600, 50
rng = np.random.default_rng(SEED)
ang = np.radians([90, 210, 330])
CEN = 1.3 * np.c_[np.cos(ang), np.sin(ang)]


def blobs(y):
    return CEN[y] + 0.55 * rng.standard_normal((len(y), 2))


def corrupt(X, k):
    a = np.radians(40 * k)
    Rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (X * [1 + 0.8 * k, 1 - 0.35 * k]) @ Rot.T + [1.4 * k, -0.9 * k] + 0.35 * k * rng.standard_normal(X.shape)


def forward(net, X, stats=None, gb=None):
    g, b = (net["g"], net["b"]) if gb is None else gb
    Z = X @ net["W1"].T + net["b1"]
    mu, sd = (Z.mean(0), np.sqrt(Z.var(0) + 1e-5)) if stats is None else stats   # None: the batch's own statistics
    Zh = (Z - mu) / sd
    U = g * Zh + b
    A = np.maximum(U, 0)
    logits = A @ net["W2"].T + net["b2"]
    P = np.exp(logits - logits.max(1, keepdims=True))
    return dict(Zh=Zh, U=U, A=A, P=P / P.sum(1, keepdims=True), stats=(mu, sd))


def train():                                     # full-batch Adam on cross-entropy; BN statistics treated as constants
    y = np.arange(NSRC) % 3
    X = blobs(y)
    net = dict(W1=rng.standard_normal((H, 2)), b1=np.zeros(H), g=np.ones(H), b=np.zeros(H),
               W2=rng.standard_normal((3, H)) / np.sqrt(H), b2=np.zeros(3))
    m = {k: 0 * v for k, v in net.items()}
    v = {k: 0 * v for k, v in net.items()}
    Y = np.eye(3)[y]
    for it in range(1, 301):
        F = forward(net, X)
        da = (F["P"] - Y) / NSRC
        du = (da @ net["W2"]) * (F["U"] > 0)
        dz = du * net["g"] / F["stats"][1]
        grads = dict(W2=da.T @ F["A"], b2=da.sum(0), g=(du * F["Zh"]).sum(0), b=du.sum(0), W1=dz.T @ X, b1=dz.sum(0))
        for k, gr in grads.items():
            m[k] = 0.9 * m[k] + 0.1 * gr
            v[k] = 0.999 * v[k] + 0.001 * gr**2
            net[k] = net[k] - 0.03 * (m[k] / (1 - 0.9**it)) / (np.sqrt(v[k] / (1 - 0.999**it)) + 1e-8)
    F = forward(net, X)
    net["src"] = F["stats"]
    return net, np.mean(F["P"].argmax(1) == y)


def entropy(P):
    return -(P * np.log(np.clip(P, 1e-12, None))).sum(1)


def tent_step(net, F, gb, lr):                  # gradient of the mean entropy w.r.t. gamma and beta only
    P = F["P"]
    da = -P * (np.log(np.clip(P, 1e-12, None)) + entropy(P)[:, None]) / len(P)
    du = (da @ net["W2"]) * (F["U"] > 0)
    return gb[0] - lr * (du * F["Zh"]).sum(0), gb[1] - lr * du.sum(0)


net, src_acc = train()
pc = (1 - LSHIFT) / 3 + LSHIFT * np.eye(3)[0]
gb = (net["g"].copy(), net["b"].copy())
rows = []
for t in range(NB):
    y = rng.choice(3, BATCH, p=pc)
    X = corrupt(blobs(y), CORR)
    Fs, Fb, Ft = forward(net, X, net["src"]), forward(net, X), forward(net, X, gb=gb)   # TENT predicts, then updates
    shares = np.bincount(Ft["P"].argmax(1), minlength=3) / BATCH
    rows.append([np.mean(F["P"].argmax(1) == y) for F in (Fs, Fb, Ft)] + list(shares))
    gb = tent_step(net, Ft, gb, LR)
rows = np.array(rows)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
smooth = lambda a: np.convolve(a, np.ones(5) / 5, mode="valid")
for k, (name, col, ls) in enumerate([("source model", "k", "--"), ("BN statistics from each batch", "C3", "-"),
                                     ("TENT", "C4", "-")]):
    ax1.plot(np.arange(5, NB + 1), smooth(rows[:, k]), color=col, ls=ls, lw=2, label=name)
ax1.axhline(1 / 3, color="0.6", ls=":")
ax1.set(xlabel="test batch", ylabel="accuracy (running mean of 5)", ylim=(0, 1), title="Accuracy along the stream")
ax1.legend(fontsize=8)
ax2.stackplot(np.arange(1, NB + 1), rows[:, 3:].T, colors=["C0", "C1", "C2"], alpha=0.8,
              labels=["class 1", "class 2", "class 3"])
ax2.plot([1, NB], [pc[0]] * 2, "k--", lw=1)
ax2.plot([1, NB], [pc[0] + pc[1]] * 2, "k--", lw=1)
ax2.set(xlabel="test batch", ylabel="share of TENT's predictions", ylim=(0, 1), xlim=(1, NB),
        title="Collapse monitor (dashed: true shares)")
ax2.legend(fontsize=8, loc="lower left")

print(f"source model on clean data {src_acc:.1%}")
print(f"on the stream: source {rows[:, 0].mean():.1%}   BN statistics {rows[:, 1].mean():.1%}   "
      f"TENT {rows[:, 2].mean():.1%}   (TENT last 10 batches {rows[-10:, 2].mean():.1%})")
plt.show()
