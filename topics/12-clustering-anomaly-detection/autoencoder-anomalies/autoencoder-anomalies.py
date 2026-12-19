"""Autoencoder anomalies: unusual means hard to reconstruct.

Trains a small autoencoder on normal "heartbeats" with hand-written backpropagation and
flags signals whose reconstruction error is unusually large.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ANOMALY = "missing"     # spike, missing, order, noisy, big
BOTTLENECK = 2          # size of the code, 1 to 16
NONLINEAR = True        # False: linear network, equivalent to PCA
CONTAMINATION = 0.0     # share of anomalies hidden in the training data
EPOCHS = 60
SEED = 17
D, HIDDEN = 32, 24


def wave(centre, width):
    return np.exp(-((np.arange(D) - centre) ** 2) / (2 * width**2))


def signals(n, kind, rng):
    """A tall wave followed by a low broad one; amplitudes, position and noise vary."""
    shift = rng.normal(0, 1.3, (n, 1))
    tall, low = rng.normal(1, 0.13, (n, 1)), rng.normal(0.6, 0.1, (n, 1))
    first, second = (21, 9) if kind == "order" else (9, 21)
    X = tall * wave(first + shift, 1.8)
    if kind != "missing":
        X = X + low * wave(second + shift, 3.2)
    if kind == "spike":
        X = X + 0.7 * wave(rng.uniform(4, 26, (n, 1)), 0.8)
    if kind == "big":
        X = 2 * X
    return X + rng.normal(0, 0.2 if kind == "noisy" else 0.05, (n, D))


class Autoencoder:
    """D -> HIDDEN -> BOTTLENECK -> HIDDEN -> D, trained with Adam."""
    def __init__(self, rng):
        sizes = [D, HIDDEN, BOTTLENECK, HIDDEN, D]
        self.W = [rng.normal(0, np.sqrt(1 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.params = self.W + self.b
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def layers(self, X):
        out = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = out[-1] @ W + b
            out.append(np.tanh(z) if NONLINEAR and i in (0, 2) else z)      # code and output stay linear
        return out

    def rebuild(self, X):
        return self.layers(X)[-1]

    def train_step(self, X, rate):
        A = self.layers(X)
        delta, grads = (A[-1] - X) / len(X), [None] * 8
        for i in (3, 2, 1, 0):                                   # chain rule, from the output backwards
            if NONLINEAR and i in (0, 2):
                delta = delta * (1 - A[i + 1] ** 2)
            grads[i], grads[4 + i] = A[i].T @ delta, delta.sum(0)
            delta = delta @ self.W[i].T
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            p -= rate * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def error(net, X):
    return ((net.rebuild(X) - X) ** 2).mean(1)


# --- train on normal data -----------------------------------------------
rng = np.random.default_rng(SEED)
hidden = round(240 * CONTAMINATION)
train = np.vstack([signals(hidden, ANOMALY, rng), signals(240 - hidden, "normal", rng)])
validation, normal, anomalous = signals(400, "normal", rng), signals(200, "normal", rng), signals(200, ANOMALY, rng)
net, history = Autoencoder(rng), []
for epoch in range(EPOCHS):
    history.append((error(net, normal).mean(), error(net, anomalous).mean()))
    for batch in np.array_split(rng.permutation(240), 15):
        net.train_step(train[batch], 0.01 * (1 - 0.8 * epoch / EPOCHS))
history.append((error(net, normal).mean(), error(net, anomalous).mean()))

threshold = np.quantile(error(net, validation), 0.95)            # accept 5% false alarms
e_normal, e_anomalous = error(net, normal), error(net, anomalous)
auc = (e_anomalous[:, None] > e_normal).mean()                   # chance that an anomaly scores higher

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9.5, 7), layout="constrained")
for a, X, name in [(ax[0, 0], normal, "normal"), (ax[0, 1], anomalous, f"anomaly: {ANOMALY}")]:
    x, copy = X[0], net.rebuild(X[:1])[0]
    a.plot(x, color="k", label="input")
    a.plot(copy, "--", label="reconstruction")
    a.fill_between(np.arange(D), x, copy, color="C7", alpha=0.3, label="error")
    a.set(title=f"{name}, error {error(net, X[:1])[0]:.4f}", xlabel="time")
    a.legend(loc="upper right")
bins = np.logspace(np.log10(min(e_normal.min(), e_anomalous.min())), np.log10(max(e_normal.max(), e_anomalous.max())), 36)
ax[1, 0].hist(e_normal, bins, color="C2", alpha=0.65, label="normal")
ax[1, 0].hist(e_anomalous, bins, color="C7", alpha=0.6, label="anomalous")
ax[1, 0].axvline(threshold, color="k", ls="--", label="threshold")
ax[1, 0].set(xscale="log", title=f"reconstruction errors, AUC {auc:.3f}", xlabel="error")
ax[1, 0].legend()
ax[1, 1].semilogy([h[0] for h in history], color="C2", label="normal")
ax[1, 1].semilogy([h[1] for h in history], color="C7", label="anomalous (not trained on)")
ax[1, 1].set(title="mean error during training", xlabel="epoch")
ax[1, 1].legend()

print(f"bottleneck {BOTTLENECK}, {'nonlinear' if NONLINEAR else 'linear'} network, anomaly: {ANOMALY}")
print(f"mean error          normal {e_normal.mean():.4f}, anomalous {e_anomalous.mean():.4f}")
print(f"ROC AUC             {auc:.3f}")
print(f"anomalies caught    {(e_anomalous > threshold).mean():.0%}")
print(f"false alarms        {(e_normal > threshold).mean():.0%}")
plt.show()
