"""Grokking: a network memorizes modular addition first and understands it much later.

A two-layer network with squared activations learns (a + b) mod 23 from a part of the table.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SHARE = 0.45           # share of all pairs used for training
WEIGHT_DECAY = 1.0
TABLE = "add"          # add: (a + b) mod p;  sub: (a - b) mod p;  random: no rule at all
STEPS = 1500
SEED = 1

P, HIDDEN = 23, 48
LR, BETA1, BETA2 = 0.01, 0.9, 0.98


def make_table(kind, rng):
    """All p*p questions and their answers."""
    a, b = np.divmod(np.arange(P * P), P)
    c = {"add": (a + b) % P, "sub": (a - b) % P, "random": rng.integers(P, size=P * P)}[kind]
    return a, b, c


def forward(weights, a, b):
    """Look up one number per neuron for a and for b, add them, square, let the outputs vote."""
    U, V, W = weights
    h = U[a] + V[b]
    return h, h**2 @ W


def gradients(weights, a, b, target):
    U, V, W = weights
    h, out = forward(weights, a, b)
    e = 2 * (out - target) / len(a)
    back = 2 * h * (e @ W.T)
    gU, gV = np.zeros_like(U), np.zeros_like(V)
    np.add.at(gU, a, back)
    np.add.at(gV, b, back)
    return gU, gV, (h**2).T @ e


def frequency_share(weights):
    """Power of every frequency in each neuron's input weights, and the share of the strongest one."""
    power = sum(abs(np.fft.rfft(M, axis=0)[1:])**2 for M in weights[:2])
    return power, np.mean(power.max(0) / power.sum(0))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
a, b, c = make_table(TABLE, rng)
onehot = np.eye(P)[c]
order = rng.permutation(P * P)
train, unseen = np.split(order, [round(SHARE * P * P)])

weights = [rng.normal(size=s) / np.sqrt(HIDDEN) for s in [(P, HIDDEN), (P, HIDDEN), (HIDDEN, P)]]
m, v = [0 * w for w in weights], [0 * w for w in weights]
log = []
for t in range(1, STEPS + 1):
    for i, g in enumerate(gradients(weights, a[train], b[train], onehot[train])):
        m[i] = BETA1 * m[i] + (1 - BETA1) * g
        v[i] = BETA2 * v[i] + (1 - BETA2) * g**2
        adam = m[i] / (1 - BETA1**t) / (np.sqrt(v[i] / (1 - BETA2**t)) + 1e-8)
        weights[i] = weights[i] - LR * adam - LR * WEIGHT_DECAY * weights[i]      # AdamW: pull to zero
    if t % 5 == 0:
        out = forward(weights, a, b)[1]
        right, loss = out.argmax(1) == c, np.sum((out - onehot)**2, axis=1)
        log.append([t, right[train].mean(), right[unseen].mean(), loss[train].mean(), loss[unseen].mean(),
                    frequency_share(weights)[1]])
log = np.array(log)

# --- draw ---------------------------------------------------------------
plt.rcParams["axes.grid"] = False
fig, ax = plt.subplot_mosaic([["acc", "acc"], ["table", "freq"], ["loss", "loss"]], figsize=(9, 9.5),
                             height_ratios=[1, 1.3, 0.8], layout="constrained")
t = log[:, 0]
ax["acc"].semilogx(t, log[:, 1], "C0", lw=2.5, label="training pairs")
ax["acc"].semilogx(t, log[:, 2], "C1", lw=2.5, label="unseen pairs")
ax["acc"].semilogx(t, log[:, 5], "C6--", label="hidden progress: share of each neuron's main frequency")
ax["acc"].set(ylabel="accuracy", xlabel="training step", ylim=(-0.02, 1.05), title=f"table: {TABLE}, mod {P}")
ax["acc"].legend(fontsize=8, loc=(0.3, 0.64))
status = np.where(right, 2, 1)
status[train] = 0
colours = plt.matplotlib.colors.ListedColormap(["#cfe0f5", "C7", "C2"])
ax["table"].imshow(status.reshape(P, P), cmap=colours, vmin=0, vmax=2)
ax["table"].set(title="pale: training, green: right, red: wrong", xlabel="b", ylabel="a")
power = frequency_share(weights)[0]
by_frequency = np.argsort(power.argmax(0), kind="stable")
ax["freq"].imshow((power / power.max(0))[:, by_frequency], cmap="Purples", aspect="auto", origin="lower",
                  extent=(0, HIDDEN, 0.5, P // 2 + 0.5))
ax["freq"].set(title="what each neuron responds to", xlabel="neuron (sorted)", ylabel="frequency")
ax["loss"].loglog(t, log[:, 3], "C0", lw=2, label="training pairs")
ax["loss"].loglog(t, log[:, 4], "C1", lw=2, label="unseen pairs")
ax["loss"].set(ylabel="squared error", xlabel="training step")
ax["loss"].legend(fontsize=8)


def first(column, level):
    hit = log[:, column] >= level
    return int(t[hit.argmax()]) if hit.any() else "not reached"


print(f"{len(train)} training pairs, {len(unseen)} unseen pairs, {sum(w.size for w in weights)} weights")
print("all training pairs right at step ", first(1, 1.0))
print("95% of the unseen pairs at step  ", first(2, 0.95))
print(f"at the end: training {log[-1, 1]:.1%}, unseen {log[-1, 2]:.1%}, guessing {1 / P:.1%}")
plt.show()
