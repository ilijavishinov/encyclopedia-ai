"""Mixture of Depths and early exit: let every input decide how many layers it uses.

A residual network with six small layers learns a two-armed spiral. Version 1 has an output head behind every
layer and stops as soon as one is confident enough. In version 2 only a fixed share of the inputs may pass
through each layer, chosen by a learned router (or at random, as a check).
"""
import numpy as np
import matplotlib.pyplot as plt

THRESHOLD = 0.9       # try 0.7 or 0.98: early exit stops at this confidence
CAPACITY = 0.5        # try 0.125: share of inputs that each layer after the first accepts
LAYERS = 6
WIDTH, HIDDEN = 12, 5
GROUP = 16            # inputs that compete for the seats of a layer
STEPS = 1400
SEED = 6


def spiral(n, rng):
    y, t = rng.integers(0, 2, n), np.sqrt(rng.random(n))
    angle = 2.5 * np.pi * t + np.pi * y
    return 0.95 * t[:, None] * np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.03, (n, 2)), y


def normalize(x):
    """Layer normalization and the function that sends a gradient back through it."""
    c = x - x.mean(1, keepdims=True)
    s = np.sqrt((c ** 2).mean(1, keepdims=True) + 1e-6)
    z = c / s
    return z, lambda g: (g - g.mean(1, keepdims=True) - z * (g * z).mean(1, keepdims=True)) / s


def forward(W, X, kind, rng):
    """Run all layers. kind: 'exit' (everyone uses every layer), 'router' or 'random'."""
    x, steps = np.c_[2 * X, np.ones(len(X))] @ W["in"], []
    for l in range(LAYERS):
        z, back = normalize(x)
        score, seat, gate = np.zeros(len(x)), np.ones(len(x), bool), np.ones(len(x))
        if kind != "exit" and l > 0:
            score = z @ W[f"r{l}"] + W[f"q{l}"]
            rivals = (rng.random(len(x)) if kind == "random" else score).reshape(-1, GROUP)
            seats = max(1, round(CAPACITY * GROUP))
            seat = (rivals >= np.sort(rivals, 1)[:, [-seats]]).ravel()
            if kind == "router":
                gate = 2 / (1 + np.exp(-score))
        u = np.maximum(z @ W[f"A{l}"] + W[f"a{l}"], 0)
        f = u @ W[f"B{l}"]
        x = x + (seat * gate)[:, None] * f
        z2, back2 = normalize(x)
        p = 1 / (1 + np.exp(-(z2 @ W["out"] + W["bias"])))
        steps.append(dict(z=z, back=back, u=u, f=f, seat=seat, gate=gate, z2=z2, back2=back2, p=p))
    return steps


def train(kind):
    rng = np.random.default_rng(SEED)
    W = {"in": rng.normal(0, 1, (3, WIDTH)), "out": rng.normal(0, 0.1, WIDTH), "bias": np.zeros(1)}
    for l in range(LAYERS):
        W |= {f"A{l}": rng.normal(0, np.sqrt(2 / WIDTH), (WIDTH, HIDDEN)),
              f"a{l}": rng.normal(0, 0.5, HIDDEN),
              f"B{l}": rng.normal(0, 0.3 / np.sqrt(HIDDEN), (HIDDEN, WIDTH)),
              f"r{l}": rng.normal(0, 0.3, WIDTH), f"q{l}": np.zeros(1)}
    m, v = ({k: np.zeros_like(w) for k, w in W.items()} for _ in range(2))
    for t in range(1, STEPS + 1):
        X, y = spiral(48, rng)
        steps, G, g = forward(W, X, kind, rng), {k: np.zeros_like(w) for k, w in W.items()}, 0.0
        for l in reversed(range(LAYERS)):
            s = steps[l]
            if kind == "exit" or l == LAYERS - 1:            # this layer has an output head
                e = (s["p"] - y) / len(X) / (LAYERS if kind == "exit" else 1)
                G["out"] += e @ s["z2"]
                G["bias"] += e.sum()
                g = g + s["back2"](e[:, None] * W["out"])
            gf = g * (s["seat"] * s["gate"])[:, None]
            G[f"B{l}"] += s["u"].T @ gf
            gu = gf @ W[f"B{l}"].T * (s["u"] > 0)
            G[f"A{l}"] += s["z"].T @ gu
            G[f"a{l}"] += gu.sum(0)
            gz = gu @ W[f"A{l}"].T
            if kind == "router" and l > 0:                   # the gate is how the router learns
                gr = (g * s["f"]).sum(1) * s["seat"] * s["gate"] * (1 - s["gate"] / 2)
                G[f"r{l}"] += gr @ s["z"]
                G[f"q{l}"] += gr.sum()
                gz = gz + gr[:, None] * W[f"r{l}"]
            g = g + s["back"](gz)
        G["in"] = np.c_[2 * X, np.ones(len(X))].T @ g
        for k in W:                                          # Adam, with a falling learning rate
            m[k] = 0.9 * m[k] + 0.1 * G[k]
            v[k] = 0.999 * v[k] + 0.001 * G[k] ** 2
            rate = 0.004 * min(1, 2 * (1 - t / STEPS))
            W[k] = W[k] - rate * m[k] / (1 - 0.9 ** t) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return W


def early_exit(P, threshold):
    """Index of the first layer that is confident enough; P has one row of probabilities per layer."""
    sure = np.maximum(P, 1 - P) >= threshold
    sure[-1] = True
    return sure.argmax(0)


test_rng = np.random.default_rng(99)
X, y = spiral(2048, test_rng)
P = np.array([s["p"] for s in forward(train("exit"), X, "exit", test_rng)])
fixed = [((p > 0.5) == y).mean() for p in P]
sweep = [(early_exit(P, t), t) for t in np.linspace(0.55, 0.995, 30)]
curve = [((e + 1).mean(), ((P[e, range(len(y))] > 0.5) == y).mean()) for e, _ in sweep]
used = early_exit(P, THRESHOLD) + 1
print("same depth for all:", " ".join(f"{a:.3f}" for a in fixed))
accuracy = ((P[used - 1, range(len(y))] > 0.5) == y).mean()
print(f"early exit at {THRESHOLD}: {used.mean():.2f} layers, {accuracy:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
sc = ax[0].scatter(*X.T, c=used, s=8, cmap="viridis", vmin=1, vmax=LAYERS)
fig.colorbar(sc, ax=ax[0], label="layers used")
ax[0].set(title=f"early exit at confidence {THRESHOLD}", aspect="equal")
ax[2].plot(range(1, LAYERS + 1), fixed, "o--", color="gray", label="same depth for all")
ax[2].plot(*np.array(curve).T, color="C0", lw=2, label="early exit")
for kind, color in (("router", "C2"), ("random", "C3")):
    steps = forward(train(kind), X, kind, test_rng)
    seats = np.array([s["seat"] for s in steps])
    accuracy = ((steps[-1]["p"] > 0.5) == y).mean()
    print(f"MoD, {kind}: {seats.sum(0).mean():.2f} layers, {accuracy:.3f}")
    ax[2].plot(seats.sum(0).mean(), accuracy, "o", ms=8, color=color, label=f"MoD, {kind}")
    if kind == "router":
        ax[1].imshow(seats[:, :32].T, cmap="Blues", vmin=-0.1, vmax=1.4, aspect="auto",
                     extent=(0.5, LAYERS + 0.5, 32, 0))
        ax[1].set(title="Mixture of Depths: who gets a seat", xlabel="layer", ylabel="input")
ax[2].set(title="correct answers for the effort", xlabel="layers used on average", ylabel="accuracy")
ax[2].legend()
plt.show()
