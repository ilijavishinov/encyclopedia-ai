"""Muon: every direction of a weight matrix learns at the same speed.

Trains one linear layer on badly conditioned inputs with SGD + momentum, Adam
and Muon. Muon replaces the momentum matrix by (almost) the nearest orthogonal
matrix, computed with a few matrix products instead of an SVD.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CONDITION = 2.0       # log10 of the condition number of the input covariance, 0 to 3
NEWTON_SCHULZ = 5     # iterations, 0 to 10
STEPS = 300
D, EXAMPLES = 16, 256
SEED = 1
MOMENTUM = 0.9


def newton_schulz(M, iterations):
    """Push all singular values of M towards 1, and keep its singular vectors."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = M / np.linalg.norm(M)
    for _ in range(iterations):
        S = X @ X.T
        X = a * X + b * S @ X + c * S @ S @ X
    return X


def loss(W):
    return np.mean(np.sum((X @ (W - W_true).T)**2, axis=1))


def gradient(W):
    return 2 * (W - W_true) @ X.T @ X / len(X)


def sgd(G, state, step):
    state["M"] = MOMENTUM * state["M"] + G
    return 0.05 * state["M"]


def adam(G, state, step):
    state["M"] = 0.9 * state["M"] + 0.1 * G
    state["V"] = 0.999 * state["V"] + 0.001 * G**2            # every single number gets its own scale
    return 0.05 * (state["M"] / (1 - 0.9**step)) / (np.sqrt(state["V"] / (1 - 0.999**step)) + 1e-8)


def muon(G, state, step):
    state["M"] = MOMENTUM * state["M"] + G
    return 0.08 * newton_schulz(MOMENTUM * state["M"] + G, max(1, NEWTON_SCHULZ))   # Nesterov look-ahead


def train(update):
    W, state, losses = np.zeros((D, D)), {"M": 0, "V": 0}, []
    for step in range(1, STEPS + 1):
        decay = max(0.02, 1 - step / STEPS)                   # the learning rate falls linearly for all three
        W = W - decay * update(gradient(W), state, step)
        losses.append(loss(W) / loss(np.zeros((D, D))))
    return np.array(losses)


# --- data: inputs with very different variance in different directions --
rng = np.random.default_rng(SEED)
W_true = rng.normal(size=(D, D))
scales = 10 ** (-CONDITION * np.arange(D) / (D - 1) / 2)
rotation = np.linalg.qr(rng.normal(size=(D, D)))[0]
X = (rng.normal(size=(EXAMPLES, D)) * scales) @ rotation.T

curves = {"SGD + momentum": train(sgd), "Adam": train(adam), "Muon": train(muon)}
G = gradient(np.zeros((D, D)))                                # the momentum matrix after the first step
before = np.linalg.svd(G, compute_uv=False)
after = np.linalg.svd(newton_schulz(G, NEWTON_SCHULZ), compute_uv=False)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), height_ratios=[1.3, 1], layout="constrained")
for (name, curve), color in zip(curves.items(), ("C3", "C2", "C0")):
    top.semilogy(np.arange(1, STEPS + 1), curve, color=color, lw=2, label=name)
top.set(title=f"input condition number 10^{CONDITION:g}", xlabel="training step",
        ylabel="loss / initial loss")
top.legend()
index = np.arange(1, D + 1)
bottom.bar(index - 0.2, before / before[0], 0.38, color="0.7", label="momentum matrix (largest = 1)")
bottom.bar(index + 0.2, after, 0.38, color="C0", label=f"after {NEWTON_SCHULZ} Newton-Schulz steps")
bottom.axhline(1, color="k", ls="--", lw=1)
bottom.set(yscale="log", ylim=(1e-5, 8), xlabel="singular value, sorted", ylabel="size", xticks=index)
bottom.legend(loc="upper right", ncols=2)

print(f"condition number 10^{CONDITION:g}       step 20    step 100    step {STEPS}")
for name, curve in curves.items():
    print(f"{name:<22}" + "".join(f"{curve[min(s, STEPS) - 1]:>12.1e}" for s in (20, 100, STEPS)))
near_one = np.sum((after > 0.7) & (after < 1.2))
print(f"singular values: {before[-1] / before[0]:.1e} to 1 before,"
      f" {after.min():.2g} to {after.max():.2g} after {NEWTON_SCHULZ} steps"
      f" ({near_one} of {D} between 0.7 and 1.2)")
plt.show()
