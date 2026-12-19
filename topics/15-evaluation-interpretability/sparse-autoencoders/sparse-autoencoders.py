"""Sparse autoencoder on toy superposition.

Six hidden features are squeezed into two dimensions. A sparse autoencoder
with hand-written gradients and Adam tries to find their directions again.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SPARSITY = "topk"    # topk: keep the K largest activations; l1: ReLU with an L1 penalty
K = 1                # 1 to 4 (topk only)
LATENTS = 6          # size of the dictionary, 2 to 16. With 6, only about 4 of 10 seeds find every feature
L1_PENALTY = 0.1     # 0 to 0.3 (l1 only)
RESAMPLE = True      # revive dead latents every 400 steps
DENSITY = 0.08       # probability that a feature is active, 0.02 to 0.6
STEPS = 6000
SEED = 2

N_FEATURES = 6
angle = 2 * np.pi * np.arange(N_FEATURES) / N_FEATURES + 0.3
TRUE = np.c_[np.cos(angle), np.sin(angle)]           # one direction per hidden feature
rng = np.random.default_rng(SEED)


def activations(n):
    """Each feature is on with probability DENSITY; the 2-D activation is the sum of the active ones."""
    strength = rng.random((n, N_FEATURES)) * (rng.random((n, N_FEATURES)) < DENSITY)
    return strength @ TRUE


def encode(x):
    z = np.maximum(0, (x - b_dec) @ W_enc.T + b_enc)
    if SPARSITY == "topk":
        kth = np.sort(z, axis=1)[:, -min(K, LATENTS)]
        z = np.where(z >= kth[:, None], z, 0)
    return z


def decode(z):
    return z @ W_dec + b_dec


def gradients(x):
    z = encode(x)
    error = decode(z) - x
    dz = 2 * error @ W_dec.T + (L1_PENALTY if SPARSITY == "l1" else 0)   # d loss / d z
    dz = dz * (z > 0)                                                    # silent latents learn nothing
    grads = [dz.T @ (x - b_dec), dz.sum(0), 2 * z.T @ error, (2 * error - dz @ W_enc).sum(0)]
    return [g / len(x) for g in grads], np.mean(np.sum(error**2, 1)), np.mean(np.sum(z > 0, 1))


def revive_dead():
    """Point latents that never fire at the inputs with the worst reconstruction."""
    x = activations(512)
    z = encode(x)
    worst = x[np.argsort(-np.sum((decode(z) - x) ** 2, 1))]
    for r, j in enumerate(np.flatnonzero(~(z > 0).any(0))):
        direction = worst[r] / max(np.linalg.norm(worst[r]), 1e-9)
        W_dec[j], W_enc[j], b_enc[j] = direction, 0.5 * direction, 0
        for moment in (m, v):
            moment[0][j], moment[1][j], moment[2][j] = 0, 0, 0


# --- train with Adam ----------------------------------------------------
start = rng.uniform(0, 2 * np.pi, LATENTS)
W_dec = np.c_[np.cos(start), np.sin(start)]           # dictionary: one unit vector per latent
W_enc, b_enc, b_dec = W_dec.copy(), np.zeros(LATENTS), np.zeros(2)
params = [W_enc, b_enc, W_dec, b_dec]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
history = []
for step in range(1, STEPS + 1):
    grads, mse, l0 = gradients(activations(64))
    for p, g, mi, vi in zip(params, grads, m, v):
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= 0.01 * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
    W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True)
    history.append((mse, l0))
    if RESAMPLE and step % 400 == 0 and step < 4000:
        revive_dead()

data = activations(500)
alive = (encode(data) > 0).any(0)
cosine = TRUE @ W_dec[alive].T
recovered = (cosine > 0.97).any(1)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["plane", "mse"], ["plane", "l0"]], figsize=(10.5, 5.8), width_ratios=[1.45, 1],
                             layout="constrained")
for i, (a, b) in enumerate(1.5 * TRUE):
    ax["plane"].plot([0, a], [0, b], "--", color="0.6", label="true directions" if i == 0 else None)
ax["plane"].scatter(*data.T, s=8, color="C0", alpha=0.45, label="activations")
for j, d in enumerate(W_dec):
    ax["plane"].annotate("", b_dec + 1.25 * d, b_dec,
                         arrowprops=dict(arrowstyle="-|>", lw=2, color="C1" if alive[j] else "C7"))
ax["plane"].plot([], [], color="C1", lw=2, label="learned directions")
ax["plane"].plot([], [], color="C7", lw=2, label="dead latents")
ax["plane"].set(title=f"{recovered.sum()} of {N_FEATURES} features recovered",
                xlabel="activation 1", ylabel="activation 2", xlim=(-1.7, 1.7), ylim=(-1.7, 2.1),
                aspect="equal")
ax["plane"].legend(loc="upper center", ncols=2)
smooth = np.array(history)[: STEPS // 50 * 50].reshape(-1, 50, 2).mean(1)    # mean of 50 steps
for key, values, color, title in [("mse", smooth[:, 0], "C0", "reconstruction error"),
                                  ("l0", smooth[:, 1], "C1", "L0: active latents per input")]:
    ax[key].plot(50 * np.arange(1, len(values) + 1), values, color=color)
    ax[key].set(title=title, xlabel="training step", ylim=(0, None))

setting = f"k = {K}" if SPARSITY == "topk" else f"penalty {L1_PENALTY}"
final_mse, final_l0 = np.mean(history[-200:], axis=0)
print(f"{SPARSITY}, {setting}, {LATENTS} latents, {STEPS} steps")
print(f"features recovered (cosine > 0.97)   {recovered.sum()} / {N_FEATURES}")
print(f"dead latents                         {(~alive).sum()}")
print(f"reconstruction MSE (last 200 steps)  {final_mse:.4f}")
print(f"L0, active latents per input         {final_l0:.2f}")
plt.show()
