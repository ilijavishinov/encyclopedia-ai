"""Loss spikes and their cures, in one attention head.

Trains a tiny attention head to look up the value stored under a queried key. At a high
learning rate the attention logits grow, and the loss starts to jump. Compares no cure
with QK-norm, soft-capping, z-loss and gradient clipping.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LEARNING_RATE = 0.2
CURE = "QK-norm"          # QK-norm, soft-capping, z-loss or clipping: drawn next to "no cure"
CAP = 10.0                # soft-capping: logits stay between -CAP and CAP
Z_LOSS = 0.01             # weight of (log Z)^2
CLIP = 0.3                # largest gradient norm
STEPS = 400
STARTS = 1                # random starts averaged in the sweep over learning rates (2 on the page)
SEED = 1

KEYS, PAIRS, VALUES, D, BATCH, WARMUP = 24, 8, 8, 16, 16, 20
CURES = ["no cure", "QK-norm", "soft-capping", "z-loss", "clipping"]
embed = np.random.default_rng(99).normal(size=(KEYS, D))                # fixed vectors for the keys
embed *= np.sqrt(D) / 2 / np.linalg.norm(embed, axis=1, keepdims=True)


def rms(v):
    return np.sqrt(np.mean(v**2, axis=-1, keepdims=True)) + 1e-9


def make_batch(rng):
    """PAIRS different keys with random values; one key is queried and its value is the answer."""
    keys = rng.random((BATCH, KEYS)).argsort(axis=1)[:, :PAIRS]
    values = rng.integers(VALUES, size=(BATCH, PAIRS))
    asked = rng.integers(PAIRS, size=BATCH)
    rows = np.arange(BATCH)
    return embed[keys], np.eye(VALUES)[values], embed[keys[rows, asked]], np.eye(VALUES)[values[rows, asked]]


def loss_and_gradients(params, batch, cure):
    WQ, WK, WO, bias = params
    k_in, values, q_in, target = batch
    q, k = q_in @ WQ.T, k_in @ WK.T                                     # (batch, D), (batch, pairs, D)
    if cure == "QK-norm":
        q_size, k_size = rms(q), rms(k)
        q, k = q / q_size, k / k_size
    z = np.einsum("bd,bpd->bp", q, k) / np.sqrt(D)                      # attention logits
    if cure == "soft-capping":
        z = CAP * np.tanh(z / CAP)
    a = np.exp(z - z.max(axis=1, keepdims=True))
    a /= a.sum(axis=1, keepdims=True)
    h = np.einsum("bp,bpv->bv", a, values)                              # mixture of the stored values
    out = h @ WO.T + bias
    top = out.max(axis=1, keepdims=True)
    log_z = top + np.log(np.sum(np.exp(out - top), axis=1, keepdims=True))
    p = np.exp(out - log_z)
    loss = np.mean(log_z[:, 0] - np.sum(out * target, axis=1))

    # backward pass, from the output to the queries and keys
    g_out = (p - target) / BATCH
    if cure == "z-loss":
        g_out += 2 * Z_LOSS * log_z * p / BATCH
    g_a = np.einsum("bpv,bv->bp", values, g_out @ WO)
    g_z = a * (g_a - np.sum(a * g_a, axis=1, keepdims=True)) / np.sqrt(D)
    if cure == "soft-capping":
        g_z *= 1 - (z / CAP)**2                                         # almost 0 far beyond the cap
    g_q, g_k = np.einsum("bp,bpd->bd", g_z, k), g_z[:, :, None] * q[:, None, :]
    if cure == "QK-norm":                                               # only directions matter
        g_q = (g_q - np.mean(g_q * q, axis=-1, keepdims=True) * q) / q_size
        g_k = (g_k - np.mean(g_k * k, axis=-1, keepdims=True) * k) / k_size
    grads = [g_q.T @ q_in, np.einsum("bpd,bpe->de", g_k, k_in), g_out.T @ h, g_out.sum(axis=0)]
    return loss, grads, np.abs(z).max(), np.abs(log_z).mean()


def train(cure, rate, seed):
    """Adam with warm-up. Returns loss, largest attention logit and mean |log Z| of every step."""
    rng = np.random.default_rng([SEED, seed])
    params = [rng.normal(0, D**-0.5, (D, D)), rng.normal(0, D**-0.5, (D, D)),
              rng.normal(0, VALUES**-0.5, (VALUES, VALUES)), np.zeros(VALUES)]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    history = []
    for t in range(1, STEPS + 1):
        loss, grads, *sizes = loss_and_gradients(params, make_batch(rng), cure)
        norm = np.sqrt(sum(np.sum(g**2) for g in grads))
        shrink = min(1, CLIP / norm) if cure == "clipping" else 1
        for p, g, mi, vi in zip(params, grads, m, v):
            mi += 0.1 * (shrink * g - mi)
            vi += 0.01 * ((shrink * g)**2 - vi)
            p -= rate * min(1, t / WARMUP) * (mi / (1 - 0.9**t)) / (np.sqrt(vi / (1 - 0.99**t)) + 1e-8)
        history.append([loss, *sizes])
    return np.array(history).T


def count_spikes(loss):
    """How often the loss jumps 0.3 above the calm level (lower quartile) of the 30 steps before."""
    high = [loss[t] > np.quantile(loss[t - 30:t], 0.25) + 0.3 for t in range(40, len(loss))]
    return int(np.sum(np.diff(high, prepend=False) & np.array(high)))


# --- compute ------------------------------------------------------------
runs = {cure: train(cure, LEARNING_RATE, 0) for cure in CURES}
rates = 10 ** np.linspace(-1.7, -0.1, 9)
sweep = {cure: [np.mean([train(cure, r, 1 + s)[0, STEPS // 2:].mean() for s in range(STARTS)]) for r in rates]
         for cure in CURES}

# --- draw ---------------------------------------------------------------
colors = dict(zip(CURES, ["C7", "C0", "C2", "C6", "C1"]))
fig, axes = plt.subplots(3, 1, figsize=(8, 9), height_ratios=[1.3, 1, 1.2], layout="constrained")
for cure in ["no cure", CURE]:
    axes[0].semilogy(runs[cure][0], color=colors[cure], lw=1.2, label=cure)
    axes[1].semilogy(runs[cure][1], color=colors[cure], lw=1.5, label=cure)
for cure in CURES:
    shown = cure in ("no cure", CURE)
    axes[2].loglog(rates, sweep[cure], "o-", color=colors[cure], label=cure,
                   alpha=1 if shown else 0.5, lw=2.5 if shown else 1.2)
axes[0].axhline(np.log(VALUES), color="0.5", ls="--", lw=1)
axes[0].set(title=f"learning rate {LEARNING_RATE} (dashed: guessing)", ylabel="loss of the batch")
axes[1].set(xlabel="training step", ylabel="largest attention logit")
axes[2].axvline(LEARNING_RATE, color="0.5", ls="--", lw=1)
axes[2].set(xlabel="learning rate", ylabel=f"mean loss, last {STEPS - STEPS // 2} steps")
axes[0].legend()
axes[2].legend(ncols=2)

print(f"learning rate {LEARNING_RATE}; averages over the second half of one run")
print(f"{'':<14}{'spikes':>7}{'mean loss':>11}{'largest logit':>15}{'|log Z|':>9}")
for cure, (loss, logit, log_z) in runs.items():
    half = STEPS // 2
    print(f"{cure:<14}{count_spikes(loss):>7}{loss[half:].mean():>11.4f}"
          f"{np.median(logit[half:]):>15.0f}{np.median(log_z[half:]):>9.1f}")
plt.show()
