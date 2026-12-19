"""Mixed-precision training & loss scaling.

Trains a small network while really rounding its weights, activations and
gradients to FP16, bfloat16 or FP8, with and without the usual remedies.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FORMAT = "FP16"          # FP16, bfloat16, FP8, FP32
LOSS_SCALING = "off"     # off, fixed, dynamic
FIXED_SCALE = 2.0**16
GRADIENT_SIZE = 1e-6     # the loss is multiplied by this, to imitate a deep network with tiny gradients
MASTER_WEIGHTS = True    # keep a 32-bit copy of the weights
STEPS = 600
SEED = 3

SIZES, BATCH, GROWTH_INTERVAL = [1, 24, 24, 1], 24, 25
FORMATS = {  # mantissa bits, smallest normal exponent, largest number
    "FP32": (23, -126, 3.4e38), "bfloat16": (7, -126, 3.39e38), "FP16": (10, -14, 65504.0), "FP8": (3, -6, 448.0)}


def to_format(x, name):
    """Round every entry to the nearest number the format can represent."""
    mantissa, min_exponent, largest = FORMATS[name]
    scale = 1.0
    if name == "FP8" and abs(x).max() > 0:         # FP8: one power-of-two scale per tensor
        scale = 2.0 ** np.floor(np.log2(largest / abs(x).max()))
    x = x * scale
    exponent = np.maximum(np.frexp(x)[1] - 1, min_exponent)
    gap = 2.0 ** (exponent - mantissa)             # distance between neighbouring numbers
    rounded = np.round(x / gap) * gap
    return np.where(abs(rounded) > largest, np.inf * np.sign(x), rounded) / scale


def train(name, scaling, master_weights, size):
    rng = np.random.default_rng(SEED)
    params = []
    for i, (a, b) in enumerate(zip(SIZES, SIZES[1:])):
        std = 1 / np.sqrt(a) if i else 2.5
        params += [rng.normal(0, std, (a, b)), rng.normal(0, std, b)]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    scale = {"off": 1.0, "fixed": FIXED_SCALE, "dynamic": 2.0**16}[scaling]
    log = {"loss": [], "scale": [], "signals": [], "lost": [], "skipped": 0}
    good, t, smooth = 0, 0, None

    for step in range(STEPS):
        W0, b0, W1, b1, W2, b2 = [to_format(p, name) for p in params]      # low-precision copy
        x = rng.uniform(-1, 1, (BATCH, 1))
        y = 0.8 * np.sin(4 * x) + 0.3 * np.cos(9 * x)
        h1 = to_format(np.tanh(x @ W0 + b0), name)
        h2 = to_format(np.tanh(h1 @ W1 + b1), name)
        error = to_format(h2 @ W2 + b2, name) - y
        loss = np.mean(error**2)
        smooth = loss if smooth is None else 0.95 * smooth + 0.05 * loss
        log["loss"].append(smooth)
        log["scale"].append(scale)

        # backward pass: the loss is multiplied by `scale`, so all signals are
        d3 = to_format(scale * size * 2 * error / BATCH, name)
        exact2 = (d3 @ W2.T) * (1 - h2**2)
        d2 = to_format(exact2, name)
        exact1 = (d2 @ W1.T) * (1 - h1**2)
        d1 = to_format(exact1, name)
        grads = [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3, d3.sum(0)]
        grads = [to_format(g, name) for g in grads]
        log["signals"].append(np.r_[exact1.ravel(), exact2.ravel()] / scale)
        log["lost"].append(np.mean(np.r_[d1[abs(h1) < 1], d2[abs(h2) < 1]] == 0))

        if not all(np.isfinite(g).all() for g in grads):
            if scaling != "dynamic":
                log["failed"] = step
                break                              # infinite gradients would turn the weights into NaN
            scale, good = scale / 2, 0
            log["skipped"] += 1
            continue
        t += 1
        lr = 0.004 * (1 - 0.95 * step / STEPS)
        for p, g, mi, vi in zip(params, grads, m, v):
            g = g / scale / size                   # unscale in high precision, then plain Adam
            mi += 0.1 * (g - mi)
            vi += 0.001 * (g**2 - vi)
            p -= lr * (mi / (1 - 0.9**t)) / (np.sqrt(vi / (1 - 0.999**t)) + 1e-8)
            if not master_weights:
                p[...] = to_format(p, name)
        good += 1
        if scaling == "dynamic" and good >= GROWTH_INTERVAL:
            scale, good = scale * 2, 0
    return log


# --- compute ------------------------------------------------------------
with np.errstate(over="ignore", invalid="ignore"):    # overflow is part of the experiment
    reference = train("FP32", "off", True, 1.0)
    run = train(FORMAT, LOSS_SCALING, MASTER_WEIGHTS, GRADIENT_SIZE)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(8, 8.5), height_ratios=[1, 1.2, 0.6], layout="constrained")
mantissa, low, largest = FORMATS[FORMAT]
signals = np.concatenate(reference["signals"])
signals = np.log2(abs(signals[signals != 0]) * GRADIENT_SIZE)
weight = np.full(len(signals), 1 / len(signals))
last_scale = run["scale"][-1]
if last_scale != 1:
    ax[0].hist(signals, np.arange(-62, 25), weights=weight, color="0.8", label="without scaling")
ax[0].hist(signals + np.log2(last_scale), np.arange(-62, 25), weights=weight, color="C6",
           label=f"gradients × loss scale 2^{np.log2(last_scale):.0f}")
if FORMAT == "FP16":
    ax[0].axvspan(-62, low - mantissa - 1, color="C7", alpha=0.15, label="rounds to 0")
    ax[0].axvspan(low - mantissa - 1, low, color="C3", alpha=0.18, label="fewer correct bits")
    ax[0].axvspan(np.log2(largest), 24, color="C7", alpha=0.3, label="overflow")
ax[0].set(title=f"backward signals and the range of {FORMAT}", xlabel="size (power of 2)", ylabel="share",
          xlim=(-62, 24))
ax[0].legend(loc="upper left", fontsize=7.5)

ax[1].semilogy(reference["loss"], "k--", label="everything in FP32")
weights_kept = " + 32-bit master weights" if MASTER_WEIGHTS else ", weights too"
ax[1].semilogy(run["loss"], "C6", lw=2, label=FORMAT + weights_kept)
ax[1].set(title="training loss", xlabel="training step", ylabel="loss", xlim=(0, STEPS))
ax[1].legend()
ax[2].plot(np.log2(run["scale"]), "C1")
ax[2].set(title=f"loss scale ({LOSS_SCALING}), {run['skipped']} steps skipped", xlabel="training step",
          ylabel="log2 S", xlim=(0, STEPS))

print(f"final loss FP32            {reference['loss'][-1]:.5f}")
result = f"failed at step {run['failed']} (overflow)" if "failed" in run else f"{run['loss'][-1]:.5f}"
print(f"final loss {FORMAT:<15} {result}")
print(f"backward signals lost      {np.mean(run['lost']):.1%}")
print(f"steps skipped              {run['skipped']}")
plt.show()
