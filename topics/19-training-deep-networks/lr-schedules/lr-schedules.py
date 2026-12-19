"""Learning-rate schedules: start careful, go fast, land softly.

Runs noisy gradient descent in a valley that is 1000 times steeper in one
direction than in another, with two schedules, and compares the loss.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SCHEDULE = "cosine"         # constant, step, cosine, linear, inverse sqrt, wsd (warmup-stable-decay)
COMPARE_WITH = "constant"   # one of these, or None
PEAK = 0.15                 # highest learning rate, 0.05 to 0.25
WARMUP = 100                # steps of linear warmup, 0 to 400
NOISE = 1.5                 # gradient noise σ
STEPS = 2000
RUNS = 20                   # independent runs; the figure shows the first one
SEED = 1
CURVATURE = np.logspace(-2, 1, 20)   # second derivative of the loss along each of the 20 axes


def learning_rate(name, t):
    if t < WARMUP:
        return PEAK * (t + 1) / WARMUP
    low = 0.01 * PEAK
    u = (t - WARMUP) / max(1, STEPS - WARMUP)                # progress after the warmup, 0 to 1
    if name == "constant":
        return PEAK
    if name == "step":                                       # divide by 10 at 50% and again at 75%
        return PEAK * (1 if u < 0.5 else 0.1 if u < 0.75 else 0.01)
    if name == "cosine":
        return low + 0.5 * (PEAK - low) * (1 + np.cos(np.pi * u))
    if name == "linear":
        return low + (PEAK - low) * (1 - u)
    if name == "inverse sqrt":
        return PEAK * np.sqrt(max(1, WARMUP) / max(1, t))
    if name == "wsd":                                        # constant, then a linear decay in the last 20%
        return PEAK if t < 0.8 * STEPS else low + (PEAK - low) * (1 - (t - 0.8 * STEPS) / (0.2 * STEPS))
    raise ValueError(name)


def descend(name):
    """Loss = ½ Σ curvature · x². The gradient noise is larger in steep directions. Returns [run, step]."""
    rng = np.random.default_rng(SEED)
    x, loss = np.full((RUNS, len(CURVATURE)), 3.0), []
    for t in range(STEPS):
        gradient = CURVATURE * x + NOISE * np.sqrt(CURVATURE) * rng.normal(size=x.shape)
        x = np.clip(x - learning_rate(name, t) * gradient, -1e6, 1e6)     # clip: a diverging run stays finite
        loss.append(0.5 * (CURVATURE * x**2).sum(1))
    return np.array(loss).T


def noise_floor(rate):
    """Exact average loss at which a constant learning rate gets stuck (infinite above 2 / curvature)."""
    if rate * CURVATURE.max() >= 2:
        return np.inf
    return np.sum(rate * NOISE**2 * CURVATURE / (2 * (2 - rate * CURVATURE)))


def final(loss):
    return loss[..., -100:].mean(-1)


# --- compute and draw ---------------------------------------------------
names = list(dict.fromkeys(n for n in (SCHEDULE, COMPARE_WITH) if n))
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), height_ratios=[1, 1.6], sharex=True,
                                  layout="constrained")
for name, style in zip(names, ("C0-", "C1--")):
    top.plot([learning_rate(name, t) for t in range(STEPS)], style, lw=2, label=name)
    loss = descend(name)[0]
    smooth = np.convolve(loss, np.ones(16))[:STEPS] / np.minimum(np.arange(STEPS) + 1, 16)   # 16-step average
    bottom.semilogy(smooth, style, lw=1.5, label=f"{name}: ends at {final(loss):.3g}")
limit = 2 / CURVATURE.max()
if PEAK > 0.8 * limit:
    top.axhline(limit, color="C7", ls=":", label="stability limit")
if 0 < noise_floor(PEAK) < np.inf:
    bottom.axhline(noise_floor(PEAK), color="0.4", ls=":", label=f"noise floor at rate {PEAK:g} (theory)")
top.set(ylabel="learning rate", ylim=(0, None))
top.legend()
bottom.set(xlabel="training step", ylabel="loss (log scale)")
bottom.legend()

print(f"peak rate {PEAK:g}, warmup {WARMUP} steps, noise {NOISE:g}; stability limit 2/λ_max = {limit:.2f}")
print(f"noise floor of a constant rate (theory): {noise_floor(PEAK):.2f}")
print(f"final loss, median of {RUNS} runs:")
for name in ["constant", "step", "cosine", "linear", "inverse sqrt", "wsd"]:
    print(f"  {name:<14}{np.median(final(descend(name))):.3g}")
plt.show()
