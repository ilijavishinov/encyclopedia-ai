"""Backpropagation through time & gradient clipping.

Follows the error signal back through a random recurrent network, then runs
gradient descent on a one-unit network whose loss surface has a cliff.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ACTIVATION = "tanh"   # tanh, relu
STRENGTH = 0.9        # spectral radius of the recurrent weights
WINDOW = 60           # truncation window k: how many steps back the gradient may travel
LEARNING_RATE = 0.3   # bottom plot
CLIP = 0.5            # clipping threshold c
START = (6.5, -3.0)   # starting point (w, b) of the descent
SEED = 4

T, UNITS, SEQUENCES, STEPS = 60, 24, 8, 300
rng = np.random.default_rng(SEED)


def random_weights():
    """Gaussian matrix, rescaled so that its largest |eigenvalue| is STRENGTH."""
    W = rng.normal(size=(UNITS, UNITS))
    return W * STRENGTH / np.abs(np.linalg.eigvals(W)).max()


def bptt(W, activation):
    """Run forward, then walk back. Returns the error norms and the gradient summed over time."""
    f, slope = {"tanh": (np.tanh, lambda h: 1 - h**2),
                "relu": (lambda z: np.maximum(z, 0), lambda h: (h > 0) * 1.0),
                "none": (lambda z: z, np.ones_like)}[activation]
    h = [0.5 * rng.normal(size=UNITS)]
    for _ in range(T):
        h.append(f(W @ h[-1] + 0.15 * rng.normal(size=UNITS)))
    error = readout / np.linalg.norm(readout)      # d loss / d h_T, scaled to length 1
    norms, grad, truncated = [1.0], np.zeros_like(W), None
    for back, t in enumerate(range(T, 0, -1), 1):
        at_input = error * slope(h[t])
        grad += np.outer(at_input, h[t - 1])       # W was used at step t as well: add its share
        if back == WINDOW:
            truncated = grad.copy()
        error = W.T @ at_input
        norms.append(np.linalg.norm(error))
    cosine = (grad * truncated).sum() / (np.linalg.norm(grad) * np.linalg.norm(truncated))
    return np.log10(norms), cosine


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))  # the clip only avoids overflow warnings


def cliff_loss(w, b):
    """One-unit network h = w*sigmoid(h) + b, 50 steps; the final output should be 0.7."""
    h, dw, db = 0.5, 0.0, 0.0                      # dw, db: derivatives of h, carried forward
    for _ in range(50):
        s = sigmoid(h)
        slope = w * s * (1 - s)
        dw, db = s + slope * dw, 1 + slope * db
        h = w * s + b
    s = sigmoid(h)
    outer = 2 * (s - 0.7) * s * (1 - s)
    return (s - 0.7)**2, outer * dw, outer * db


def descend(w, b, clip=None):
    """Gradient descent from many starting points at once (w and b may be arrays)."""
    path, largest = [(w, b)], 0
    for _ in range(STEPS):
        _, gw, gb = cliff_loss(w, b)
        norm = np.hypot(gw, gb)
        largest = np.maximum(largest, norm)
        shrink = 1 if clip is None else np.minimum(1, clip / norm)
        w, b = w - LEARNING_RATE * shrink * gw, b - LEARNING_RATE * shrink * gb
        path.append((w, b))
    return np.array(path), largest, cliff_loss(w, b)[0]


# --- compute ------------------------------------------------------------
W, readout = random_weights(), rng.normal(size=UNITS)
runs = [bptt(W, ACTIVATION) for _ in range(SEQUENCES)]
signal = np.array([r[0] for r in runs])
cosine = np.mean([r[1] for r in runs])
no_activation = np.mean([bptt(W, "none")[0] for _ in range(SEQUENCES)], axis=0)

plain, largest, plain_loss = descend(*START)
clipped, _, clipped_loss = descend(*START, CLIP)

many_w = np.linspace(4.5, 7, 60)                   # 60 starting points along the valley floor
many_b = 0.45 - 0.53 * many_w + 0.1 * rng.normal(size=60)
solved = [(descend(many_w, many_b, c)[2] < 0.01).sum() for c in (None, CLIP)]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), height_ratios=[1, 1.4], layout="constrained")
back = np.arange(T + 1)
top.fill_between(back, signal.min(0), signal.max(0), color="C0", alpha=0.2)
top.plot(back, signal.mean(0), lw=2, label=f"{ACTIVATION} network (mean and range of {SEQUENCES} sequences)")
top.plot(back, no_activation, "--", color="0.4", label="same weights, no activation")
if WINDOW < T:
    top.axvspan(WINDOW, T, color="k", alpha=0.08, label="cut off by truncation")
top.axhline(0, color="0.6", lw=1, ls=":")
top.set(title="How much of the error signal survives", xlabel="steps back in time",
        ylabel="error signal left (log10)", xlim=(0, T))
top.legend()

ww, bb = np.meshgrid(np.linspace(3, 7.5, 300), np.linspace(-4, -0.8, 220))
bottom.pcolormesh(ww, bb, np.sqrt(cliff_loss(ww, bb)[0]), cmap="Blues", vmin=-0.05, vmax=0.95, rasterized=True)
bottom.plot(*clipped.T, color="C2", lw=1.8, label=f"clipped at {CLIP}: final loss {clipped_loss:.3f}")
bottom.plot(*plain.T, color="C1", lw=1.8, label=f"plain: final loss {plain_loss:.3f}")
bottom.plot(*START, "ko", mfc="white", ms=9)
bottom.set(title="The cliff: loss of a one-unit recurrent network (dark = high)", xlabel="recurrent weight w",
           ylabel="bias b", xlim=(3, 7.5), ylim=(-4, -0.8))
bottom.grid(False)
bottom.legend(loc="upper right", facecolor="white", frameon=True)

print(f"signal left 50 steps back        {10**signal.mean(0)[50]:.2g}")
print(f"truncated vs full gradient       cosine {cosine:.2f} (window {WINDOW})")
print(f"largest raw gradient met         {largest:.1f}")
print(f"final loss                       plain {plain_loss:.3f}, clipped {clipped_loss:.3f}")
print(f"60 starts solved                 plain {solved[0]}, clipped {solved[1]}")
plt.show()
