"""Long-context extension: RoPE frequency scaling and ALiBi.

Takes two attention heads that work inside a trained context window, stretches the window,
and shows what position interpolation, NTK-aware scaling and YaRN do to them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "none"          # none, PI, NTK, YaRN
STRETCH = 4              # new context length / trained context length
TRAINED = 1024           # context length seen in training
WINDOW = 64              # the local head attends evenly to this many recent tokens
PAIRS = 16               # number of rotating coordinate pairs per head
BASE = 10000.0
METHODS = ["none", "PI", "NTK", "YaRN"]

dim = 2 * PAIRS
trained_speed = BASE ** (-2 * np.arange(PAIRS) / dim)     # radians per token of every pair


def speeds(method):
    """Rotation speed of every pair after the extension, and the factor on the attention scores."""
    s, theta = STRETCH, trained_speed
    if method == "PI":                                    # squeeze all positions into the trained range
        return theta / s, 1.0
    if method == "NTK":                              # change the base: fast pairs stay, slow pairs slow down
        return (BASE * s ** (dim / (dim - 2))) ** (-2 * np.arange(PAIRS) / dim), 1.0
    if method == "YaRN":                             # decide per pair, by its turns within the trained window
        turns = TRAINED * theta / (2 * np.pi)
        keep = np.clip((turns - 1) / (32 - 1), 0, 1)
        return (1 - keep) * theta / s + keep * theta, (0.1 * np.log(s) + 1) ** 2
    return theta, 1.0


def features(distance, speed):
    angle = np.outer(distance, speed)
    return np.hstack([np.cos(angle), np.sin(angle)])


def previous_token_head(distance, speed):
    """Query = key rotated by one step, so in training the score peaks at distance 1."""
    return 2 * (features(distance, speed) @ features([1], trained_speed)[0])


def fit_local_head():
    """Weights on the RoPE features so that the score is 0 inside the window and -8 outside (ridge fit)."""
    d = np.arange(TRAINED)
    X, y = features(d, trained_speed), np.where(d < WINDOW, 0.0, -8.0)
    return np.linalg.solve(X.T @ X + 1e-2 * TRAINED * np.eye(dim), X.T @ y)


def attention(score):
    p = np.exp(score - score.max())
    return p / p.sum()


new = TRAINED * STRETCH
d = np.arange(new)
local_weights = fit_local_head()
fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
print(f"trained on {TRAINED} tokens, now reading {new}; chosen method: {METHOD}")
print(f"{'method':<8}{'previous-token head looks back':>32}{'weight there':>14}"
      f"{'local head beyond training':>28}{'inside window':>15}")
for i, method in enumerate(METHODS):
    speed, sharpen = speeds(method)
    prev = attention(sharpen * previous_token_head(d, speed))
    score = sharpen * features(d, speed) @ local_weights
    local = attention(score)
    style = dict(color=f"C{i}", lw=2.8 if method == METHOD else 1.3, label=method)
    ax[0, 0].plot(np.arange(1, PAIRS + 1), 2 * np.pi / speed, "o-", ms=3, **style)
    ax[0, 1].plot(d[:13], prev[:13], "o-", ms=3, **style)
    ax[1, 0].plot(d, score, **style)
    ax[1, 1].plot(d, np.cumsum(local), **style)
    print(f"{method:<8}{f'{prev.argmax()} tokens':>32}{prev.max():>14.2f}"
          f"{local[TRAINED:].sum():>28.0%}{local[:WINDOW].sum():>15.0%}")
slope = 8 / (2 * WINDOW)                                  # ALiBi: no rotation, a straight penalty instead
alibi = attention(-slope * d)
ax[1, 1].plot(d, np.cumsum(alibi), "k:", label="ALiBi")
print(f"{'ALiBi':<8}{'-':>32}{'-':>14}{alibi[TRAINED:].sum():>28.0%}{alibi[:WINDOW].sum():>15.0%}")

ax[0, 0].axhline(TRAINED, color="0.6", ls="--")
ax[0, 0].axhline(new, color="0.6", ls=":")
ax[0, 0].set(title="tokens per full turn (dashed: trained, dotted: new length)",
             xlabel="coordinate pair", yscale="log")
ax[0, 1].set(title="previous-token head: attention by distance", xlabel="tokens back")
ax[1, 0].axvspan(0, TRAINED, color="0.9")
ax[1, 0].set(title="local head: score by distance (grey: trained range)", xlabel="tokens back")
ax[1, 1].axvspan(0, TRAINED, color="0.9")
ax[1, 1].set(title="local head: attention within this distance", xlabel="tokens back", ylim=(0, 1.02))
ax[0, 0].legend()
ax[1, 1].legend(loc="center right")
plt.show()
