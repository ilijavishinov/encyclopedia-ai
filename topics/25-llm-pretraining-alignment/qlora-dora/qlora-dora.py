"""QLoRA, DoRA & adapters.

Rounds a pretrained weight matrix to 4 bits, then trains a low-rank correction
(LoRA) and its magnitude-aware version (DoRA) on top, and counts GPU memory.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BASE = "NF4"          # NF4, INT4, 2-bit, 16-bit: precision of the frozen weights
RANK = 4
RESCALING = 0.3       # how much the task needs to rescale weight columns (0 = not at all)
MODEL_SIZE = "65B"    # 7B, 13B, 33B, 65B (memory plot)
STEPS = 400
SEED = 4
D = 24                # size of the toy matrix

LEVELS = {            # values a stored weight can take, relative to the largest weight of its block
    "NF4": np.array([-1, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0,
                     0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1]),
    "INT4": np.arange(-7, 8) / 7,
    "2-bit": np.array([-1, -1 / 3, 1 / 3, 1]),
    "16-bit": None,
}
MODELS = {            # billions of parameters, width, layers, feed-forward width (LLaMA family)
    "7B": (7, 4096, 32, 11008), "13B": (13, 5120, 40, 13824),
    "33B": (33, 6656, 60, 17920), "65B": (65, 8192, 80, 22016),
}


def quantize(W, levels, block=64):
    """Scale each block of 64 weights to [-1, 1] and round to the nearest allowed level."""
    if levels is None:
        return W.copy()
    blocks = W.reshape(-1, block)
    scale = np.abs(blocks).max(1, keepdims=True)
    nearest = np.abs(blocks[..., None] / scale[..., None] - levels).argmin(-1)
    return (levels[nearest] * scale).reshape(W.shape)


class Adam:
    def __init__(self, p):
        self.p, self.m, self.v, self.t = p, np.zeros_like(p), np.zeros_like(p), 0

    def step(self, g, lr):
        self.t += 1
        self.m += 0.1 * (g - self.m)
        self.v += 0.001 * (g**2 - self.v)
        self.p -= lr * (self.m / (1 - 0.9**self.t)) / (np.sqrt(self.v / (1 - 0.999**self.t)) + 1e-8)


def train(method, base, target, rng):
    """Minimise the squared error of the adapted matrix. Returns the error (start = 1) at every step."""
    W, B = base.copy(), np.zeros((D, RANK))
    A = rng.normal(0, 0.3 / np.sqrt(RANK), (RANK, D))
    length = np.linalg.norm(base, axis=0)            # DoRA's trainable column lengths
    params = [W] if method == "full" else [B, A, length] if method == "DoRA" else [B, A]
    optimizers = [Adam(p) for p in params]
    errors = []
    for step in range(STEPS + 1):
        raw = W if method == "full" else base + B @ A
        norm = np.linalg.norm(raw, axis=0)
        adapted = raw * length / norm if method == "DoRA" else raw
        G = 2 * (adapted - target)
        errors.append(np.sum((adapted - target) ** 2) / np.sum((target - W0) ** 2))
        if method == "full":
            grads = [G]
        elif method == "LoRA":
            grads = [G @ A.T, B.T @ G]
        else:                                        # the norm is treated as a constant, as in the paper
            g_raw = G * length / norm
            grads = [g_raw @ A.T, B.T @ g_raw, np.sum(G * raw / norm, axis=0)]
        for opt, g in zip(optimizers, grads):
            opt.step(g, 0.02 * (1 - 0.95 * step / STEPS))
    return np.array(errors)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
W0 = rng.normal(0, 1 / np.sqrt(D), (D, D))
low_rank_change = 0.35 / np.sqrt(D) * rng.normal(size=(D, 3)) @ rng.normal(size=(3, D))
target = (W0 + low_rank_change) * (1 + RESCALING * np.clip(rng.normal(size=D), -2, 2))
base = quantize(W0, LEVELS[BASE])
curves = {"full": train("full", W0, target, rng), "LoRA": train("LoRA", base, target, rng),
          "DoRA": train("DoRA", base, target, rng)}
leftover = np.linalg.svd(target - base, compute_uv=False)[RANK:]     # Eckart-Young: best rank-r correction
floor = np.sum(leftover**2) / np.sum((target - W0) ** 2)

weights = rng.normal(size=4096)
rounding = {k: np.sqrt(np.mean((quantize(weights, q) - weights) ** 2)) for k, q in LEVELS.items()}

billions, width, layers, ff = MODELS[MODEL_SIZE]
# rank 16 on all linear layers, in billions
adapter = 16 * layers * (11 * width + 3 * ff) / 1e9
memory = {                                                           # GB: weights, gradients, Adam states
    "full": (2 * billions, 2 * billions, 8 * billions),
    "LoRA, 16-bit": (2 * billions, 4 * adapter, 12 * adapter),
    "QLoRA, 4-bit": (4.127 / 8 * billions, 4 * adapter, 12 * adapter),
}

# --- draw ---------------------------------------------------------------
fig, (a, b, c) = plt.subplots(3, 1, figsize=(8.5, 9), height_ratios=[1, 1.5, 0.9], layout="constrained")
blocks = weights.reshape(-1, 64)
a.hist((blocks / np.abs(blocks).max(1, keepdims=True)).ravel(), 50, color="0.75", label="pretrained weights")
if LEVELS[BASE] is not None:
    for i, v in enumerate(LEVELS[BASE]):
        a.axvline(v, color="C0", lw=1.5, label=f"values {BASE} can store" if i == 0 else None)
a.set(title="Where the stored values sit", xlabel="weight ÷ largest weight in its block of 64",
      ylabel="count")
a.legend()

for (name, e), color in zip(curves.items(), ["0.4", "C0", "C1"]):
    b.semilogy(np.maximum(e, 1e-5), color=color, label=name if name == "full" else f"{name} on {BASE} base")
b.axhline(max(floor, 1e-5), color="C0", ls="--", lw=1, label=f"best possible rank-{RANK} correction")
b.set(title="Fine-tuning a toy weight matrix", xlabel="training step", ylabel="error left (start = 1)",
      ylim=(1e-4, 2))
b.legend()

for row, (name, parts) in enumerate(memory.items()):
    left = 0
    for part, color, label in zip(parts, ["C0", "C2", "C3"], ["weights", "gradients", "Adam states"]):
        c.barh(row, part, left=left, color=color, label=label if row == 0 else None)
        left += part
    c.text(left, row, f"  {left:.0f} GB", va="center")
c.axvline(48, color="k", ls="--", lw=1.2, label="one 48 GB GPU")
c.set(title=f"Memory to fine-tune a {MODEL_SIZE} model", xlabel="GB", yticks=range(3), yticklabels=memory,
      xlim=(0, 14 * billions))
c.invert_yaxis()
c.legend(loc="lower right")

print("rounding error (in standard deviations): "
      + ", ".join(f"{k} {rounding[k]:.3f}" for k in ("NF4", "INT4", "2-bit")))
for name, e in curves.items():
    print(f"error left, {name:<5} {e[-1]:.4f}")
print(f"best rank-{RANK} correction: {floor:.4f}")
print(f"trained numbers: LoRA {2 * D * RANK}, DoRA {2 * D * RANK + D}, full {D * D}")
plt.show()
