"""Gated attention and attention sinks.

Trains one attention head that only has work to do now and then. Watches where it parks
its attention the rest of the time, with and without a learned output gate.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GATE_SPEED = 4           # learning speed of the gate relative to the other weights (0 = gate stays half open)
WORK = 0.25              # how often a token gives the head something to do
DECAY = 0.5              # weight decay
STEPS = 600
SEED = 1
LENGTH, WIDTH, LETTERS, BATCH = 14, 16, 8, 16

rng = np.random.default_rng(SEED)
FIRST, COPY = 0, 1       # special tokens; the letters are 2, 3, 4, ...
embed = np.linalg.qr(rng.normal(size=(WIDTH, WIDTH)))[0][:LETTERS + 2] * 4   # orthogonal token vectors
distance = np.arange(LENGTH)[:, None] - np.arange(LENGTH)[None]
future = np.where(distance < 0, -1e9, 0.0)


def make_batch(rng, n):
    """Letters with a COPY token here and there. Target: at COPY the previous letter, elsewhere nothing."""
    tokens = rng.integers(2, LETTERS + 2, (n, LENGTH))
    work = rng.random((n, LENGTH)) < WORK
    work[:, :2] = False
    for i in range(2, LENGTH):
        work[:, i] &= ~work[:, i - 1]
    tokens[work], tokens[:, 0] = COPY, FIRST
    target = np.where(work[..., None], embed[np.roll(tokens, 1, 1)] / 2, 0)
    return embed[tokens], work, target


def forward(w, x, gated, evict=False):
    q, k, v = x @ w["Q"], x @ w["K"], x @ w["V"]
    score = q @ k.swapaxes(1, 2) / WIDTH**0.5 + w["bias"][np.maximum(distance, 0)] + future
    if evict:                                             # the first token is dropped from the cache
        score[:, 1:, 0] = -1e9
    a = np.exp(score - score.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    gate = 1 / (1 + np.exp(-(x @ w["gate"] + w["gate0"]))) if gated else np.ones((*x.shape[:2], 1))
    return gate * (a @ v), a, gate, (q, k, v)


def gradients(w, x, target, gated):
    out, a, gate, (q, k, v) = forward(w, x, gated)
    n = x.shape[0] * LENGTH
    g = 2 * (out - target) / n                            # derivative of the squared error
    g_mix = g * gate
    g_att = g_mix @ v.swapaxes(1, 2)
    g_score = a * (g_att - (a * g_att).sum(-1, keepdims=True))
    grad = {"V": np.einsum("bti,btj->ij", x, a.swapaxes(1, 2) @ g_mix),
            "Q": np.einsum("bti,btj->ij", x, g_score @ k) / WIDTH**0.5,
            "K": np.einsum("bti,btj->ij", x, g_score.swapaxes(1, 2) @ q) / WIDTH**0.5,
            "bias": np.bincount(np.maximum(distance, 0).ravel(), g_score.sum(0).ravel(), LENGTH)}
    if gated:
        slope = (g * (a @ v)).sum(-1, keepdims=True) * gate * (1 - gate)
        grad |= {"gate": np.einsum("bti,btj->ij", x, slope), "gate0": slope.sum((0, 1))}
    return grad, ((out - target)**2).sum(-1).mean()


def train(gated):
    rng = np.random.default_rng(SEED)
    w = {n: rng.normal(0, 0.1, (WIDTH, WIDTH)) for n in "QKV"}
    w |= {"bias": np.zeros(LENGTH), "gate": np.zeros((WIDTH, 1)), "gate0": np.zeros(1)}
    m, s, sink = {n: 0 for n in w}, {n: 0 for n in w}, []
    for t in range(1, STEPS + 1):
        x, work, target = make_batch(rng, BATCH)
        grad, _ = gradients(w, x, target, gated)
        for n, g in grad.items():                         # Adam with weight decay
            m[n], s[n] = 0.9 * m[n] + 0.1 * g, 0.999 * s[n] + 0.001 * g**2
            rate = 0.02 * (GATE_SPEED if n.startswith("gate") else 1)
            step = m[n] / (1 - 0.9**t) / (np.sqrt(s[n] / (1 - 0.999**t)) + 1e-8)
            w[n] = w[n] * (1 - 0.02 * DECAY) - rate * step
        if t % 10 == 0:
            idle = ~work
            idle[:, 0] = False
            sink.append((t, forward(w, x, gated)[1][..., 0][idle].mean()))
    return w, np.array(sink)


# --- train both heads and look at them ---------------------------------
x, work, target = make_batch(np.random.default_rng(99), 300)
idle = ~work
idle[:, 0] = False
one = np.argmax(work.sum(1) == 4)                        # a sequence with four copy tokens, for the pictures
fig, ax = plt.subplots(2, 3, figsize=(11, 6.6), layout="constrained", width_ratios=[1, 1, 1.1])
print(f"{'':<14}{'attention on token 0 (idle)':>28}{'gate idle / busy':>18}"
      f"{'size of value 0 / others':>26}{'error':>8}{'error, token 0 evicted':>24}")
for row, (name, gated) in enumerate([("plain softmax", False), ("with gate", True)]):
    w, sink = train(gated)
    out, a, gate, (q, k, v) = forward(w, x, gated)
    evicted = forward(w, x, gated, evict=True)[0]
    error, broken = (((o - target)**2).sum(-1).mean() for o in (out, evicted))
    size = np.linalg.norm(v, axis=-1)
    others = size[:, 1:][~work[:, 1:]].mean()
    ax[row, 0].imshow(a[one], vmin=0, vmax=1)
    ax[row, 0].set(title=f"{name}: attention in one sequence", xlabel="looks at position",
                   ylabel="token (c = copy)",
                   yticks=range(LENGTH), yticklabels=["c" if c else "·" for c in work[one]])
    ax[row, 0].grid(False)
    ax[row, 1].bar(range(LENGTH), gate[one, :, 0], color=["C2" if c else "0.75" for c in work[one]])
    ax[row, 1].set(title="gate per token (green = has work)", ylim=(0, 1.05), xlabel="position")
    ax[0, 2].plot(*sink.T, color=f"C{1 - row}", label=name)
    ax[1, 2].bar([row - 0.2, row + 0.2], [error, broken], 0.38, color=["0.75", f"C{1 - row}"])
    gates = f"{gate[idle].mean():.2f} / {gate[work].mean():.2f}"
    print(f"{name:<14}{a[..., 0][idle].mean():>28.2f}{gates:>18}"
          f"{f'{size[:, 0].mean():.2f} / {others:.2f}':>26}{error:>8.3f}{broken:>24.2f}")
ax[0, 2].set(title="attention on token 0 while idle", xlabel="training step", ylim=(0, 1.02))
ax[0, 2].legend()
ax[1, 2].set(title="error: normal (grey), token 0 evicted (colour)", xticks=[0, 1],
             xticklabels=["plain softmax", "with gate"])
plt.show()
