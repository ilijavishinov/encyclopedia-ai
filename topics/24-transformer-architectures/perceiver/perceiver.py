"""Perceiver: a few learned latents read any number of inputs, think, and answer output queries.

A small real Perceiver is trained on random wavy curves. Input: measuring points (position, value) in random
order. The latents read them with cross-attention and exchange information with self-attention. Output queries
ask them for the value at any position. Afterwards the same weights read far more points than in training.
"""
import numpy as np
import matplotlib.pyplot as plt

LATENTS = 8           # try 1, 2 or 16: size of the bottleneck
POINTS = 48           # try 8 or 2000: input points at test time (24 to 48 in training)
STEPS = 600
WIDTH, KEY, WAVES = 24, 12, 8
SEED = 2


def position_code(t):
    """Sine and cosine waves of rising frequency, plus a constant."""
    angle = np.pi * t[..., None] * np.arange(1, WAVES + 1)
    return np.concatenate([np.sin(angle), np.cos(angle), np.ones(t.shape + (1,))], -1)


def normalize(x):
    c = x - x.mean(-1, keepdims=True)
    s = np.sqrt((c ** 2).mean(-1, keepdims=True) + 1e-6)
    z = c / s
    return z, lambda g: (g - g.mean(-1, keepdims=True) - z * (g * z).mean(-1, keepdims=True)) / s


def attend(W, G, name, query_in, key_in, value_in):
    """One attention head. Returns the output, the attention table and the backward function."""
    q, k, v = query_in @ W[name + "q"], key_in @ W[name + "k"], value_in @ W[name + "v"]
    score = q @ k.swapaxes(1, 2) / np.sqrt(KEY)
    a = np.exp(score - score.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)

    def back(g):                                              # gradients for the three inputs
        g_att = g @ v.swapaxes(1, 2)
        g_score = a * (g_att - (a * g_att).sum(-1, keepdims=True)) / np.sqrt(KEY)
        result = []
        for part, x, gx in (("q", query_in, g_score @ k), ("k", key_in, g_score.swapaxes(1, 2) @ q),
                            ("v", value_in, a.swapaxes(1, 2) @ g)):
            G[name + part] += np.einsum("bni,bnj->ij", x, gx)
            result.append(gx @ W[name + part].T)
        return result
    return a @ v, a, back


def perceiver(W, G, t, y, ask):
    """t, y: input points; ask: positions to answer. Returns answers, reading table, backward function."""
    code, question = position_code(t), position_code(ask)
    value = np.concatenate([code * y[..., None], np.ones(t.shape + (1,))], -1)
    z0 = np.repeat(W["Z"][None], len(t), 0)
    read, table, back_read = attend(W, G, "r", z0, code, value)                       # read
    z1 = z0 + read
    n1, back_n1 = normalize(z1)
    talk, _, back_talk = attend(W, G, "s", n1, n1, n1)                                # think
    z2 = z1 + talk
    n2, back_n2 = normalize(z2)
    u2 = np.maximum(n2 @ W["A"], 0)
    z3 = z2 + u2 @ W["B"]
    n3, back_n3 = normalize(z3)
    heard, _, back_write = attend(W, G, "w", question, n3, n3)                        # write
    joint = np.concatenate([heard, question], -1)
    u4 = np.maximum(joint @ W["C"], 0)

    def back(g):
        G["E"] += np.einsum("bni,bn->i", u4, g)
        gu = g[..., None] * W["E"] * (u4 > 0)
        G["C"] += np.einsum("bni,bnj->ij", joint, gu)
        _, gk, gv = back_write((gu @ W["C"].T)[..., :WIDTH])
        gz = back_n3(gk + gv)
        G["B"] += np.einsum("bni,bnj->ij", u2, gz)
        ga = gz @ W["B"].T * (u2 > 0)
        G["A"] += np.einsum("bni,bnj->ij", n2, ga)
        gz = gz + back_n2(ga @ W["A"].T)
        gz = gz + back_n1(sum(back_talk(gz)))
        G["Z"] += (gz + back_read(gz)[0]).sum(0)
    return u4 @ W["E"], table, back


def random_signals(n, rng):
    """n curves, each a sum of four sine waves, as a function of (n, points) positions."""
    size, phase = rng.normal(0, 0.55, (n, 1, 4)), rng.uniform(0, 2 * np.pi, (n, 1, 4))
    speed = 2 * np.pi * rng.uniform(0.3, 2.7, (n, 1, 4))
    return lambda t: np.clip((size * np.sin(speed * t[..., None] + phase)).sum(-1), -1.6, 1.6)


rng, code = np.random.default_rng(SEED), 2 * WAVES + 1
shapes = {"Z": (LATENTS, WIDTH), "rq": (WIDTH, KEY), "rk": (code, KEY), "rv": (code + 1, WIDTH),
          "sq": (WIDTH, KEY), "sk": (WIDTH, KEY), "sv": (WIDTH, WIDTH), "A": (WIDTH, 48), "B": (48, WIDTH),
          "wq": (code, KEY), "wk": (WIDTH, KEY), "wv": (WIDTH, WIDTH), "C": (WIDTH + code, 32), "E": (32,)}
W = {k: rng.normal(0, 1 if k == "Z" else 0.1 if k == "E" else s[0] ** -0.5, s) for k, s in shapes.items()}
m, v, errors = {k: 0 * w for k, w in W.items()}, {k: 0 * w for k, w in W.items()}, []
for step in range(1, STEPS + 1):
    signal, G = random_signals(12, rng), {k: 0 * w for k, w in W.items()}
    t, ask = rng.random((12, rng.integers(24, 49))), rng.random((12, 16))
    answer, _, back = perceiver(W, G, t, signal(t), ask)
    e = answer - signal(ask)
    errors.append(np.sqrt((e ** 2).mean()))
    back(2 * e / e.size)
    rate = 0.008 * min(1, 1.6 * (1 - step / STEPS) + 0.02)
    for k in W:                                               # Adam
        m[k] = 0.9 * m[k] + 0.1 * G[k]
        v[k] = 0.99 * v[k] + 0.01 * G[k] ** 2
        W[k] = W[k] - rate * m[k] / (1 - 0.9 ** step) / (np.sqrt(v[k] / (1 - 0.99 ** step)) + 1e-8)

print(f"{LATENTS} latents, training error: start {errors[0]:.2f}, last 50 steps {np.mean(errors[-50:]):.3f}")
signal, grid = random_signals(40, rng), np.tile(np.linspace(0, 1, 201), (40, 1))
for n in (8, 48, 500, 2000):
    t = rng.random((40, n))
    e = perceiver(W, G, t, signal(t), grid)[0] - signal(grid)
    print(f"{n:5} input points: error {np.sqrt((e ** 2).mean()):.3f}")
t = rng.random((40, POINTS))
answer, table, _ = perceiver(W, G, t, signal(t), grid)
flipped = perceiver(W, G, t[:, ::-1], signal(t)[:, ::-1], grid)[0]
print(f"largest change when the input order is reversed: {np.abs(answer - flipped).max():.0e}")

fig, ax = plt.subplots(2, 2, figsize=(12, 6.5), layout="constrained")
ax[0, 0].plot(grid[0], signal(grid)[0], "k--", lw=1.2, label="true signal")
ax[0, 0].plot(grid[0], answer[0], "C0", lw=2.5, label="answer of the Perceiver")
ax[0, 0].scatter(t[0], signal(t)[0], c=[f"C{i % 8}" for i in table[0].argmax(0)], s=24, zorder=3)
ax[0, 0].set(title="points coloured by the latent that reads them most", xlabel="position")
ax[0, 0].legend()
for i, row in enumerate(table[0]):
    order = np.argsort(t[0])
    ax[0, 1].fill_between(t[0][order], i, i + 0.9 * row[order] / row.max(), color=f"C{i % 8}", alpha=0.7)
ax[0, 1].set(title="where each latent looks (one row per latent)", xlabel="position",
             ylabel="latent", yticks=[])
ax[1, 0].plot(np.convolve(errors, np.ones(20) / 20, "valid"), "C0")
ax[1, 0].set(title="error while training", xlabel="step", ylim=(0, None))
n = np.logspace(1, 5, 50)
ax[1, 1].loglog(n, n ** 2, "C1--", label="every input looks at every input")
ax[1, 1].loglog(n, 2 * n * LATENTS + LATENTS ** 2, "C0", label="read + think + write")
ax[1, 1].set(title="entries in the attention tables", xlabel="input elements")
ax[1, 1].legend()
plt.show()
