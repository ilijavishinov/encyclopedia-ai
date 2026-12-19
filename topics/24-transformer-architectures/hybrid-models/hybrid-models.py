"""Hybrid models: attention layers mixed with recurrent layers.

Trains tiny stacks of recurrent (M) and attention (A) layers to look up a value that was
paired with a key earlier in the text, and compares the memory such layers need.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STACKS = ["MM", "AA", "AM", "MA"]       # layers from bottom to top, any length
PAIRS = 6                # key-value pairs per training sequence (2 to 12)
STEPS = 600
SEED = 0
KEYS, VALUES, WIDTH, HEADS, BATCH, QUERIES = 12, 8, 24, 4, 8, 4
DECAY = np.array([0.9, 0.97, 1.0])      # memory of heads 2-4 of a recurrent layer; head 1 reads one step back


def make_batch(rng, n, pairs):
    """key value key value ... then a few known keys again, each followed by its value."""
    q, rows = min(QUERIES, pairs), np.arange(n)[:, None]
    key = rng.permuted(np.tile(np.arange(KEYS), (n, 1)), axis=1)[:, :pairs]
    value = rng.integers(0, VALUES, (n, pairs)) + KEYS
    ask = rng.permuted(np.tile(np.arange(pairs), (n, 1)), axis=1)[:, :q]
    stored = np.stack([key, value], -1).reshape(n, -1)
    asked = np.stack([key[rows, ask], value[rows, ask]], -1).reshape(n, -1)
    return np.hstack([stored, asked]), 2 * pairs + 2 * np.arange(q), value[rows, ask]


def normalize(x):
    c = x - x.mean(-1, keepdims=True)
    sd = np.sqrt((c**2).mean(-1, keepdims=True) + 1e-6)
    y = c / sd

    def back(g):
        g = g - g.mean(-1, keepdims=True)
        return (g - y * (g * y).mean(-1, keepdims=True)) / sd
    return y, back


def split(x):
    return x.reshape(*x.shape[:2], HEADS, -1).swapaxes(1, 2)


def join(x):
    return x.swapaxes(1, 2).reshape(x.shape[0], x.shape[2], -1)


def layer(kind, w, x, grad, name):
    """One mixing layer on the normalized input. A: softmax attention. M: linear attention with decay."""
    n, root = x.shape[1], (WIDTH / HEADS) ** 0.5
    dist = np.arange(n)[:, None] - np.arange(n)
    q, k, v = (split(x @ w[name + c]) for c in "QKV")
    score = q @ k.swapaxes(2, 3) / root
    if kind == "A":
        score = np.where(dist < 0, -1e9, score)
        a = np.exp(score - score.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
    else:
        # sum over the past of decay^distance * key value' = a matrix of fixed size, updated token by token
        powers = DECAY[:, None, None] ** np.maximum(dist, 0)
        fade = np.stack([dist == 1, *np.where(dist < 0, 0, powers)]).astype(float)
        fade /= np.sqrt(np.maximum(fade.sum(-1, keepdims=True), 1))
        a = score * fade
    y, rescale = normalize(join(a @ v)) if kind == "M" else (join(a @ v), lambda g: g)

    def back(g):
        grad[name + "O"] = np.einsum("bti,btj->ij", y, g)
        g = split(rescale(g @ w[name + "O"].T))
        g_att = g @ v.swapaxes(2, 3)
        g_score = a * (g_att - (a * g_att).sum(-1, keepdims=True)) if kind == "A" else g_att * fade
        g_in = 0
        g_parts = [g_score @ k / root, g_score.swapaxes(2, 3) @ q / root, a.swapaxes(2, 3) @ g]
        for c, gc in zip("QKV", g_parts):
            grad[name + c] = np.einsum("bti,btj->ij", x, join(gc))
            g_in = g_in + join(gc) @ w[name + c].T
        return g_in
    return y @ w[name + "O"], back


def run(stack, w, tokens, grad):
    x, steps = w["embed"][tokens], []
    for i, kind in enumerate(stack):
        z, b1 = normalize(x)
        y, b2 = layer(kind, w, z, grad, str(i))
        x = x + y
        steps.append((b1, b2))
    z, b = normalize(x)

    def back(g):
        grad["out"] = np.einsum("bti,btj->ij", z, g)
        g = b(g @ w["out"].T)
        for b1, b2 in reversed(steps):
            g = g + b1(b2(g))
        grad["embed"] = np.zeros_like(w["embed"])
        np.add.at(grad["embed"], tokens, g)
    return z @ w["out"], back


def train(stack):
    rng, vocab = np.random.default_rng(SEED), KEYS + VALUES
    w = {"embed": rng.normal(size=(vocab, WIDTH)), "out": rng.normal(0, WIDTH**-0.5, (WIDTH, vocab))}
    w |= {f"{i}{c}": rng.normal(0, WIDTH**-0.5, (WIDTH, WIDTH)) for i in range(len(stack)) for c in "QKVO"}
    m, s, losses = {k: 0 for k in w}, {k: 0 for k in w}, []
    for t in range(1, STEPS + 1):
        tokens, where, answer = make_batch(rng, BATCH, PAIRS)
        grad = {}
        z, back = run(stack, w, tokens, grad)
        p = np.exp(z[:, where] - z[:, where].max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        hit = np.eye(vocab)[answer]
        losses.append(-np.log((p * hit).sum(-1) + 1e-12).mean())
        g = np.zeros_like(z)
        g[:, where] = (p - hit) / answer.size
        back(g)
        rate = 0.006 * min(1, 2 * (1 - t / STEPS))
        for k in w:                                       # Adam
            m[k], s[k] = 0.9 * m[k] + 0.1 * grad[k], 0.999 * s[k] + 0.001 * grad[k]**2
            w[k] -= rate * m[k] / (1 - 0.9**t) / (np.sqrt(s[k] / (1 - 0.999**t)) + 1e-8)
    return w, np.array(losses)


sizes, fresh = np.arange(2, KEYS + 1), np.random.default_rng(99)
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained")
print(f"{'stack':<8}{'final loss':>11}   accuracy with 3, 6, 12 pairs (trained on {PAIRS})")
for i, stack in enumerate(STACKS):
    w, losses = train(stack)
    accuracy = []
    for n in sizes:
        tokens, where, answer = make_batch(fresh, 300, n)
        accuracy.append((run(stack, w, tokens, {})[0][:, where].argmax(-1) == answer).mean())
    ax[0].plot(np.convolve(losses, np.ones(15) / 15, "valid"), label=stack, color=f"C{i}")
    ax[1].plot(sizes, accuracy, "o-", ms=4, color=f"C{i}")
    found = ", ".join(f"{accuracy[n - 2]:.0%}" for n in (3, 6, 12))
    print(f"{stack:<8}{losses[-20:].mean():>11.2f}   {found}")
ax[0].set(title="training", xlabel="step", ylabel="loss")
ax[0].legend()
ax[1].axhline(1 / VALUES, color="0.6", ls="--")
ax[1].set(title="looking up a value (dashed: guessing)", xlabel="pairs in the text",
          ylabel="accuracy", ylim=(0, 1.03))

# cache of a 32-layer model with 4096-wide keys and values in 16 bits (no head sharing)
length = np.logspace(3, 6, 50)
for j, layers in enumerate([32, 8, 4, 0]):
    cache = layers * 2 * 4096 * 2 * length / 2**30 + (32 - layers) * 16 * 4096 * 2 / 2**30
    ax[2].plot(length, cache, color=f"C{j + 4}", label=f"{layers} attention layers")
    size = np.interp(2**18, length, cache)
    print(f"{layers:>2} of 32 layers are attention: {size:9.3f} GB of cache at 262,144 tokens")
ax[2].set(title="cache of a 32-layer model", xlabel="context length", ylabel="GB", xscale="log", yscale="log")
ax[2].legend()
plt.show()
