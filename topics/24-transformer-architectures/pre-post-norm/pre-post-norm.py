"""Layer anatomy: pre-norm vs post-norm.

Builds small transformers that differ only in where the normalization sits, looks at
the signal and the gradients in a fresh network, and then trains all of them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LAYERS = 4               # transformer layers; each holds an attention and a feed-forward sublayer
LEARNING_RATE = 0.01
WARMUP = 0               # steps over which the learning rate rises from 0
STEPS = 400
SEED = 1
WIDTH, HIDDEN, LENGTH, TOKENS, BATCH = 16, 32, 8, 6, 12

# name: (norm before the sublayer, norm after it, norm on the main road after the addition)
VARIANTS = {"post-norm (2017)": (0, 0, 1), "pre-norm": (1, 0, 0), "pre + post (Gemma 2)": (1, 1, 0),
            "reordered (OLMo 2)": (0, 1, 0), "no norm": (0, 0, 0)}
COLORS = ["C1", "C0", "C2", "C6", "0.5"]


class Net:
    """A tiny transformer. Every operation appends its backward step to a tape."""

    def __init__(self, variant, layers, seed):
        rng, d = np.random.default_rng(seed), WIDTH
        self.variant, self.layers, self.w = variant, layers, {}
        for l in range(layers):
            for name in "QKVO":
                self.w[name, l] = rng.normal(0, d**-0.5, (d, d))
            self.w["up", l] = rng.normal(0, (2 / d)**0.5, (d, HIDDEN))
            self.w["down", l] = rng.normal(0, HIDDEN**-0.5, (HIDDEN, d))
        self.w["embed"], self.w["place"] = rng.normal(size=(TOKENS, d)), rng.normal(size=(LENGTH, d))
        self.w["out"] = rng.normal(0, d**-0.5, (d, TOKENS))

    def attention(self, x, l):
        q, k, v = (x @ self.w[n, l] for n in "QKV")
        score = q @ k.swapaxes(1, 2) / WIDTH**0.5 + np.triu(np.full((LENGTH, LENGTH), -1e9), 1)
        a = np.exp(score - score.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        mixed = a @ v

        def back(g):
            self.g["O", l] = np.einsum("bti,btj->ij", mixed, g)
            g = g @ self.w["O", l].T
            gv, ga = a.swapaxes(1, 2) @ g, g @ v.swapaxes(1, 2)
            gs = a * (ga - (a * ga).sum(-1, keepdims=True)) / WIDTH**0.5
            gx = 0
            for n, gn in zip("QKV", [gs @ k, gs.swapaxes(1, 2) @ q, gv]):
                self.g[n, l] = np.einsum("bti,btj->ij", x, gn)
                gx = gx + gn @ self.w[n, l].T
            return gx
        return mixed @ self.w["O", l], back

    def feed_forward(self, x, l):
        h = np.maximum(x @ self.w["up", l], 0)

        def back(g):
            self.g["down", l] = np.einsum("bti,btj->ij", h, g)
            g = g @ self.w["down", l].T * (h > 0)
            self.g["up", l] = np.einsum("bti,btj->ij", x, g)
            return g @ self.w["up", l].T
        return h @ self.w["down", l], back

    def forward(self, tokens):
        before, after, road = VARIANTS[self.variant]
        x, self.g, self.steps, self.size = self.w["embed"][tokens] + self.w["place"], {}, [], []
        for l in range(self.layers):
            for sublayer in (self.attention, self.feed_forward):
                y, b1 = norm(x) if before else (x, None)
                y, b2 = sublayer(y, l)
                y, b3 = norm(y) if after else (y, None)
                x, b4 = norm(x + y) if road else (x + y, None)
                self.steps.append(([b3, b2, b1], b4))
                self.size.append(np.sqrt((x**2).mean()))
        self.last, self.final = norm(x) if before or after else (x, None)
        return self.last @ self.w["out"]

    def backward(self, tokens, g):
        self.g["out"] = np.einsum("bti,btj->ij", self.last, g)
        g = g @ self.w["out"].T
        g = self.final(g) if self.final else g
        for branch, road in reversed(self.steps):
            g = road(g) if road else g
            gb = g
            for step in branch:
                gb = step(gb) if step else gb
            g = g + gb                                    # the addition sends the gradient down both roads
        self.g["place"] = g.sum(0)
        self.g["embed"] = np.zeros_like(self.w["embed"])
        np.add.at(self.g["embed"], tokens, g)


def norm(x):
    """Layer normalization without learned scale: mean 0, standard deviation 1 per token."""
    c = x - x.mean(-1, keepdims=True)
    sd = np.sqrt((c**2).mean(-1, keepdims=True) + 1e-6)
    y = c / sd

    def back(g):
        g = g - g.mean(-1, keepdims=True)
        return (g - y * (g * y).mean(-1, keepdims=True)) / sd
    return y, back


def loss_and_gradient(net, rng):
    """Task: output the sum of the current and the previous token, modulo the vocabulary size."""
    tokens = rng.integers(0, TOKENS, (BATCH, LENGTH))
    target = (tokens + np.c_[np.zeros(BATCH, int), tokens[:, :-1]]) % TOKENS
    z = net.forward(tokens)
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    hit = np.eye(TOKENS)[target]
    net.backward(tokens, (p - hit) / target.size)
    return -np.log((p * hit).sum(-1) + 1e-12).mean()


def train(variant):
    net, rng, curve = Net(variant, LAYERS, SEED), np.random.default_rng(SEED), []
    m, v = ({k: 0 for k in net.w} for _ in range(2))
    for t in range(1, STEPS + 1):
        curve.append(loss_and_gradient(net, rng))
        rate = LEARNING_RATE * min(1, t / max(WARMUP, 1))
        for k, g in net.g.items():                        # Adam
            m[k], v[k] = 0.9 * m[k] + 0.1 * g, 0.999 * v[k] + 0.001 * g**2
            net.w[k] -= rate * m[k] / (1 - 0.9**t) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
    return np.array(curve)


fig, ax = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
print(f"{'':<22}{'stream rms':>11}{'gradient, last / first layer':>30}{'final loss':>12}")
for i, name in enumerate(VARIANTS):
    sizes, grads = [], []
    for s in range(8):                                    # fresh networks, averaged over 8 seeds
        net = Net(name, LAYERS, 100 + s)
        loss_and_gradient(net, np.random.default_rng(s))
        sizes.append(net.size)
        grads.append([np.sqrt(sum((net.g[k]**2).sum() for k in net.g if k[-1] == l)) for l in range(LAYERS)])
    size, grad = np.mean(sizes, 0), np.mean(grads, 0)
    ax[0].plot(np.arange(1, 2 * LAYERS + 1) / 2, size, color=COLORS[i], label=name)
    ax[1].plot(np.arange(1, LAYERS + 1), grad, "o-", ms=3, color=COLORS[i])
    final = "-"
    if name != "no norm":
        curve = train(name)
        ax[2].plot(np.convolve(curve, np.ones(10) / 10, "valid"), color=COLORS[i])
        final = f"{curve[-20:].mean():.3f}"
    print(f"{name:<22}{size[-1]:>11.2f}{f'{grad[-1]:.2f} / {grad[0]:.2f}':>30}{final:>12}")
ax[0].set(title="size of the residual stream (fresh network)", xlabel="layer", ylabel="rms", yscale="log")
ax[1].set(title="gradient of each layer's weights", xlabel="layer", ylabel="norm", yscale="log")
ax[2].axhline(np.log(TOKENS), color="0.6", ls="--")
ax[2].set(title="training (dashed: guessing)", xlabel="step", ylabel="cross-entropy", ylim=(0, 2.4))
ax[0].legend()
print(f"guessing gives a loss of ln {TOKENS} = {np.log(TOKENS):.2f}")
plt.show()
