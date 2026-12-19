"""Diffusion Transformer (DiT): a plain transformer on image patches learns to remove noise.

A tiny DiT with adaLN-Zero blocks is trained from scratch in NumPy on outlines of rings,
crosses and squares (12x12 pixels). The page embeds the same kind of network, trained longer.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs -------------------------------------------------------------
PATCH = 4              # patch size in pixels: 2, 3, 4 or 6
STEPS = 1800           # training steps (the networks on the page had 26,000 to 40,000 and draw much better)
WIDTH = 24             # numbers per token
BLOCKS = 2
HEADS = 4              # attention heads, must divide WIDTH
GUIDANCE = 2.0         # classifier-free guidance weight when generating
SEED = 1

S, SD, BATCH, LR = 12, 0.6, 48, 5e-3        # image size, typical pixel size, training settings
rng = np.random.default_rng(SEED)


class T:
    """An array that remembers how it was made: a minimal reverse-mode autodiff."""
    def __init__(self, v, parents=()):
        self.v, self.parents, self.g = np.asarray(v, np.float32), parents, 0

    def __add__(a, b):
        return T(a.v + b.v, [(a, lambda g: fit(g, a.v)), (b, lambda g: fit(g, b.v))])

    def __mul__(a, b):
        return T(a.v * b.v, [(a, lambda g: fit(g * b.v, a.v)), (b, lambda g: fit(g * a.v, b.v))])

    def __matmul__(a, b):
        return T(a.v @ b.v, [(a, lambda g: fit(g @ b.v.swapaxes(-1, -2), a.v)),
                             (b, lambda g: fit(a.v.swapaxes(-1, -2) @ g, b.v))])

    def move(a, forward, back):             # reshape or transpose
        return T(forward(a.v), [(a, back)])

    def part(a, i):                         # a[i] along the first axis
        def back(g):
            full = np.zeros_like(a.v)
            full[i] = g
            return full
        return T(a.v[i], [(a, back)])

    def backward(self, g):
        order, seen = [], set()

        def visit(t):
            if id(t) not in seen:
                seen.add(id(t))
                [visit(p) for p, _ in t.parents]
                order.append(t)
        visit(self)
        self.g = g
        for t in reversed(order):
            for parent, back in t.parents:
                parent.g = parent.g + back(t.g)


def fit(g, v):                              # undo broadcasting
    while g.ndim > v.ndim:
        g = g.sum(0)
    return g.sum(tuple(i for i in range(v.ndim) if v.shape[i] == 1 != g.shape[i]), keepdims=True)


def silu(a):
    s = 1 / (1 + np.exp(-a.v))
    return T(a.v * s, [(a, lambda g: g * (s + a.v * s * (1 - s)))])


def softmax(a):
    p = np.exp(a.v - a.v.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return T(p, [(a, lambda g: p * (g - (g * p).sum(-1, keepdims=True)))])


def norm(a):                                # layer norm; scale and shift come from the condition
    s = np.sqrt(a.v.var(-1, keepdims=True) + 1e-5)
    y = (a.v - a.v.mean(-1, keepdims=True)) / s
    return T(y, [(a, lambda g: (g - g.mean(-1, keepdims=True) - y * (g * y).mean(-1, keepdims=True)) / s)])


# --- the network ----------------------------------------------------------
TOKENS = (S // PATCH) ** 2
P = {"embed": (PATCH ** 2, WIDTH), "pos": (TOKENS, WIDTH), "cls": (4, WIDTH), "time": (16, WIDTH),
     "out": (WIDTH, PATCH ** 2)}
for b in range(BLOCKS):
    P |= {f"qkv{b}": (WIDTH, 3 * WIDTH), f"mix{b}": (WIDTH, WIDTH), f"up{b}": (WIDTH, 2 * WIDTH),
          f"down{b}": (2 * WIDTH, WIDTH), f"ada{b}": (WIDTH, 6 * WIDTH)}
zero = lambda name: name == "out" or name.startswith("ada")     # adaLN-Zero: these start at 0
P = {k: T(np.zeros(s) if zero(k) else rng.normal(size=s) / np.sqrt(s[0] if k not in ("pos", "cls") else 4))
     for k, s in P.items()}


def patches(x):
    n = S // PATCH
    return x.reshape(-1, n, PATCH, n, PATCH).swapaxes(2, 3).reshape(-1, TOKENS, PATCH ** 2)


def picture(t):
    n = S // PATCH
    return t.reshape(-1, n, n, PATCH, PATCH).swapaxes(2, 3).reshape(-1, S, S)


def dit(x, sigma, label, keep=None):
    """Noisy pictures -> patches of the clean pictures. Label 3 means 'no class given'."""
    B, d, h = len(x), WIDTH, HEADS
    s = np.reshape(sigma, (-1, 1, 1))
    size = np.sqrt(s ** 2 + SD ** 2)
    waves = np.log(sigma)[:, None] / 2 * np.arange(1, 9) / 2
    cond = silu(T(np.hstack([np.sin(waves), np.cos(waves)])) @ P["time"] + T(np.eye(4)[label]) @ P["cls"])
    z = T(patches(x) / size) @ P["embed"] + P["pos"]
    split = lambda a: a.move(lambda v: v.reshape(B, TOKENS, 3, h, d // h).transpose(2, 0, 3, 1, 4),
                             lambda g: g.transpose(1, 3, 0, 2, 4).reshape(B, TOKENS, 3 * d))
    for b in range(BLOCKS):
        dials = (cond @ P[f"ada{b}"]).move(lambda v: v.reshape(B, 6, d).swapaxes(0, 1)[:, :, None],
                                           lambda g: g[:, :, 0].swapaxes(0, 1).reshape(B, 6 * d))
        scale1, shift1, gate1, scale2, shift2, gate2 = (dials.part(i) for i in range(6))
        y = norm(z) * (scale1 + T(1)) + shift1
        q, k, v = (split(y @ P[f"qkv{b}"]).part(i) for i in range(3))
        turned = k.move(lambda a: a.swapaxes(2, 3), lambda g: g.swapaxes(2, 3))
        attention = softmax(q @ turned * T(1 / np.sqrt(d // h)))
        joined = (attention @ v).move(lambda a: a.swapaxes(1, 2).reshape(B, TOKENS, d),
                                      lambda g: g.reshape(B, TOKENS, h, d // h).swapaxes(1, 2))
        z = z + joined @ P[f"mix{b}"] * gate1                    # gate 0 at the start: the block does nothing
        z = z + silu((norm(z) * (scale2 + T(1)) + shift2) @ P[f"up{b}"]) @ P[f"down{b}"] * gate2
        if keep is not None:
            keep.append((attention.v.mean(1), np.abs(gate1.v).mean(), np.abs(gate2.v).mean()))
    return norm(z) @ P["out"] * T(s * SD / size) + T(patches(x) * (SD / size) ** 2)


def outlines(n):
    """Ring, cross or square outline of random size and place."""
    label, r = rng.integers(0, 3, n), rng.uniform(2.2, 4.2, n)[:, None, None]
    cy, cx = r + 0.3 + rng.random((2, n, 1, 1)) * (10.4 - 2 * r)
    y, x = np.mgrid[:S, :S][:, None] - np.stack(np.broadcast_arrays(cy, cx))
    box = np.maximum(abs(x), abs(y))
    cross = np.where(box < r, np.minimum(abs(x - y), abs(x + y)) / np.sqrt(2), 9)
    far = np.choose(label[:, None, None], [abs(np.hypot(x, y) - 0.95 * r), cross, abs(box - 0.85 * r)])
    return 1.6 / (1 + np.exp((far - 0.75) / 0.18)) - 0.5, label


# --- train: denoise random pictures at random noise levels -------------------
m, v = {k: 0 for k in P}, {k: 0 for k in P}
losses, gates = [], []
for step in range(1, STEPS + 1):
    x, label = outlines(BATCH)
    label[rng.random(BATCH) < 0.1] = 3                            # sometimes without class, for guidance
    sigma = np.exp(rng.normal(-0.4, 1.2, BATCH))
    keep = []
    guess = dit(x + sigma[:, None, None] * rng.normal(size=x.shape), sigma, label, keep)
    weight = ((sigma ** 2 + SD ** 2) / (SD * sigma) ** 2)[:, None, None]
    error = guess.v - patches(x)
    losses.append((weight * error ** 2).mean())
    gates.append(np.mean([k[1:] for k in keep], axis=0))
    for p in P.values():
        p.g = 0
    guess.backward((2 * weight * error / error.size).astype(np.float32))
    rate = LR * min(1, step / 50) * 0.5 * (1 + np.cos(np.pi * step / STEPS))
    for k, p in P.items():                                        # Adam
        m[k], v[k] = 0.9 * m[k] + 0.1 * p.g, 0.99 * v[k] + 0.01 * p.g ** 2
        p.v = p.v - rate * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.99 ** step)) + 1e-8)
        p.v = p.v.astype(np.float32)

# --- use it: denoise test pictures, generate new ones ---------------------------
test, test_label = outlines(300)
print(f"patch {PATCH}x{PATCH}: {TOKENS} tokens, {sum(p.v.size for p in P.values()):,} weights, {STEPS} steps")
print(f"training loss: first 50 steps {np.mean(losses[:50]):.3f}, last 50 steps {np.mean(losses[-50:]):.3f}")
for s in (0.2, 0.8, 2.0):
    noisy = test + s * rng.normal(size=test.shape)
    rms = np.sqrt(np.mean((picture(dit(noisy, np.full(300, s), test_label).v) - test) ** 2))
    print(f"noise {s}: error {rms:.3f} after denoising")
level = np.append(np.linspace(20 ** 0.2, 0.05 ** 0.2, 18) ** 5, 0)
label, made = np.array([0, 0, 1, 1, 2, 2]), level[0] * rng.normal(size=(6, S, S))
for now, nxt in zip(level, level[1:]):
    with_class, without = (picture(dit(made, np.full(6, now), c).v) for c in (label, np.full(6, 3)))
    clean = without + GUIDANCE * (with_class - without)
    made = clean + nxt / now * (made - clean)

# --- draw ---------------------------------------------------------------
noisy, keep = test[:1] + 0.8 * rng.normal(size=(1, S, S)), []
clean = picture(dit(noisy, np.array([0.8]), test_label[:1], keep).v)
fig = plt.figure(figsize=(9, 6.6), layout="constrained")
top, low = fig.subfigures(2, 1, height_ratios=[1.6, 1])
axes = top.subplots(2, 6)
middle = TOKENS // 2
first = [("clean", test[0]), ("noisy, σ = 0.8", noisy[0]), ("denoised", clean[0])]
for b in range(min(BLOCKS, 3)):
    first.append((f"attention, block {b + 1}", keep[b][0][0, middle].reshape(S // PATCH, -1)))
for ax, (title, image) in zip(axes[0], first):
    ax.imshow(image, cmap="Oranges" if "attention" in title else "Blues", vmin=0 if "attention" in title else -0.5)
    ax.set_title(title, fontsize=9)
for ax, image, name in zip(axes[1], made, np.repeat(["ring", "cross", "square"], 2)):
    ax.imshow(image, cmap="Blues", vmin=-0.5, vmax=1.1)
    ax.set_title(f"generated: {name}", fontsize=9)
for ax in axes.flat:
    ax.set_axis_off()
left, right = low.subplots(1, 2)
left.plot(np.convolve(losses, np.ones(30) / 30, "valid"))
left.set(title="training loss (30-step average)", xlabel="step", ylim=(0, None))
right.plot(np.array(gates), label=["attention gate", "MLP gate"])
right.set(title="average |gate|: every block starts as the identity", xlabel="step")
right.legend()
plt.show()
