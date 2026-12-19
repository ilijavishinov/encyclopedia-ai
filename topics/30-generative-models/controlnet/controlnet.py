"""ControlNet: steer a frozen diffusion model with a side branch that starts silent.

The frozen model generates smooth random curves. A small convolutional branch reads
a hint ("above zero here, below zero there") and learns corrections. Its output layer
starts at zero, so at step 0 the combined model equals the frozen one.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
OUTPUT_START = "zero"   # output layer used for the curves: zero or random
STRENGTH = 1.0          # control strength when generating (0 ... 2)
STEPS = 1500            # training steps (0 = untrained, at most 1500)
SEED = 1

N, REACH, HIDDEN = 32, 5, 32
rng = np.random.default_rng(SEED)

# --- frozen base model: the exact denoiser for smooth random curves (a Gaussian process) ---
i = np.arange(N)
covariance = np.exp(-((i[:, None] - i) ** 2) / (2 * 3.2**2)) + 1e-4 * np.eye(N)
values, vectors = np.linalg.eigh(covariance)


def base_model(x, sigma):
    return (x @ vectors) * (values / (values + sigma[:, None] ** 2)) @ vectors.T


def random_curves(n):
    return rng.normal(size=(n, N)) * np.sqrt(values) @ vectors.T


def make_hints(curves):
    """+1 where the curve is above zero, -1 below, with up to two random gaps (0 = no wish)."""
    hints = np.sign(curves)
    for hint in hints:
        for _ in range(rng.integers(3)):
            a = rng.integers(N)
            hint[a:a + 3 + rng.integers(12)] = 0
    return hints


# --- control branch: window of hint and base guess -> tanh channels -> output layer ("zero convolution") ---
def windows(a):
    padded = np.pad(a, ((0, 0), (REACH, REACH)))
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * REACH + 1, axis=1)


def inputs(hint, guess, sigma):
    level = np.broadcast_to(np.log(sigma)[:, None, None] / 2, (*hint.shape, 1))
    return np.concatenate([windows(hint), windows(guess), level, np.ones_like(level)], axis=2)


class Branch:
    def __init__(self, start):
        n_in = 2 * (2 * REACH + 1) + 2
        self.hidden = rng.normal(0, 1 / np.sqrt(n_in - 1), (n_in, HIDDEN))
        self.out = np.zeros(HIDDEN + 1) if start == "zero" else rng.normal(0, 0.35, HIDDEN + 1)
        self.moments = [[np.zeros_like(p), np.zeros_like(p)] for p in (self.hidden, self.out)]

    def forward(self, features):
        self.x, self.h = features, np.tanh(features @ self.hidden)
        return self.h @ self.out[:-1] + self.out[-1]

    def train(self, features, wanted, lr, t):
        error = self.forward(features) - wanted
        g = 2 * error / error.size
        back = g[..., None] * self.out[:-1] * (1 - self.h**2)    # zero at step 1 if out is zero: only `out` moves
        grads = [np.einsum("bpi,bph->ih", self.x, back), np.r_[np.einsum("bp,bph->h", g, self.h), g.sum()]]
        for p, grad, m in zip((self.hidden, self.out), grads, self.moments):     # Adam
            m[0] += 0.1 * (grad - m[0])
            m[1] += 0.001 * (grad**2 - m[1])
            p -= lr * m[0] / (1 - 0.9**t) / (np.sqrt(m[1] / (1 - 0.999**t)) + 1e-8)
        return np.mean(error**2)


def scale(sigma):
    return sigma / np.sqrt(1 + sigma**2)     # size of the base model's typical error at this noise level


# --- train both branches on the same batches -----------------------------
branches = {"zero": Branch("zero"), "random": Branch("random")}
losses = {"frozen": [], "zero": [], "random": []}
for t in range(1, STEPS + 1):
    clean = random_curves(12)
    hint = make_hints(clean)
    sigma = np.exp(rng.normal(-0.2, 1, 12))
    guess = base_model(clean + sigma[:, None] * rng.normal(size=clean.shape), sigma)
    missing = (clean - guess) / scale(sigma)[:, None]            # what the frozen model gets wrong
    features = inputs(hint, guess, sigma)
    losses["frozen"].append(np.mean(missing**2))
    lr = 0.004 * min(1, (1500 - t) / 700 + 0.05)
    for name, branch in branches.items():
        losses[name].append(branch.train(features, missing, lr, t))

# --- generate -----------------------------------------------------------
wish = np.zeros(N)
wish[2:9], wish[12:20], wish[24:30] = 1, -1, 1
levels = np.r_[np.linspace(20 ** (1 / 5), 0.03 ** (1 / 5), 20) ** 5, 0]


def generate(noise, strength):
    x = noise * levels[0]
    hint = np.tile(wish, (len(x), 1))
    for s, q in zip(levels, levels[1:]):                         # DDIM steps
        sigma = np.full(len(x), s)
        clean = base_model(x, sigma)
        clean = clean + strength * scale(s) * branches[OUTPUT_START].forward(inputs(hint, clean, sigma))
        x = clean + q / s * (x - clean)
    return x


noise = rng.normal(size=(300, N))
plain, steered = generate(noise, 0.0), generate(noise, STRENGTH)
along = (steered * wish)[:, wish != 0]

# --- draw ---------------------------------------------------------------
fig, (top, low) = plt.subplots(2, 1, figsize=(9, 7), height_ratios=[1.5, 1], layout="constrained")
for p in i[wish != 0]:
    top.axvspan(p - 0.5, p + 0.5, 0.5 if wish[p] > 0 else 0, 1 if wish[p] > 0 else 0.5,
                color="C0" if wish[p] > 0 else "C1", alpha=0.15, lw=0)
top.plot(i, plain[:8].T, color="0.6", lw=0.8)
top.plot(i, steered[:8].T, color="C2", lw=1.8)
top.plot([], [], color="0.6", label="frozen model alone")
top.plot([], [], color="C2", label=f"same noise, control strength {STRENGTH}")
top.axhline(0, color="k", lw=0.6)
top.set(title="shaded: where the hint asks for above / below zero", xlabel="position", ylim=(-3.4, 3.4), xlim=(-0.5, N - 0.5))
top.legend(loc="lower right")
if STEPS:
    k = min(20, STEPS)
    for name, color in [("frozen", "0.4"), ("zero", "C2"), ("random", "C4")]:
        smooth = np.convolve(losses[name], np.ones(k) / k, "valid")[:400]
        low.plot(np.arange(len(smooth)) + 1, smooth, color=color, label={"frozen": "frozen model alone"}.get(name, f"{name} start"))
    low.set(xlabel="training step (20-step average)", ylabel="denoising loss", ylim=(0, None))
    low.legend()
    print(f"loss at step 1:  frozen {losses['frozen'][0]:.2f}, zero start {losses['zero'][0]:.2f}, "
          f"random start {losses['random'][0]:.2f}")
    print(f"loss at the end: frozen {np.mean(losses['frozen'][-200:]):.2f}, zero start {np.mean(losses['zero'][-200:]):.2f}, "
          f"random start {np.mean(losses['random'][-200:]):.2f}")
by_luck = np.mean((plain * wish)[:, wish != 0] > 0)
print(f"points that obey the hint: {np.mean(along > 0):.0%} (frozen model alone {by_luck:.0%})")
print(f"average height in the wished direction: {along.mean():.2f}")
plt.show()
