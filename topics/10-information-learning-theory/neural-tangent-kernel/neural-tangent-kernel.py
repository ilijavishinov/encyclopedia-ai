"""Neural tangent kernel: very wide networks are kernel machines.

Trains one-hidden-layer ReLU networks of different widths by gradient descent and
compares them with the kernel formula that predicts the result without training.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WIDTH = 32         # hidden neurons m (even)
SCALE = "ntk"      # ntk: output divided by sqrt(m);  mf: divided by m, so neurons must move
STEPS = 2000
PROBE = 0.8        # x0 in the kernel plot
SEED = 1

ETA = 0.04
X = np.array([-1.6, -0.8, 0, 0.8, 1.6])
Y = np.array([0.3, -0.6, 0.5, 0.9, -0.4])
grid = np.linspace(-2.2, 2.2, 89)
with_bias = lambda x: np.c_[x, np.ones(len(x))]


def infinite_kernel(x, z):
    """The tangent kernel of an infinitely wide network: closed form for ReLU."""
    A, B = with_bias(x), with_bias(z)
    dot = A @ B.T
    size = np.linalg.norm(A, axis=1)[:, None] * np.linalg.norm(B, axis=1)
    angle = np.arccos(np.clip(dot / size, -1, 1))
    from_output = size * (np.sin(angle) + (np.pi - angle) * np.cos(angle)) / (2 * np.pi)
    from_input = dot * (np.pi - angle) / (2 * np.pi)
    return from_output + from_input


def kernel_prediction(x, steps):
    """Kernel regression stopped after a number of gradient steps. No network needed."""
    values, vectors = np.linalg.eigh(infinite_kernel(X, X))
    learned = 1 - (1 - ETA * values)**steps       # directions with a large eigenvalue come first
    return infinite_kernel(x, X) @ vectors @ (learned / values * (vectors.T @ Y))


class Network:
    def __init__(self, m, scale, rng):
        a, w = rng.normal(size=m // 2), rng.normal(size=(m // 2, 2))
        self.a, self.w = np.r_[a, -a], np.r_[w, w]  # twins with opposite signs: the output starts at 0
        self.a0, self.w0 = self.a.copy(), self.w.copy()
        self.s = 1 / np.sqrt(m) if scale == "ntk" else 1 / m
        self.lr = ETA if scale == "ntk" else ETA * m

    def __call__(self, x):
        return self.s * np.maximum(with_bias(x) @ self.w.T, 0) @ self.a

    def train(self, steps):
        A = with_bias(X)
        for _ in range(steps):
            u = A @ self.w.T
            error = self.s * np.maximum(u, 0) @ self.a - Y
            grad_a = self.s * error @ np.maximum(u, 0)
            grad_w = self.s * self.a[:, None] * ((u > 0) * error[:, None]).T @ A
            self.a -= self.lr * grad_a
            self.w -= self.lr * grad_w
        return self

    def kernel(self, x, z, start=False):
        """Inner product of the gradients at x and z."""
        a, w = (self.a0, self.w0) if start else (self.a, self.w)
        u, v = with_bias(x) @ w.T, with_bias(z) @ w.T
        both = np.maximum(u, 0) @ np.maximum(v, 0).T + (with_bias(x) @ with_bias(z).T) * ((u > 0) * a**2 @ (v > 0).T)
        return self.s**2 * self.lr / ETA * both

    def movement(self):
        moved = np.sum((self.a - self.a0)**2) + np.sum((self.w - self.w0)**2)
        return np.sqrt(moved / (np.sum(self.a0**2) + np.sum(self.w0**2)))


rms = lambda d: np.sqrt(np.mean(d**2))

# --- compute ------------------------------------------------------------
net = Network(WIDTH, SCALE, np.random.default_rng(SEED)).train(STEPS)
formula = kernel_prediction(grid, STEPS)
widths = 2**np.arange(2, 11)
sweep = {}                                         # (movement, distance to the formula), mean of 3 networks
for scale in ("ntk", "mf"):
    runs = [[Network(m, scale, np.random.default_rng(100 + s)).train(400) for s in range(3)] for m in widths]
    target = kernel_prediction(grid, 400)
    sweep[scale] = np.array([[np.mean([n.movement() for n in r]), np.mean([rms(n(grid) - target) for n in r])]
                             for r in runs])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["f", "f"], ["k", "n"], ["w", "w"]], figsize=(9, 9), height_ratios=[1.3, 1, 1],
                             layout="constrained")
ax["f"].plot(grid, net(grid), "C0", lw=2.5, label=f"trained network, m = {WIDTH}")
ax["f"].plot(grid, formula, "C1--", lw=2, label="kernel formula (no training)")
ax["f"].plot(X, Y, "ko", ms=7)
ax["f"].set(title=f"after {STEPS} steps", xlabel="x", ylabel="output", ylim=(-1.5, 1.6))
ax["f"].legend()
p = np.array([PROBE])
k_start, k_now = net.kernel(p, grid, start=True)[0], net.kernel(p, grid)[0]
ax["k"].plot(grid, k_start, color="0.5", label="at the start")
ax["k"].plot(grid, k_now, "C0", lw=2, label="after training")
ax["k"].plot(grid, infinite_kernel(p, grid)[0], "C1--", lw=2, label="infinite width")
ax["k"].set(title=f"tangent kernel Θ({PROBE}, x)", xlabel="x")
ax["k"].legend()
place = lambda a, w: (-w[:, 1] / w[:, 0], a * np.linalg.norm(w, axis=1))    # where a neuron bends, how strongly
few = slice(None, None, max(1, WIDTH // 60))
(x0, y0), (x1, y1) = place(net.a0[few], net.w0[few]), place(net.a[few], net.w[few])
ax["n"].plot([x0, x1], [y0, y1], "C0", lw=1, alpha=0.5)
ax["n"].plot(x0, y0, "o", color="0.6", ms=3)
ax["n"].plot(x1, y1, "C0o", ms=4)
ax["n"].set(title="neurons: start (grey) to end", xlabel="bends at x", ylabel="strength", xlim=(-3, 3), ylim=(-5, 5))
for scale, style in [("ntk", "-"), ("mf", "--")]:
    name = "1/√m" if scale == "ntk" else "1/m"
    ax["w"].loglog(widths, sweep[scale][:, 0], "C0" + style, lw=2, label=f"relative weight movement, scale {name}")
    ax["w"].loglog(widths, sweep[scale][:, 1], "C1" + style, lw=2, label=f"distance to the formula, scale {name}")
ax["w"].set(xlabel="width m", xticks=widths, xticklabels=widths, title="400 steps, mean of 3 networks per width")
ax["w"].minorticks_off()
ax["w"].legend(fontsize=7.5)

print(f"largest training error      {abs(net(X) - Y).max():.3f}")
print(f"relative weight movement    {net.movement():.3f}")
print(f"distance to the formula     {rms(net(grid) - formula):.3f}")
print(f"kernel change at x0         {rms(k_now - k_start) / rms(k_start):.1%}")
print("formula at x = -2, 0.4, 2   " + "  ".join(f"{v:.3f}" for v in kernel_prediction(np.array([-2, 0.4, 2]), STEPS)))
plt.show()
