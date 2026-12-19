"""Hypernetworks: a network that writes the weights of another network.

A task is the function sin(frequency * x + shift). The hypernetwork reads
(frequency, shift) and outputs all 37 weights of a small main network that
should compute this function. For comparison, one ordinary network of the same
width gets the task as two extra inputs.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRAINING_TASKS = 40   # 3 to 60
FREQUENCY = 3.02      # the task shown: 0.25 to 4.75 (training range 1 to 4)
SHIFT = -0.45         # -2.25 to 2.25 (training range -1.5 to 1.5)
SINGLE_NET = [12]     # hidden layers of the comparison net: [12] or the big [47, 47]
STEPS = 1500
SEED = 1

K = 12                # hidden neurons of the main network: 1 input, 12 tanh, 1 output
N_WEIGHTS = 3 * K + 1
rng = np.random.default_rng(SEED)


def target(x, c):
    """c holds frequency and shift, rescaled so that the training range is -1 to 1."""
    return np.sin((2.5 + 1.5 * c[:, :1]) * x + 1.5 * c[:, 1:])


class Net:
    """Fully connected tanh network with a linear output, trained by Adam."""

    def __init__(self, sizes):
        self.p = [q for a, b in zip(sizes, sizes[1:]) for q in (rng.normal(0, a**-0.5, (a, b)), np.zeros(b))]
        self.m = [np.zeros_like(q) for q in self.p]
        self.v = [np.zeros_like(q) for q in self.p]
        self.t = 0

    def forward(self, x):
        self.h = [x]
        for i in range(0, len(self.p), 2):
            z = self.h[-1] @ self.p[i] + self.p[i + 1]
            self.h.append(z if i == len(self.p) - 2 else np.tanh(z))
        return self.h[-1]

    def train(self, d_out, lr):
        """Backpropagate d(loss)/d(output), then one Adam step."""
        grads, d = [], d_out
        for i in reversed(range(0, len(self.p), 2)):
            grads += [d.sum(0), self.h[i // 2].T @ d]
            if i:
                d = (d @ self.p[i].T) * (1 - self.h[i // 2]**2)
        self.t += 1
        for q, g, m, v in zip(self.p, grads[::-1], self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            q -= lr * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def main_net(w, x):
    """Main network. Each row of w holds one task's weights; each row of x its inputs."""
    a, b, out, bias = w[:, :K, None], w[:, K:2 * K, None], w[:, 2 * K:3 * K], w[:, 3 * K:]
    hidden = np.tanh(a * x[:, None, :] + b)
    return np.einsum("tk,tkx->tx", out, hidden) + bias, hidden


def main_net_gradient(w, x, d_y):
    """How every generated weight should change: d(loss)/d(w)."""
    hidden = main_net(w, x)[1]
    d_hidden = d_y[:, None, :] * w[:, 2 * K:3 * K, None] * (1 - hidden**2)
    return np.hstack([(d_hidden * x[:, None, :]).sum(2), d_hidden.sum(2),
                      np.einsum("tx,tkx->tk", d_y, hidden), d_y.sum(1, keepdims=True)])


def single_net(c, x):
    tasks = np.repeat(c, x.shape[1], axis=0)
    return single.forward(np.c_[x.reshape(-1, 1), tasks]).reshape(x.shape)


# --- train both ---------------------------------------------------------
hyper = Net([2, 32, 32, N_WEIGHTS])
hyper.p[4] *= 0.3                                   # start with sensible weights for the main network
hyper.p[5][:] = np.r_[rng.normal(0, 1.5, 2 * K), rng.normal(0, 0.3, K), 0]
single = Net([3, *SINGLE_NET, 1])
tasks = rng.uniform(-1, 1, (TRAINING_TASKS, 2))
for step in range(STEPS):
    c, x = tasks[rng.integers(0, TRAINING_TASKS, 8)], rng.uniform(-2, 2, (8, 12))
    lr = 0.01 * min(1, 2 * (1 - step / STEPS)) + 0.0003
    w = hyper.forward(c)
    d_y = 2 * (main_net(w, x)[0] - target(x, c)) / x.size
    hyper.train(main_net_gradient(w, x, d_y), lr)   # gradient for w = output error of the hypernetwork
    d_y = 2 * (single_net(c, x) - target(x, c)) / x.size
    single.train(d_y.reshape(-1, 1), 3 * lr if SINGLE_NET == [12] else lr)


def errors(c):
    x = np.tile(np.linspace(-2, 2, 16), (len(c), 1))
    y = target(x, c)
    return ((main_net(hyper.forward(c), x)[0] - y)**2).mean(1), ((single_net(c, x) - y)**2).mean(1)


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["f", "f"], ["map", "w"]], figsize=(9, 7.5), height_ratios=[1, 1.3],
                             layout="constrained")
chosen = np.array([[(FREQUENCY - 2.5) / 1.5, SHIFT / 1.5]])
x = np.linspace(-2, 2, 200)[None]
ax["f"].plot(x[0], single_net(chosen, x)[0], color="C1", label="one net, task as extra input")
generated = main_net(hyper.forward(chosen), x)[0][0]
ax["f"].plot(x[0], generated, color="C0", lw=3, label="main net with generated weights")
ax["f"].plot(x[0], target(x, chosen)[0], "k--", label="true function")
ax["f"].set(title=f"task: sin({FREQUENCY} x {SHIFT:+})", xlabel="x", ylim=(-1.6, 1.9))
ax["f"].legend(loc="upper center", ncols=3)

g = (np.arange(40) + 0.5) / 40 * 3 - 1.5
grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
error_map = np.log10(errors(grid)[0]).reshape(40, 40)
image = ax["map"].imshow(error_map, origin="lower", cmap="Reds", vmin=-3, vmax=0,
                         extent=(0.25, 4.75, -2.25, 2.25), aspect="auto")
fig.colorbar(image, ax=ax["map"], label="log10 error of the generated network")
ax["map"].plot(2.5 + 1.5 * tasks[:, 0], 1.5 * tasks[:, 1], "k.", ms=6, label="training tasks")
ax["map"].plot([1, 4, 4, 1, 1], [-1.5, -1.5, 1.5, 1.5, -1.5], "k--", lw=1)
ax["map"].plot(FREQUENCY, SHIFT, "o", ms=11, mfc="none", mec="C0", mew=2.5, label="shown above")
ax["map"].set(title="error for every possible task", xlabel="frequency", ylabel="shift")
ax["map"].legend(loc="upper left", frameon=True)

w = hyper.forward(np.c_[np.linspace(-1.5, 1.5, 80), np.full(80, chosen[0, 1])]).T
for part in [slice(0, K), slice(K, 2 * K), slice(2 * K, 3 * K), slice(3 * K, None)]:
    w[part] /= abs(w[part]).max()                   # one colour scale per group of weights
ax["w"].imshow(w, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", extent=(0.25, 4.75, N_WEIGHTS, 0))
ax["w"].axvline(FREQUENCY, color="k", ls="--")
ax["w"].set(title="the 37 generated weights", xlabel="frequency", yticks=[6, 18, 30],
            yticklabels=["input\nweights", "biases", "output\nweights"])
for key in ["map", "w"]:
    ax[key].grid(False)

new_hyper, new_single = errors(rng.uniform(-1, 1, (500, 2)))
print(f"parameters      hypernetwork {sum(q.size for q in hyper.p):,}, "
      f"single net {sum(q.size for q in single.p):,}")
print(f"weights per x   generated net {N_WEIGHTS}, single net {sum(q.size for q in single.p):,}")
print(f"this task       generated net {errors(chosen)[0][0]:.4f}, "
      f"single net {errors(chosen)[1][0]:.4f}  (mean squared error)")
print(f"500 new tasks   generated nets {new_hyper.mean():.4f}, single net {new_single.mean():.4f}")
plt.show()
