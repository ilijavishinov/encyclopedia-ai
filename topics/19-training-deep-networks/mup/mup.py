"""muP and hyperparameter transfer.

Trains small ReLU networks of several widths with many learning rates, once in the
standard setup and once with the maximal update parametrization (muP), to see
whether the best learning rate stays the same when the network gets wider.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
OPTIMIZER = "Adam"        # Adam or SGD
LOG2_RATE = -4.5          # learning rate (as a power of 2) used in the lower panels
WIDTHS = [16, 32, 64, 128]
STEPS = 60
STARTS = 2                # random starts averaged per curve
SEED = 1

INPUTS, EXAMPLES, BATCH, BASE_WIDTH = 8, 256, 32, 16
RATES = np.arange(-11.5, -1) if OPTIMIZER == "Adam" else np.arange(-8.5, 2)


def make_problem(rng):
    """Regression targets from a small random network."""
    A, c, X = rng.normal(size=(6, INPUTS)), rng.normal(size=6), rng.normal(size=(EXAMPLES, INPUTS))
    y = np.tanh(0.7 * X @ A.T) @ c
    return X, ((y - y.mean()) / y.std())[:, None]


def make_network(n, rate, mup, rng):
    """Weights and one learning rate per layer. muP changes only the last layer's start and the rates."""
    r = n / BASE_WIDTH if mup else 1
    weights = [rng.normal(0, np.sqrt(2 / INPUTS), (INPUTS, n)),      # input layer
               rng.normal(0, np.sqrt(2 / n), (n, n)),                # hidden layer
               rng.normal(0, 1 / np.sqrt(n), (n, 1)) / np.sqrt(r)]   # output layer
    biases = [np.zeros(n), np.zeros(n), np.zeros(1)]
    if OPTIMIZER == "Adam":
        rates = [rate, rate / r, rate / r]
        bias_rates = [rate, rate, rate]
    else:
        rates = [rate * r, rate, rate / r]
        bias_rates = [rate * r, rate * r, rate]
    return weights + biases, rates + bias_rates


def forward(params, x):
    W1, W2, W3, b1, b2, b3 = params
    h1 = np.maximum(x @ W1 + b1, 0)
    h2 = np.maximum(h1 @ W2 + b2, 0)
    return h1, h2, h2 @ W3 + b3


def gradients(params, x, y):
    h1, h2, out = forward(params, x)
    e3 = 2 * (out - y) / len(x)
    e2 = e3 @ params[2].T * (h2 > 0)
    e1 = e2 @ params[1].T * (h1 > 0)
    return [x.T @ e1, h1.T @ e2, h2.T @ e3, e1.sum(0), e2.sum(0), e3.sum(0)], np.mean((out - y)**2)


def train(params, rates, steps):
    """Returns the loss of every batch. Changes params in place."""
    m, v, losses = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params], []
    for t in range(1, steps + 1):
        batch = np.arange((t - 1) * BATCH, t * BATCH) % EXAMPLES
        grads, loss = gradients(params, X[batch], y[batch])
        losses.append(loss)
        if not loss < 1e3:
            return [np.inf]
        for p, g, mi, vi, rate in zip(params, grads, m, v, rates):
            if OPTIMIZER == "Adam":
                mi += 0.1 * (g - mi)
                vi += 0.001 * (g**2 - vi)
                g = (mi / (1 - 0.9**t)) / (np.sqrt(vi / (1 - 0.999**t)) + 1e-8)
            p -= rate * g
    return losses


def final_loss(n, log2_rate, mup):
    """Average loss of the last 10 batches, over the random starts."""
    results = []
    for s in range(STARTS):
        params, rates = make_network(n, 2.0**log2_rate, mup, np.random.default_rng([SEED, n, s]))
        results.append(np.mean(train(params, rates, STEPS)[-10:]))
    return np.mean(results)


def output_move(n, log2_rate, mup):
    """Coordinate check: average |change of the output| after a single training step."""
    moves = []
    for s in range(20):
        params, rates = make_network(n, 2.0**log2_rate, mup, np.random.default_rng([SEED, n, 100 + s]))
        before = forward(params, X[-32:])[2]
        train(params, rates, 1)
        moves.append(abs(forward(params, X[-32:])[2] - before).mean())
    return np.mean(moves)


# --- compute ------------------------------------------------------------
X, y = make_problem(np.random.default_rng(SEED))
setups = {"standard": False, "muP": True}
loss = {name: np.array([[final_loss(n, r, mup) for r in RATES] for n in WIDTHS])
        for name, mup in setups.items()}
at_rate = {name: [final_loss(n, LOG2_RATE, mup) for n in WIDTHS] for name, mup in setups.items()}
move = {name: [output_move(n, LOG2_RATE, mup) for n in WIDTHS] for name, mup in setups.items()}

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9, 7.5), height_ratios=[1.25, 1], layout="constrained")
blues = plt.cm.Blues(np.linspace(0.4, 1, len(WIDTHS)))
for ax, name in zip(axes[0], setups):
    for n, values, color in zip(WIDTHS, np.minimum(loss[name], 3), blues):
        ax.plot(RATES, values, color=color, label=f"width {n}")
        best = values.argmin()
        ax.plot(RATES[best], values[best], "o", ms=8, color=color)
    ax.axvline(LOG2_RATE, color="0.5", ls="--", lw=1)
    ax.set(title=f"{name}: dots mark the best learning rate", xlabel="log2 of the learning rate",
           yscale="log",
           ylabel=f"loss after {STEPS} steps (3 = or diverged)", ylim=(0.02, 3.3))
    ax.legend()
for ax, values, title in [(axes[1, 0], at_rate, f"final loss at rate 2^{LOG2_RATE}"),
                          (axes[1, 1], move, f"output change after one step at 2^{LOG2_RATE}")]:
    for (name, v), color in zip(values.items(), ["C7", "C0"]):
        ax.loglog(WIDTHS, np.minimum(v, 1e3), "o-", base=2, color=color, label=name)
    ax.set(title=title, xlabel="width")
    ax.set_xticks(WIDTHS, WIDTHS)
    ax.legend()

print(f"{OPTIMIZER}: best learning rate and its loss")
print("width     " + "".join(f"{n:>16}" for n in WIDTHS))
for name in setups:
    print(f"{name:<10}" + "".join(f"{f'2^{RATES[v.argmin()]:.1f} ({v.min():.3f})':>16}" for v in loss[name]))
print(f"at 2^{LOG2_RATE}: width {WIDTHS[-1]} reaches {at_rate['standard'][-1]:.3f} (standard), "
      f"{at_rate['muP'][-1]:.3f} (muP)")
plt.show()
