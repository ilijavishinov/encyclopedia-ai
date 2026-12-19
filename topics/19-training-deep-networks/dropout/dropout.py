"""Dropout and weight decay on a network that can memorise its data.

Fits a 100-unit network to 20 noisy points, once without any brake and once
with dropout: in every step, every example sees a different random subset of
the hidden units.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DROPOUT = 0.3         # share of hidden units switched off, 0 to 0.7 (the page starts at 0)
WEIGHT_DECAY = 0.0    # the λ of the formula, 0 to 10
STEPS = 6000
HIDDEN, N_TRAIN, NOISE, LEARNING_RATE = 100, 20, 0.3, 0.01
SEED = 11


def truth(x):
    return 0.8 * np.sin(2.5 * x) + 0.3 * x


def dropout_mask(shape, rate, rng):
    """0 for a unit that is off, 1/(1-rate) for one that is on: the expected output stays the same."""
    return (rng.random(shape) >= rate) / (1 - rate)


def hidden(p, x):
    return np.tanh(np.outer(x, p["W1"]) + p["b1"])


def predict(p, x, mask=1.0):
    """Without a mask, all units are on: this is the network used at test time."""
    return (hidden(p, x) * mask) @ p["W2"] + p["b2"]


def gradients(p, x, y, mask):
    h = hidden(p, x)
    d = 2 * ((h * mask) @ p["W2"] + p["b2"] - y) / len(x)    # derivative of the mean squared error
    dz = np.outer(d, p["W2"]) * mask * (1 - h**2)            # zero for the units that are off
    return {"W1": x @ dz, "b1": dz.sum(0), "W2": (h * mask).T @ d, "b2": d.sum()}


def train(rate, decay, rng):
    p = {"W1": rng.normal(0, 2.5, HIDDEN), "b1": rng.normal(0, 2, HIDDEN),
         "W2": rng.normal(0, 1 / np.sqrt(HIDDEN), HIDDEN), "b2": 0.0}
    m, v, history = dict.fromkeys(p, 0), dict.fromkeys(p, 0), []
    for step in range(1, STEPS + 1):
        g = gradients(p, x, y, dropout_mask((len(x), HIDDEN), rate, rng))
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k]**2
            adam = m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
            pull = decay * p[k] if k in ("W1", "W2") else 0  # AdamW: pull the weights toward zero
            p[k] = p[k] - LEARNING_RATE * (adam + pull)
        if step % 20 == 0:
            history.append((step, np.mean((predict(p, x) - y)**2), np.mean((predict(p, x_test) - y_test)**2)))
    return p, np.array(history).T


# --- draw the data, train two networks from the same starting weights ---
rng = np.random.default_rng(SEED)
x, x_test = rng.uniform(-1.8, 1.8, N_TRAIN), np.linspace(-1.8, 1.8, 120)
y, y_test = (truth(a) + rng.normal(0, NOISE, len(a)) for a in (x, x_test))

fig, ax = plt.subplot_mosaic([[0, 1], ["loss", "loss"]], figsize=(10, 7.5), height_ratios=[1.4, 1],
                             layout="constrained")
grid = np.linspace(-2, 2, 200)
print(f"{'':<34}{'training MSE':>13}{'test MSE':>10}{'best test MSE':>15}{'size of weights':>17}")
for i, (rate, decay) in enumerate([(0, 0), (DROPOUT, WEIGHT_DECAY)]):
    p, (step, train_mse, test_mse) = train(rate, decay, np.random.default_rng(SEED + 1000))
    name = f"dropout {rate:g}, weight decay {decay:g}"
    if rate > 0:             # MC dropout: predict with 30 random masks (one per curve) and look at the spread
        curves = np.array([predict(p, grid, dropout_mask(HIDDEN, rate, rng)) for _ in range(30)])
        mean, spread = curves.mean(0), curves.std(0)
        ax[i].fill_between(grid, mean - 2 * spread, mean + 2 * spread, color="C2", alpha=0.2,
                           label="30 masks: ± 2 std")
        ax[i].plot(grid, curves[:6].T, color="0.6", lw=0.7, label=["single masks"] + [None] * 5)
    ax[i].plot(grid, truth(grid), "k--", lw=1.2, label="true function")
    ax[i].plot(grid, predict(p, grid), color=f"C{i}", lw=2.5, label="network, all units on")
    ax[i].plot(x, y, "ko", ms=5, label="training points")
    ax[i].set(title=name, xlabel="x", ylabel="y", ylim=(-2.4, 2))
    ax[i].legend(loc="lower right", ncols=2)
    ax["loss"].plot(step, test_mse, color=f"C{i}", lw=2, label=f"test: {name}")
    ax["loss"].plot(step, train_mse, ":", color=f"C{i}", label="training")
    weights = np.sqrt((p["W1"]**2).sum() + (p["W2"]**2).sum())
    print(f"{name:<34}{train_mse[-1]:>13.3f}{test_mse[-1]:>10.3f}{test_mse.min():>15.3f}{weights:>17.1f}")
ax["loss"].axhline(NOISE**2, color="0.6", ls="--", label="noise floor")
ax["loss"].set(xlabel="training step", ylabel="mean squared error", yscale="log")
ax["loss"].legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
print(f"noise floor (variance of the noise): {NOISE**2:.2f}")
plt.show()
