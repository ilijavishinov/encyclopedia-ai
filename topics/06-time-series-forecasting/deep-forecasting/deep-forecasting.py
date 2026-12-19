"""Deep forecasting models: an N-BEATS-style network in plain NumPy.

Trains one global model with residual blocks on many series (pinball loss for P10, P50, P90)
and tests it on new series against a seasonal naive forecast and a per-series autoregression.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
OWN_CYCLE = True        # True: every series has its own cycle length (8-16), False: all repeat every 12 steps
MODEL = "nbeats"        # linear (one layer), mlp (one block), nbeats (three residual blocks)
TRAIN_SERIES = 500      # try 5
NOISE = 0.2
STEPS = 2000
SEED = 1

LOOKBACK, HORIZON, LENGTH = 36, 12, 84
QUANTILES = np.repeat([0.1, 0.5, 0.9], HORIZON)
rng = np.random.default_rng(SEED)


def make_series(n):
    """Repeating shapes with their own period, phase and sharpness, plus trend and noise."""
    draw = lambda scale: scale * rng.normal(size=(n, 1))
    period = 8 + 8 * rng.random((n, 1)) if OWN_CYCLE else 12
    sharp = 1 + 3 * rng.random((n, 1))
    t = np.arange(LENGTH)
    angle = 2 * np.pi * (t / period + rng.random((n, 1)))
    shape = 2 * np.exp(sharp * (np.cos(angle) - 1)) + draw(0.3) * np.sin(2 * angle)
    return draw(5) + np.exp(draw(1.2)) * (shape + draw(0.02) * t + NOISE * rng.normal(size=(n, LENGTH)))


def windows(series, start):
    """Cut history and future out of each series, normalised by the history alone."""
    cut = np.take_along_axis(series, start[:, None] + np.arange(LOOKBACK + HORIZON), axis=1)
    past = cut[:, :LOOKBACK]
    cut = (cut - past.mean(1, keepdims=True)) / past.std(1, keepdims=True)
    return cut[:, :LOOKBACK], cut[:, LOOKBACK:]


class Block:
    """Small ReLU network: history in, backcast + three forecast quantiles out."""

    def __init__(self, sizes):
        self.params = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            last = i == len(sizes) - 2
            size = 0.3 / np.sqrt(a) if last else np.sqrt(2 / a)
            self.params += [size * rng.normal(size=(a, b)), np.zeros(b)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def forward(self, x):
        self.inputs = []
        for i in range(0, len(self.params), 2):
            self.inputs.append(x)
            x = x @ self.params[i] + self.params[i + 1]
            if i + 2 < len(self.params):
                x = np.maximum(x, 0)
        return x[:, :LOOKBACK], x[:, LOOKBACK:]

    def backward(self, grad):
        """Backpropagation; stores the gradients and returns the gradient for the input."""
        self.grads = []
        for i in reversed(range(len(self.inputs))):
            self.grads = [self.inputs[i].T @ grad, grad.sum(0)] + self.grads
            grad = grad @ self.params[2 * i].T
            if i > 0:
                grad = grad * (self.inputs[i] > 0)
        return grad

    def adam(self, t, rate):
        for p, g, m, v in zip(self.params, self.grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= rate * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)


def predict(x):
    """Doubly residual: every block explains a part of the history and adds a part of the forecast."""
    rest, backcasts, forecasts = x, [], []
    for block in blocks:
        back, fore = block.forward(rest)
        rest = rest - back
        backcasts.append(back)
        forecasts.append(fore)
    return sum(forecasts), backcasts, forecasts


def autoregression(x, p=8, ridge=0.5):
    """Classical alternative: an AR(8) fitted to this single window."""
    X = np.array([np.r_[1, x[t - p:t][::-1]] for t in range(p, LOOKBACK)])
    coef = np.linalg.solve(X.T @ X + ridge * np.diag([0] + [1] * p), X.T @ x[p:])
    z = list(x)
    for _ in range(HORIZON):
        z.append(np.clip(coef @ np.r_[1, z[:-p - 1:-1]], -6, 6))
    return z[LOOKBACK:]


# --- compute ------------------------------------------------------------
train = make_series(TRAIN_SERIES)
x_test, y_test = windows(make_series(150), np.full(150, 10))
out = LOOKBACK + 3 * HORIZON
blocks = [Block([LOOKBACK, out] if MODEL == "linear" else [LOOKBACK, 40, 40, out])
          for _ in range(3 if MODEL == "nbeats" else 1)]

baselines = {"last value": np.repeat(x_test[:, -1:], HORIZON, axis=1),
             "seasonal naive (12 steps)": x_test[:, LOOKBACK - 12:],
             "AR(8) per window": np.array([autoregression(x) for x in x_test])}
baselines = {name: abs(p - y_test).mean() for name, p in baselines.items()}

history = []
for step in range(STEPS + 1):
    if step % 20 == 0:
        history.append((step, abs(predict(x_test)[0][:, HORIZON:2 * HORIZON] - y_test).mean()))
    pick = rng.integers(TRAIN_SERIES, size=16)
    x, y = windows(train[pick], rng.integers(LENGTH - LOOKBACK - HORIZON + 1, size=16))
    error = np.tile(y, 3) - predict(x)[0]
    d_forecast = np.where(error > 0, -QUANTILES, 1 - QUANTILES) / HORIZON / len(x)  # slope of the pinball loss
    d_rest = np.zeros_like(x)
    for block in reversed(blocks):
        d_rest = d_rest + block.backward(np.hstack([-d_rest, d_forecast]))
        block.adam(step + 1, 0.002 if step < 0.6 * STEPS else 0.0005)

forecast, backcasts, parts = predict(x_test)
q = np.sort(forecast.reshape(-1, 3, HORIZON)[:, [0, 2]], axis=1)
inside = np.mean((y_test >= q[:, 0]) & (y_test <= q[:, 1]))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["f", "f"], ["loss", "blocks"]], figsize=(9, 6.5), layout="constrained")
past, future = np.arange(-LOOKBACK + 1, 1), np.arange(1, HORIZON + 1)
ax["f"].fill_between(future, q[0, 0], q[0, 1], color="C1", alpha=0.25, label="P10-P90")
ax["f"].plot(past, x_test[0], "C0", label="history (input)")
ax["f"].plot(future, y_test[0], "k", label="what really happened")
ax["f"].plot(future, forecast[0, HORIZON:2 * HORIZON], "C1", lw=2.5, label="forecast: median")
ax["f"].set(title="a series the network has never seen", xlabel="steps from now")
ax["f"].legend(ncols=4, loc="upper left")
ax["f"].set_ylim(top=ax["f"].get_ylim()[1] + 0.8)
ax["loss"].plot(*zip(*history), "C1", lw=2, label="this network")
for (name, value), color in zip(baselines.items(), ["C6", "C2", "C3"]):
    ax["loss"].axhline(value, color=color, ls="--", label=name)
ax["loss"].set(title="error on 150 new series", xlabel="training step", ylabel="mean absolute error")
ax["loss"].set_ylim(0, 1.75)
ax["loss"].legend(ncols=2, loc="upper center", fontsize=8)
for k, color in zip(range(len(blocks)), ["C0", "C3", "C6"]):
    if k < len(blocks) - 1:         # nothing uses the last backcast, so it is never trained
        ax["blocks"].plot(past, backcasts[k][0], color, lw=1.5)
    ax["blocks"].plot(future, parts[k][0, HORIZON:2 * HORIZON], color, lw=2.5, label=f"block {k + 1}")
for name in ("f", "blocks"):
    ax[name].axvline(0.5, color="0.6", ls="--", lw=1)
ax["blocks"].set(title="backcast | forecast of every block", xlabel="steps from now")
ax["blocks"].legend()

results = {**baselines, "network, before training": history[0][1], "network, trained": history[-1][1]}
for name, value in results.items():
    print(f"{name:<28}error {value:.3f}")
print(f"inside P10-P90: {inside:.0%} (target 80%)")
plt.show()
