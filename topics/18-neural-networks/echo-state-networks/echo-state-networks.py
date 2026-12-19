"""Echo state networks: a random recurrent network with a trained linear readout.

Drives a fixed random reservoir with the chaotic Mackey-Glass series, predicts it
with one ridge regression, and measures how many past inputs the reservoir remembers.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SPECTRAL_RADIUS = 0.9  # how strongly past activity reverberates (0.05 to 1.6)
NEURONS = 100          # reservoir size (10 to 200)
LEAK_RATE = 1.0        # 1 = react at once, small = slow neurons (0.05 to 1)
HORIZON = 10           # predict this many steps ahead (1 to 40)
INPUT_SCALE = 0.5
RIDGE = 1e-6
WASHOUT, TRAIN, TEST = 100, 1000, 400
MAX_DELAY = 40
SEED = 0


def mackey_glass(n, tau=17, dt=0.1):
    """Euler steps of dx/dt = 0.2 x(t - tau) / (1 + x(t - tau)^10) - 0.1 x, one value per time unit."""
    per_unit, lag = round(1 / dt), round(tau / dt)
    x = np.full(lag + 1 + (n + 300) * per_unit, 1.2)
    for t in range(lag, len(x) - 1):
        past = x[t - lag]
        x[t + 1] = x[t] + dt * (0.2 * past / (1 + past**10) - 0.1 * x[t])
    series = x[lag + 1 + 300 * per_unit::per_unit]         # skip the start, where the series still settles
    return (series - series.mean()) / series.std()


def random_reservoir(rng):
    """10 random incoming connections per neuron, scaled to spectral radius 1."""
    W, links = np.zeros((NEURONS, NEURONS)), min(NEURONS, 10)
    for row in W:
        row[rng.choice(NEURONS, links, replace=False)] = rng.normal(size=links)
    W /= abs(np.linalg.eigvals(W)).max()
    return W, rng.uniform(-1, 1, NEURONS), rng.uniform(-0.2, 0.2, NEURONS)


def run(u):
    """States of all neurons over time while the input u drives the network."""
    x, states = np.zeros(NEURONS), []
    for value in u:
        drive = SPECTRAL_RADIUS * W @ x + INPUT_SCALE * W_in * value + bias
        x = (1 - LEAK_RATE) * x + LEAK_RATE * np.tanh(drive)
        states.append(x)
    return np.array(states)


def readout(states, targets):
    """The only training: ridge regression from [1, states] to the targets. Returns test predictions."""
    X = np.c_[np.ones(len(states)), states]
    A, Y = X[train], targets[train]
    w = np.linalg.solve(A.T @ A + RIDGE * TRAIN * np.eye(NEURONS + 1), A.T @ Y)
    return X[test] @ w


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
W, W_in, bias = random_reservoir(rng)
length = WASHOUT + TRAIN + TEST
train, test = slice(WASHOUT, WASHOUT + TRAIN), slice(WASHOUT + TRAIN, length)

series = mackey_glass(length + HORIZON)
states = run(series[:length])
future = series[HORIZON:]                                  # future[t] = the value HORIZON steps after t
prediction = readout(states, future)


def nrmse(guess):                                          # 1 = as bad as always guessing the mean
    return np.sqrt(np.mean((guess - future[test])**2) / future[test].var())


noise = rng.uniform(-1, 1, length)                         # memory test: recall u(t - k) from random input
past = np.array([np.roll(noise, k) for k in range(1, MAX_DELAY + 1)]).T
recalled = readout(run(noise), past)
memory = np.array([np.corrcoef(recalled[:, k], past[test][:, k])[0, 1]**2 for k in range(MAX_DELAY)])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(9, 8.5), layout="constrained")
ax[0].plot(future[test][:250], color="0.7", lw=5, label=f"Mackey-Glass, {HORIZON} steps ahead")
ax[0].plot(prediction[:250], label="prediction of the readout")
ax[0].set(title=f"test prediction, NRMSE = {nrmse(prediction):.3f}", ylim=(-2.6, 3.6))
ax[0].legend(ncols=2, loc="upper right")
ax[1].plot(states[test][:250, :8], lw=1.1)
ax[1].set(title="8 reservoir neurons driven by the series", xlabel="test time step", ylabel="state")
ax[2].bar(np.arange(1, MAX_DELAY + 1), memory, color="C2")
ax[2].set(title=f"memory curve: recall of random input, capacity = {memory.sum():.1f}",
          xlabel="delay k", ylabel="r² of the recalled input", ylim=(0, 1.05))

print(f"test NRMSE            {nrmse(prediction):.3f}")
print(f"repeat current value  {nrmse(series[:length][test]):.3f}")
print(f"memory capacity       {memory.sum():.1f} (can never exceed {NEURONS})")
print(f"trained parameters    {NEURONS + 1}")
print(f"fixed random weights  {np.count_nonzero(W) + 2 * NEURONS}")
plt.show()
