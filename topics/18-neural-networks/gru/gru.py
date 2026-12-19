"""GRU: gates that let a recurrent network remember through distractions.

Trains a GRU and a plain tanh RNN to report the first input of a noisy
sequence, with hand-written backpropagation through time.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DELAY = 60             # distractor steps between the signal and the question (5 to 60)
DISTRACTOR_SIZE = 0.5
UPDATE_BIAS = 2.0      # start value of the update gate's bias: 2 means z = 0.88, mostly "keep" (0 to 3)
STEPS = 400            # the page stops at 1200
HIDDEN, BATCH, LEARNING_RATE = 8, 32, 0.01
SEED = 3


def sigmoid(a):
    return 1 / (1 + np.exp(-a))


def sequences(signal, rng):
    """x[t] has two channels: value and marker. The signal (+1 or -1) comes first, flagged by the marker."""
    x = np.zeros((DELAY + 1, len(signal), 2))
    x[0] = np.c_[signal, np.ones(len(signal))]
    x[1:, :, 0] = DISTRACTOR_SIZE * rng.normal(size=(DELAY, len(signal)))
    return x


def new_network(kind, rng):
    p = {}
    for g in ("z", "r", "n") if kind == "GRU" else ("n",):   # update gate, reset gate, new content
        p["W" + g] = rng.normal(0, 0.7, (2, HIDDEN))
        p["U" + g] = rng.normal(0, 1 / np.sqrt(HIDDEN), (HIDDEN, HIDDEN))
        p["b" + g] = np.full(HIDDEN, UPDATE_BIAS if g == "z" else 0.0)
    return p | {"w_out": rng.normal(0, 0.3, HIDDEN), "b_out": np.zeros(1)}


def forward(p, x):
    """Runs the network; returns everything that backpropagation needs, step by step."""
    h, tape = np.zeros((x.shape[1], HIDDEN)), []
    for x_t in x:
        z = r = None
        if "Wz" in p:
            z = sigmoid(x_t @ p["Wz"] + h @ p["Uz"] + p["bz"])
            r = sigmoid(x_t @ p["Wr"] + h @ p["Ur"] + p["br"])
            n = np.tanh(x_t @ p["Wn"] + (r * h) @ p["Un"] + p["bn"])
            new = z * h + (1 - z) * n                        # keep a part of the old, take a part of the new
        else:
            n = new = np.tanh(x_t @ p["Wn"] + h @ p["Un"] + p["bn"])
        tape.append((x_t, h, z, r, n, new))
        h = new
    return tape


def loss_and_gradients(p, x, y):
    """Also returns |d loss / d h_t| for every step t, averaged over the sequences."""
    tape = forward(p, x)
    h = tape[-1][-1]
    logit = h @ p["w_out"] + p["b_out"]
    error = sigmoid(logit) - y
    g = {k: np.zeros_like(v) for k, v in p.items()}
    g["w_out"], g["b_out"] = h.T @ error, error.sum(keepdims=True)
    dh, reach = error[:, None] * p["w_out"], []

    def through(name, delta, state):                         # one layer: collect gradients, pass delta down
        g["W" + name] += x_t.T @ delta
        g["U" + name] += state.T @ delta
        g["b" + name] += delta.sum(0)
        return delta @ p["U" + name].T

    for x_t, h, z, r, n, _ in reversed(tape):
        reach.append(np.linalg.norm(dh, axis=1).mean())
        if z is None:
            dh = through("n", dh * (1 - n**2), h)
        else:
            d_rh = through("n", dh * (1 - z) * (1 - n**2), r * h)
            dh = (dh * z + d_rh * r                          # dh * z is the undamped "keep" path
                  + through("z", dh * (h - n) * z * (1 - z), h) + through("r", d_rh * h * r * (1 - r), h))
    loss = np.mean(np.logaddexp(0, logit) - y * logit)
    return loss, {k: v / len(y) for k, v in g.items()}, np.array(reach[::-1])


def train(p, rng):
    m, v = [{k: np.zeros_like(a) for k, a in p.items()} for _ in range(2)]
    losses = []
    for step in range(1, STEPS + 1):
        signal = rng.choice([-1, 1], BATCH)
        loss, g, _ = loss_and_gradients(p, sequences(signal, rng), signal > 0)
        clip = min(1, 1 / np.sqrt(sum((a**2).sum() for a in g.values())))
        for k in p:                                          # Adam
            m[k] += 0.1 * (clip * g[k] - m[k])
            v[k] += 0.001 * ((clip * g[k])**2 - v[k])
            p[k] -= LEARNING_RATE * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
        losses.append(0.8 * losses[-1] + 0.2 * loss if losses else loss)
    return np.array(losses)


# --- train both, then test on pairs that differ only in the signal --------
half = np.ones(8)
test = sequences(half, np.random.default_rng(SEED + 100))
test = np.concatenate([test, test], axis=1)
test[0, 8:, 0] = -1
answer = np.r_[half, 0 * half]

fig, ax = plt.subplots(3, 1, figsize=(9, 9), layout="constrained")
time = np.arange(DELAY + 1)
for kind, color in [("plain RNN", "C1"), ("GRU", "C0")]:
    net = new_network(kind, np.random.default_rng(SEED))
    losses = train(net, np.random.default_rng(SEED + 1))     # the same batches for both
    test_loss, _, reach = loss_and_gradients(net, test, answer)
    tape = forward(net, test)
    states = np.array([step[-1] for step in tape])
    gap = np.linalg.norm(states[:, :8] - states[:, 8:], axis=2).mean(1)
    ax[0].plot(np.arange(1, STEPS + 1), losses, color=color, label=kind)
    ax[1].plot(time, gap, color=color, label=kind)
    ax[2].semilogy(time, np.maximum(reach / reach[-1], 1e-20), color=color, label=kind)
    learned = f"after {np.argmax(losses < 0.01) + 1} steps" if losses.min() < 0.01 else "never"
    print(f"{kind:<10} {sum(a.size for a in net.values())} parameters, test loss {test_loss:.3f}, "
          f"training loss below 0.01: {learned}, gradient at t = 0 / at the end: {reach[0] / reach[-1]:.0e}")
    if kind == "GRU":                                        # the unit that carries the signal to the output
        unit = abs((states[-1, 0] - states[-1, 8]) * net["w_out"]).argmax()
        gate = np.array([step[2][0, unit] for step in tape])
        print(f"{'':<10} memory unit #{unit + 1}: update gate {gate[0]:.2f} at the signal, "
              f"{gate[1:].mean():.2f} afterwards")

# --- draw ---------------------------------------------------------------
ax[0].axhline(np.log(2), color="0.5", ls=":", label="guessing")
ax[0].set(title=f"training loss, delay {DELAY}", xlabel="training step", ylim=(0, 0.85))
ax[1].set(title="memory: distance between the states after signal +1 and after signal -1",
          xlabel="time step t (signal at t = 0)", ylim=(0, None))
ax[2].set(title="gradient that reaches step t, relative to the last step (log scale)", xlabel="time step t")
for a in ax:
    a.legend()
plt.show()
