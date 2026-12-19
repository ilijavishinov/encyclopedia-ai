"""RNN & LSTM: why plain recurrent networks forget, and how a gated cell remembers.

Follows the gradient back through a vanilla RNN, then lets a hand-wired
one-unit LSTM cell and a one-unit RNN read the same noisy input.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WEIGHT_SCALE = 0.9     # spectral radius of the RNN's recurrent weights (0.5 to 1.5)
FORGET_BIAS = 4.0      # high = keep the memory, low = let it leak (-3 to 6)
GATE_SHARPNESS = 6.0   # how firmly the LSTM's input gate opens and closes
DISTRACTORS = 0.4      # size of the noise in the input between the writes
EVENTS = {3: 1, 22: -1}  # {time step: bit to write}
T = 40                 # sequence length
SEED = 0


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def gradient_norms(scale, rng, n=16):
    """|dL/dh_t| / |dL/dh_T| for every step t of a tanh RNN with n units."""
    W = scale * np.linalg.qr(rng.normal(size=(n, n)))[0]  # orthogonal: all singular values equal the scale
    W_in = rng.normal(0, 0.3, n)
    h, states = np.zeros(n), []
    for t in range(T):
        h = np.tanh(W @ h + W_in * rng.normal(0, 0.3))
        states.append(h)

    g = rng.normal(size=n)               # dL/dh at the last step, in a random direction
    norms = [np.linalg.norm(g)]
    for h in reversed(states[1:]):
        g = W.T @ ((1 - h**2) * g)       # one Jacobian: tanh slope, then the weights
        norms.append(np.linalg.norm(g))
    return np.array(norms[::-1]) / norms[0]


def lstm_cell(x, write):
    """One LSTM unit whose gates are wired by hand: open when there is something to write."""
    i = sigmoid(GATE_SHARPNESS * (2 * write - 1))           # input gate
    f = sigmoid(FORGET_BIAS - 2 * GATE_SHARPNESS * write)   # forget gate: clear the cell before a write
    candidate = np.tanh(2 * x)
    c, cell = 0.0, []
    for t in range(T):
        c = f[t] * c + i[t] * candidate[t]                  # keep a part of the old, add a part of the new
        cell.append(c)
    return i, f, np.array(cell)


def vanilla_rnn(x):
    h, states = 0.0, []
    for value in x:
        h = np.tanh(0.9 * h + 1.2 * value)
        states.append(h)
    return np.array(states)


def recalled(value, threshold):
    return "+1" if value > threshold else "-1" if value < -threshold else "nothing"


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
gradient = gradient_norms(WEIGHT_SCALE, rng)

time = np.arange(T)
x = DISTRACTORS * 0.6 * np.tanh(rng.normal(size=T))
write = np.isin(time, list(EVENTS)).astype(float)
for t, bit in EVENTS.items():
    x[t] = bit
input_gate, forget_gate, cell = lstm_cell(x, write)
hidden = vanilla_rnn(x)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(9, 9), height_ratios=[1.6, 0.8, 0.8, 1.5], layout="constrained")
back = T - 1 - time
ax[0].axhline(1, color="0.6", lw=1)
ax[0].semilogy(back, np.maximum(gradient, 1e-7), color="C1", lw=2.2, label="vanilla RNN gradient")
ax[0].semilogy(back, 0.95**back, "--", color="C0", lw=2.2, label="LSTM cell path with forget gate 0.95")
ax[0].set(title=f"gradient through time, weight scale {WEIGHT_SCALE}", xlabel="steps back from the end",
          ylabel="size relative to the end", xlim=(T - 1, 0), ylim=(1e-7, 1e3))
ax[0].legend(loc="lower right")

ax[1].bar(time, x, color=np.where(write == 0, "0.6", np.where(x > 0, "C1", "C0")))
ax[1].set(title="input (coloured bars = bits to write, grey = distractors)", ylim=(-1.1, 1.1))
ax[2].step(time, input_gate, where="mid", color="C2", lw=2, label="input gate (1 = write)")
ax[2].step(time, forget_gate, where="mid", color="C6", lw=2, label="forget gate (1 = keep)")
ax[2].set(title="LSTM gates", ylim=(-0.05, 1.1))
ax[2].legend(loc="upper left", bbox_to_anchor=(1, 1))
ax[3].axhline(0, color="0.6", lw=1)
ax[3].plot(time, cell, color="C0", lw=2.4, label="LSTM cell state")
ax[3].plot(time, hidden, "--", color="C1", label="vanilla RNN state")
ax[3].set(title="memory", xlabel="time step t", ylim=(-1.1, 1.1))
ax[3].legend(loc="upper left", bbox_to_anchor=(1, 1))
for a in ax[1:]:
    a.set_xlim(-0.6, T - 0.4)

last = max(EVENTS, default=None)
print(f"RNN gradient after {T - 1} steps  {gradient[0]:.2g} of its size at the end")
print(f"last written bit             {'none' if last is None else f'{EVENTS[last]:+d} at t = {last}'}")
print(f"LSTM recalls                 {recalled(cell[-1], 0.05)}   (cell state {cell[-1]:+.2f})")
print(f"vanilla RNN recalls          {recalled(hidden[-1], 0.3)}   (hidden state {hidden[-1]:+.2f})")
plt.show()
