"""Spiking neural networks: leaky integrate-and-fire neurons and surrogate gradients.

Shows one spiking neuron, then trains a small spiking network to tell which of
two groups of input spikes came first. Spike counts carry no information here,
only timing does.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CURRENT = 1.5        # constant input current of the single neuron (threshold is 1)
TAU = 10.0           # membrane time constant in ms
GAP = 15             # ms between the two groups of input spikes
SPIKE_PRICE = 0.0    # training penalty per hidden spike, 0 to 0.1
RULE = "surrogate"   # surrogate, true (the true slope of a jump is zero)
STEPS = 300
SEED = 1

T, PER_GROUP, HIDDEN, BATCH = 50, 8, 16, 32
BETA, LEARNING_RATE, REFRACTORY = 5, 0.02, 2.0
rng = np.random.default_rng(SEED)


def single_neuron(current, dt=0.05, duration=100):
    """Leaky integrate-and-fire: leak, integrate, fire, reset, rest."""
    u, rest, voltage, spikes = 0.0, 0.0, [], []
    for t in np.arange(0, duration, dt):
        if rest > 0:
            rest, u = rest - dt, 0.0
        else:
            u += dt / TAU * (current - u)
        if u >= 1:
            spikes.append(t)
            u, rest = 0.0, REFRACTORY
        voltage.append(u)
    return np.arange(0, duration, dt), np.array(voltage), np.array(spikes)


def make_examples(n):
    """Every channel spikes once. Class 0: group A first, class 1: group B first."""
    y = rng.integers(0, 2, n)
    group = np.repeat([0, 1], PER_GROUP)
    start = 5 + 8 * rng.random((n, 1))
    second = group[None, :] != y[:, None]          # the group that comes second
    times = np.rint(start + GAP * second + rng.normal(0, 1.5, (n, 2 * PER_GROUP))).astype(int)
    x = np.zeros((T, n, 2 * PER_GROUP))
    np.put_along_axis(x, np.clip(times, 0, T - 1)[None], 1, axis=0)
    return x, y


def forward(x):
    """Voltages and spikes of the hidden layer, and the running output score."""
    keep = np.exp(-1 / TAU)
    U, S = np.zeros((2, T, x.shape[1], HIDDEN))
    u = s = np.zeros((x.shape[1], HIDDEN))
    for t in range(T):
        u = keep * u - s + x[t] @ W                # leak, reset, incoming spikes
        s = (u >= 1).astype(float)
        U[t], S[t] = u, s
    return U, S, bias + np.cumsum(S @ V, axis=0)


def gradients(x, y):
    """Backpropagation through time; the jump gets a made-up smooth slope."""
    U, S, score = forward(x)
    keep = np.exp(-1 / TAU)
    error = 1 / (1 + np.exp(-score[-1])) - y       # d loss / d score
    slope = 1 / (1 + BETA * np.abs(U - 1))**2 if RULE == "surrogate" else np.zeros_like(U)
    gW, du = np.zeros_like(W), np.zeros_like(U[0])
    for t in reversed(range(T)):
        ds = error[:, None] * V + SPIKE_PRICE - du  # a spike moves the output and resets the voltage
        du = keep * du + ds * slope[t]
        gW += x[t].T @ du
    return gW / len(y), np.einsum("tnh,n->h", S, error) / len(y), np.array([error.mean()])


def test(n=1000):
    x, y = make_examples(n)
    _, S, score = forward(x)
    return np.mean((score[-1] > 0) == y), S.sum((0, 2)).mean()


# --- train with Adam ----------------------------------------------------
W = rng.normal(0, 0.5, (2 * PER_GROUP, HIDDEN))
V = rng.normal(0, 0.5, HIDDEN)
bias = np.zeros(1)
params = [W, V, bias]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
curve = [(0, test(200)[0])]
for step in range(1, STEPS + 1):
    for p, g, mi, vi in zip(params, gradients(*make_examples(BATCH)), m, v):
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= LEARNING_RATE * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
    if step % 10 == 0:
        curve.append((step, test(200)[0]))
accuracy, spikes_per_example = test()

# --- draw ---------------------------------------------------------------
fig, (a, b, o, c) = plt.subplots(4, 1, figsize=(9, 9), height_ratios=[1, 1.7, 0.6, 1], layout="constrained")
t, voltage, spikes = single_neuron(CURRENT)
a.plot(t, voltage, label="voltage")
a.axhline(1, color="0.5", ls="--", label="threshold")
a.vlines(spikes, 1, 1.4, color="C1", lw=2, label="spikes")
a.set(title=f"one neuron, constant current {CURRENT}", xlabel="time (ms)", ylim=(0, 1.8), yticks=[0, 0.5, 1])
a.legend(loc="upper right", ncols=3)

x, y = make_examples(1)
_, S, score = forward(x)
rows = [np.flatnonzero(x[:, 0, i]) for i in range(2 * PER_GROUP)]
rows += [np.flatnonzero(S[:, 0, h]) for h in range(HIDDEN)]
colors = ["C2"] * PER_GROUP + ["C6"] * PER_GROUP + ["C1"] * HIDDEN
b.eventplot(rows, colors=colors, linelengths=0.8, linewidths=2)
truth, answer = "AB"[int(y[0])], "AB"[int(score[-1, 0] > 0)]
b.set(title=f"one example ({truth} first, network says {answer} first)",
      xlim=(0, T), yticks=[3.5, 11.5, 23.5], yticklabels=["group A", "group B", "hidden"])
b.grid(False)
o.plot(score[:, 0])
o.axhline(0, color="0.5", ls="--")
o.set(title="output score of the same example (above 0: B first)", xlabel="time (ms)", xlim=(0, T))

c.plot(*np.array(curve).T, lw=2)
c.axhline(0.5, color="0.5", ls=":")
c.set(title=f"learning curve ({RULE} slope)", xlabel="training step", ylabel="test accuracy")
c.set_ylim(0.4, 1.03)

formula = REFRACTORY + TAU * np.log(CURRENT / (CURRENT - 1)) if CURRENT > 1 else np.inf
measured = np.diff(spikes).mean() if len(spikes) > 1 else np.inf
additions = 2 * PER_GROUP * HIDDEN + spikes_per_example          # one per spike and connection
dense = T * (2 * PER_GROUP * HIDDEN + HIDDEN)                    # every connection, every step
print(f"ms between spikes      {measured:.1f} measured, {formula:.1f} by the formula")
print(f"test accuracy          {accuracy:.1%}")
print(f"spikes per neuron      {spikes_per_example / HIDDEN:.2f} per example")
print(f"operations             {additions:.0f} additions, dense net {dense:,} multiply-adds")
saving = dense * 4.6 / (additions * 0.9)
print(f"arithmetic energy      {saving:.0f}x less than the dense net (45 nm estimate)")
plt.show()
