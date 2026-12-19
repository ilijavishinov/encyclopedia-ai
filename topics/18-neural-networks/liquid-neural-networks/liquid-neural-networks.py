"""Liquid neural networks: a time constant that depends on the input.

Part 1 compares a liquid neuron with a neuron of fixed speed on three pulses.
Part 2 trains one liquid neuron to follow a noisy signal with sudden jumps and
compares it with the best running average that has a fixed time constant.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PULSE = 3.0          # strength of the pulses in the first plot, 0.5 to 12
FIXED_TAU = 0.2      # time constant (s) of the fixed comparison, 0.02 to 1.6
NOISE = 0.35         # measurement noise, 0.05 to 1
JUMPS = 0.25         # jumps per second, 0.05 to 2
STEPS = 600
SEED = 1

HIDDEN, BATCH, LEARNING_RATE = 6, 16, 0.03
rng = np.random.default_rng(SEED)


def pulse_response(dt=0.005):
    """dx/dt = -(1/tau + f) x + f A with tau = 1 s, A = 1 and the rate f equal to the input."""
    t = np.arange(0, 9, dt)
    pulses = ((0.5, 0.5), (3.5, 1), (6.5, 2))                       # start, relative size; each lasts 1 s
    f = sum(PULSE * size * ((t > start) & (t < start + 1)) for start, size in pulses)
    liquid, fixed = np.zeros_like(t), np.zeros_like(t)
    for i in range(1, len(t)):
        liquid[i] = liquid[i - 1] + dt * (-(1 + f[i]) * liquid[i - 1] + f[i])
        fixed[i] = fixed[i - 1] + dt * (-fixed[i - 1] + f[i])       # same drive, but the leak never changes
    return t, f, liquid, fixed


def make_signals(n, length):
    """A level that jumps at random moments, measured at irregular times with noise."""
    gap = 0.02 + rng.exponential(0.08, (n, length))
    jumped = rng.random((n, length)) < 1 - np.exp(-JUMPS * gap)
    jumped[:, 0] = True
    last_jump = np.maximum.accumulate(np.where(jumped, np.arange(length), 0), axis=1)
    level = np.take_along_axis(rng.normal(size=(n, length)), last_jump, axis=1)
    return gap, level, level + rng.normal(0, NOISE, (n, length))


def rate(surprise):
    """The small network that decides how fast the neuron reacts (1 / time constant)."""
    h = np.tanh(surprise[..., None] * w + b)
    return np.exp(np.clip(h @ v + c[0], -3, 5)), h


def run_liquid(gap, seen):
    """x moves toward each new measurement; how far depends on rate * time passed."""
    x, states, rates, tape = seen[:, 0], [seen[:, 0]], [], []
    for i in range(1, seen.shape[1]):
        surprise = seen[:, i] - x
        f, h = rate(surprise)
        keep = np.exp(-f * gap[:, i])
        x = seen[:, i] - keep * surprise
        states.append(x)
        rates.append(f)
        tape.append((surprise, h, f, keep))
    return np.array(states).T, np.array(rates).T, tape


def gradients(gap, level, seen):
    """Backpropagation through time."""
    states, _, tape = run_liquid(gap, seen)
    n, length = seen.shape
    g, dx = [np.zeros_like(p) for p in params], np.zeros(n)
    for i in range(length - 1, 0, -1):
        surprise, h, f, keep = tape[i - 1]
        dx = dx + 2 * (states[:, i] - level[:, i]) / ((length - 1) * n)
        dz = dx * surprise * gap[:, i] * keep * f
        dh = dz[:, None] * v * (1 - h**2)
        g[0] += (dh * surprise[:, None]).sum(0)
        g[1] += dh.sum(0)
        g[2] += h.T @ dz
        g[3] += dz.sum()
        dx = dx * keep - (dh @ w)                  # d(surprise)/d(previous state) = -1
    return g


def run_fixed(gap, seen, tau):
    x, states = seen[:, 0], [seen[:, 0]]
    for i in range(1, seen.shape[1]):
        x = x + (1 - np.exp(-gap[:, i] / tau)) * (seen[:, i] - x)
        states.append(x)
    return np.array(states).T


def error(states, level):
    return ((states - level)[:, 1:]**2).mean()


# --- train the liquid neuron with Adam ----------------------------------
w, b, v, c = rng.normal(0, 2, HIDDEN), rng.normal(size=HIDDEN), rng.normal(0, 0.3, HIDDEN), np.array([2.0])
params = [w, b, v, c]
m, s = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
for step in range(1, STEPS + 1):
    for p, g, mi, si in zip(params, gradients(*make_signals(BATCH, 60)), m, s):
        g = np.clip(g, -1, 1)
        mi += 0.1 * (g - mi)
        si += 0.001 * (g**2 - si)
        p -= LEARNING_RATE * (mi / (1 - 0.9**step)) / (np.sqrt(si / (1 - 0.999**step)) + 1e-8)

gap, level, seen = make_signals(400, 80)
taus = 0.02 * 1.13**np.arange(36)
fixed_errors = np.array([error(run_fixed(gap, seen, tau), level) for tau in taus])
states, rates, _ = run_liquid(gap, seen)
liquid_error = error(states, level)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["pulse", "pulse"], ["signal", "signal"], ["tau", "tau"], ["rule", "error"]],
                             figsize=(9, 10), height_ratios=[1, 1.4, 0.6, 1.2], layout="constrained")
t, f, liquid, fixed = pulse_response()
ax["pulse"].fill_between(t, 0, 3 * f / (2 * PULSE), color="C3", alpha=0.2, label="input (scaled)")
ax["pulse"].plot(t, fixed, color="C1", label="fixed time constant 1 s")
ax["pulse"].plot(t, liquid, color="C0", lw=2.5, label="liquid neuron")
ax["pulse"].axhline(1, color="0.5", ls="--")
ax["pulse"].set(title=f"three pulses: {PULSE / 2:g}, {PULSE:g}, {2 * PULSE:g}", ylabel="state", ylim=(0, 3))
ax["pulse"].legend(loc="upper left")

k = np.abs(np.diff(level[:100, 20:60], axis=1)).max(1).argmax()  # show a signal with a big jump
clock = gap[k].cumsum()
ax["signal"].plot(clock, seen[k], ".", color="0.6", label="noisy measurements")
ax["signal"].step(clock, level[k], "k--", where="post", lw=1.2, label="true level")
average = run_fixed(gap[k:k + 1], seen[k:k + 1], FIXED_TAU)[0]
ax["signal"].plot(clock, average, color="C1", label=f"fixed, {FIXED_TAU:g} s")
ax["signal"].plot(clock, states[k], color="C0", lw=2.5, label="trained liquid neuron")
ax["signal"].legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
ax["tau"].semilogy(clock[1:], 1 / rates[k], color="C0")
ax["tau"].axhline(FIXED_TAU, color="C1")
ax["tau"].set(title="time constant (s) during this signal", xlabel="time (s)", xlim=ax["signal"].get_xlim())
ax["tau"].set(ylim=(0.004, 2), yticks=[0.01, 0.1, 1], yticklabels=["0.01", "0.1", "1"])
ax["tau"].minorticks_off()

surprise = np.linspace(-2.5, 2.5, 200)
ax["rule"].semilogy(surprise, 1 / rate(surprise)[0], color="C0", lw=2.5)
ax["rule"].axhline(FIXED_TAU, color="C1")
ax["rule"].set(title="time constant (s) it has learned", xlabel="surprise: input - state")
ax["error"].semilogx(taus, fixed_errors, color="C1", label="fixed time constant")
ax["error"].axhline(liquid_error, color="C0", lw=2.5, label="trained liquid neuron")
ax["error"].set(title="mean squared error on 400 new signals", xlabel="fixed time constant (s)")
ax["error"].set_ylim(0, 4 * fixed_errors.min())
ax["error"].legend()

best = fixed_errors.argmin()
print(f"highest state      liquid {liquid.max():.2f}, fixed {fixed.max():.2f}  (first plot)")
print(f"error              best fixed {fixed_errors[best]:.4f} (at {taus[best]:.2f} s), "
      f"liquid {liquid_error:.4f}, that is {liquid_error / fixed_errors[best] - 1:+.0%}")
learned = 1 / rate(np.array([0.0, 1.0, 2.0]))[0]
print("time constant      {:.3f} s at surprise 0, {:.3f} s at 1, {:.3f} s at 2".format(*learned))
plt.show()
