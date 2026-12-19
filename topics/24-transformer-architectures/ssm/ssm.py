"""State-space models: one linear memory, computed two ways.

Discretizes a small diagonal state-space model (S4D), runs it as a recurrence
and as a convolution, and can switch on Mamba-style selective step sizes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STATE_SIZE = 4         # number of damped oscillators in the memory
DECAY = 0.5            # how fast the memory fades
FREQUENCY = 1.2        # spread of the oscillator frequencies
DT = 0.1               # step size delta of the fixed (time-invariant) model
INPUT = "impulses"     # impulses, step, noise, markers (made for selective mode)
SELECTIVE = False      # True: the step size depends on the input, as in Mamba
T = 160                # sequence length
SEED = 4

rng = np.random.default_rng(SEED)
t = np.arange(T)


def make_input():
    if INPUT == "impulses":
        return np.isin(t, [5, 80]).astype(float)
    if INPUT == "step":
        return ((t >= 10) & (t < 90)).astype(float)
    if INPUT == "noise":
        return rng.normal(0, 0.5, T)
    signs = rng.choice([-3.0, 3.0], T)       # markers: a big spike every 40 steps, small noise between
    return np.where(t % 40 == 8, signs, rng.normal(0, 0.25, T))


# The continuous system h' = A h + B x, y = C h. A is diagonal, so every state is one damped oscillator.
n = np.arange(STATE_SIZE)
lam = -DECAY * (1 + 0.15 * n) + 2j * FREQUENCY * (n + (0.5 if STATE_SIZE > 1 else 0))
B = np.ones(STATE_SIZE)
C = np.full(STATE_SIZE, 1 / STATE_SIZE)


def discretize(dt):
    """Zero-order hold: the exact solution over one step if the input is constant during the step."""
    A_bar = np.exp(lam * dt)
    return A_bar, (A_bar - 1) / lam * B


def step_sizes(x):
    """Mamba: delta_t = softplus(...) of the token. Here it is hand-set to react to large inputs only."""
    return 1.2 * np.log1p(np.exp(6 * abs(x) - 9)) + 0.01


def recurrence(x, dts):
    """Generation: O(1) work and memory per token."""
    h, y = np.zeros(STATE_SIZE, dtype=complex), []
    for x_t, dt in zip(x, dts):
        A_bar, B_bar = discretize(dt)
        if SELECTIVE:
            B_bar = dt * B                   # the simpler rule that Mamba uses
        h = A_bar * h + B_bar * x_t
        y.append(2 * (C @ h).real)           # 2 * real part = this state plus its complex conjugate
    return np.array(y)


def kernel(dt):
    """K[k] = C A_bar^k B_bar: the answer to a single 1 in the input, k steps later."""
    A_bar, B_bar = discretize(dt)
    return 2 * ((A_bar ** t[:, None]) @ (C * B_bar)).real


# --- compute ------------------------------------------------------------
x = make_input()
dts = step_sizes(x) if SELECTIVE else np.full(T, DT)
y = recurrence(x, dts)
K = kernel(DT)
size = 2 * T                                 # zero padding, so that the end does not wrap to the start
y_conv = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(K, size), size)[:T]    # training: all t at once
A_bar = discretize(DT)[0]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["kernel", "eigen"], ["io", "io"], ["dt", "dt"]], figsize=(9, 8.5),
                             width_ratios=[1.5, 1], height_ratios=[1.3, 1.3, 0.6], layout="constrained")
ax["kernel"].axhline(0, color="0.6", lw=1)
ax["kernel"].plot(t, K, "C0")
ax["kernel"].set(title="kernel K" + (" (for the fixed Δ only)" if SELECTIVE else ""), xlabel="lag k",
                 xlim=(0, T))

circle = np.exp(1j * np.linspace(0, 2 * np.pi, 200))
ax["eigen"].plot(circle.real, circle.imag, "--", color="0.5", lw=1, label="unit circle")
ax["eigen"].plot(A_bar.real, A_bar.imag, "o", color="C0", label="eigenvalues of Ā")
ax["eigen"].plot(A_bar.real, -A_bar.imag, "o", color="C0", ms=4, alpha=0.4, label="their conjugates")
ax["eigen"].set(title=f"fixed step Δ = {DT}", aspect="equal", xlim=(-1.15, 1.15), ylim=(-1.15, 1.15))
ax["eigen"].legend(loc="center left")

ax["io"].plot(t, x, color="0.5", lw=1.2, label="input x")
ax["io"].plot(t, y, "C1", lw=2.5, label="output y (recurrence)")
if not SELECTIVE:
    ax["io"].plot(t, y_conv, "C0--", lw=1.4, label="output y (convolution)")
ax["io"].set(title=f"input and output ({INPUT})", xlim=(0, T))
ax["io"].legend(loc="upper right")
ax["dt"].sharex(ax["io"])
ax["dt"].fill_between(t, dts, step="mid", color="C3", alpha=0.6)
ax["dt"].set(title="step size Δ at each token", xlabel="t", ylim=(0, None))

print(f"largest |eigenvalue|   {abs(A_bar).max():.4f}")
print(f"memory 1/(a Δ)         {1 / (DECAY * DT):.1f} steps")
if SELECTIVE:
    print("recurrence vs conv.    n/a: the step size changes, so there is no single kernel")
    print(f"step size              {dts.min():.3f} to {dts.max():.2f}")
else:
    print(f"recurrence vs conv.    largest difference {abs(y - y_conv).max():.0e}")
print(f"largest |output|       {abs(y).max():.3f}")
plt.show()
