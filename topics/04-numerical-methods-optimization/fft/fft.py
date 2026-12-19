"""Fast Fourier transform (radix-2 Cooley-Tukey).

Runs the FFT stage by stage, draws its butterfly diagram with the numbers that
flow through it, and times it against the direct N² Fourier sum.
"""
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N = 16                # transform length: 8 or 16 for a readable diagram (any power of two works)
SIGNAL = "two tones"  # cosine, two tones, impulse, square wave, noise
STAGE = 4             # stages shown as computed, 0 .. log2(N)
TIMED = range(5, 13)  # run-time test for N = 2**5 .. 2**12
SEED = 5

STAGES = int(np.log2(N))
STAGE = min(STAGE, STAGES)
rng = np.random.default_rng(SEED)
t = np.arange(N) / N
x = {"cosine": np.cos(2 * np.pi * t),
     "two tones": np.cos(2 * np.pi * 2 * t) + 0.6 * np.sin(2 * np.pi * 5 * t),
     "impulse": (np.arange(N) == 0).astype(float),
     "square wave": np.where(t < 0.5, 1.0, -1.0),
     "noise": rng.normal(size=N)}[SIGNAL]


def bit_reversal(n):
    """Positions 0..n-1 with their binary digits reversed, e.g. 001 -> 100."""
    order = np.array([0])
    while len(order) < n:
        order = np.r_[2 * order, 2 * order + 1]     # even-indexed samples first, then the odd ones
    return order


def fft_stages(x):
    """Array after the reordering and after each stage; the last one is the transform."""
    a = x[bit_reversal(len(x))].astype(complex)
    history = [a]
    size = 2
    while size <= len(a):                           # merge pairs of half-size transforms
        half = size // 2
        twiddle = np.exp(-2j * np.pi * np.arange(half) / size)
        blocks = a.reshape(-1, size)                # one row per transform of this size
        upper, lower = blocks[:, :half], blocks[:, half:] * twiddle
        a = np.hstack([upper + lower, upper - lower]).ravel()   # the butterfly
        history.append(a)
        size *= 2
    return history


def naive_dft(x):
    """The definition: correlate x with one rotating clock hand per frequency."""
    n = len(x)
    roots = np.exp(-2j * np.pi * np.arange(n) / n)
    return np.array([roots[(k * np.arange(n)) % n] @ x for k in range(n)])


def seconds(function, x, repeats):
    """Fastest of several runs (the least disturbed one)."""
    times = []
    for _ in range(repeats):
        t0 = perf_counter()
        function(x)
        times.append(perf_counter() - t0)
    return min(times)


# --- compute ------------------------------------------------------------
history = fft_stages(x)
X = history[-1]
signals = [rng.normal(size=2**b) for b in TIMED]
time_fft = np.array([seconds(fft_stages, s, 20) for s in signals])
time_dft = np.array([seconds(naive_dft, s, 2) for s in signals])
error = max(abs(fft_stages(s)[-1] - naive_dft(s)).max() for s in signals)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["flow", "spectrum", "cost"]], figsize=(12, 5.6), width_ratios=[2.2, 0.8, 1.6],
                             layout="constrained")
flow = ax["flow"]
for stage in range(1, STAGES + 1):
    size, half = 2**stage, 2**(stage - 1)
    active = stage == STAGE
    style = dict(color="C0", lw=1.5) if active else dict(color="0.5", lw=0.8, alpha=0.6 if stage < STAGE else 0.2)
    for top in range(N):
        j = top % size
        if j >= half:
            continue
        low = top + half                            # this butterfly joins rows top and low
        for a, b in [(top, top), (low, top), (top, low), (low, low)]:
            flow.plot([stage - 1, stage], [a, b], zorder=1, **style)
        if active:
            flow.text(stage - 1.1, low, f"$W_{{{size}}}^{{{j}}}$", color="C0", fontsize=9, ha="right", va="center",
                      bbox=dict(color="white", pad=0.5))       # the lower input is multiplied by this twiddle
for stage, values in enumerate(history):
    size = abs(values) / abs(values).max()          # scaled per stage
    shown = stage <= STAGE
    color = np.where(size < 1e-9, "0.8", np.where(values.real >= 0, "C7", "C0")) if shown else "0.85"
    flow.scatter(np.full(N, stage), range(N), s=12 + 130 * size * (size > 1e-9) * shown, c=color, zorder=2)
flow.set(title=f"{SIGNAL}: butterflies, stage {STAGE} of {STAGES} in blue\n"
               "(dot: red = real part > 0, blue < 0, grey = zero)", ylim=(N - 0.4, -0.6),
         xticks=range(STAGES + 1), xticklabels=["input"] + [f"stage {s}" for s in range(1, STAGES + 1)],
         yticks=range(N), yticklabels=[f"x[{n}]  {n:0{STAGES}b}" for n in bit_reversal(N)])
flow.grid(False)

ax["spectrum"].barh(range(N), abs(X), 0.6, color="C1")
ax["spectrum"].set(title="result |X[k]|", ylim=(N - 0.4, -0.6), yticks=range(N), ylabel="frequency k")

b = np.arange(3, 17)
naive_cost, fft_cost = 4.0**b, 2.0**b / 2 * b
ax["cost"].semilogy(b, naive_cost, color="C7", label="naive DFT: N²")
ax["cost"].semilogy(b, fft_cost, color="C0", label="FFT: (N/2)·log₂N")
for measured, cost, color in [(time_dft, naive_cost, "C7"), (time_fft, fft_cost, "C0")]:
    # shift the timings to meet the curve at the largest N; for small N the overhead of calling NumPy dominates
    scale = cost[b == TIMED[-1]][0] / measured[-1]
    ax["cost"].semilogy(TIMED, measured * scale, "o", color=color, ms=5)
ax["cost"].plot([], [], "o", color="0.5", label="measured time, shifted to\nmeet the curve at the largest N")
ax["cost"].set(title="cost", xlabel="log₂ N", ylabel="complex multiplications")
ax["cost"].legend(loc="upper left")

big = 2**TIMED[-1]
print(f"multiplications at N = {N}:   naive {N * N}, FFT {N // 2 * STAGES}")
fewer = big**2 / (big // 2 * TIMED[-1])
print(f"multiplications at N = {big}: naive {big**2}, FFT {big // 2 * TIMED[-1]} ({fewer:.0f} times fewer)")
print(f"measured at N = {big}:        naive {1e3 * time_dft[-1]:.0f} ms, FFT {1e3 * time_fft[-1]:.2f} ms")
print(f"largest |FFT − DFT|           {error:.1e}")
print("nonzero values per stage     ", [int((abs(a) > 1e-9).sum()) for a in history])
print("|X[k]|, k = 0 .. N/2         ", np.round(abs(X[:N // 2 + 1]), 2))
plt.show()
