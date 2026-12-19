"""Fourier series: any repeating signal is a sum of sine waves.

Computes the Fourier coefficients of a signal by projecting it onto sines and
cosines, then rebuilds the signal from the first few of them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WAVE = "square"      # square, sawtooth, triangle, pulse, half sine, or your own (add it to WAVES)
HARMONICS = 5        # highest frequency used in the sum (0 to 60)

WAVES = {            # one period, for t between -pi and pi
    "square": lambda t: np.where(t >= 0, 1.0, -1.0),
    "sawtooth": lambda t: t / np.pi,
    "triangle": lambda t: 1 - 2 * abs(t) / np.pi,
    "pulse": lambda t: (abs(t) < 0.5).astype(float),
    "half sine": lambda t: np.maximum(0, np.sin(t)),
}
MAX_K = 60
POINTS = 512         # samples per period

t = -np.pi + 2 * np.pi * np.arange(POINTS) / POINTS
k = np.arange(MAX_K + 1)
cosines, sines = np.cos(np.outer(k, t)), np.sin(np.outer(k, t))   # row k: the wave of frequency k


def coefficients(f):
    """Multiply the signal by every wave and average over the period (times 2)."""
    return 2 * cosines @ f / POINTS, 2 * sines @ f / POINTS


def rebuild(a, b, K):
    """Average level plus the waves of frequency 1 to K."""
    return a[0] / 2 + a[1:K + 1] @ cosines[1:K + 1] + b[1:K + 1] @ sines[1:K + 1]


# --- compute ------------------------------------------------------------
signal = WAVES[WAVE](t)
a, b = coefficients(signal)
partial = rebuild(a, b, HARMONICS)
amplitude = np.hypot(a, b)
amplitude[0] = abs(a[0] / 2)
errors = np.array([np.mean((signal - rebuild(a, b, K)) ** 2) for K in k])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["signal", "signal"], ["spectrum", "error"]], figsize=(9, 7),
                             height_ratios=[1.5, 1], layout="constrained")
for j in range(1, min(HARMONICS, 12) + 1):
    if amplitude[j] > 1e-3:
        ax["signal"].plot(t, a[j] * cosines[j] + b[j] * sines[j], color="C2", lw=1, alpha=0.6)
ax["signal"].plot([], [], color="C2", lw=1, label="individual harmonics (first 12)")
ax["signal"].plot(t, signal, "k--", lw=1.5, label="target f(t)")
ax["signal"].plot(t, partial, color="C0", lw=2.2, label=f"sum up to k = {HARMONICS}")
ax["signal"].set(title=f"{WAVE} wave from its harmonics", xlabel="t", ylim=(-1.6, 1.9))
ax["signal"].set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ["−π", "−π/2", "0", "π/2", "π"])
ax["signal"].legend(ncols=3, loc="upper center")

used = k[:31] <= HARMONICS
ax["spectrum"].bar(k[:31], amplitude[:31], color=np.where(used, "C0", "0.8"))
ax["spectrum"].set(title="amplitude spectrum (blue = used in the sum)", xlabel="frequency k",
                   ylabel="√(aₖ² + bₖ²)")
ax["error"].plot(k, errors, color="C1")
ax["error"].plot(HARMONICS, errors[HARMONICS], "o", color="C1", label=f"now: K = {HARMONICS}")
ax["error"].set(title="what is still missing", xlabel="highest frequency K in the sum",
                ylabel="mean squared error")
ax["error"].legend()

print(f"{'k':>3}{'a_k':>10}{'b_k':>10}")
for j in range(6):
    print(f"{j:>3}{a[j]:>10.4f}{b[j]:>10.4f}".replace("-0.0000", " 0.0000"))
print(f"\nsum up to k = {HARMONICS}")
print(f"mean squared error   {errors[HARMONICS]:.4f}")
print(f"energy captured      {1 - errors[HARMONICS] / np.mean(signal**2):.1%}")
print(f"overshoot            {partial.max() - signal.max():.3f} above the highest point of the signal")
plt.show()
