"""Spectral analysis & periodograms.

Estimates how the variance of a noisy series is spread over frequencies, with
the raw periodogram or with Welch's method (windowed, averaged segments).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SCENARIO = "hidden"    # hidden (a cycle in red noise), two (two close cycles), leak (strong + very weak), none
WINDOW = "none"        # none (abrupt edges), hann (faded edges)
N = 512                # series length
SEGMENTS = 1           # number of overlapping segments that are averaged
REDNESS = 0.7          # memory of the noise, 0 = white
SECOND_FREQUENCY = 0.11 if SCENARIO == "two" else 0.25
SEED = 4

FIRST_FREQUENCY = 0.1003
AMPLITUDES, NOISE_SD = {"hidden": ([0.7, 0], 1.0), "two": ([1, 1], 0.6),
                        "leak": ([1, 0.005], 0.001), "none": ([0, 0], 1.0)}[SCENARIO]
GRID = 4096            # zero-padding gives a fine frequency grid (it adds no information)


def simulate(rng):
    """Cycles plus red noise: u[t] = redness * u[t-1] + shock, with standard deviation NOISE_SD."""
    u = np.empty(N)
    u[0] = NOISE_SD * rng.normal()
    shocks = NOISE_SD * np.sqrt(1 - REDNESS**2) * rng.normal(size=N)
    for t in range(1, N):
        u[t] = REDNESS * u[t - 1] + shocks[t]
    t = np.arange(N)
    cycles = (AMPLITUDES[0] * np.cos(2 * np.pi * FIRST_FREQUENCY * t + 1)
              + AMPLITUDES[1] * np.cos(2 * np.pi * SECOND_FREQUENCY * t))
    return cycles + u


def welch(x, segments):
    """Average the periodograms of segments that overlap by half."""
    m = 2 * len(x) // (segments + 1)
    fade = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(m) + 0.5) / m)
    window = fade if WINDOW == "hann" else np.ones(m)
    total = 0
    for k in range(segments):
        start = k * m // 2
        piece = window * (x[start:start + m] - x.mean())
        total = total + abs(np.fft.rfft(piece, GRID)) ** 2 / np.sum(window**2)
    return np.fft.rfftfreq(GRID), total / segments, m


def true_noise_spectrum(f):
    return NOISE_SD**2 * (1 - REDNESS**2) / (1 + REDNESS**2 - 2 * REDNESS * np.cos(2 * np.pi * f))


def decibel(power):
    return 10 * np.log10(np.maximum(power, 1e-12))


# --- compute ------------------------------------------------------------
x = simulate(np.random.default_rng(SEED))
f, power, m = welch(x, SEGMENTS)
truth = true_noise_spectrum(f)
cycles = [c for a, c in zip(AMPLITUDES, [FIRST_FREQUENCY, SECOND_FREQUENCY]) if a]


def peak_near(frequency):
    return power[abs(f - frequency) <= 0.004].max()


# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), height_ratios=[1, 2.2], layout="constrained")
show = min(N, 256)
top.plot(x[:show], lw=1.2)
top.set(title=f"the series (first {show} of {N} steps)", xlabel="time", xlim=(0, show))
bottom.plot(f, decibel(power), lw=1.2, label="periodogram" if SEGMENTS == 1 else f"average of {SEGMENTS} periodograms")
bottom.plot(f, decibel(truth), lw=2.2, label="true spectrum of the noise")
for c in cycles:
    bottom.axvline(c, ls="--", color="C2", lw=1.3, label=f"true cycle, period {1 / c:.1f}")
bottom.set(title=f"window: {WINDOW}, segment length {m}", xlabel="frequency (cycles per step)", ylabel="power (dB)",
           xlim=(0, 0.5), ylim=(-75 if SCENARIO == "leak" else -25, max(decibel(power).max(), 6) + 6))
bottom.legend(loc="upper right")

top_peak = 40 + np.argmax(power[40:])               # skip the very lowest frequencies
print(f"highest peak                 f = {f[top_peak]:.3f}, period {1 / f[top_peak]:.1f}")
if cycles:
    print(f"first cycle above noise      {decibel(peak_near(FIRST_FREQUENCY) / true_noise_spectrum(FIRST_FREQUENCY)):.1f} dB")
if SCENARIO == "two":
    between = (f >= FIRST_FREQUENCY) & (f <= SECOND_FREQUENCY)
    lower_peak = min(peak_near(c) for c in cycles)
    print(f"dip between the two peaks    {decibel(lower_peak) - decibel(power[between]).min():.1f} dB")
if SCENARIO == "leak":
    distance = abs(f - SECOND_FREQUENCY)
    around = np.quantile(power[(distance > 0.01) & (distance < 0.04)], 0.9)
    print(f"weak cycle above background  {decibel(peak_near(SECOND_FREQUENCY)) - decibel(around):.1f} dB")
else:                                               # scatter at independent frequencies away from the cycles
    probe = np.arange(0.02, 0.49, 1 / m)
    probe = probe[[all(abs(p - c) > 4 / m + 0.02 for c in cycles) for p in probe]]
    ratio = power[np.round(probe * GRID).astype(int)] / true_noise_spectrum(probe)
    print(f"relative scatter             {ratio.std():.2f}   (theory 1/√K = {1 / np.sqrt(SEGMENTS):.2f})")
print(f"frequency resolution 1/m     {1 / m:.4f}")
plt.show()
