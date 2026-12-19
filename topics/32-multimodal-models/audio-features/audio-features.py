"""Audio features: spectrograms, mel scale & MFCCs.

Synthesizes vowels, computes spectrogram, log-mel bands and MFCCs from scratch,
and measures which of them react to the vowel and which to the pitch of the voice.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SOUND = "vowels"    # vowels, tones (two close tones and two clicks), sweep (rising tone)
WINDOW = 256        # samples per piece: 64, 128, 256, 512 or 1024 (8 to 128 ms)
PITCH = 120         # pitch of the voice in Hz, 80 to 300
MEL_BANDS = 40
MFCCS = 13          # cosine coefficients kept
MOMENT = 0.1        # seconds; the moment shown in the middle plot

RATE, HOP, N_FFT = 8000, 80, 1024
VOWELS = {"a": (730, 1090, 2440), "e": (530, 1840, 2480), "i": (270, 2290, 3010),   # resonances in Hz,
          "o": (570, 840, 2410), "u": (300, 870, 2240)}                              # Peterson & Barney (1952)


def resonance(x, frequency, bandwidth):
    """A two-pole filter that rings at one frequency, like the air in the mouth."""
    r = np.exp(-np.pi * bandwidth / RATE)
    a, b = 2 * r * np.cos(2 * np.pi * frequency / RATE), -r * r
    y = np.zeros(len(x) + 2)
    for i, v in enumerate(x):
        y[i + 2] = (1 - a - b) * v + a * y[i + 1] + b * y[i]
    return y[2:]


def vowel(name, n, pitch):
    """Buzz of the vocal cords (one pulse per period), then three resonances."""
    turns = np.floor(0.5 + pitch / RATE * np.arange(1, n + 1))
    pulses = np.diff(turns, prepend=0)
    buzz = np.convolve(pulses, 0.85 ** np.arange(60))[:n] - 0.1
    for frequency, bandwidth in zip(VOWELS[name], (80, 100, 130)):
        buzz = resonance(buzz, frequency, bandwidth)
    return buzz


def make_sound():
    t = np.arange(RATE) / RATE
    if SOUND == "tones":
        x = 0.3 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 1100 * t)
        x[[4000, 4240]] += 12
        return x
    if SOUND == "sweep":
        return 0.5 * np.sin(2 * np.pi * (200 * t + 1700 * t**2))
    ramp = np.minimum(1, np.minimum(np.arange(1600), np.arange(1600)[::-1]) / 160)
    x = np.concatenate([ramp * vowel(v, 1600, PITCH) for v in VOWELS])
    return x / abs(x).max()


def power_spectrum(x, centre):
    """Cut out one piece, fade it in and out, Fourier-transform it."""
    padded = np.pad(x, WINDOW)
    piece = padded[centre + WINDOW // 2:centre + WINDOW // 2 + WINDOW]
    fade = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(WINDOW) + 0.5) / WINDOW)
    return abs(np.fft.rfft(piece * fade * 2 / WINDOW, N_FFT)) ** 2


def mel(hz):
    return 2595 * np.log10(1 + hz / 700)


def mel_filters(n):
    """Triangles with equal spacing on the mel scale; each one averages the energy under it."""
    edges = 700 * (10 ** (mel(RATE / 2) * np.arange(n + 2) / (n + 1) / 2595) - 1)
    f = np.arange(N_FFT // 2 + 1) * RATE / N_FFT
    up = (f - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - f) / (edges[2:] - edges[1:-1])[:, None]
    triangles = np.maximum(0, np.minimum(up, down))
    for j in np.flatnonzero(triangles.sum(1) == 0):        # band narrower than one FFT bin
        triangles[j, round(edges[j + 1] * N_FFT / RATE)] = 1
    return triangles / triangles.sum(1, keepdims=True), edges[1:-1]


def db(power):
    return 10 * np.log10(power + 1e-7)


filters, centres = mel_filters(MEL_BANDS)
j = np.arange(MEL_BANDS)
cosines = np.cos(np.pi * np.arange(MEL_BANDS)[:, None] * (j + 0.5) / MEL_BANDS)     # row k = ripple number k


def log_mel(power):
    return db(filters @ power)


def mfcc(power):
    return cosines @ log_mel(power)


# --- compute --------------------------------------------------------------
x = make_sound()
spectrogram = np.array([power_spectrum(x, int((t + 0.5) * HOP)) for t in range(100)])
now = spectrogram[int(MOMENT * 100)]
c = mfcc(now)
kept = min(MFCCS, MEL_BANDS)
envelope = (c[0] + 2 * c[1:kept] @ cosines[1:kept]) / MEL_BANDS                     # back from the kept MFCCs

# what do the features react to? the same vowels at 24 pitches
features = {"full log-spectrum": lambda p: db(p) - db(p).mean(),
            f"{MEL_BANDS} log-mel bands": lambda p: log_mel(p) - log_mel(p).mean(),
            f"first {kept} MFCCs": lambda p: mfcc(p)[1:max(2, kept)]}
examples = [power_spectrum(vowel(v, 1800, 120), 1300) for v in VOWELS]
others = [[power_spectrum(vowel(v, 1800, f), 1300) for v in VOWELS] for f in np.linspace(80, 300, 24)]
ratio = {}
for name, feature in features.items():
    ref = np.array([feature(p) for p in examples])
    new = np.array([[feature(p) for p in row] for row in others])                   # (pitch, vowel, feature)
    same_vowel = np.linalg.norm(new - ref, axis=-1).mean()
    pairs = np.linalg.norm(new[:, :, None] - new[:, None], axis=-1)                  # different vowels, same pitch
    ratio[name] = pairs.sum() / (24 * 5 * 4) / same_vowel

# --- draw -------------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(9, 8.5), height_ratios=[1.2, 1.2, 0.6], layout="constrained")
loud = 10 * np.log10(spectrogram.T / spectrogram.max() + 1e-12)
top.imshow(loud, origin="lower", aspect="auto", vmin=-60, vmax=0, extent=(0, 1, 0, RATE / 2))
top.axvline(MOMENT, color="C1", lw=2)
top.set(title=f"spectrogram ({SOUND}), window {1000 * WINDOW // RATE} ms", xlabel="time (s)", ylabel="Hz")
top.grid(False)
f = np.arange(N_FFT // 2 + 1) * RATE / N_FFT
middle.plot(f, db(now), color="0.5", lw=1, label="spectrum at the orange line")
middle.plot(centres, log_mel(now), "o", ms=4, label=f"{MEL_BANDS} mel bands")
middle.plot(centres, envelope, lw=3, label=f"shape kept by {kept} MFCCs")
if SOUND == "vowels":
    for k, resonance_hz in enumerate(VOWELS[list(VOWELS)[int(MOMENT * 5)]]):
        middle.axvline(resonance_hz, color="C2", ls="--", label="true resonances" if k == 0 else None)
middle.set(xlabel="frequency (Hz)", ylabel="energy (dB)", ylim=(db(now).max() - 62, db(now).max() + 6), xlim=(0, RATE / 2))
middle.legend(loc="upper right")
bars = bottom.barh(list(ratio), list(ratio.values()), color=["0.5", "C0", "C1"])
bottom.bar_label(bars, fmt="%.1f", padding=4)
bottom.axvline(1, color="k", ls="--", lw=1)
bottom.invert_yaxis()
bottom.set(title="what the features react to", xlabel="effect of the vowel / effect of the pitch")

print(f"window            {1000 * WINDOW / RATE:.0f} ms, tones closer than {2 * RATE / WINDOW:.0f} Hz merge")
print(f"numbers per second  sound {RATE}, log-mel {100 * MEL_BANDS}, MFCC {100 * kept}")
for name, r in ratio.items():
    print(f"{name:<20}vowel / pitch effect {r:.2f}")
plt.show()
