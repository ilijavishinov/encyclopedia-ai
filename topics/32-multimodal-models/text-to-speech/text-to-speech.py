"""Text-to-speech: from letters to a voice.

Builds a spoken sentence step by step (phonemes, durations, melody,
spectrogram) and turns the spectrogram into a sound wave with the Griffin-Lim
algorithm. Compares one reading with the average of many readings.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TEXT = "we are early"   # any key of SENTENCES
QUESTION = False        # True: the voice rises at the end
PREDICTION = "one"      # "one" plausible reading or the "average" of all readings
SPEED = 1.0
BASE_PITCH = 170        # Hz
ROUNDS = 60             # Griffin-Lim iterations
SEED = 0
READINGS = 20

SENTENCES = {"we are early": "w iː ɑː r ɜː l iː", "she saw a moon": "ʃ iː s ɔː ə m uː n",
             "see you soon": "s iː j uː s uː n", "hello you": "h ə l oʊ j uː"}
# phoneme: three resonances (Hz), voice, breath, hiss, centre of the hiss (Hz), length (ms)
SOUNDS = {
    "iː": (270, 2290, 3010, 1, 0, 0, 0, 130), "uː": (300, 870, 2240, 1, 0, 0, 0, 140),
    "ɑː": (730, 1090, 2440, 1, 0, 0, 0, 140), "ɔː": (570, 840, 2410, 1, 0, 0, 0, 150),
    "ɜː": (490, 1350, 1690, 1, 0, 0, 0, 130), "oʊ": (480, 880, 2350, 1, 0, 0, 0, 150),
    "ə": (560, 1300, 2450, 0.8, 0, 0, 0, 70), "l": (360, 1100, 2600, 0.6, 0, 0, 0, 70),
    "r": (400, 1200, 1600, 0.6, 0, 0, 0, 70), "m": (250, 1000, 2200, 0.4, 0, 0, 0, 80),
    "n": (250, 1500, 2500, 0.4, 0, 0, 0, 90), "w": (300, 650, 2200, 0.6, 0, 0, 0, 70),
    "j": (270, 2200, 3000, 0.6, 0, 0, 0, 60), "h": (500, 1500, 2500, 0, 0.35, 0, 0, 70),
    "s": (400, 1700, 2600, 0, 0, 0.5, 3500, 120), "ʃ": (400, 1700, 2600, 0, 0, 0.6, 2500, 120),
}
RATE, WINDOW, HOP, N_FFT = 8000, 400, 100, 512
fade = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(WINDOW) + 0.5) / WINDOW))
rng = np.random.default_rng(SEED)

# 1. text -> phonemes, 2. durations -> number of samples and frames
phonemes = SENTENCES[TEXT].split()
borders = np.r_[0, np.cumsum([round(SOUNDS[p][7] * RATE / 1000 / SPEED) for p in phonemes])]
n, frames = borders[-1], borders[-1] // HOP + 1
owner = np.searchsorted(borders, np.arange(n), side="right") - 1      # which phoneme owns each sample


def melody():
    """Semitones above the base pitch: slow fall, two random accents, and the end of the sentence."""
    u = np.linspace(0, 1, frames)
    st = rng.normal(0, 1.5) - 3 * u + (9 if QUESTION else -3) / (1 + np.exp(-25 * (u - 0.86)))
    for k in range(2):
        centre, width, height = 0.12 + 0.38 * k + 0.3 * rng.random(), rng.uniform(0.07, 0.12), rng.normal(2, 4.5)
        st += height * np.exp(-(((u - centre) / width) ** 2))
    return st


def speak(semitones):
    """A small formant synthesizer: buzz or noise through three moving resonances, plus hiss."""
    table = np.array([SOUNDS[p] for p in phonemes], dtype=float)
    middle = (borders[:-1] + borders[1:]) / 2
    inner = np.stack([np.maximum(borders[:-1] + 200, middle - 1e-3), np.minimum(borders[1:] - 200, middle + 1e-3)])
    knots, rows = np.sort(inner, 0).T.ravel(), np.repeat(np.arange(len(phonemes)), 2)
    f1, f2, f3, voice, breath, hiss = (np.interp(np.arange(n), knots, table[rows, j]) for j in range(6))
    pitch = BASE_PITCH * 2 ** (np.interp(np.arange(n) / HOP, np.arange(frames), semitones) / 12)
    pulses = np.diff(np.floor(0.5 + np.cumsum(pitch) / RATE), prepend=0)      # one pulse per period
    buzz = np.convolve(pulses, 0.85 ** np.arange(60))[:n] - pitch / RATE / 0.15
    x = voice * buzz + 0.6 * breath * rng.normal(size=n)
    for f, bandwidth in ((f1, 80), (f2, 100), (f3, 140)):
        x = resonance(x, f, np.exp(-np.pi * bandwidth / RATE), unit_gain=True)
    centre = table[owner, 6]
    x += 0.09 * hiss * resonance(rng.normal(size=n), np.where(centre > 0, centre, 3000), 0.75)
    return x * np.minimum(1, np.minimum(np.arange(n) / 240, np.arange(n)[::-1] / 480))


def resonance(x, frequency, r, unit_gain=False):
    a, b = (2 * r * np.cos(2 * np.pi * frequency / RATE)).tolist(), -r * r
    y, p, q = [], 0.0, 0.0
    for v, ai in zip(x.tolist(), a):
        p, q = ((1 - ai - b) * v if unit_gain else v) + ai * p + b * q, p
        y.append(p)
    return np.array(y)


starts = np.arange(frames)[:, None] * HOP + np.arange(WINDOW)          # sample numbers of every piece


def stft(x):
    padded = np.pad(x, (WINDOW // 2, WINDOW))
    return np.fft.rfft(padded[starts] * fade, N_FFT)


def istft(Z):
    """Put the overlapping pieces back together."""
    x, weight = np.zeros(n + 2 * WINDOW), np.zeros(n + 2 * WINDOW)
    np.add.at(x, starts, np.fft.irfft(Z, N_FFT)[:, :WINDOW] * fade)
    np.add.at(weight, starts, np.broadcast_to(fade**2, starts.shape))
    return (x / np.where(weight > 1e-3, weight, 1))[WINDOW // 2:WINDOW // 2 + n]


def griffin_lim(S, rounds):
    phase, mismatch = rng.uniform(0, 2 * np.pi, S.shape), []
    for _ in range(rounds + 1):
        x = istft(S * np.exp(1j * phase))                               # wanted loudness, current phases
        Z = stft(x)
        phase = np.angle(Z)                                             # keep only the phases
        mismatch.append(np.linalg.norm(abs(Z) - S) / np.linalg.norm(S))
    return x, mismatch


def clearness(S):
    """Height of the harmonics above the gaps beside them (dB), in voiced frames, 150 to 1500 Hz."""
    level, half = 20 * np.log10(S[voiced] + 1e-4), round(BASE_PITCH * N_FFT / RATE / 2)
    near = np.lib.stride_tricks.sliding_window_view(level[:, 10 - half:96 + half], 2 * half + 1, axis=1)
    return (near.max(-1) - near.min(-1)).mean()


# --- compute ----------------------------------------------------------------
melodies = np.array([melody() for _ in range(READINGS)])
recordings = np.array([abs(stft(speak(m))) for m in melodies])          # 20 "recordings" of the same text
voiced = np.array([SOUNDS[phonemes[owner[min(t * HOP, n - 1)]]][3] > 0.5 for t in range(frames)])
if PREDICTION == "one":
    target, chosen = recordings[0], melodies[0]
else:                                        # what a model trained with squared error converges to
    target, chosen = recordings.mean(0), melodies.mean(0)
wave, mismatch = griffin_lim(target, ROUNDS)

# --- draw ---------------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["pitch", "pitch"], ["spectrogram", "spectrogram"], ["wave", "error"]], figsize=(9, 8.5),
                             height_ratios=[1.1, 1.2, 1], layout="constrained")
seconds = np.arange(frames) * HOP / RATE
hz = np.where(np.array([SOUNDS[phonemes[owner[min(t * HOP, n - 1)]]][3] > 0 for t in range(frames)]), 1.0, np.nan)
for m in melodies:
    ax["pitch"].plot(seconds, BASE_PITCH * 2 ** (m / 12) * hz, color="0.75", lw=0.8)
ax["pitch"].plot(seconds, BASE_PITCH * 2 ** (chosen / 12) * hz, color="C1", lw=3, label=f"prediction: {PREDICTION}")
ax["pitch"].set(title="20 readings of the same text", ylabel="pitch (Hz)", xlim=(0, n / RATE), xlabel="time (s)")
ax["pitch"].legend(loc="upper right")
for p, a, b in zip(phonemes, borders, borders[1:]):
    ax["pitch"].axvline(a / RATE, color="0.6", lw=0.8)
    ax["pitch"].text((a + b) / 2 / RATE, 0.03, p, transform=ax["pitch"].get_xaxis_transform(), ha="center", fontsize=12)
ax["spectrogram"].imshow(20 * np.log10(target.T / target.max() + 1e-6), origin="lower", aspect="auto", vmin=-50, vmax=0,
                         extent=(0, n / RATE, 0, RATE / 2))
ax["spectrogram"].set(title=f'spectrogram for "{TEXT}"', ylabel="Hz")
ax["spectrogram"].grid(False)
longest = max((b - a, (a + b) // 2) for p, a, b in zip(phonemes, borders, borders[1:]) if SOUNDS[p][3] == 1)[1]
ax["wave"].plot(np.arange(320) / 8, wave[longest - 160:longest + 160])
ax["wave"].set(title=f"the wave after {ROUNDS} rounds (40 ms)", xlabel="ms", yticks=[])
ax["error"].plot(mismatch)
ax["error"].set(title="Griffin-Lim", xlabel="round", ylabel="mismatch", ylim=(0, None))

print(f'"{TEXT}" = {" ".join(phonemes)}, {frames} frames, {n / RATE:.2f} s')
typical = melodies[:, voiced].std(1).mean()
print(f"pitch movement           {chosen[voiced].std():.1f} semitones (typical single reading {typical:.1f})")
print(f"clearness of harmonics   {clearness(target):.0f} dB")
print(f"vocoder mismatch         {mismatch[0]:.0%} at the start, {mismatch[-1]:.0%} after {ROUNDS} rounds")
plt.show()
