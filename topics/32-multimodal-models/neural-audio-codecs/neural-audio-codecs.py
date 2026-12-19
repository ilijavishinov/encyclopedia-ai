"""Neural audio codecs: sound as a handful of tokens.

Learns a small linear encoder (PCA) and residual vector quantizers (k-means) from a
synthetic voice, and shows how quality grows with the bitrate on a new sound.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CODEBOOKS_USED = 4      # 1 to 8
ENTRIES = 64            # entries per codebook: 16, 64 or 256
FRAMES_PER_SECOND = 200  # moments per second: 400, 200 or 100
SOUND = "voice"         # voice (a new one) or tune (plucked melody, never trained on)
SEED = 1                # training voice and start of the codebooks

RATE, FEATURES, CODEBOOKS, ROUNDS = 8000, 16, 8, 6
VOWELS = np.array([(730, 1090, 2440), (530, 1840, 2480), (270, 2290, 3010), (570, 840, 2410),   # a e i o
                   (300, 870, 2240), (250, 1500, 2500), (400, 1200, 1600)], float)              # u n r


def voice(seconds, rng):
    """Buzz with gliding pitch and loudness, sent through three gliding resonances."""
    n, knots = seconds * RATE, np.arange(seconds * RATE // 1200 + 2) * 1200
    def glide(values):
        return np.interp(np.arange(n), knots, values)
    mouth = VOWELS[rng.integers(len(VOWELS), size=len(knots))]
    pitch = glide(110 * 2 ** rng.uniform(0, 1.2, len(knots)))
    pulses = np.diff(np.floor(np.cumsum(pitch) / RATE), prepend=0)
    x = (np.convolve(pulses, 0.85 ** np.arange(60))[:n] - pitch / RATE / 0.15) * glide(rng.uniform(0.2, 1, len(knots)))
    for k, bandwidth in enumerate((80, 100, 130)):
        r = np.exp(-np.pi * bandwidth / RATE)
        a, b = 2 * r * np.cos(2 * np.pi * glide(mouth[:, k]) / RATE), -r * r
        gain, y = (1 - a - b) * x, np.zeros(n + 2)
        for i in range(n):
            y[i + 2] = gain[i] + a[i] * y[i + 1] + b * y[i]
        x = y[2:]
    return 0.9 * x / abs(x).max()


def tune():
    x, t = np.zeros(RATE), np.arange(RATE) / RATE
    for k, f in enumerate((262, 330, 392, 523, 392)):
        s = np.maximum(t - 0.2 * k, 0)
        x += np.exp(-5 * s) * np.minimum(1, 200 * s) * sum(
            v * np.sin(2 * np.pi * h * f * s) for h, v in ((1, 1), (2, 0.5), (3, 0.3)))
    return 0.9 * x / abs(x).max()


hop = RATE // FRAMES_PER_SECOND
fade = np.sin(np.pi * (np.arange(2 * hop) + 0.5) / (2 * hop))       # overlapping pieces add up to the original


def pieces(x):
    padded = np.pad(x, (hop, 2 * hop))
    return np.array([padded[i * hop:(i + 2) * hop] * fade for i in range(len(x) // hop + 1)])


def overlap_add(p, n):
    x = np.zeros((len(p) + 2) * hop)
    for i, piece in enumerate(p):
        x[i * hop:(i + 2) * hop] += piece * fade
    return x[hop:hop + n]


def nearest(x, codebook):
    return ((x**2).sum(1)[:, None] - 2 * x @ codebook.T + (codebook**2).sum(1)).argmin(1)


def k_means(x, k, rng):
    codebook = x[rng.integers(len(x), size=k)]
    for _ in range(ROUNDS):
        chosen = nearest(x, codebook)
        for j in range(k):
            members = x[chosen == j]
            codebook[j] = members.mean(0) if len(members) else x[rng.integers(len(x))]
    return codebook


def decibels(x, y):
    return 10 * np.log10((x**2).sum() / ((x - y)**2).sum())


# --- compute --------------------------------------------------------------
rng = np.random.default_rng(SEED)
train = pieces(voice(10, rng))
sound = voice(1, np.random.default_rng(77)) if SOUND == "voice" else tune()
encoder = np.linalg.svd(train[::2], full_matrices=False)[2][:FEATURES]      # best linear encoder; decoder = transpose
train_z, z = train @ encoder.T, pieces(sound) @ encoder.T

rest, rest_train = z.copy(), train_z.copy()                                  # what is still unexplained
tokens, steps, quality = [], [], []
for _ in range(CODEBOOKS):
    codebook = k_means(rest_train, ENTRIES, rng)
    rest_train = rest_train - codebook[nearest(rest_train, codebook)]
    code = nearest(rest, codebook)
    rest = rest - codebook[code]
    tokens.append(code)
    steps.append(codebook[code])
    quality.append(decibels(sound, overlap_add((z - rest) @ encoder, len(sound))))
decoded = overlap_add(sum(steps[:CODEBOOKS_USED]) @ encoder, len(sound))
kbps = FRAMES_PER_SECOND * np.log2(ENTRIES) / 1000 * np.arange(1, CODEBOOKS + 1)

rounding_bits = np.arange(1, 6)                                              # for comparison: round every sample
rounded = [(np.floor(sound * 2**(b - 1)) + 0.5) / 2**(b - 1) for b in rounding_bits]

# --- draw -------------------------------------------------------------------
fig, axes = plt.subplot_mosaic("ww;tt;zq", figsize=(9, 9), height_ratios=[1, 0.9, 1.7], layout="constrained")
frame = len(z) // 2
span = slice(frame * hop - 160, frame * hop + 160)
ms = 1000 * np.arange(len(sound))[span] / RATE
axes["w"].plot(ms, sound[span], color="0.4", label="original")
axes["w"].plot(ms, decoded[span], lw=2, label=f"decoded from {CODEBOOKS_USED} codes per moment")
axes["w"].set(xlabel="ms", title="the wave")
axes["w"].legend(loc="upper right")
axes["t"].imshow(np.array(tokens), aspect="auto", cmap="Blues", extent=(0, 1, CODEBOOKS + 0.5, 0.5))
axes["t"].axhline(CODEBOOKS_USED + 0.5, color="C1", lw=2)
axes["t"].set(title="the tokens (used: above the line)", xlabel="seconds", ylabel="codebook")
axes["t"].grid(False)
path = np.vstack([np.zeros(FEATURES), np.cumsum(steps[:CODEBOOKS_USED], axis=0)[:, frame]])
axes["z"].plot(*train_z[::3, :2].T, ".", color="0.8", ms=3, label="training data")
axes["z"].plot(*path[:, :2].T, "o-", label="one step per codebook")
axes["z"].plot(*z[frame, :2], "x", color="C1", ms=12, mew=3, label="true point")
axes["z"].set(title="one moment as a path", xlabel="feature 1", ylabel="feature 2")
axes["z"].legend()
axes["q"].plot(kbps, quality, "o-", label=f"residual codebooks, {ENTRIES} entries")
axes["q"].plot(8 * rounding_bits, [decibels(sound, r) for r in rounded], "--", color="0.4", label="plain rounding")
axes["q"].plot(kbps[CODEBOOKS_USED - 1], quality[CODEBOOKS_USED - 1], "o", color="C1", ms=10)
axes["q"].set(title="quality against bitrate", xlabel="kbit per second", ylabel="dB", ylim=(0, None))
axes["q"].legend()

used = kbps[CODEBOOKS_USED - 1]
print(f"bitrate          {used:.1f} kbps, {128 / used:.0f} times less than 16-bit samples")
print(f"quality          {quality[CODEBOOKS_USED - 1]:.1f} dB")
print("with 1..8 codes  " + " ".join(f"{q:.1f}" for q in quality) + " dB")
print(f"entries stored   {CODEBOOKS_USED * ENTRIES}, one flat codebook would need {float(ENTRIES)**CODEBOOKS_USED:.1e}")
plt.show()
