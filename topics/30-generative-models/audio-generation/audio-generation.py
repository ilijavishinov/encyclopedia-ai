"""Audio generation in miniature: a codec, a language model over its codes, and back to sound.

Frames of 10 ms are encoded with principal components and residual vector quantisation. A
table of all contexts in the training music continues the codes; its memory decides whether
notes, and finally the form A A B A, come out right.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CODEBOOKS = 3          # codes per frame
MEMORY = 10            # frames (of 10 ms) that the language model can look back
TUNES = 240            # training tunes of 2.4 s
TESTS = 60             # generated tunes per memory length in the curve
SEED = 3

RATE, FRAME, NOTE, BAR, LENGTH = 8000, 80, 15, 60, 240      # samples per second and frame; frames per ...
ENTRIES, LATENT, MAX_BOOKS = 32, 12, 6
rng = np.random.default_rng(SEED)

# --- training music: two voices, pitches are multiples of 100 Hz -------------
n = np.arange(FRAME)


def wave(pitch, amplitudes):
    return sum(a * np.sin(2 * np.pi * pitch * (i + 1) * n / FRAME) for i, a in enumerate(amplitudes))


def fade(frames, seconds):
    s = np.arange(frames * FRAME)
    return (np.minimum(1, s / 40) * np.exp(-s / (RATE * seconds))).reshape(frames, FRAME)


melody = np.array([wave(h, [0.5, 0.22, 0.1]) for h in (4, 5, 6, 8, 10, 12)])
bass = np.array([wave(h, [0.3, 0.15, 0.08, 0.04]) for h in (2, 3)])
themes = []
for _ in range(40):                          # melodies of four notes that move in small steps
    notes = [rng.integers(6)]
    for step in rng.integers(-2, 3, 3):
        notes.append(int(np.clip(notes[-1] + step, 0, 5)))
    themes.append(notes)
themes = np.array(themes)


def compose(count):
    """Notes (count x 16) in the form A A B A and their sound (count x frames x samples)."""
    a = rng.integers(40, size=count)
    b = (a + rng.integers(1, 40, count)) % 40
    notes = np.stack([themes[a], themes[a], themes[b], themes[a]], 1).reshape(count, 16)
    t = np.arange(LENGTH)
    sound = fade(NOTE, 0.12)[t % NOTE] * melody[notes[:, t // NOTE]]
    sound = sound + fade(BAR, 0.5)[t % BAR] * bass[(t // BAR == 2).astype(int)]
    return notes, sound + 0.02 * rng.normal(size=sound.shape)         # breath noise


# --- codec: linear encoder, then each codebook describes what the previous ones missed ----
songs, sound = compose(TUNES)
sample = sound.reshape(-1, FRAME)[rng.integers(TUNES * LENGTH, size=3000)]
basis = np.linalg.svd(sample, full_matrices=False)[2][:LATENT]        # principal directions


def nearest(book, z):
    return ((z ** 2).sum(1)[:, None] - 2 * z @ book.T + (book ** 2).sum(1)).argmin(1)


books, rest = [], sample @ basis.T
for _ in range(MAX_BOOKS):
    book = rest[rng.choice(len(rest), ENTRIES, replace=False)]
    for _ in range(9):                                                # k-means
        code = nearest(book, rest)
        book = np.array([rest[code == k].mean(0) if (code == k).any() else book[k] for k in range(ENTRIES)])
    books.append(book)
    rest = rest - book[nearest(book, rest)]


def decode(latent, count):
    """Keep only `count` codes per frame and rebuild the sound."""
    total = np.zeros_like(latent)
    for book in books[:count]:
        total += book[nearest(book, latent - total)]
    return total @ basis


# --- language model: a table of everything that followed each context in training ---------
latents = sound.reshape(-1, FRAME) @ basis.T
tokens = nearest(books[0], latents).astype(np.uint8).reshape(TUNES, LENGTH)
tables = {}


def table(memory):
    if memory not in tables:
        tables[memory] = {}
        for s, row in enumerate(tokens):
            for t in range(LENGTH):                                   # (context, does it reach the start?)
                key = row[max(0, t - memory):t].tobytes(), t <= memory
                tables[memory].setdefault(key, []).append(s * LENGTH + t)
    return tables[memory]


def generate(memory):
    """Indices of the training frames whose codes the model writes one after the other."""
    written, source = bytearray(), []
    for t in range(LENGTH):
        m = memory
        while not (options := table(m).get((bytes(written[max(0, t - m):t]), t <= m))):
            m = m // 2                                                # unseen context: look back less far
        source.append(options[rng.integers(len(options))])
        written.append(tokens.flat[source[-1]])
    return np.array(source)


known = {tuple(s) for s in songs}


def judge(source):
    starts = np.flatnonzero(source % NOTE == 0)
    pitch = songs[source // LENGTH, source % LENGTH // NOTE]
    bars = pitch.reshape(4, BAR)
    same = lambda i, j: np.mean(bars[i] == bars[j]) > 0.9
    return (np.mean(np.diff(starts) == NOTE) if len(starts) > 1 else 0,
            same(0, 1) and same(0, 3) and not same(0, 2), tuple(pitch[NOTE // 2::NOTE]) in known)


memories = sorted({1, 3, 10, 20, 40, 70, 120, 240, MEMORY})
curve = {m: np.mean([judge(generate(m)) for _ in range(TESTS)], axis=0) for m in memories}
_, fresh = compose(4)
fresh = fresh.reshape(-1, FRAME)
quality = [10 * np.log10((fresh ** 2).sum() / ((fresh - decode(fresh @ basis.T, q)) ** 2).sum())
           for q in range(1, MAX_BOOKS + 1)]

# --- draw ---------------------------------------------------------------
original, rebuilt = fresh[:LENGTH], decode(fresh[:LENGTH] @ basis.T, CODEBOOKS)
new = decode(latents[generate(MEMORY)], CODEBOOKS)
fig = plt.figure(figsize=(9, 7), layout="constrained")
axes = fig.subplot_mosaic("AA;BB;CD;EE", height_ratios=[1, 1, 1, 0.8])
for name, frames, title in (("A", rebuilt, f"a new tune by the composer, coded with {CODEBOOKS} codes per frame"),
                            ("B", new, f"a tune by the language model, memory {MEMORY * 10} ms")):
    strength = np.abs(np.fft.rfft(frames, axis=1))[:, 1:17].T
    axes[name].imshow(strength, aspect="auto", origin="lower", cmap="Blues", extent=(0, 2.4, 50, 1650))
    axes[name].vlines([0.6, 1.2, 1.8], 50, 1650, color="C1", ls="--")
    axes[name].set(title=title, ylabel="pitch (Hz)")
    axes[name].grid(False)
for k, label in enumerate(["notes of the right length", "form A A B A", "copied from training"]):
    axes["C"].plot(range(len(memories)), [100 * curve[m][k] for m in memories], "o-", ms=4, label=label)
axes["C"].set_xticks(range(len(memories)), [f"{m * 10}" for m in memories])
axes["C"].set(title="what memory is good for", xlabel="memory (ms)", ylabel="%")
axes["C"].legend(fontsize=8)
axes["D"].plot(range(1, MAX_BOOKS + 1), quality, "o-", color="C4")
axes["D"].axvline(CODEBOOKS, color="k", ls=":")
axes["D"].set(title="sound quality", xlabel="codebooks (500 bits per second each)", ylabel="signal to error (dB)", ylim=0)
axes["E"].plot(np.arange(240) / 8, original[31:34].ravel(), lw=4, alpha=0.5, color="C2", label="original")
axes["E"].plot(np.arange(240) / 8, rebuilt[31:34].ravel(), color="C1", label="rebuilt")
axes["E"].set(title="three frames", xlabel="milliseconds")
axes["E"].legend(loc="upper right")

print(f"{CODEBOOKS} codes per frame: {CODEBOOKS * 500} bits per second instead of {RATE * 16:,}")
print("signal to error by number of codebooks: " + ", ".join(f"{q:.1f}" for q in quality) + " dB")
print("memory (ms)   right note length   form A A B A   copied from training")
for m in memories:
    print(f"{m * 10:>11} {curve[m][0]:>18.0%} {curve[m][1]:>14.0%} {curve[m][2]:>18.0%}")
plt.show()
