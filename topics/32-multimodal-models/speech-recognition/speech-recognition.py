"""Speech recognition: from sound to text.

Trains a tiny recognizer with the CTC loss. The training data contains only
sounds and words, never the moment at which a letter was spoken.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WORD = "noon"     # word shown in the figure: any word made of the letters a c e h n o s t
NOISE = 0.3
TEST_SPEED = 1.0  # speaking speed in the test; the training always uses 1
STEPS, BATCH = 300, 12
SEED = 0

LETTERS = "acehnost"
BLANK, BANDS, CONTEXT = len(LETTERS), 12, 2
DICTIONARY = """cat hat noon seat chess ocean toast coat nose tease once hens teeth notes chest stone cheese acne has can
not too see sea the one than then hot cost test east shoe echo scent sonnet tattoo canoe cocoa tent""".split()
rng = np.random.default_rng(SEED)


def bumps(*peaks):
    return sum(height * np.exp(-(((np.arange(BANDS) - centre) / width) ** 2)) for centre, height, width in peaks)


# rough sketches of how the letters sound: energy in 12 frequency bands
SOUND = dict(a=bumps((3.5, 1, 1), (5.5, 0.9, 1)), c=bumps((7, 0.5, 1), (9.5, 0.8, 1.2)), e=bumps((2, 1, 0.9), (8, 0.8, 0.9)),
             h=bumps((5, 0.45, 4)), n=bumps((0.5, 1, 1), (5, 0.35, 1)), o=bumps((2, 1, 0.9), (4, 0.8, 0.8)),
             s=bumps((10.5, 1.1, 1.2)), t=bumps((8, 0.9, 1.6), (4, 0.3, 1.5)))


def speak(word, speed=1.0):
    """A voice that spells the word. Returns the noisy frames and where each letter really was."""
    frames, spans = [np.zeros(BANDS)] * rng.integers(1, 3), []
    for letter in word:
        n = max(2, round(rng.integers(3, 7) / speed))
        loudness = np.full(n, rng.uniform(0.8, 1.2))
        if n > 2:
            loudness[[0, -1]] *= 0.65
        spans.append((len(frames), len(frames) + n))
        frames += [g * SOUND[letter] for g in loudness] + [np.zeros(BANDS)] * max(1, round(rng.integers(1, 3) / speed))
    return np.array(frames) + NOISE * rng.normal(size=(len(frames), BANDS)), spans


def inputs(frames):
    """Each frame together with its two neighbours on both sides, plus a constant."""
    padded = np.pad(frames, ((CONTEXT, CONTEXT), (0, 0)))
    return np.c_[np.hstack([padded[i:len(frames) + i] for i in range(2 * CONTEXT + 1)]), np.ones(len(frames))]


def probabilities(W, frames):
    z = inputs(frames) @ W
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def with_blanks(word):
    z = [BLANK]
    for letter in word:
        z += [LETTERS.index(letter), BLANK]
    return np.array(z)


def moves(z):
    """Allowed steps between positions of z: stay, go on by one, or skip a blank between different letters."""
    n = len(z)
    skip = np.array([s >= 2 and z[s] != BLANK and z[s] != z[s - 2] for s in range(n)])
    return np.eye(n) + np.eye(n, k=1) + np.eye(n, k=2) * skip        # moves[from, to]


def forward(p, z):
    """Add up all timings that spell the text. Returns the scaled alphas and log p(text | sound)."""
    step, alpha, log_p = moves(z), np.zeros((len(p), len(z))), 0.0
    for t in range(len(p)):
        reach = alpha[t - 1] @ step if t else (np.arange(len(z)) < 2).astype(float)
        alpha[t] = reach * p[t, z]
        total = alpha[t].sum()
        if total == 0:
            return alpha, -np.inf                                    # fewer frames than letters
        alpha[t] /= total
        log_p += np.log(total)
    return alpha, log_p + np.log(alpha[-1, -2:].sum() + 1e-300)


def ctc_target(p, word):
    """Probability of every symbol in every frame, given that the text is `word` (forward x backward)."""
    z = with_blanks(word)
    step, (alpha, log_p) = moves(z), forward(p, z)
    beta, target = (np.arange(len(z)) >= len(z) - 2).astype(float), np.zeros_like(p)
    for t in reversed(range(len(p))):
        occupied = alpha[t] * beta
        np.add.at(target[t], z, occupied / (occupied.sum() or 1))
        beta = step @ (beta * p[t, z])
        beta /= beta.max() or 1
    return target, log_p


def read(path):
    """Merge repeated symbols, then delete the blanks."""
    return "".join(LETTERS[k] for t, k in enumerate(path) if k != BLANK and (t == 0 or k != path[t - 1]))


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def best_word(p):
    return max(DICTIONARY, key=lambda w: forward(p, with_blanks(w))[1])


def wrong_letters(W, use_dictionary):
    reading = [best_word(p) if use_dictionary else read(p.argmax(1)) for p in (probabilities(W, f) for _, f in test)]
    return sum(edit_distance(r, w) for r, (w, _) in zip(reading, test)) / sum(len(w) for w, _ in test)


# --- train with Adam --------------------------------------------------------
train = [(w, speak(w)[0]) for w in rng.choice(DICTIONARY, 400)]
test = [(w, speak(w, TEST_SPEED)[0]) for w in rng.choice(DICTIONARY, 60)]
W = np.zeros((BANDS * (2 * CONTEXT + 1) + 1, len(LETTERS) + 1))
m, v, history = np.zeros_like(W), np.zeros_like(W), []
for step in range(STEPS + 1):
    if step % 50 == 0 or step == 20:
        history.append((step, wrong_letters(W, False), wrong_letters(W, True)))
    g = np.zeros_like(W)
    for i in rng.integers(len(train), size=BATCH):
        word, frames = train[i]
        p = probabilities(W, frames)
        g += inputs(frames).T @ (p - ctc_target(p, word)[0]) / BATCH   # gradient of -log p(text | sound)
    m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g**2
    W -= 0.05 * (m / (1 - 0.9 ** (step + 1))) / (np.sqrt(v / (1 - 0.99 ** (step + 1))) + 1e-8)

# --- draw ---------------------------------------------------------------------
frames, spans = speak(WORD, TEST_SPEED)
p = probabilities(W, frames)
path = p.argmax(1)
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(9, 8.5), height_ratios=[1, 1.2, 1], layout="constrained")
top.imshow(frames.T, origin="lower", aspect="auto", vmin=0, vmax=1.4, extent=(0, len(p), 0, BANDS))
for letter, (a, b) in zip(WORD, spans):
    top.add_patch(plt.Rectangle((a, 0), b - a, BANDS, fill=False, ec="C1", lw=2))
    top.text((a + b) / 2, BANDS + 0.4, letter, ha="center", color="C1", weight="bold")
top.set(ylabel="frequency band", xticks=[])
top.set_title("the sound; orange = true letters (never told to the model)", pad=18)
middle.imshow(p.T, aspect="auto", vmin=0, vmax=1, extent=(0, len(p), BLANK + 0.5, -0.5))
middle.plot(np.arange(len(p)) + 0.5, path, "s", mfc="none", mec="C1", ms=8, label="best guess per frame")
middle.set(title=f'per frame "{"".join((LETTERS + "-")[k] for k in path)}", read as "{read(path)}"', xlabel="frame",
           yticks=range(BLANK + 1), yticklabels=[*LETTERS, "blank"])
middle.legend(loc="upper right")
steps, plain, helped = np.array(history).T
bottom.plot(steps, plain, "o-", label="best guess per frame")
bottom.plot(steps, helped, "o-", color="C2", label="best word from the dictionary")
bottom.set(xlabel="training step", ylabel="wrong letters (60 test words)", ylim=(0, 1.1))
bottom.legend()
for ax in (top, middle):
    ax.grid(False)

print(f"wrong letters, best guess per frame   {plain[-1]:.1%}")
print(f"wrong letters, with dictionary        {helped[-1]:.1%}")
print(f'p("{WORD}" | sound), all timings      {np.exp(forward(p, with_blanks(WORD))[1]):.3f}')
print(f"p(single best path)                   {p.max(1).prod():.3f}")
print(f'best dictionary word                  "{best_word(p)}"')
plt.show()
