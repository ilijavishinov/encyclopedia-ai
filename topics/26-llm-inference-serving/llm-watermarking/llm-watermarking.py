"""Watermarking LLM text.

Writes nonsense texts with a secret statistical mark, changes some of the words
afterwards, and tests how reliably a detector that knows the key finds them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "green"          # green (Kirchenbauer et al.) or gumbel (Aaronson)
DELTA = 2.0               # strength of the green-list bonus
GAMMA = 0.5               # share of green words
FREEDOM = 0.7             # 0 = only one word fits at each position, 1 = many words fit
LENGTH = 150              # words per text
EDITED = 0.0              # share of words replaced by random words afterwards
SEED = 1

WORDS = 97                # size of the vocabulary
TEXTS = 300               # texts of each kind
ALARM = 4                 # z-score above which the detector says "marked"

rng = np.random.default_rng(SEED)
logits = rng.gumbel(size=(60, WORDS)) * (5 * (1 - FREEDOM) + 0.6)        # 60 invented next-word distributions
MODEL = np.exp(logits - logits.max(1, keepdims=True))
MODEL /= MODEL.sum(1, keepdims=True)

# The key: one secret number per pair (previous word, next word). Real systems use a hash function for it.
SECRET = np.random.default_rng(20240).random((WORDS, WORDS))


def write(marked):
    """TEXTS texts at once, as an array of word numbers. The first column is only the start word."""
    text = [rng.integers(WORDS, size=TEXTS)]
    for _ in range(LENGTH):
        p, r = MODEL[rng.integers(60, size=TEXTS)], SECRET[text[-1]]
        if marked and METHOD == "gumbel":
            text.append((np.log(r) / p).argmax(1))                         # same winner as r ** (1 / p)
            continue
        if marked:
            p = p * np.exp(DELTA * (r < GAMMA))
            p = p / p.sum(1, keepdims=True)
        text.append((p.cumsum(1) > rng.random((TEXTS, 1)) * 0.999999).argmax(1))
    return np.array(text).T


def points(text):
    """What the detector sees: one number per word, computed from the key alone."""
    r = SECRET[text[:, :-1], text[:, 1:]]
    return (r < GAMMA).astype(float) if METHOD == "green" else -np.log(1 - r)


def z_scores(text):
    """z-score after 1, 2, 3, ... words."""
    mean, var = (GAMMA, GAMMA * (1 - GAMMA)) if METHOD == "green" else (1, 1)
    t = np.arange(1, LENGTH + 1)
    return (points(text).cumsum(1) - mean * t) / np.sqrt(var * t)


# --- compute ------------------------------------------------------------
original = write(marked=True)
edited = np.where(rng.random(original.shape) < EDITED, rng.integers(WORDS, size=original.shape), original)
plain = write(marked=False)
z_marked, z_plain = z_scores(edited), z_scores(plain)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["curves", "curves"], ["scores", "found"]], figsize=(9, 7),
                             layout="constrained")
t = np.arange(1, LENGTH + 1)
ax["curves"].plot(t, z_plain[:15].T, color="0.6", lw=0.7)
ax["curves"].plot(t, z_marked[:15].T, color="C0", lw=0.7)
ax["curves"].plot(t, z_marked.mean(0), color="C0", lw=3,
                  label=f"marked, {EDITED:.0%} of the words replaced (mean)")
ax["curves"].plot(t, z_plain.mean(0), color="0.3", lw=3, label="without watermark (mean)")
ax["curves"].axhline(ALARM, color="C3", ls="--", label=f"alarm at z = {ALARM}")
ax["curves"].set(title=f"{METHOD}: the evidence grows with the length", xlabel="words read", ylabel="z-score")
ax["curves"].legend()
bins = np.linspace(-4, max(6, z_marked[:, -1].max()) + 0.5, 45)
ax["scores"].hist(z_plain[:, -1], bins, color="0.6", label="without watermark")
ax["scores"].hist(z_marked[:, -1], bins, color="C0", alpha=0.75, label="marked")
ax["scores"].axvline(ALARM, color="C3", ls="--")
ax["scores"].set(title=f"after {LENGTH} words", xlabel="z-score", ylabel="texts")
ax["scores"].legend()
ax["found"].plot(t, (z_marked > ALARM).mean(0), color="C0", label="marked texts")
ax["found"].plot(t, (z_plain > ALARM).mean(0), color="0.4", label="false alarms")
ax["found"].set(title="share of texts above the alarm line", xlabel="words read", ylabel="share",
                ylim=(-0.03, 1.03))
ax["found"].legend()

print(f"marked texts found: {(z_marked[:, -1] > ALARM).mean():.0%}, "
      f"false alarms: {(z_plain[:, -1] > ALARM).sum()} of {TEXTS}")
name = "green words" if METHOD == "green" else "points per word"
print(f"{name}: marked {points(original).mean():.2f}, after editing {points(edited).mean():.2f}, "
      f"without watermark {points(plain).mean():.2f}")
plt.show()
